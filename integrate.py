#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
串联水下图像增强与缺陷检测模块（实验 + 可视化界面）
用法：
    python integrate.py --mode run      # 运行完整实验，生成所有结果和评估指标
    python integrate.py --mode gui      # 启动 GUI 界面，查看结果对比
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk
from tkinter import Tk, Label, Button, Frame, LEFT, RIGHT, BOTH
from ultralytics import YOLO

# ---------------------------- 固定路径配置（可根据需要修改） ----------------------------
PROJECT_ROOT = Path(__file__).parent

# 原始图像与标注
BASE_IMAGES_DIR = PROJECT_ROOT / "test" / "base" / "images"
BASE_LABELS_DIR = PROJECT_ROOT / "test" / "base" / "labels"

# 实验结果输出目录
ENHANCED_DIR = PROJECT_ROOT / "test" / "result" / "enhance"          # 增强后的图像
NOENHANCE_DIR = PROJECT_ROOT / "test" / "result" / "noenhance"      # 无增强的检测结果图
WITHENHANCE_DIR = PROJECT_ROOT / "test" / "result" / "withenhance"  # 增强后的检测结果图
INF_DIR = PROJECT_ROOT / "test" / "inf"                             # 评估指标 JSON

# 模型路径
ENHANCE_MODEL_CKPT = PROJECT_ROOT / "enhance" / "weights" / "UIEC2Net" / "best.ckpt"
DETECT_WEIGHTS = PROJECT_ROOT / "detect" / "runs" / "train" / "weights" / "best.pt"

# 图像增强参数（与训练保持一致）
CROP_SIZE = 256
INPUT_NORM = False          # 输出 [0,1]
CONF_THRES = 0.25

# ----------------------------------------------------------------------------------

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_enhance_model(device):
    """加载 UIEC2Net+ECA 增强模型"""
    sys.path.insert(0, str(PROJECT_ROOT / "enhance"))
    from enhance.models.UIEC2Net import UIEC2Net

    model = UIEC2Net().to(device)
    ckpt = torch.load(ENHANCE_MODEL_CKPT, map_location=device)
    state_dict = ckpt.get('state_dict', ckpt)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('model.'):
            new_state_dict[k[6:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    print(f"增强模型已加载: {ENHANCE_MODEL_CKPT}")
    return model

def preprocess_image(img_bgr, crop_size=CROP_SIZE, norm=INPUT_NORM):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    if h != crop_size or w != crop_size:
        img_rgb = cv2.resize(img_rgb, (crop_size, crop_size))
    img_norm = img_rgb.astype(np.float32) / 255.0
    if norm:
        img_norm = img_norm * 2.0 - 1.0
    img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0)
    return img_tensor

def postprocess_output(tensor, norm=INPUT_NORM):
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().detach().numpy()
    if norm:
        img = (img + 1.0) / 2.0
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img_bgr

# def enhance_image(model, img_bgr, device):
#     input_tensor = preprocess_image(img_bgr).to(device)
#     with torch.no_grad():
#         output_tensor = model(input_tensor)
#     return postprocess_output(output_tensor)
def enhance_image(model, img_bgr, device):
    orig_h, orig_w = img_bgr.shape[:2]
    input_tensor = preprocess_image(img_bgr).to(device)   # 预处理时已经 resize 到 256x256
    with torch.no_grad():
        output_tensor = model(input_tensor)
    enhanced_small = postprocess_output(output_tensor)    # 输出 256x256
    # 放大回原始尺寸
    enhanced_bgr = cv2.resize(enhanced_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return enhanced_bgr
def run_experiment():
    """运行完整串联实验，生成所有结果和评估指标"""
    # 创建输出目录
    for d in [ENHANCED_DIR, NOENHANCE_DIR, WITHENHANCE_DIR, INF_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # 获取所有图像文件
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
    image_files = [f for f in BASE_IMAGES_DIR.iterdir() if f.suffix.lower() in image_extensions]
    if not image_files:
        print(f"错误：{BASE_IMAGES_DIR} 中没有图片文件")
        return

    device = get_device()
    print(f"使用设备: {device}")

    # 加载模型
    print("加载增强模型...")
    enhance_model = load_enhance_model(device)

    print("加载检测模型...")
    if not DETECT_WEIGHTS.exists():
        print(f"错误：检测模型权重不存在 {DETECT_WEIGHTS}")
        return
    detect_model = YOLO(str(DETECT_WEIGHTS))
    print("检测模型加载成功")

    # 存储指标用于 JSON
    metrics_noenhance = {}
    metrics_withenhance = {}

    for img_path in image_files:
        name = img_path.stem
        print(f"\n处理: {name}")

        # 读取原始图像
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  无法读取 {img_path.name}，跳过")
            continue

        # ---- 1. 无增强检测（直接在原始图像上） ----
        results_no = detect_model(img_bgr, conf=CONF_THRES, save=False)
        detected_no = results_no[0].plot()
        save_path_no = NOENHANCE_DIR / f"{name}.jpg"
        cv2.imwrite(str(save_path_no), detected_no)
        print(f"  无增强检测保存: {save_path_no}")

        # 保存原始图像的检测指标（此处需要调用 YOLO 验证模式获取精确 mAP，为简化，只保存检测框数量）
        # 在实际完整评估中，建议单独运行 yolo val 获得全量指标。这里仅示意保存基础信息。
        metrics_noenhance[name] = {
            "num_boxes": len(results_no[0].boxes),
            "filename": img_path.name
        }

        # ---- 2. 图像增强 ----
        enhanced_bgr = enhance_image(enhance_model, img_bgr, device)
        save_path_enh = ENHANCED_DIR / f"{name}.jpg"
        cv2.imwrite(str(save_path_enh), enhanced_bgr)
        print(f"  增强图像保存: {save_path_enh}")

        # ---- 3. 增强后检测 ----
        results_en = detect_model(enhanced_bgr, conf=CONF_THRES, save=False)
        detected_en = results_en[0].plot()
        save_path_en = WITHENHANCE_DIR / f"{name}.jpg"
        cv2.imwrite(str(save_path_en), detected_en)
        print(f"  增强后检测保存: {save_path_en}")

        metrics_withenhance[name] = {
            "num_boxes": len(results_en[0].boxes),
            "filename": img_path.name
        }

    # 保存评估指标（简化版，仅示例检测框数量；完整指标需要 yolo val 输出 mAP）
    (INF_DIR / "metrics_noenhance.json").write_text(json.dumps(metrics_noenhance, indent=2))
    (INF_DIR / "metrics_withenhance.json").write_text(json.dumps(metrics_withenhance, indent=2))
    print("\n实验完成，结果已保存。")

# ---------------------------- GUI 界面 ----------------------------
class CompareGUI:
    def __init__(self, master):
        self.master = master
        master.title("水下图像增强与检测对比系统")
        
        # 绑定键盘事件
        master.bind('<KeyPress-a>', self.on_key_press)
        master.bind('<KeyPress-A>', self.on_key_press)  # 大写 A
        master.bind('<KeyPress-d>', self.on_key_press)
        master.bind('<KeyPress-D>', self.on_key_press)  # 大写 D
        
        # 获取所有图像名称
        self.image_files = sorted([f for f in BASE_IMAGES_DIR.glob("*.*") if
                                   f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.tif')])
        self.total = len(self.image_files)
        self.idx = 0
        
        if self.total == 0:
            Label(master, text="没有找到测试图像！请检查 ./test/base/images 目录。").pack()
            return
        
        # 显示当前编号
        self.info_label = Label(master, text="", font=("Arial", 12))
        self.info_label.pack(pady=5)
        
        # 2x2 网格框架
        frame = Frame(master)
        frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        self.label_orig = Label(frame, relief="solid", bg="black")
        self.label_orig.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.label_enh = Label(frame, relief="solid", bg="black")
        self.label_enh.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        self.label_no = Label(frame, relief="solid", bg="black")
        self.label_no.grid(row=1, column=0, padx=5, pady=5, sticky="nsew")
        self.label_yes = Label(frame, relief="solid", bg="black")
        self.label_yes.grid(row=1, column=1, padx=5, pady=5, sticky="nsew")
        
        for i in range(2):
            frame.grid_rowconfigure(i, weight=1)
            frame.grid_columnconfigure(i, weight=1)
        
        # 按钮
        btn_frame = Frame(master)
        btn_frame.pack(pady=10)
        Button(btn_frame, text="上一组", command=self.prev_image).pack(side=LEFT, padx=20)
        Button(btn_frame, text="下一组", command=self.next_image).pack(side=RIGHT, padx=20)
        
        self.update_display()
    
    def on_key_press(self, event):
        """键盘事件处理：A 上一组，D 下一组"""
        if event.char in ('a', 'A'):
            self.prev_image()
        elif event.char in ('d', 'D'):
            self.next_image()
    
    # ... 其他方法保持原样（update_display, show_image, prev_image, next_image）

    def update_display(self):
        """加载当前索引对应的四张图片并显示"""
        stem = self.image_files[self.idx].stem
        self.info_label.config(text=f"第 {self.idx+1} / {self.total} 张  |  文件名: {stem}")

        # 原始图像
        orig_path = BASE_IMAGES_DIR / f"{stem}.jpg"
        if not orig_path.exists():
            # 尝试其他扩展名
            orig_path = self.image_files[self.idx]
        self.show_image(orig_path, self.label_orig)

        # 增强图像
        enh_path = ENHANCED_DIR / f"{stem}.jpg"
        if enh_path.exists():
            self.show_image(enh_path, self.label_enh)
        else:
            self.label_enh.config(text="增强图像未生成")

        # 无增强检测结果
        no_path = NOENHANCE_DIR / f"{stem}.jpg"
        if no_path.exists():
            self.show_image(no_path, self.label_no)
        else:
            self.label_no.config(text="无增强检测结果未生成")

        # 增强后检测结果
        with_path = WITHENHANCE_DIR / f"{stem}.jpg"
        if with_path.exists():
            self.show_image(with_path, self.label_yes)
        else:
            self.label_yes.config(text="增强后检测结果未生成")

    def show_image(self, path, label):
        """加载并显示图片，适应 Label 大小"""
        img = Image.open(path)
        # 获取 Label 当前可用尺寸（如果还没有几何信息，先缩放一个默认大小）
        w = label.winfo_width() if label.winfo_width() > 100 else 400
        h = label.winfo_height() if label.winfo_height() > 100 else 300
        img = img.resize((w, h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        label.config(image=photo)
        label.image = photo  # 保持引用

    def prev_image(self):
        self.idx = (self.idx - 1) % self.total
        self.update_display()

    def next_image(self):
        self.idx = (self.idx + 1) % self.total
        self.update_display()

def launch_gui():
    root = Tk()
    app = CompareGUI(root)
    root.geometry("1200x800")
    root.mainloop()

def main():
    parser = argparse.ArgumentParser(description="水下图像增强与检测串联实验")
    parser.add_argument("--mode", type=str, default="run", choices=["run", "gui"],
                        help="运行模式：run 执行实验并生成结果；gui 启动可视化对比界面")
    args = parser.parse_args()

    if args.mode == "run":
        run_experiment()
    else:
        launch_gui()

if __name__ == "__main__":
    main()