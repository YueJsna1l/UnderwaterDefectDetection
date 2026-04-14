#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
串联水下图像增强与缺陷检测模块
功能：对 ./test/before_enhance 中的图像先增强（默认 UWCNN），再使用 YOLO 检测缺陷，
      增强图像保存到 ./test/after_enhance，检测结果图像保存到 ./test/after_detect。
"""

import os
import sys
import torch
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ---------------------------- 路径配置（请根据实际情况修改）----------------------------
# 项目根目录（脚本所在目录）
PROJECT_ROOT = Path(__file__).parent

# 增强模型相关路径
ENHANCE_WEIGHTS_DIR = PROJECT_ROOT / "enhance" / "weights" / "UWCNN"
ENHANCE_MODEL_CKPT = ENHANCE_WEIGHTS_DIR / "UWCNN.ckpt"   # UWCNN 权重文件
ENHANCE_MODEL_CLASS = "UWCNN"   # 使用的增强模型类型

# 检测模型相关路径
DETECT_WEIGHTS = PROJECT_ROOT / "detect" / "runs" / "train" / "weights" / "best.pt"

# 输入输出文件夹
INPUT_DIR = PROJECT_ROOT / "test" / "before_enhance"
ENHANCED_DIR = PROJECT_ROOT / "test" / "after_enhance"
DETECTED_DIR = PROJECT_ROOT / "test" / "after_detect"

# 图像预处理参数（与训练时保持一致）
CROP_SIZE = 256          # 裁剪尺寸（UWCNN 训练时使用）
INPUT_NORM = False       # 是否将输入归一化到 [-1,1]（根据模型要求，UWCNN 通常使用 [0,1]）

# ----------------------------------------------------------------------------------

def get_device():
    """自动选择设备：如果有 GPU 则使用 cuda，否则使用 cpu"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_enhance_model(device):
    """
    加载 UWCNN 图像增强模型
    返回: model (torch.nn.Module), 已设置为 eval 模式并移到 device
    """
    # 动态导入 UWCNN 模型类（确保 enhance/models 目录在 Python 路径中）
    sys.path.insert(0, str(PROJECT_ROOT / "enhance"))
    from enhance.models.UWCNN import UWCNN

    model = UWCNN().to(device)
    # 加载权重
    ckpt = torch.load(ENHANCE_MODEL_CKPT, map_location=device)
    # 处理 checkpoint 的 state_dict 键名（可能以 'model.' 开头）
    state_dict = ckpt.get('state_dict', ckpt)
    # 移除可能的前缀 'model.'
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

def preprocess_image(img_bgr, crop_size=256, norm=False):
    """
    将 BGR 图像转换为模型输入 tensor
    Args:
        img_bgr: numpy array, shape (H, W, 3), BGR 格式
        crop_size: 裁剪尺寸（宽高相等）
        norm: 是否归一化到 [-1,1]（False 表示归一化到 [0,1]）
    Returns:
        tensor: (1, 3, crop_size, crop_size), 值域取决于 norm
    """
    # 转换为 RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    # 缩放并裁剪到 crop_size x crop_size
    h, w = img_rgb.shape[:2]
    if h != crop_size or w != crop_size:
        img_rgb = cv2.resize(img_rgb, (crop_size, crop_size))
    # 归一化到 [0,1]
    img_norm = img_rgb.astype(np.float32) / 255.0
    if norm:
        # 归一化到 [-1,1]
        img_norm = img_norm * 2.0 - 1.0
    # 转换为 tensor (C, H, W) 并增加 batch 维度
    img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0)
    return img_tensor

def postprocess_output(tensor, norm=False):
    """
    将模型输出 tensor 转换为 BGR 图像
    Args:
        tensor: (1, 3, H, W), 值域取决于 norm
        norm: 是否从 [-1,1] 转换回 [0,1]
    Returns:
        img_bgr: numpy array, shape (H, W, 3), BGR 格式
    """
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().detach().numpy()
    if norm:
        # 从 [-1,1] 转换到 [0,1]
        img = (img + 1.0) / 2.0
    # 限制范围并转换为 uint8
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    # RGB 转 BGR
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img_bgr

def enhance_image(model, img_bgr, device, crop_size=256, input_norm=False):
    """
    对单张 BGR 图像进行增强
    Returns:
        enhanced_bgr: 增强后的 BGR 图像
    """
    # 预处理
    input_tensor = preprocess_image(img_bgr, crop_size, input_norm)
    input_tensor = input_tensor.to(device)
    with torch.no_grad():
        output_tensor = model(input_tensor)
    # 后处理
    enhanced_bgr = postprocess_output(output_tensor, input_norm)
    return enhanced_bgr

def main():
    # 1. 创建输出目录
    ENHANCED_DIR.mkdir(parents=True, exist_ok=True)
    DETECTED_DIR.mkdir(parents=True, exist_ok=True)

    # 2. 检查输入目录是否存在且有图片
    if not INPUT_DIR.exists():
        print(f"错误：输入目录不存在 {INPUT_DIR}")
        return
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
    image_files = [f for f in INPUT_DIR.iterdir() if f.suffix.lower() in image_extensions]
    if not image_files:
        print(f"警告：输入目录 {INPUT_DIR} 中没有图片文件")
        return

    # 3. 自动选择设备
    device = get_device()
    print(f"使用设备: {device}")

    # 4. 加载增强模型
    print("正在加载增强模型...")
    enhance_model = load_enhance_model(device)

    # 5. 加载检测模型
    print("正在加载检测模型...")
    if not DETECT_WEIGHTS.exists():
        print(f"错误：检测模型权重不存在 {DETECT_WEIGHTS}")
        return
    detect_model = YOLO(str(DETECT_WEIGHTS))
    print("检测模型加载成功")

    # 6. 处理每一张图片
    for img_path in image_files:
        print(f"\n处理图片: {img_path.name}")
        # 读取原始图像（BGR）
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  无法读取图片，跳过")
            continue

        # 6.1 图像增强
        enhanced_bgr = enhance_image(enhance_model, img_bgr, device, CROP_SIZE, INPUT_NORM)
        # 保存增强后的图像
        enhanced_path = ENHANCED_DIR / img_path.name
        cv2.imwrite(str(enhanced_path), enhanced_bgr)
        print(f"  增强图像已保存: {enhanced_path}")

        # 6.2 缺陷检测（在增强图像上）
        results = detect_model(enhanced_bgr, conf=0.25, save=False)
        # 获取带检测框的图像（BGR）
        detected_bgr = results[0].plot()  # 直接在原图上绘制
        # 保存检测结果
        detected_path = DETECTED_DIR / img_path.name
        cv2.imwrite(str(detected_path), detected_bgr)
        print(f"  检测结果已保存: {detected_path}")

    print("\n所有图片处理完成！")

if __name__ == "__main__":
    main()