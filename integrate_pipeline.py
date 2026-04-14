#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
水下图像增强 + 缺陷检测串联脚本
用法: python integrate_pipeline.py --image ./test_data/sample.jpg --enhance_model UIEC2Net --detect_model ./detect/runs/train/weights/best.pt
"""

import argparse
import sys
import cv2
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# 将项目根目录加入 sys.path，以便导入 enhance 模块
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# 导入增强模型相关组件
from enhance.models.UIEC2Net import UIEC2Net
from enhance.models.UWCNN import UWCNN
from enhance.models.NU2Net import NU2Net
from enhance.models.FIVE_APLUS import FIVE_APLUSNet
from enhance.models.UTrans import UTrans
from enhance.utils.quality_refer import normalize_img  # 用于后处理

# 支持的增强模型字典
ENHANCE_MODELS = {
    "UIEC2Net": UIEC2Net,
    "UWCNN": UWCNN,
    "NU2Net": NU2Net,
    "FIVE_APLUS": FIVE_APLUSNet,
    "UTrans": UTrans,
}


def load_enhance_model(model_name: str, weights_dir: Path, device: torch.device):
    """
    加载图像增强模型
    :param model_name: 模型名称（与 ENHANCE_MODELS 中的 key 一致）
    :param weights_dir: 权重根目录（通常为 PROJECT_ROOT / "enhance" / "weights"）
    :param device: torch 设备
    :return: 加载好权重的模型（eval 模式）
    """
    model_class = ENHANCE_MODELS.get(model_name)
    if model_class is None:
        raise ValueError(f"不支持的增强模型: {model_name}，可选: {list(ENHANCE_MODELS.keys())}")
    
    # 权重文件路径：enhance/weights/模型名/模型名.ckpt
    ckpt_path = weights_dir / model_name / f"{model_name}.ckpt"
    if not ckpt_path.exists():
        # 尝试查找任意 .ckpt 文件（例如用户可能命名为 last.ckpt 或 best.ckpt）
        ckpt_files = list((weights_dir / model_name).glob("*.ckpt"))
        if not ckpt_files:
            raise FileNotFoundError(f"未找到 {model_name} 的权重文件，目录: {weights_dir / model_name}")
        ckpt_path = ckpt_files[0]
        print(f"使用权重文件: {ckpt_path}")
    
    model = model_class().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    # 处理 checkpoint 的 state_dict 键名（原训练脚本可能添加了 'model.' 前缀）
    state_dict = ckpt.get('state_dict', ckpt)
    # 去除可能的 'model.' 前缀（根据实际训练保存方式调整）
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('model.'):
            new_state_dict[k[6:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    print(f"增强模型 {model_name} 加载成功，设备: {device}")
    return model


def preprocess_image(img: np.ndarray, target_size: int = 256, input_norm: bool = False):
    """
    图像预处理：调整尺寸、转换为 tensor、归一化
    :param img: BGR 图像 (H,W,3)
    :param target_size: 目标尺寸（正方形）
    :param input_norm: 是否将像素值归一化到 [-1,1]（根据训练时的设置）
    :return: 预处理后的 tensor (1,3,H,W)，值域取决于 input_norm
    """
    # 转换为 RGB 并缩放
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    # 转为 tensor 并归一化到 [0,1]
    img_tensor = torch.from_numpy(img_resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    if input_norm:
        # 从 [0,1] 映射到 [-1,1]
        img_tensor = img_tensor * 2 - 1
    return img_tensor


def enhance_image(model, img_tensor: torch.Tensor, device: torch.device, input_norm: bool = False):
    """
    执行增强推理，并返回后处理后的 BGR 图像
    """
    img_tensor = img_tensor.to(device)
    with torch.no_grad():
        output = model(img_tensor)
    # 后处理：将输出转换为 [0,1] 范围的 tensor（假设模型输出与输入范围一致）
    # 如果模型输出是 [-1,1]，需要还原到 [0,1]
    if input_norm:
        output = (output + 1) / 2.0
    # 使用 normalize_img 函数（来自 quality_refer）将 tensor 转为 [0,1] 并裁剪
    output = normalize_img(output)  # 返回 tensor 范围 [0,1]
    # 转换为 numpy 并转为 BGR
    out_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    out_np = (out_np * 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
    return out_bgr


def main():
    parser = argparse.ArgumentParser(description="水下图像增强 + 缺陷检测串联")
    parser.add_argument("--image", type=str, required=True, help="输入水下图像路径")
    parser.add_argument("--output_dir", type=str, default="./integration_results", help="输出目录")
    parser.add_argument("--enhance_model", type=str, default="UIEC2Net",
                        choices=list(ENHANCE_MODELS.keys()), help="增强模型名称")
    parser.add_argument("--detect_model", type=str, default="./detect/runs/train/weights/best.pt",
                        help="YOLO 检测模型权重路径")
    parser.add_argument("--enhance_weights_dir", type=str, default="./enhance/weights",
                        help="增强模型权重根目录")
    parser.add_argument("--target_size", type=int, default=256, help="增强模型输入尺寸（训练时用的 crop_size）")
    parser.add_argument("--input_norm", action="store_true", help="增强模型是否使用 [-1,1] 归一化")
    parser.add_argument("--conf_thres", type=float, default=0.25, help="检测置信度阈值")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="推理设备")
    args = parser.parse_args()
    
    # 设置设备
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，使用 CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 加载增强模型
    weights_dir = Path(args.enhance_weights_dir)
    enhance_model = load_enhance_model(args.enhance_model, weights_dir, device)
    
    # 2. 加载检测模型
    detect_model_path = Path(args.detect_model)
    if not detect_model_path.exists():
        raise FileNotFoundError(f"检测模型不存在: {detect_model_path}")
    detect_model = YOLO(str(detect_model_path))
    print(f"检测模型加载成功: {detect_model_path}")
    
    # 3. 读取输入图像
    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"图像不存在: {img_path}")
    original_img = cv2.imread(str(img_path))
    if original_img is None:
        raise ValueError(f"无法读取图像: {img_path}")
    print(f"输入图像尺寸: {original_img.shape}")
    
    # 4. 增强
    img_tensor = preprocess_image(original_img, args.target_size, args.input_norm)
    enhanced_img = enhance_image(enhance_model, img_tensor, device, args.input_norm)
    print("图像增强完成")
    
    # 5. 检测（分别在原图和增强图上）
    print("在原图上运行检测...")
    results_orig = detect_model(original_img, conf=args.conf_thres)
    print("在增强图上运行检测...")
    results_enh = detect_model(enhanced_img, conf=args.conf_thres)
    
    # 6. 提取检测框数量
    boxes_orig = results_orig[0].boxes
    boxes_enh = results_enh[0].boxes
    num_orig = len(boxes_orig) if boxes_orig is not None else 0
    num_enh = len(boxes_enh) if boxes_enh is not None else 0
    print(f"原图检测框数: {num_orig}")
    print(f"增强图检测框数: {num_enh}")
    
    # 7. 绘制检测框并保存结果
    # 在原图上绘制（如果不需要可以省略）
    img_with_boxes_orig = results_orig[0].plot()
    img_with_boxes_enh = results_enh[0].plot()
    
    # 保存结果
    orig_save_path = output_dir / f"orig_{img_path.name}"
    enh_save_path = output_dir / f"enhanced_{img_path.name}"
    cv2.imwrite(str(orig_save_path), img_with_boxes_orig)
    cv2.imwrite(str(enh_save_path), img_with_boxes_enh)
    print(f"结果已保存:\n  原始检测: {orig_save_path}\n  增强检测: {enh_save_path}")
    
    # 可选：并排显示对比图（如果环境支持GUI可取消注释）
    # concat_img = np.hstack([img_with_boxes_orig, img_with_boxes_enh])
    # cv2.imshow("Comparison (Original | Enhanced)", concat_img)
    # cv2.waitKey(0)


if __name__ == "__main__":
    main()