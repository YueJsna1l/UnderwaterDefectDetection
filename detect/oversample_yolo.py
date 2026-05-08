#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
过采样 YOLO 格式数据集中的少数类。
用法示例:
    python oversample_yolo.py --data_dir ./detect/data/yolo --classes defect corrosion --scale_factor 3
"""

import os
import shutil
import argparse
import random
from pathlib import Path
import yaml


def get_class_name_to_id(yaml_path):
    """从 data.yaml 读取类别名称到 ID 的映射"""
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    names = data['names']
    # 假设 names 是列表，索引即 ID
    name_to_id = {name: idx for idx, name in enumerate(names)}
    return name_to_id


def parse_annotation(txt_path):
    """读取 YOLO 格式的标注文件，返回每行的类别 ID 列表"""
    if not os.path.exists(txt_path):
        return []
    with open(txt_path, 'r') as f:
        lines = f.readlines()
    class_ids = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 1:
            class_ids.append(int(parts[0]))
    return class_ids


def oversample_dataset(data_dir, target_classes, scale_factor=2, seed=42):
    """
    对训练集中的 target_classes 样本进行过采样（复制）。
    data_dir: 包含 images 和 labels 的目录
    target_classes: 类别名称列表，例如 ['defect', 'corrosion']
    scale_factor: 复制倍数（整数），例如 3 表示将每个包含目标类的图片复制 3 份
    """
    random.seed(seed)
    
    train_img_dir = Path(data_dir) / 'images'
    train_lbl_dir = Path(data_dir) / 'labels'
    
    if not train_img_dir.exists() or not train_lbl_dir.exists():
        raise FileNotFoundError(f"请确保 {train_img_dir} 和 {train_lbl_dir} 存在")
    
    # 读取类别映射
    yaml_path = Path(data_dir) / 'data.yaml'
    if not yaml_path.exists():
        raise FileNotFoundError(f"未找到 data.yaml: {yaml_path}")
    name_to_id = get_class_name_to_id(yaml_path)
    
    # 检查目标类别是否存在
    target_ids = []
    for cls_name in target_classes:
        if cls_name not in name_to_id:
            print(f"警告: 类别 '{cls_name}' 不存在于 data.yaml 中，跳过")
        else:
            target_ids.append(name_to_id[cls_name])
    if not target_ids:
        print("没有有效的目标类别，退出")
        return
    
    print(f"目标类别 ID: {target_ids} (对应名称: {target_classes})")
    
    # 获取所有图片文件
    img_files = list(train_img_dir.glob("*.*"))
    img_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif'}
    img_files = [f for f in img_files if f.suffix.lower() in img_extensions]
    print(f"找到 {len(img_files)} 张训练图片")
    
    # 筛选出包含目标类别的图片
    candidate_files = []
    for img_path in img_files:
        lbl_path = train_lbl_dir / (img_path.stem + '.txt')
        class_ids = parse_annotation(lbl_path)
        if any(cid in target_ids for cid in class_ids):
            candidate_files.append((img_path, lbl_path))
    print(f"包含目标类别的图片数: {len(candidate_files)}")
    
    if not candidate_files:
        print("没有找到包含目标类别的图片，退出")
        return
    
    # 复制
    copied_count = 0
    for img_path, lbl_path in candidate_files:
        for copy_idx in range(1, scale_factor + 1):
            # 生成新文件名
            stem = img_path.stem
            new_stem = f"{stem}_oversample_{copy_idx}"
            new_img = train_img_dir / f"{new_stem}{img_path.suffix}"
            new_lbl = train_lbl_dir / f"{new_stem}.txt"
            
            # 如果已存在，跳过（避免重复覆盖）
            if new_img.exists():
                continue
            
            # 复制文件
            shutil.copy2(img_path, new_img)
            shutil.copy2(lbl_path, new_lbl)
            copied_count += 1
    
    print(f"过采样完成！共复制了 {copied_count} 个样本（{len(candidate_files)} 张图片 × {scale_factor} 倍）。")
    print("提示: 运行后请重新划分训练/验证集或直接使用扩充后的数据集训练。")


def main():
    parser = argparse.ArgumentParser(description="过采样 YOLO 数据集中的少数类")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="数据集根目录（包含 images/train, labels/train, data.yaml）")
    parser.add_argument("--classes", nargs="+", required=True, help="需要过采样的类别名称，例如 defect corrosion")
    parser.add_argument("--scale_factor", type=int, default=2, help="复制倍数，例如 3 表示每个样本复制 3 份（默认 2）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()
    
    oversample_dataset(args.data_dir, args.classes, args.scale_factor, args.seed)


if __name__ == "__main__":
    main()