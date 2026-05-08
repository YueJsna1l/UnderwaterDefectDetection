#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
读取 YOLO 数据集（图片 + 标注），在图片上绘制标注框并保存。
支持从 data.yaml 读取类别名称，支持自定义输出目录。
"""

import os
import cv2
import argparse
import yaml
from pathlib import Path
from tqdm import tqdm
import random


def load_class_names(yaml_path):
    """从 data.yaml 文件中读取类别名称"""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    # 类别名称通常在 names 字段，可能是列表或字典
    names = data.get('names', [])
    if isinstance(names, dict):
        # 如果是字典，按索引排序
        names = [names[i] for i in sorted(names.keys())]
    return names


def draw_bbox(image, bbox, class_name, color=None, label=True):
    """
    在图像上绘制单个边界框。
    bbox: [x_center, y_center, width, height] 归一化坐标 (0~1)
    class_name: 类别名称
    color: BGR 颜色，若为 None 则随机生成
    label: 是否显示类别文本
    """
    h, w = image.shape[:2]
    x_center = bbox[0] * w
    y_center = bbox[1] * h
    width = bbox[2] * w
    height = bbox[3] * h
    x1 = int(x_center - width / 2)
    y1 = int(y_center - height / 2)
    x2 = int(x_center + width / 2)
    y2 = int(y_center + height / 2)
    
    if color is None:
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    
    # 绘制矩形框
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    
    if label:
        # 绘制标签背景和文字
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        text = class_name
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(image, (x1, y1 - text_h - 5), (x1 + text_w, y1), color, -1)
        cv2.putText(image, text, (x1, y1 - 5), font, font_scale, (255, 255, 255), thickness)


def visualize_dataset(images_dir, labels_dir, output_dir, class_names=None, class_yaml=None, ext='.jpg'):
    """
    批量可视化数据集。
    images_dir: 存放图片的目录（如 ./images/train）
    labels_dir: 存放对应标注 .txt 文件的目录（与 images_dir 中图片同名）
    output_dir: 输出目录（保存带标注的图片）
    class_names: 类别列表（优先级高于 class_yaml）
    class_yaml: data.yaml 文件路径
    ext: 图片扩展名（如 .jpg、.png）
    """
    # 确定类别名称
    if class_names is None and class_yaml is not None:
        class_names = load_class_names(class_yaml)
    if class_names is None:
        # 默认类别名称为 'class_0', 'class_1', ...
        class_names = {}
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有图片文件
    img_files = list(Path(images_dir).glob(f'*{ext}'))
    img_files += list(Path(images_dir).glob('*.png'))  # 也支持 png
    img_files = list(set(img_files))  # 去重
    
    print(f"找到 {len(img_files)} 张图片")
    
    for img_path in tqdm(img_files, desc="可视化进度"):
        # 读取图片
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        # 对应的标注文件
        label_path = Path(labels_dir) / (img_path.stem + '.txt')
        if not label_path.exists():
            # 没有标注文件，直接保存原图（或不保存）
            # 这里选择跳过
            continue
        
        # 解析标注文件
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = int(parts[0])
            bbox = [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
            # 获取类别名称
            if class_names and class_id < len(class_names):
                class_name = class_names[class_id]
            else:
                class_name = f'class_{class_id}'
            # 随机颜色（可改为固定颜色，按类别分配）
            color = None  # 随机生成
            draw_bbox(img, bbox, class_name, color, label=True)
        
        # 保存输出图片
        out_path = Path(output_dir) / img_path.name
        cv2.imwrite(str(out_path), img)
    
    print(f"可视化完成！结果保存至: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="可视化 YOLO 格式数据集标注")
    parser.add_argument('--images', type=str, required=True,
                        help='存放图片的目录（如 ./data/yolo/images/train）')
    parser.add_argument('--labels', type=str, required=True,
                        help='存放标注 .txt 文件的目录（与图片目录对应）')
    parser.add_argument('--output', type=str, required=True,
                        help='输出目录，保存带标注的图片')
    parser.add_argument('--class-yaml', type=str, default=None,
                        help='data.yaml 文件路径，用于读取类别名称')
    parser.add_argument('--class-names', type=str, nargs='+', default=None,
                        help='直接指定类别名称列表，例如 --class-names paint_peel defect corrosion')
    parser.add_argument('--ext', type=str, default='.jpg',
                        help='图片扩展名（默认 .jpg）')
    args = parser.parse_args()
    
    visualize_dataset(
        images_dir=args.images,
        labels_dir=args.labels,
        output_dir=args.output,
        class_names=args.class_names,
        class_yaml=args.class_yaml,
        ext=args.ext
    )

# 标注图片
if __name__ == '__main__':
    main()