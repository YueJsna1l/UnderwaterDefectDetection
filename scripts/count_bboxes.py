#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统计 YOLO 训练数据集中三类缺陷的边界框数量，并绘制条形统计图（避免标签重叠）。
用法: python ./scripts/count_bboxes.py --labels_dir ./detect/data/yolo/labels/train --data_yaml ./detect/data/yolo/data.yaml

    python ./scripts/count_bboxes.py --labels_dir ./detect/data/yolo/labels/train --data_yaml ./detect/data/yolo/data.yaml --save_plot ./bbox_stats.png

"""

import os
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="统计 YOLO 数据集中三类缺陷的方框数量")
    parser.add_argument("--labels_dir", type=str, required=True,
                        help="YOLO 标注文件目录（labels/train）")
    parser.add_argument("--data_yaml", type=str, required=True,
                        help="YOLO 数据集配置文件 data.yaml 路径")
    parser.add_argument("--save_plot", type=str, default=None,
                        help="统计图保存路径（可选，不指定则显示）")
    return parser.parse_args()


def load_class_names(data_yaml):
    """从 data.yaml 中加载类别名称列表"""
    with open(data_yaml, 'r') as f:
        data = yaml.safe_load(f)
    return data['names']


def count_bboxes(labels_dir, class_names):
    """统计每个类别的边界框数量"""
    label_dir_path = Path(labels_dir)
    if not label_dir_path.exists():
        raise FileNotFoundError(f"标注目录不存在: {labels_dir}")
    
    counts = {name: 0 for name in class_names}
    txt_files = list(label_dir_path.glob("*.txt"))
    print(f"找到 {len(txt_files)} 个标注文件")
    
    for txt_path in txt_files:
        with open(txt_path, 'r') as f:
            lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 0:
                continue
            class_id = int(parts[0])
            if class_id < len(class_names):
                class_name = class_names[class_id]
                counts[class_name] += 1
            else:
                print(f"警告: 文件 {txt_path.name} 中存在无效类别 ID: {class_id}")
    
    return counts


def plot_counts(counts, save_path=None):
    """绘制条形统计图，避免标签重叠"""
    # 设置全局字体大小（可选）
    # plt.rcParams['font.size'] = 14          # 全局字体大小
    plt.rcParams['axes.labelsize'] = 25     # 坐标轴标签大小
    # plt.rcParams['axes.titlesize'] = 16     # 标题大小
    plt.rcParams['xtick.labelsize'] = 25    # X轴刻度大小
    plt.rcParams['ytick.labelsize'] = 25    # Y轴刻度大小
    # plt.rcParams['legend.fontsize'] = 12    # 图例大小
    
    
    target_categories = ['paint_peel', 'corrosion', 'defect']
    filtered_counts = {k: v for k, v in counts.items() if k in target_categories}
    
    if not filtered_counts:
        print("错误: 未找到目标类别，请检查 data.yaml 中的类别名称")
        return
    
    categories = list(filtered_counts.keys())
    values = [filtered_counts[k] for k in categories]
    
    # 动态调整 Y 轴上限，为数值标签留出空间
    y_max = max(values) * 1.1
    if y_max < 1:
        y_max = 1
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(categories, values, color=['skyblue', 'lightcoral', 'lightgreen'])
    plt.xlabel("Defect Category", fontsize=25)
    plt.ylabel("Number of \nBounding Boxes", fontsize=25)
    plt.title("Count of Bounding Boxes per \nDefect Category in YOLO Training Set", fontsize=25)
    plt.ylim(0, y_max)
    
    # 在柱顶显示数值（垂直居中于柱顶上方）
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.02 * y_max,
                 str(val),
                 ha='center', va='bottom',
                 fontsize=20, fontweight='bold')
    
    plt.xticks(rotation=15)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"统计图已保存至: {save_path}")
    else:
        plt.show()
    plt.close()


def main():
    args = parse_args()
    class_names = load_class_names(args.data_yaml)
    print(f"类别列表: {class_names}")
    counts = count_bboxes(args.labels_dir, class_names)
    print("\n各类别边界框数量统计:")
    for name, cnt in counts.items():
        print(f"  {name}: {cnt}")
    plot_counts(counts, args.save_plot)


if __name__ == "__main__":
    main()