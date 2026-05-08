#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
绘制 UIEC2Net 及其改进模型的水平条形对比图（2x2 布局）。
用法: python ./scripts/plot_model_comparison_horizontal.py --save ./model_comparison_horizontal.png
"""

import matplotlib.pyplot as plt
import numpy as np
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="绘制模型性能对比水平条形图")
    parser.add_argument("--save", type=str, default="./model_comparison_horizontal.png",
                        help="输出图片保存路径")
    return parser.parse_args()


def main():
    args = parse_args()
    plt.rcParams['font.size'] = 15
    # 模型名称
    models = ['Baseline', '+SE', '+ECA']
    
    # 性能数据（与 models 顺序对应）
    psnr = [23.26, 20.97, 24.07]  # 越高越好
    ssim = [0.910, 0.876, 0.924]  # 越高越好
    niqe = [4.71, 4.82, 4.39]  # 越低越好
    piqe = [35.94, 39.33, 32.56]  # 越低越好
    
    metrics = [
        {'name': 'PSNR (dB)', 'data': psnr, 'higher_better': True, 'xlim': (10, 25)},
        {'name': 'SSIM', 'data': ssim, 'higher_better': True, 'xlim': (0.5, 0.94)},
        {'name': 'NIQE', 'data': niqe, 'higher_better': False, 'xlim': (2, 5.0)},
        {'name': 'PIQE', 'data': piqe, 'higher_better': False, 'xlim': (10, 42)}
    ]
    
    # 设置全局字体（若中文显示问题可改为 Arial 或其他）
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建 2 行 2 列的子图布局
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    
    # 将 axes 展平为一维数组，便于按指标索引
    axes_flat = axes.flatten()
    
    # 条形高度（每个模型占用一个条形）
    y = np.arange(len(models))
    height = 0.8  # 每个条形的厚度（相对高度）
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for idx, metric in enumerate(metrics):
        ax = axes_flat[idx]
        # 绘制水平条形图：barh(y, data, height)
        bars = ax.barh(y, metric['data'], height, color=colors, edgecolor='black', linewidth=0.8)
        
        # 在条形末端添加数值标签
        for bar, val in zip(bars, metric['data']):
            # 根据指标好坏决定标签位置（较高者通常放在条形右侧）
            ax.text(bar.get_width() + (0.02 if metric['higher_better'] else -0.02),
                    bar.get_y() + bar.get_height() / 2,
                    f'{val:.2f}', ha='left' if metric['higher_better'] else 'right',
                    va='center', fontsize=15)
        
        # 设置 Y 轴刻度标签为模型名称
        ax.set_yticks(y)
        ax.set_yticklabels(models, fontsize=15)
        ax.set_xlabel(metric['name'], fontsize=15)
        ax.set_xlim(metric['xlim'])
        
        # 添加网格线（垂直方向）
        ax.grid(axis='x', linestyle='--', alpha=0.5)
        
        # 添加基线参考线（Baseline 的值）
        baseline_val = metric['data'][0]
        ax.axvline(x=baseline_val, color='gray', linestyle=':', linewidth=1, alpha=0.7,
                   label=f'Baseline = {baseline_val:.2f}')
        if idx == 0:
            ax.legend(fontsize=15)
    
    # 隐藏多余的子图（如果有 2x2 布局刚好四个，不会多余，但保险）
    # 此处无需额外处理
    
    fig.suptitle("UIEC2Net及其改进模型性能对比（水平条形图）", fontsize=14, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(args.save, dpi=300, bbox_inches='tight')
    print(f"统计图已保存至: {args.save}")
    plt.show()


if __name__ == "__main__":
    main()
    """
    python ./scripts/plot_model_comparison.py --save ./model_comparison_horizontal.png
    """
    