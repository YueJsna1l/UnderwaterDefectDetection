import os
import random
import shutil
from pathlib import Path

def split_yolo_dataset(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42
):
    """
    将 YOLO 格式的数据集随机划分为训练集和验证集。

    参数:
        images_dir: 原始图片目录（例如 ./data/raw/images）
        labels_dir: 原始标注目录（例如 ./data/raw/labels）
        output_dir: 输出根目录（例如 ./data/yolo），将在其中创建 images/train, images/val, labels/train, labels/val
        train_ratio: 训练集比例（默认 0.8）
        seed: 随机种子
    """
    random.seed(seed)

    # 获取所有图片文件
    img_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif'}
    img_files = [p for p in Path(images_dir).iterdir() if p.suffix.lower() in img_extensions]
    img_files = sorted(img_files)  # 排序保证顺序一致
    n_total = len(img_files)
    n_train = int(n_total * train_ratio)
    n_val = n_total - n_train

    # 随机打乱
    random.shuffle(img_files)
    train_files = img_files[:n_train]
    val_files = img_files[n_train:]

    print(f"总图片数: {n_total}, 训练集: {n_train}, 验证集: {n_val}")

    # 创建输出目录结构
    out_path = Path(output_dir)
    for split in ['train', 'val']:
        (out_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out_path / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # 复制图片和对应的标注文件
    for img in train_files:
        shutil.copy(img, out_path / 'images' / 'train' / img.name)
        lbl = Path(labels_dir) / (img.stem + '.txt')
        if lbl.exists():
            shutil.copy(lbl, out_path / 'labels' / 'train' / lbl.name)
        else:
            print(f"警告: 标注文件不存在 {lbl}")

    for img in val_files:
        shutil.copy(img, out_path / 'images' / 'val' / img.name)
        lbl = Path(labels_dir) / (img.stem + '.txt')
        if lbl.exists():
            shutil.copy(lbl, out_path / 'labels' / 'val' / lbl.name)
        else:
            print(f"警告: 标注文件不存在 {lbl}")

    print(f"划分完成！结果保存在: {output_dir}")
    print(f"训练集图片: {len(train_files)}")
    print(f"验证集图片: {len(val_files)}")

if __name__ == "__main__":
    # 假设脚本位于 ./scripts/ 目录下，从项目根目录运行
    # 项目根目录为当前工作目录（例如 DefectDetection/）
    split_yolo_dataset(
        images_dir="./detect/data/raw/images",
        labels_dir="./detect/data/raw/labels",
        output_dir="./detect/data/yolo",
        train_ratio=0.8
    )