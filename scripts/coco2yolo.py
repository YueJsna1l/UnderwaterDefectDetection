import json
import os
import argparse
from pathlib import Path
from tqdm import tqdm

def coco_to_yolo(
    json_path: str,
    output_dir: str,
    images_dir: str = None,
    copy_images: bool = False
):
    """
    将 COCO 格式的标注文件转换为 YOLO 格式的 .txt 文件。

    参数:
        json_path: COCO 格式的 JSON 文件路径
        output_dir: 输出目录（将创建 labels/ 子目录，以及可选的 images/）
        images_dir: 原始图片目录（如果需要复制图片到输出目录，则需提供）
        copy_images: 是否将图片复制到 output_dir/images/ 中（默认为 False）
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)

    # 构建 image_id -> 图片信息的映射
    image_info = {img['id']: img for img in coco_data['images']}

    # 构建 annotation 按 image_id 分组
    annotations_by_image = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        annotations_by_image.setdefault(img_id, []).append(ann)

    # 创建输出目录
    labels_dir = Path(output_dir) / 'labels'
    labels_dir.mkdir(parents=True, exist_ok=True)

    if copy_images and images_dir:
        images_out_dir = Path(output_dir) / 'images'
        images_out_dir.mkdir(parents=True, exist_ok=True)

    # 遍历所有图片
    for img_id, img in tqdm(image_info.items(), desc="转换进度"):
        # 获取图片尺寸
        width = img['width']
        height = img['height']

        # 获取该图片的所有标注
        annotations = annotations_by_image.get(img_id, [])
        if not annotations:
            # 没有标注的图片，生成空的 .txt 文件（YOLO 允许空文件）
            yolo_lines = []
        else:
            yolo_lines = []
            for ann in annotations:
                category_id = ann['category_id']
                bbox = ann['bbox']  # [x_min, y_min, width, height]
                x_min, y_min, bbox_w, bbox_h = bbox

                # 转换为 YOLO 格式（归一化中心点坐标和宽高）
                x_center = (x_min + bbox_w / 2) / width
                y_center = (y_min + bbox_h / 2) / height
                norm_w = bbox_w / width
                norm_h = bbox_h / height

                # 确保坐标在 [0,1] 范围内（防止浮点误差）
                x_center = min(max(x_center, 0.0), 1.0)
                y_center = min(max(y_center, 0.0), 1.0)
                norm_w = min(max(norm_w, 0.0), 1.0)
                norm_h = min(max(norm_h, 0.0), 1.0)

                yolo_lines.append(f"{category_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

        # 生成 .txt 文件名（与图片文件名相同，后缀改为 .txt）
        img_filename = Path(img['file_name'])
        txt_filename = img_filename.stem + '.txt'
        txt_path = labels_dir / txt_filename

        with open(txt_path, 'w') as f:
            f.write('\n'.join(yolo_lines))

        # 可选：复制图片到输出目录
        if copy_images and images_dir:
            src_img = Path(images_dir) / img_filename
            if src_img.exists():
                dst_img = images_out_dir / img_filename.name
                import shutil
                shutil.copy2(src_img, dst_img)
            else:
                print(f"警告: 图片不存在 {src_img}")

    print(f"转换完成！YOLO 标签保存在: {labels_dir}")
    if copy_images:
        print(f"图片已复制到: {images_out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将 COCO JSON 标注转换为 YOLO 格式")
    parser.add_argument("json", help="输入的 COCO JSON 文件路径")
    parser.add_argument("-o", "--output", required=True, help="输出目录（将创建 labels/ 子目录）")
    parser.add_argument("--images", help="原始图片目录（如果需要同时复制图片，请提供此参数）")
    parser.add_argument("--copy-images", action="store_true", help="是否复制图片到输出目录的 images/ 中")
    args = parser.parse_args()

    coco_to_yolo(
        json_path=args.json,
        output_dir=args.output,
        images_dir=args.images,
        copy_images=args.copy_images
    )
    
    
    # 仅txt
    # python scripts/coco2yolo.py ./data/raw/coco-labels.json -o ./data/raw
    
    # 转移图片
    # python scripts/coco2yolo.py ./data/raw/coco-labels.json -o ./data/raw --images D:\AA河海\数据集\缺陷识别数据集\LIACi_dataset_pretty\images --copy-images
    
    # ./data/raw/coco-labels.json：重映射 ID 后的 COCO JSON 文件。
    # -o ./data/raw：输出目录，会在其中创建 labels/ 子目录存放 .txt 文件。
    # --images D:\AA河海\数据集\缺陷识别数据集\LIACi_dataset_pretty\images：
    #   原始图片所在目录（脚本会根据 JSON 中的 file_name 查找图片）。
    # --copy-images：将图片复制到输出目录的 images/ 子目录中。
    