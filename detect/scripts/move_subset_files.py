import json
import os
import shutil
from pathlib import Path

def extract_images_by_json(
    json_path: str,
    source_images_dir: str,
    target_images_dir: str,
    copy_mode: bool = True
):
    """
    根据 COCO JSON 文件中的图片文件名，提取对应的图片文件到新目录（不处理掩码）。

    参数:
        json_path: 子集 coco-labels.json 文件路径
        source_images_dir: 原始 images 文件夹路径
        target_images_dir: 目标 images 文件夹路径（将在此目录下存放图片）
        copy_mode: True 为复制，False 为移动（剪切）
    """
    # 读取 JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 获取所有图片文件名
    image_files = [item['file_name'] for item in data['images']]
    print(f"找到 {len(image_files)} 个图片文件需要处理")

    # 创建目标目录
    target_dir = Path(target_images_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    for img_name in image_files:
        src_img = Path(source_images_dir) / img_name
        dst_img = target_dir / img_name

        if src_img.exists():
            if copy_mode:
                shutil.copy2(src_img, dst_img)
                print(f"复制图片: {src_img} -> {dst_img}")
            else:
                shutil.move(str(src_img), str(dst_img))
                print(f"移动图片: {src_img} -> {dst_img}")
        else:
            print(f"警告: 图片不存在 {src_img}")

    print("图片提取完成！")

if __name__ == "__main__":
    # 根据文件拷贝所需要的图像
    # =====================================
    json_file   ="./detect/data/raw/coco-labels.json"
    # 子集 JSON 文件路径
    
    src_images  ="D:\AA河海\数据集\缺陷识别数据集\LIACi_dataset_pretty\images"
    # 原始 images 目录
    
    dst_images = "./detect/data/raw/images"
    # 目标 images 目录
    # ======================================

    # copy_mode=True 复制，False 移动
    extract_images_by_json(json_file, src_images, dst_images, copy_mode=True)