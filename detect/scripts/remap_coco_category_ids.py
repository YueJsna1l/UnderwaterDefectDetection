import json
import argparse
from pathlib import Path

def remap_coco_category_ids(input_json_path, output_json_path, sort_by='id'):
    """
    将 COCO JSON 文件中的 category_id 重新映射为从 0 开始的连续整数。

    参数:
        input_json_path: 输入的 COCO JSON 文件路径
        output_json_path: 输出的新 JSON 文件路径
        sort_by: 类别排序方式，'id' 按原始 id 排序，'name' 按类别名称排序
    """
    with open(input_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 获取原始类别列表
    categories = data.get('categories', [])
    if not categories:
        print("警告: 没有找到 categories 字段")
        return

    # 确定类别排序
    if sort_by == 'name':
        categories_sorted = sorted(categories, key=lambda x: x['name'])
    else:  # 默认按 id 排序
        categories_sorted = sorted(categories, key=lambda x: x['id'])

    # 建立旧 id -> 新 id 的映射
    old_to_new = {}
    for new_id, cat in enumerate(categories_sorted):
        old_id = cat['id']
        old_to_new[old_id] = new_id
        print(f"映射: 旧 ID {old_id} ('{cat['name']}') -> 新 ID {new_id}")

    # 更新 categories 中的 id
    for cat in categories_sorted:
        cat['id'] = old_to_new[cat['id']]
    data['categories'] = categories_sorted  # 用排序后的列表替换

    # 更新 annotations 中的 category_id
    annotations = data.get('annotations', [])
    for ann in annotations:
        old_cat_id = ann['category_id']
        if old_cat_id in old_to_new:
            ann['category_id'] = old_to_new[old_cat_id]
        else:
            print(f"警告: annotation 中的 category_id {old_cat_id} 不在 categories 中，已跳过")

    # 保存新 JSON
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\n完成！新文件已保存至: {output_json_path}")
    print(f"类别数量: {len(categories_sorted)}，新 ID 范围: 0 ~ {len(categories_sorted)-1}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将 COCO JSON 中的类别 ID 重映射为连续整数（从 0 开始）")
    parser.add_argument("input", help="输入的 COCO JSON 文件路径")
    parser.add_argument("-o", "--output", help="输出的 JSON 文件路径（默认在原文件名后添加 _remapped）")
    parser.add_argument("-s", "--sort", choices=['id', 'name'], default='id',
                        help="类别排序方式: 'id' 按原始 id 排序，'name' 按类别名称排序（默认 id）")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 文件 {input_path} 不存在")
        exit(1)

    if args.output:
        output_path = args.output
    else:
        output_path = input_path.parent / f"{input_path.stem}_remapped.json"

    remap_coco_category_ids(str(input_path), str(output_path), sort_by=args.sort)
    
    
    # python ./detect/scripts/remap_coco_category_ids.py ./detect/data/raw/coco-labels_old.json -o ./detect/data/raw/coco-labels.json -s id
    # ./detect/data/raw/coco-labels_old.json：原始 JSON 文件路径（可以是子集 JSON）。
    # -o：指定输出文件路径（可选，不指定则自动生成 _remapped 后缀）。
    # -s：类别排序方式，id 按原始 ID 排序，name 按类别名称排序（一般选 id 即可）。