
"""
YOLOv8 模型评估脚本
用法: python ./detect/evaluate_yolo.py --model ./detect/runs/train/weights/best.pt --data ./detect/data/yolo/data.yaml --device cuda --json ./detect/evaluation_results.json
"""

import argparse
import json
from pathlib import Path
from ultralytics import YOLO
import torch
from pathlib import Path
script_dir = Path(__file__).parent
output_dir = str(script_dir / "runs" / "detect" / "val")
def evaluate_model(model_path, data_yaml, device='cpu', conf_thres=0.5, iou_thres=0.5):
    """
    加载 YOLO 模型并在验证集上评估，返回指标字典。
    """
    # 加载模型
    model = YOLO(model_path)
    
    # 运行验证
    results = model.val(
        data=data_yaml,
        device=device,
        conf=conf_thres,
        iou=iou_thres,
        # save_json=False,  # 不保存 COCO 格式的 JSON
        batch=4 if device=='cpu' else 16,
        workers=0,
        save_dir=output_dir
    )
    
    # 提取总体指标
    metrics = results.results_dict  # 字典，包含 keys: metrics/precision(B), metrics/recall(B), metrics/mAP50(B), metrics/mAP50-95(B)
    overall = {
        "precision": metrics.get("metrics/precision(B)", 0.0),
        "recall": metrics.get("metrics/recall(B)", 0.0),
        "mAP50": metrics.get("metrics/mAP50(B)", 0.0),
        "mAP50-95": metrics.get("metrics/mAP50-95(B)", 0.0)
    }
    
    # 获取类别名称（从 data.yaml 中读取，或者从 results 中获取）
    # results.names 是一个字典 {id: name}
    class_names = results.names if hasattr(results, 'names') else {}
    # 获取每个类别的 AP、精确率、召回率、F1
    # results.ap 是一个列表，对应每个类别的 AP (mAP50)
    # results.class_precision, results.class_recall 等可能不存在，需要从混淆矩阵或其他途径获取
    # 为了简单，我们只输出每个类别的 AP (mAP50) 和 F1 分数（如果可以计算）
    # 这里我们使用 results.box 的方法
    
    box = results.box
    ap_per_class = box.ap if hasattr(box, 'ap') else []  # 每个类别的 AP (mAP50)
    ap50_95_per_class = box.ap50_95 if hasattr(box, 'ap50_95') else []  # 每个类别的 AP@0.5:0.95
    # 精确率和召回率可以从 box 的 mp 和 mr 获得，但这是总体，不是按类的
    # 如果需要按类的精确率和召回率，可以通过 confusion_matrix 计算，比较复杂。
    # 这里我们只输出 AP 和 AP50-95 按类
    
    per_class = {}
    for i, name in class_names.items():
        ap_val = ap_per_class[i] if i < len(ap_per_class) else 0.0
        ap95_val = ap50_95_per_class[i] if i < len(ap50_95_per_class) else 0.0
        per_class[name] = {
            "AP50": ap_val,
            "AP50-95": ap95_val
        }
    
    # 尝试获取每个类别的精确率和召回率（如果有）
    # 如果 results 中有 class_precision 和 class_recall 属性
    if hasattr(results, 'class_precision'):
        for i, name in class_names.items():
            per_class[name]["precision"] = results.class_precision[i]
    if hasattr(results, 'class_recall'):
        for i, name in class_names.items():
            per_class[name]["recall"] = results.class_recall[i]
    # 计算 F1 分数（如果 precision 和 recall 都存在）
    for name, metrics in per_class.items():
        if "precision" in metrics and "recall" in metrics:
            p = metrics["precision"]
            r = metrics["recall"]
            if p + r > 0:
                metrics["f1_score"] = 2 * (p * r) / (p + r)
            else:
                metrics["f1_score"] = 0.0
    
    return {
        "overall": overall,
        "per_class": per_class,
        "data_yaml": str(data_yaml),
        "model_path": str(model_path)
    }


def main():
    parser = argparse.ArgumentParser(description="评估 YOLOv8 模型性能并保存 JSON")
    parser.add_argument("--model", type=str, required=True,  help="训练好的模型权重路径 (.pt)")
    parser.add_argument("--data", type=str, required=True, help="数据集配置文件路径 (data.yaml)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "0", "cuda"], help="推理设备 (cpu, cuda, 0)")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS 的 IoU 阈值")
    parser.add_argument("--json", type=str, default="./evaluation_results.json", help="保存评估结果的 JSON 文件路径")
    parser.add_argument('--precision', type=str, default='high', choices=['highest', 'high', 'medium'])
    args = parser.parse_args()
    torch.set_float32_matmul_precision(args.precision)
    # 自动选择设备
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，将使用 CPU")
        device = "cpu"
    else:
        device = args.device
    
    print(f"使用设备: {device}")
    print(f"加载模型: {args.model}")
    print(f"数据集配置: {args.data}")
    
    # 评估
    results = evaluate_model(args.model, args.data, device, args.conf, args.iou)
    
    # 打印总体指标
    print("\n=== 评估结果 ===")
    print(f"精确率 (Precision): {results['overall']['precision']:.4f}")
    print(f"召回率 (Recall): {results['overall']['recall']:.4f}")
    print(f"mAP@0.5: {results['overall']['mAP50']:.4f}")
    print(f"mAP@0.5:0.95: {results['overall']['mAP50-95']:.4f}")
    
    # 打印每个类别的 AP
    print("\n--- 各类别 AP ---")
    for name, metrics in results['per_class'].items():
        ap = metrics.get('AP50', 0.0)
        ap95 = metrics.get('AP50-95', 0.0)
        print(f"{name}: AP@0.5 = {ap:.4f}, AP@0.5:0.95 = {ap95:.4f}")
    
    # 保存 JSON
    output_path = Path(args.json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\n评估结果已保存至: {output_path}")


if __name__ == "__main__":
    main()