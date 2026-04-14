from ultralytics import YOLO
from pathlib import Path
script_dir = Path(__file__).parent
# 注意：使用你的实际权重路径，例如 best.pt 或 last.pt
model = YOLO(str(script_dir / "runs" / "train" / "weights" / "best.pt"))  # 如果 best.pt 存在，否则用 last.pt

# 对 test_images 文件夹中的所有图片进行检测
results = model.predict(source=str(script_dir / "test_images"), save=True, conf=0.25)

print("检测完成，结果保存在 runs/detect/ 下")
# python test_detect.py