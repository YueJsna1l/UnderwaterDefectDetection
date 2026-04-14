from ultralytics import YOLO
from pathlib import Path

# 项目根目录（假设脚本放在 UnderwaterDefectDetection/ 下）
PROJECT_ROOT = Path(__file__).parent
# 检测模型权重路径（根据您实际存放位置调整）
model_path = PROJECT_ROOT / "runs" /  "train" / "weights" / "best.pt"


model = YOLO(str(model_path))
results = model.predict(
    source=str(PROJECT_ROOT / "test_images"),
    save=True,
    conf=0.25,
    save_dir=PROJECT_ROOT / "runs" / "detect" / "result",
    # project=str(PROJECT_ROOT / "runs" / "detect"),
    # name="result"          # 指定输出文件夹名，避免自动递增
)
print("检测完成，结果保存在 runs/detect/result/ 下")