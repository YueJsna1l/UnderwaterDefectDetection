import torch
import os
from ultralytics import YOLO
from pathlib import Path
script_dir = Path(__file__).parent
# 1. 自动检测设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🚀 使用设备: {device}")

# 2. 根据设备选择训练参数
if device == 'cuda':
    epochs = 100          # 正式训练轮数
    batch = 16            # 批次大小（根据 GPU 显存调整）
    imgsz = 640           # 输入图像尺寸
    workers = 8           # 数据加载线程数
    patience = 50         # 早停轮数
    save_period = 10      # 每 10 个 epoch 保存一次
else:
    epochs = 1            # CPU 仅测试用
    batch = 4             # 减小批次
    imgsz = 320           # 缩小图像尺寸
    workers = 0           # CPU 下设为 0 更稳定
    patience = 0          # 禁用早停
    save_period = 1       # 每个 epoch 都保存

print(f"📊 训练参数: epochs={epochs}, batch={batch}, imgsz={imgsz}, workers={workers}")

# 3. 确保输出目录的父目录存在（防止保存权重时找不到目录）
# output_dir = './runs/train'
output_dir = str(script_dir / "runs" / "train")
os.makedirs(output_dir, exist_ok=True)

# 4. 加载预训练模型
# model = YOLO('weights/yolov8n.pt')
model = YOLO(str(script_dir / "weights" / "yolov8n.pt"))

# 5. 开始训练
results = model.train(
    data=str(script_dir / "data" / "yolo" / "data.yaml"),   # 数据集配置文件
    epochs=epochs,
    batch=batch,
    imgsz=imgsz,
    device=device,
    workers=workers,
    patience=patience,
    save=True,
    save_period=save_period,
    seed=42,
    save_dir=output_dir
)

print("✅ 训练完成！")