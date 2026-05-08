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
    epochs = 500          # 正式训练轮数
    batch = 16            # 批次大小（根据 GPU 显存调整）
    imgsz = 640           # 输入图像尺寸
    workers = 8           # 数据加载线程数
    patience = 50         # 早停轮数
    save_period = 10      # 每 10 个 epoch 保存一次
    lr0=0.01
    lrf=0.01
else:
    epochs = 1            # CPU 仅测试用
    batch = 4             # 减小批次
    imgsz = 320           # 缩小图像尺寸
    workers = 0           # CPU 下设为 0 更稳定
    patience = 0          # 禁用早停
    save_period = 1       # 每个 epoch 都保存

print(f"📊 训练参数: epochs={epochs}, batch={batch}, imgsz={imgsz}, workers={workers}")

# 3. 确保输出目录的父目录存在（防止保存权重时找不到目录）
output_dir = str(script_dir / "runs" / "train")
os.makedirs(output_dir, exist_ok=True)

# 4. 加载预训练模型
# model = YOLO('weights/yolov8n.pt')
model = YOLO(str(script_dir / "weights" / "yolov8n.pt"))

# 5. 开始训练
results = model.train(
    data=str(script_dir / "data" / "yolo" / "data.yaml"),   # 数据集配置文件
    # #自定义训练器
    # trainer=WeightedTrainer,
    cls_pw=2.0,  # 正样本权重加倍
    cls=1.0,  # 分类损失权重提高
    epochs=epochs,
    batch=batch,
    imgsz=imgsz,
    device=device,
    workers=workers,
    patience=patience,
    save=True,
    save_period=save_period,
    seed=42,
    save_dir=output_dir,
    verbose=False,   # 关闭详细的训练日志

    mosaic = 1.0,  # 默认 1.0，保持
    mixup = 0.2,  # 混合增强概率
    copy_paste = 0.5,  # 复制粘贴增强（适用于分割，检测也可用）
    erasing = 0.4,  # 随机擦除
    hsv_h = 0.015,  # 色调变化
    hsv_s = 0.7,  # 饱和度变化
    hsv_v = 0.4,  # 亮度变化
    degrees = 10.0,  # 随机旋转 ±10°
    translate = 0.1,  # 平移
    scale = 0.5,  # 缩放
    shear = 5.0,  # 剪切
    perspective = 0.0,  # 透视变换（谨慎）
    flipud = 0.5,  # 垂直翻转概率
    fliplr = 0.5,  # 水平翻转概率
)

print("✅ 训练完成！")