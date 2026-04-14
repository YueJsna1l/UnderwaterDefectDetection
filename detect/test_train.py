from ultralytics import YOLO
from pathlib import Path
script_dir = Path(__file__).parent
# model = YOLO('weights/yolov8n.pt')
model = YOLO(str(script_dir / "weights" / "yolov8n.pt"))
model.train(data=str(script_dir / "data" / "yolo" / "data.yaml"),
            epochs=1, batch=4, imgsz=320, device='cpu',
            save_dir=str(script_dir / "runs" / "train"))