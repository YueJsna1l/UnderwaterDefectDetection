"""
一键运行图像增强模块：训练、测试、评估所有模型。
用法：python run_all_enhance.py
"""

import subprocess
import sys
from pathlib import Path

# 项目根目录（脚本所在目录）
PROJECT_ROOT = Path(__file__).parent
ENHANCE_DIR = PROJECT_ROOT / "enhance"

# 模型列表
MODELS = [
    "UWCNN",
    "UIEC2Net",
    "NU2Net",
    "FIVE_APLUS",
    "UTrans"
]

# 训练参数
BATCH_SIZE = 16
EPOCHS = 100

def run_command(cmd, description):
    """执行命令并打印状态"""
    print(f"\n{'='*60}")
    print(f"▶ {description}")
    print(f"命令: {cmd}")
    print('='*60)
    result = subprocess.run(cmd, shell=True, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"❌ 命令执行失败，退出码 {result.returncode}")
        sys.exit(1)
    print(f"✅ {description} 完成")

def main():
    # 检查 enhance 目录是否存在
    if not ENHANCE_DIR.exists():
        print(f"错误: 找不到 {ENHANCE_DIR} 目录，请确保在项目根目录下运行此脚本。")
        sys.exit(1)

    # 1. 训练所有模型
    for model in MODELS:
        cmd = (f"python ./enhance/train_enhance.py "
               f"--model_name {model} "
               f"--batch_size {BATCH_SIZE} "
               f"--epochs {EPOCHS}")
        run_command(cmd, f"训练模型 {model}")

    # 2. 测试所有模型（生成增强图像）
    for model in MODELS:
        cmd = f"python ./enhance/test_enhance.py --model_name {model}"
        run_command(cmd, f"测试模型 {model}（生成增强图像）")

    # 3. 评估所有模型（T90 和 C60）
    for model in MODELS:
        for folder in ["T90", "C60"]:
            cmd = f"python ./enhance/evaluate_enhance.py --method_name {model} --folder {folder}"
            run_command(cmd, f"评估模型 {model} 在 {folder} 集上")

    print("\n🎉 所有任务执行完毕！")

if __name__ == "__main__":
    main()