"""
一键运行图像增强模块：训练、测试、评估所有模型。
用法：python run_all_enhance.py
支持断点续传：已训练的模型会自动跳过，失败的模型不会影响后续任务。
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
    # "NU2Net",
    # "FIVE_APLUS",
    # "UTrans"
]

# 训练参数
BATCH_SIZE = 16
EPOCHS = 500

def is_model_trained(model_name):
    """检查模型是否已经训练过（存在权重文件）"""
    weight_dir = ENHANCE_DIR / "weights" / model_name
    if not weight_dir.exists():
        return False
    # 仅当 best.ckpt 存在时返回 True
    best_ckpt_path = weight_dir / "best.ckpt"
    return best_ckpt_path.exists()
    
    # # 检查是否存在任何 .ckpt 文件（last.ckpt 或 epoch*.ckpt）
    # ckpt_files = list(weight_dir.glob("*.ckpt"))
    # return len(ckpt_files) > 0

def run_command(cmd, description, ignore_errors=False):
    """执行命令并打印状态，如果 ignore_errors=True，则失败时不退出"""
    print(f"\n{'='*60}")
    print(f"▶ {description}")
    print(f"命令: {cmd}")
    print('='*60)
    result = subprocess.run(cmd, shell=True, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"❌ 命令执行失败，退出码 {result.returncode}")
        if not ignore_errors:
            sys.exit(1)
        else:
            return False
    print(f"✅ {description} 完成")
    return True

def main():
    # 检查 enhance 目录是否存在
    if not ENHANCE_DIR.exists():
        print(f"错误: 找不到 {ENHANCE_DIR} 目录，请确保在项目根目录下运行此脚本。")
        sys.exit(1)

    failed_models = set()   # 记录训练失败的模型

    # 1. 训练所有模型（跳过已训练的）
    for model in MODELS:
        if is_model_trained(model):
            print(f"\n⏭️  模型 {model} 权重已存在，跳过训练")
            continue

        cmd = (f"python ./enhance/train_enhance.py "
               f"--model_name {model} "
               f"--batch_size {BATCH_SIZE} "
               f"--epochs {EPOCHS} "
               f"--note CBAM"
               )
        success = run_command(cmd, f"训练模型 {model}", ignore_errors=True)
        if not success:
            failed_models.add(model)

    # 2. 测试所有模型（生成增强图像）
    for model in MODELS:
        if model in failed_models:
            print(f"\n⏭️  模型 {model} 训练失败，跳过测试")
            continue
        cmd = f"python ./enhance/test_enhance.py --model_name {model}"
        run_command(cmd, f"测试模型 {model}（生成增强图像）", ignore_errors=True)

    # 3. 评估所有模型（T90 和 C60）
    for model in MODELS:
        if model in failed_models:
            print(f"\n⏭️  模型 {model} 训练失败，跳过评估")
            continue
        for folder in ["T90", "C60"]:
            cmd = f"python ./enhance/evaluate_enhance.py --method_name {model} --folder {folder}"
            run_command(cmd, f"评估模型 {model} 在 {folder} 集上", ignore_errors=True)

    print("\n🎉 所有任务执行完毕！")
    if failed_models:
        print(f"⚠️  以下模型训练失败，已跳过后续步骤: {', '.join(failed_models)}")

if __name__ == "__main__":
    main()