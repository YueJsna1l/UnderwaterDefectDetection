import os
import numpy as np
import argparse
from PIL import Image
from utils.quality_no_refer import calculate_path_NRIQA
from utils.quality_refer import calc_psnr, calc_mse, calc_ssim
import json
from pathlib import Path
# 喵 导入用于无参考指标计算的库
import torch
import pyiqa

# 获取当前脚本所在目录（即 enhance/）
SCRIPT_DIR = Path(__file__).parent

# 模型列表
MODELS = [
    "UWCNN",
    "UIEC2Net",
    "NU2Net",
    "FIVE_APLUS",
    "UTrans"
]
# 喵 定义无参考指标计算函数（基于 pyiqa）
def compute_no_refer_metrics(folder_path, device='cpu'):
    """
    计算文件夹中所有图像的平均无参考质量指标
    返回包含 NIQE, PIQE, BRISQUE 等指标的字典
    """
    # 喵 创建指标模型（使用 CPU）
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    piqe_metric = pyiqa.create_metric('piqe', device=device)
    brisque_metric = pyiqa.create_metric('brisque', device=device)
    
    niqe_list = []
    piqe_list = []
    brisque_list = []
    
    # 遍历文件夹中的图像
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img_path = os.path.join(folder_path, filename)
            # 喵 读取图像并转换为 tensor (C, H, W), 值域 [0,1]
            img = Image.open(img_path).convert('RGB')
            img_tensor = torch.from_numpy(np.array(img)).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            img_tensor = img_tensor.to(device)
            
            with torch.no_grad():
                niqe_list.append(niqe_metric(img_tensor).item())
                piqe_list.append(piqe_metric(img_tensor).item())
                brisque_list.append(brisque_metric(img_tensor).item())
    
    # 喵 返回平均值
    return {
        'NIQE': np.mean(niqe_list) if niqe_list else None,
        'PIQE': np.mean(piqe_list) if piqe_list else None,
        'BRISQUE': np.mean(brisque_list) if brisque_list else None
    }


# 喵 定义保存评估结果的函数
def save_evaluation_results(method_name, folder, metrics):
    """
    将评估结果保存到 JSON 文件中，更新已有条目并保持排序
    metrics: 包含有参考指标（PSNR, SSIM, MSE）和无参考指标的字典
    """
    json_path = SCRIPT_DIR / 'evaluation_results.json'
    
    # 喵 读取已有结果
    if json_path.exists():
        with open(json_path, 'r') as f:
            all_results = json.load(f)
    else:
        all_results = {}
    
    # 喵 更新当前模型的结果
    if method_name not in all_results:
        all_results[method_name] = {}
    if folder not in all_results[method_name]:
        all_results[method_name][folder] = {}
    
    # 喵 合并指标（保留原有指标，更新新指标）
    all_results[method_name][folder].update(metrics)
    
    # # 喵 按模型名称排序
    # sorted_results = dict(sorted(all_results.items()))
    # 喵 按模型名称排序（使用自定义顺序）
    sorted_results = {}
    for model_name in MODELS:
        if model_name in all_results:
            sorted_results[model_name] = all_results[model_name]
    # 喵 写入文件（格式化输出）
    with open(json_path, 'w') as f:
        json.dump(sorted_results, f, indent=4, ensure_ascii=False)
    print(f"结果已保存至 {json_path}")


parser = argparse.ArgumentParser(description='Evaluating UIEB dataset')

parser.add_argument('--method_name', type=str, default='UIEC2Net',
                    help='method name, any subfolder in ./enhance/data/UIEB/All_Results/')
parser.add_argument('--folder', type=str, default='T90', choices=['T90', 'C60'],
                    help='options:[T90 or C60]')
parser.add_argument('--precision', type=str, default='high', choices=['highest', 'high', 'medium'])
hparams = parser.parse_args()
torch.set_float32_matmul_precision(hparams.precision)
# 喵 确定 GT 路径（仅 T90 需要）
if hparams.folder == 'T90':
    gt_path = str(SCRIPT_DIR / 'data' / 'UIEB' / 'reference-890') + '/'
else:
    gt_path = None

# 喵 待评估图像路径
test_path = str(SCRIPT_DIR / 'data' / 'UIEB' / 'All_Results' / hparams.method_name / hparams.folder) + '/'

# 喵 初始化指标字典
metrics = {}

# 喵 计算有参考指标（仅 T90）
if gt_path is not None:
    PSNR_list = []
    SSIM_list = []
    MSE_list = []
    for filename in os.listdir(test_path):
        file_path = os.path.join(test_path, filename)
        file_path_gt = os.path.join(gt_path, filename)
        pred_img = Image.open(file_path)
        gt_img = Image.open(file_path_gt)
        gt_img = gt_img.resize(pred_img.size)
        pred_img = np.array(pred_img) / 255.0
        gt_img = np.array(gt_img) / 255.0
        PSNR_list.append(calc_psnr(pred_img, gt_img, is_for_torch=False))
        SSIM_list.append(calc_ssim(pred_img, gt_img, is_for_torch=False))
        MSE_list.append(calc_mse(pred_img, gt_img, is_for_torch=False).item())
    
    metrics['PSNR'] = np.mean(PSNR_list)
    metrics['SSIM'] = np.mean(SSIM_list)
    metrics['MSE'] = np.mean(MSE_list)
    
    print("PSNR: ", metrics['PSNR'])
    print("SSIM: ", metrics['SSIM'])
    print("MSE: ", metrics['MSE'])

# 喵 计算无参考指标（T90 和 C60 都需要）
print("Computing no-reference metrics...")
no_ref_metrics = compute_no_refer_metrics(test_path)
metrics.update(no_ref_metrics)

# 喵 打印无参考指标
for k, v in no_ref_metrics.items():
    print(f"{k}: {v}")

# 喵 保存所有指标到 JSON
save_evaluation_results(hparams.method_name, hparams.folder, metrics)

# 喵 保留原有函数调用（可选，但不影响 JSON 保存）
# calculate_path_NRIQA(test_path)   # 若需要可以保留，但为避免重复计算可注释