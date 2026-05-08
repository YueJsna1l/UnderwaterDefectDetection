本项目提供了图像增强与缺陷识别两个模块

# 环境配置

```
conda create -n uie python=3.9
conda activate uie
pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 torchaudio==0.13.0 -f https://download.pytorch.org/whl/torch_stable.html
pip install pyiqa
pip install pytorch_lightning==2.0.9.post0
```

```bash
cd UnderwaterDefectDetection
```

conda create -n UnderWater python=3.9
conda activate UnderWater

pip install ./ku/torch-1.13.0+cu117-cp39-cp39-linux_x86_64.whl
pip install ./ku/torchvision-0.14.0+cu117-cp39-cp39-linux_x86_64.whl
pip install ./ku/torchaudio-0.13.0+cu117-cp39-cp39-linux_x86_64.whl

pip install ./ku/niqe_modelparameters.mat
pip install pytorch_lightning==2.0.9.post0

```



## 新方法

设置清华源

```bash
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r/
conda config --set show_channel_urls yes

pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn
```



在[requirements_gpu.txt](requirements_gpu.txt)文件中保存了环境参数。

```bash

conda create -n UnderWater python=3.9
conda activate UnderWater
pip install -r requirements_gpu.txt

```

需要安装pyiqa
通过`python ./enhance/train_enhance.py --model_name UWCNN --batch_size 16 --epochs 100`调试

```bash
pip install --no-deps pyiqa
pip install pyyaml







pip install accelerate addict einops future lmdb openai-clip pre-commit pytest ruff tensorboard yapf huggingface_hub safetensors tokenizers transformers scikit-image timm facexlib sentencepiece
pip install huggingface_hub safetensors tokenizers transformers
pip install accelerate addict einops future lmdb openai-clip pre-commit pytest ruff tensorboard yapf
pip install pytorch-lightning==2.0.9

```





还需要将[niqe_modelparameters.mat](ku/niqe_modelparameters.mat)文件存放到`.cache/torch/hub/pyiqa/`








# 水下图像增强模型

本仓库提供了一些水下图像增强方法与数据集的实现，包括：

**支持的算法**

| 方法        | 发表出处      | 语言      | 论文                                                                                              | 参考代码                                                                                                    |
|-----------|-----------|---------|-------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------|
| UWCNN     | 2020 PR   | Pytorch | [基于水下场景先验的深度水下图像与视频增强](https://www.sciencedirect.com/science/article/abs/pii/S0031320319303401) | [UWCNN](https://github.com/BIGWangYuDong/UWEnhancement/blob/master/core/Models/UWModels/UWCNN.py)       |
| UIEC2Net  | 2021 SPIC | Pytorch | [UIEC^2-Net：基于双色彩空间的CNN水下图像增强网络](https://arxiv.org/abs/2103.07138)                              | [UIEC2Net](https://github.com/BIGWangYuDong/UWEnhancement/blob/master/core/Models/UWModels/UIEC2Net.py) |
| NU2Net    | 2023 AAAI | Pytorch | [水下排序器：学习孰优孰劣以及如何变优](https://arxiv.org/abs/2208.06857)                                          | [NU2Net](https://github.com/RQ-Wu/UnderwaterRanker)                                                     |
| FiveAPlus | 2023 BMVC | Pytorch | [Five A+ 网络：仅需9K参数实现水下图像增强](https://arxiv.org/abs/2305.08824)                                   | [FiveAPlus](https://github.com/Owen718/FiveAPlus-Network)                                               |
| UTrans    | 2023 TIP  | Pytorch | [用于水下图像增强的U型Transformer](https://arxiv.org/abs/2111.11843)                                      | [UTrans](https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement)            |
|           |           |         |                                                                                                 |                                                                                                         |
| MLLE      | 2022 TIP  | MATLAB  | [通过最小颜色损失与局部自适应对比度增强的水下图像增强](https://ieeexplore.ieee.org/abstract/document/9788535)             | [MLLE](https://github.com/Li-Chongyi/MMLE_code)                                                         |
| Fusion    | 2012 CVPR | MATLAB  | [通过融合增强水下图像与视频](https://ieeexplore.ieee.org/abstract/document/6247661)                          | [Fusion](https://github.com/bilityniu/underwater_image_fusion)                                          |

**支持的数据集**

| 数据集  | 链接                                                                                                                                                                       |
|------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| UIEB | [https://li-chongyi.github.io/proj_benchmark.html](https://li-chongyi.github.io/proj_benchmark.html)                                                                     |
| U45  | [https://github.com/IPNUISTlegal/underwater-test-dataset-U45-](https://github.com/IPNUISTlegal/underwater-test-dataset-U45-)                                             |
| LSUI | [https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement](https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement) |


## 数据准备

[UIEB数据集下载](https://li-chongyi.github.io/proj_benchmark.html)


将UIEB数据集下载到 `./enhance/data/UIEB/` 文件夹中，你将得到三个子文件夹 `raw-890/`、`reference-890/`、`challenging-60/`，结构如下：



```
./enhance/data/UIEB/
├── challenging-60/
├── challenging.txt
├── raw-890/
├── reference-890/
├── test.txt
└── train.txt
```


## 试运行
简单地的尝试程序的运行

```
python ./enhance/train_enhance.py --test True

```


## 训练

在UIEB数据集训练集上进行训练：



```
python ./enhance/train_enhance.py --model_name UWCNN --batch_size 16 --epochs 100
python ./enhance/train_enhance.py --model_name UIEC2Net --batch_size 16 --epochs 100
python ./enhance/train_enhance.py --model_name MU2Net --batch_size 16 --epochs 100
python ./enhance/train_enhance.py --model_name FIVE_APLUS --batch_size 16 --epochs 100
python ./enhance/train_enhance.py --model_name UTrans --batch_size 16 --epochs 100
```

作用

使用 UIEB 数据集的训练集（raw-890 + reference-890）训练 UWCNN 模型，进行水下图像增强。

具体流程

加载 model/UWCNN.py 定义的网络结构。  
从 data/UIEB/ 读取训练图像对（原始水下图像 + 对应的清晰参考图像）。
使用损失函数（通常包括 L1 损失、感知损失等）优化模型参数。 
训练 100 个 epoch，每个 batch 16 张图像（GPU 显存允许时）。 
每 1 个 epoch 在验证集上计算 PSNR/SSIM，并保存最佳 checkpoint。 

得到的结果

模型权重文件：保存在 enhance/weights/UWCNN/ 下，例如：

epoch02-psnr22.156-ssim0.890.ckpt

last.ckpt（最后一个 epoch）

epochXX-psnr...-ssim...ckpt（验证指标最好的若干份）

训练日志：控制台输出 loss、PSNR、SSIM 等指标变化。

WandB 记录（如果启用）：离线或在线记录训练曲线。

输出目录（默认）

权重：./enhance/weights/

若使用 ModelCheckpoint 指定了 dirpath=checkpoint_path，则按模型名分子文件夹。











我们在 `./enhance/weights` 文件夹中提供了四个模型在UIEB数据集上训练好的检查点文件：

```
./enhance/weights/
├── FIVE_APLUS.ckpt
├── NU2Net.ckpt
├── UIEC2Net.ckpt
└── UWCNN.ckpt
```

## 测试

训练完成后，你可以对UIEB数据集的测试集和挑战集图像进行增强：



```
python ./enhance/test_enhance.py --model_name UWCNN
python ./enhance/test_enhance.py --model_name UIEC2Net
python ./enhance/test_enhance.py --model_name NU2Net
python ./enhance/test_enhance.py --model_name FIVE_APLUS
python ./enhance/test_enhance.py --model_name UTrans
```


作用
加载训练好的 UWCNN 模型权重，对 UIEB 数据集的测试集（T90，90张图像）进行增强，生成增强后的图像。

具体流程
读取 ./data/UIEB/raw-890/ 中属于测试集的图像（实际根据 train_flag=False, pred_flag=False 加载的是 T90 集）。

加载 ./weights/UWCNN/UWCNN.ckpt（或 --model_name 对应子文件夹下的 .ckpt）。

逐张图像通过模型前向传播得到增强结果。

将增强后的图像保存到指定目录。

得到的结果
增强图像：保存在 ./enhance/data/UIEB/All_Results/UWCNN/T90/ 下，文件名与原始图像相同（如 image_0001.jpg）。

控制台输出进度条和文件名。

输出目录
./enhance/data/UIEB/All_Results/UWCNN/T90/


生成的增强图像将保存在 `./enhance/data/UIEB/All_Results/` 文件夹中。  
该文件夹的结构如下：



```
./enhance/data/UIEB/All_Results/
├── FIVE_APLUSNet
│   ├── C60/
│   └── T90/
├── NU2Net
│   ├── C60/
│   └── T90/
├── UIEC2Net
│   ├── C60/
│   └── T90/
├── UTrans
│   ├── C60/
│   └── T90/
└── UWCNN
    ├── C60/
    └── T90/
```

每个子文件夹对应一种方法的增强结果。

## 评估

测试完成后，你可以评估任意方法在UIEB数据集测试集上的性能：


```
python ./enhance/evaluate_enhance.py --method_name UWCNN --folder T90
python ./enhance/evaluate_enhance.py --method_name UIEC2Net --folder T90
python ./enhance/evaluate_enhance.py --method_name NU2Net --folder T90
python ./enhance/evaluate_enhance.py --method_name FIVE_APLUS --folder T90
python ./enhance/evaluate_enhance.py --method_name UTrans --folder T90
```

或者评估在UIEB数据集挑战集上的性能：



```
python ./enhance/evaluate_enhance.py --method_name UWCNN --folder C60
python ./enhance/evaluate_enhance.py --method_name UIEC2Net --folder C60
python ./enhance/evaluate_enhance.py --method_name NU2Net --folder C60
python ./enhance/evaluate_enhance.py --method_name FIVE_APLUS --folder C60
python ./enhance/evaluate_enhance.py --method_name UTrans --folder C60

```
## 批量训练脚本


```
python run_all_enhance.py
```





# 缺陷检测

## 数据准备  

### 选择数据集
本项目选用了[LIACi](https://liaci.sintef.cloud/)数据集。
LIACi数据集包含以下缺陷。
```text
sea_chest_grating 
paint_peel
over_board_valve
defect
corrosion
propeller
anode
bilge_keel
marine_growth
ship_hull
```
此处选用了其中部分小缺陷数据集
```text
paint_peel  油漆剥落
defect      缺陷
corrosion   腐蚀
```

### 创建子集

```
python ./detect/scripts/coco_sub.py
```
通过这个程序可以指向性地从一个庞大的多标签数据集中筛选出自己想要的部分标签。

由于YOLO要求数据集的标注ID（缺陷类型）是连续的，因此需要通过下面的脚本优化一下。
```
python ./detect/scripts/remap_coco_category_ids.py ./detect/data/raw/coco-labels_old.json -o ./detect/data/raw/coco-labels.json -s id
# ./detect/data/raw/coco-labels_old.json：原始 JSON 文件路径（可以是子集 JSON）。
# -o：指定输出文件路径（可选，不指定则自动生成 _remapped 后缀）。
# -s：类别排序方式，id 按原始 ID 排序，name 按类别名称排序（一般选 id 即可）。
```
然后将对应的图片从数据集中提取出来
```
python ./detect/scripts/move_subset_files.py
```
这会将图片存储在`./detect/data/raw/images`

然后利用json标注，创建YOLO格式的标注。（.txt文件）
```

python ./detect/scripts/coco2yolo.py ./detect/data/raw/coco-labels.json -o ./detect/data/raw
    
# 转移图片
# python scripts/coco2yolo.py ./detect/data/raw/coco-labels.json -o ./detect/data/raw --images D:\AA河海\数据集\缺陷识别数据集\LIACi_dataset_pretty\images --copy-images

# ./detect/data/raw/coco-labels.json：重映射 ID 后的 COCO JSON 文件。
# -o ./detect/data/raw：输出目录，会在其中创建 labels/ 子目录存放 .txt 文件。
# --images D:\AA河海\数据集\缺陷识别数据集\LIACi_dataset_pretty\images：
#   原始图片所在目录（脚本会根据 JSON 中的 file_name 查找图片）。
#   默认为NONE
# --copy-images：将图片复制到输出目录的 images/ 子目录中。
```
文件将会保存到`./detect/data/raw/labels`，如果选择了复制图片，图片会保存到`./detect/data/raw/images`。

各种缺陷的数量不平衡，进行复制。
```bash
python ./detect/oversample_yolo.py --data_dir ./detect/data/raw --classes defect corrosion --scale_factor 3

```






最后分割数据集，将数据集分割成训练集与测试集。
```
python ./detect/scripts/split_yolo_dataset.py
```
```
detect/data/
├─raw
│  ├─images
│  └─labels
└─yolo
    ├─images
    │  ├─train
    │  └─val
    └─labels
        ├─train
        └─val
```




## 训练模型


```
python ./detect/train.py

python ./detect/train.py --cls_pw 2.0 --cls 1.0
```
当在CPU上运行时会自动选择测试模式

## 模型预测
```
python ./detect/detect.py
```
## 模型评估

CPU测试
```
python ./detect/evaluate_yolo.py --model ./detect/runs/train/weights/best.pt --data ./detect/data/yolo/data.yaml --device cpu --json ./detect/evaluation_results.json
```
GPU
```
python ./detect/evaluate_yolo.py --model ./detect/runs/train/weights/best.pt --data ./detect/data/yolo/data.yaml --device cuda --json ./detect/evaluation_results.json
```










# 串联脚本

```bash
python integrate.py
"""
串联水下图像增强与缺陷检测模块
功能：对 ./test/before_enhance 中的图像先增强（默认 UWCNN），再使用 YOLO 检测缺陷，
      增强图像保存到 ./test/after_enhance，检测结果图像保存到 ./test/after_detect。
"""

```



```
水下图像增强 + 缺陷检测串联脚本
python integrate_pipeline.py --image ./test_data/sample.jpg --enhance_model UIEC2Net --detect_model ./detect/runs/train/weights/best.pt
    """
    加载图像增强模型
    :param model_name: 模型名称（与 ENHANCE_MODELS 中的 key 一致）
    :param weights_dir: 权重根目录（通常为 PROJECT_ROOT / "enhance" / "weights"）
    :param device: torch 设备
    :return: 加载好权重的模型（eval 模式）
    """
    """
    图像预处理：调整尺寸、转换为 tensor、归一化
    :param img: BGR 图像 (H,W,3)
    :param target_size: 目标尺寸（正方形）
    :param input_norm: 是否将像素值归一化到 [-1,1]（根据训练时的设置）
    :return: 预处理后的 tensor (1,3,H,W)，值域取决于 input_norm
    """
运行实验

bash
python integrate.py --mode run
这将依次增强所有图像、执行两次检测（原始和增强后），并保存结果图像和 JSON 指标文件。

启动对比界面

bash
python integrate.py --mode gui
出现窗口，显示当前图像的四组对比（原始图像 | 增强图像 | 无增强检测 | 增强后检测）。可使用“上一组/下一组”按钮浏览所有图像，顶部显示文件名和序号。


```


# 引用


```
@article{du2025uiedp,
  title={UIEDP: Boosting underwater image enhancement with diffusion prior},
  author={Du, Dazhao and Li, Enhan and Si, Lingyu and Zhai, Wenlong and Xu, Fanjiang and Niu, Jianwei and Sun, Fuchun},
  journal={Expert Systems with Applications},
  volume={259},
  pages={125271},
  year={2025},
  publisher={Elsevier}
}
```