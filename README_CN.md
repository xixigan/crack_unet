# 基于U-Net的裂缝检测

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D1.9-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**基于U-Net架构的先进裂缝检测系统用于语义分割**

</div>

## 概述

本项目实现了基于U-Net架构的先进裂缝检测系统，用于语义分割。该模型能够精确地识别和分割图像中的裂缝，在基础设施检测、质量控制和结构健康监测等应用中具有重要价值。

## 功能特性

- **U-Net架构**: 实现标准U-Net与跳跃连接，实现精确分割
- **注意力U-Net**: 可选的注意力门控变体，提升裂缝定位精度
- **完整流水线**: 从数据准备到模型评估的完整工作流程
- **数据增强**: 专为裂缝检测定制的高级增强技术
- **多指标评估**: IoU、Dice、精确率、召回率和F1分数等指标
- **可视化工具**: 集成预测可视化和结果分析
- **可配置参数**: 易于修改的超参数和模型配置

## 架构设计

模型采用U-Net架构，具有以下特点：
- 带跳跃连接的对称编码器-解码器结构
- 每个分辨率级别的双卷积块
- 双线性上采样实现平滑重建
- 可配置的输入通道和输出类别
- 可选注意力门控增强特征选择

## 项目结构

```
crack_unet/
├── config.py              # 配置文件，包含超参数
├── train.py               # 带验证循环的训练脚本
├── predict.py             # 单图像预测推理脚本
├── evaluate.py            # 带指标计算的评估脚本
├── split_dataset.py       # 数据集分割工具
├── dataset.py             # 数据集类与数据增强
├── models/
│   └── unet.py           # U-Net实现（标准+注意力变体）
├── utils/
│   ├── metrics.py        # 评估指标实现
│   └── helpers.py        # 实用函数
├── data/                  # 训练数据目录
├── checkpoints/           # 训练模型检查点
├── logs/                  # TensorBoard日志
├── predictions/           # 预测输出
├── evaluate/              # 评估结果和指标
└── requirements.txt       # 项目依赖
```

## 安装

### 前置要求

- Python 3.7 或更高版本
- CUDA兼容GPU（推荐用于训练）

### 设置

1. 克隆仓库：
```bash
git clone <repository-url>
cd crack_unet
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 在 `data/` 目录中准备数据集：
```
data/
├── images/    # 原始图像 (.jpg, .png)
└── masks/     # 二进制掩码图像 (.jpg, .png)
```

## 使用方法

### 1. 数据集准备

将数据集分割为训练/验证/测试集：
```bash
python split_dataset.py
```

### 2. 训练

开始训练模型：
```bash
python train.py
```

训练参数可在 `config.py` 中调整。

### 3. 评估

在测试集上评估训练好的模型：
```bash
python evaluate.py --model_path ./checkpoints/best_model.pth
```

### 4. 预测

对单个图像执行推理：
```bash
python predict.py --model_path ./checkpoints/best_model.pth --input_image path/to/image.jpg
```

## 配置

关键参数可在 `config.py` 中调整：

- `IMAGE_HEIGHT`, `IMAGE_WIDTH`: 输入图像尺寸（默认：512x512）
- `BATCH_SIZE`: 训练批次大小（默认：4）
- `LEARNING_RATE`: 初始学习率（默认：1e-4）
- `NUM_EPOCHS`: 训练轮数（默认：100）
- `INPUT_CHANNELS`: 输入通道数（默认：3，RGB）
- `NUM_CLASSES`: 输出类别数（默认：1，二元分割）

## 数据格式

- **输入图像**: RGB格式，任意尺寸（预处理时会调整大小）
- **真实掩码**: 二进制格式（0表示背景，255表示裂缝）
- **文件命名**: 图像和掩码文件应具有匹配的名称（例如：`image001.jpg` 和 `mask001.jpg`）

## 模型变体

项目支持多种U-Net架构：
- **标准U-Net**: 具有对称编码器-解码器的基本U-Net
- **注意力U-Net**: 增强的注意力门控，实现更好的特征选择

## 评估指标

模型使用多种指标进行评估：
- **IoU（交并比）**: 标准分割准确性度量
- **Dice系数**: 与IoU类似，但对类别不平衡更鲁棒
- **像素准确率**: 整体像素级分类准确性
- **精确率与召回率**: 每类性能度量
- **F1分数**: 精确率和召回率的调和平均值

## 结果

系统输出：
- 叠加在原始图像上的分割裂缝掩码
- JSON格式的定量评估指标
- 通过TensorBoard的训练进度可视化
- 预测置信度图

## 自定义

为您的特定用例适配此模型：

1. **修改配置**: 在 `config.py` 中调整参数
2. **更新模型**: 在 `models/unet.py` 中修改架构
3. **自定义增强**: 在 `dataset.py` 中调整技术
4. **评估指标**: 在 `utils/metrics.py` 中扩展指标

## 性能建议

- 使用GPU加速以获得更快的训练和推理
- 根据可用GPU内存调整批次大小
- 考虑使用混合精度训练以提高效率
- 根据数据集特性微调学习率

## 贡献

欢迎贡献！请随时提交Pull Request。对于重大更改，请先开issue讨论您想要更改的内容。

## 许可证

本项目根据MIT许可证授权 - 详情请参阅 [LICENSE](LICENSE) 文件。

## 致谢

- 受Ronneberger等人原始U-Net论文启发
- 基于PyTorch和深度学习社区的贡献而构建