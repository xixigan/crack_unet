# 基于U-Net的裂缝检测

本项目实现了基于深度学习的裂缝检测系统，使用U-Net架构进行语义分割。该模型旨在识别和分割图像中的裂缝，特别适用于基础设施检查和维护应用。

## 特点

- 采用U-Net架构实现精确的裂缝分割
- 专门针对裂缝检测定制的数据增强技术
- 支持标准U-Net和带注意力门控的U-Net变体
- 完整的训练和评估流程
- 集成TensorBoard以监控训练进度
- 使用双边滤波进行预处理以增强边缘检测

## 架构

模型使用具有以下特性的U-Net架构：
- 具有跳跃连接的编码器-解码器结构
- 每一层的双卷积块
- 双线性上采样实现平滑重建
- 可配置的输入通道和类别数量

为了更好地关注裂缝区域，实现了一个可选的注意力门控机制。

## 项目结构

```
crack_unet/
├── config.py              # 配置文件，包含超参数
├── train.py               # 训练脚本
├── predict.py             # 推理脚本
├── evaluate.py            # 评估脚本
├── split_dataset.py       # 数据集分割工具
├── models/
│   └── unet.py           # U-Net实现
├── dataset/
│   └── crack_dataset.py  # 带有数据增强的数据集类
├── utils/
│   ├── metrics.py        # 评估指标
│   └── helpers.py        # 辅助函数
├── data/                  # 训练数据目录
├── checkpoints/           # 模型检查点
├── logs/                  # TensorBoard日志
└── predictions/          # 预测输出
```

## 安装

1. 克隆仓库
2. 安装所需包（参见requirements.txt）
3. 在 `data/` 目录中准备数据集，包含子目录：
   - `data/images/` - 包含输入图像
   - `data/masks/` - 包含相应的二进制掩码图像

## 使用方法

### 1. 准备数据
将图像和相应的掩码放在适当的目录中：
- 图像: `./data/images/`
- 掩码: `./data/masks/`

### 2. 分割数据集
```bash
python split_dataset.py
```

### 3. 训练模型
```bash
python train.py
```

### 4. 评估模型
```bash
python evaluate.py --model_path ./checkpoints/best_model.pth
```

### 5. 进行预测
```bash
python predict.py --model_path ./checkpoints/best_model.pth --input_image path/to/image.jpg
```

## 配置

所有超参数和路径都在 `config.py` 中配置：
- 图像尺寸（默认：512x512）
- 批次大小（默认：4）
- 学习率（默认：1e-4）
- 训练轮数（默认：100）
- 数据路径

## 数据格式

- 输入图像应为RGB格式
- 真实掩码应为二进制（0表示背景，255表示裂缝）
- 图像和掩码文件名应匹配（例如，image001.jpg 和 mask001.png）

## 评估指标

模型使用以下指标进行评估：
- 交并比 (IoU)
- Dice系数
- 像素准确率
- 精确率和召回率
- F1分数

## 预处理

图像经历以下预处理：
- 调整大小至512x512（可配置）
- 归一化至[0, 1]
- 可选的双边滤波降噪
- 训练期间的数据增强（翻转、旋转、亮度调整）

## 自定义

要将此模型适应您的特定用例：
1. 修改 `config.py` 以调整超参数
2. 更新数据路径指向您的数据集
3. 如需要，在 `models/unet.py` 中调整模型架构
4. 在 `dataset/crack_dataset.py` 中修改数据增强

## 结果

模型输出：
- 分割的裂缝掩码
- 保存为JSON的评估指标
- 预测的可视化
- 用于TensorBoard的训练日志

## 贡献

欢迎提交问题和改进建议。欢迎提交拉取请求以修复错误和改进功能。

## 许可证

本项目根据MIT许可证授权 - 详情请参见LICENSE文件。