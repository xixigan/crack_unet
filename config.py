"""
配置文件 - 集中管理所有超参数和路径
"""
import os
from dataclasses import dataclass


@dataclass
class Config:
    # 数据路径
    DATA_ROOT = "./data"
    IMAGE_DIR = os.path.join(DATA_ROOT, "images")
    MASK_DIR = os.path.join(DATA_ROOT, "masks")
    SPLIT_DIR = os.path.join(DATA_ROOT, "split")
    
    # 划分比例
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # 模型参数
    INPUT_CHANNELS = 3      # RGB图像
    NUM_CLASSES = 1         # 二分类（裂纹/背景）
    BILATERAL_FILTER = True # 是否使用双边滤波预处理
    
    # 训练参数
    BATCH_SIZE = 4
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # 图像尺寸（必须是16的倍数，因为U-Net有4次下采样）
    IMAGE_HEIGHT = 512
    IMAGE_WIDTH = 512
    
    # 设备
    DEVICE = "cuda"  # 或 "cpu"
    
    # 保存路径
    CHECKPOINT_DIR = "./checkpoints"
    LOG_DIR = "./logs"
    
    # 早停策略
    PATIENCE = 10  # 验证损失不改善的轮数
    
    def __post_init__(self):
        # 创建必要的目录
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)
        os.makedirs(self.SPLIT_DIR, exist_ok=True)


# 实例化配置
cfg = Config()