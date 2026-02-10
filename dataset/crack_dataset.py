"""
裂纹分割数据集类 - 支持数据增强和预处理
"""
import os
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import cfg


class CrackDataset(Dataset):
    """
    裂纹分割数据集
    
    支持两种模式:
    1. 基于JSON划分文件加载
    2. 直接加载已划分的文件夹
    """
    
    def __init__(self, 
                 split: str = 'train',  # 'train', 'val', 'test'
                 transform=None,
                 target_transform=None,
                 use_augmentation: bool = True):
        """
        Args:
            split: 数据集划分
            transform: 图像变换
            target_transform: 掩码变换
            use_augmentation: 是否使用数据增强（仅训练集）
        """
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.use_augmentation = use_augmentation and (split == 'train')
        
        # 加载文件列表
        self.image_files = self._load_split_files()
        
        # 构建数据增强pipeline
        self.aug_pipeline = self._build_augmentation()
        
        # 基础预处理
        self.to_tensor = ToTensorV2()
        
        print(f"{split} 数据集加载完成: {len(self.image_files)} 个样本")
    
    def _load_split_files(self) -> list:
        """从划分文件中加载图像列表"""
        split_file = os.path.join(cfg.SPLIT_DIR, f"{self.split}.txt")
        
        if not os.path.exists(split_file):
            raise FileNotFoundError(
                f"划分文件不存在: {split_file}\n"
                f"请先运行 split_dataset.py 进行数据集划分"
            )
        
        with open(split_file, 'r') as f:
            files = [line.strip() for line in f if line.strip()]
        
        return files
    
    def _build_augmentation(self):
        """构建数据增强pipeline"""
        if not self.use_augmentation:
            return None
        
        # 针对裂纹检测的数据增强策略
        # 裂纹是细长的，需要保持几何结构
        return A.Compose([
            # 几何变换
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, 
                scale_limit=0.1, 
                rotate_limit=15, 
                p=0.5,
                border_mode=cv2.BORDER_CONSTANT
            ),
            
            # 颜色变换（模拟不同光照条件）
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1),
                A.RandomGamma(gamma_limit=(80, 120), p=1),
                A.CLAHE(clip_limit=2.0, p=1),
            ], p=0.5),
            
            # 噪声（模拟图像质量差异）
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=1),
                A.ISONoise(intensity=(0.1, 0.5), p=1),
            ], p=0.3),
            
            # 模糊（模拟焦距变化）
            A.OneOf([
                A.MotionBlur(blur_limit=3, p=1),
                A.MedianBlur(blur_limit=3, p=1),
            ], p=0.2),
            
            # 弹性变形（模拟表面不平整）
            A.ElasticTransform(
                alpha=1, 
                sigma=50, 
                alpha_affine=50, 
                p=0.2
            ),
            
        ], p=0.9)  # 90%概率应用增强
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        
        # 加载图像
        img_path = os.path.join(cfg.IMAGE_DIR, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 加载掩码（支持多种命名格式）
        base_name = os.path.splitext(img_name)[0]
        possible_masks = [
            f"{base_name}.png",
            f"{base_name}_mask.png",
            f"{base_name}_label.png",
        ]
        
        mask = None
        for mask_name in possible_masks:
            mask_path = os.path.join(cfg.MASK_DIR, mask_name)
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                break
        
        if mask is None:
            raise FileNotFoundError(f"找不到掩码文件 for {img_name}")
        
        # 调整尺寸
        image = cv2.resize(image, (cfg.IMAGE_WIDTH, cfg.IMAGE_HEIGHT))
        mask = cv2.resize(mask, (cfg.IMAGE_WIDTH, cfg.IMAGE_HEIGHT), 
                         interpolation=cv2.INTER_NEAREST)
        
        # 二值化掩码（确保是0和1）
        mask = (mask > 127).astype(np.float32)
        
        # 数据增强（同时对图像和掩码）
        if self.aug_pipeline:
            augmented = self.aug_pipeline(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # 归一化并转为tensor
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)  # HWC -> CHW
        mask = torch.from_numpy(mask).unsqueeze(0)  # HW -> CHW
        
        return {
            'image': image,
            'mask': mask,
            'name': img_name
        }


def get_data_loaders(batch_size: int = None, num_workers: int = 4):
    """获取数据加载器"""
    if batch_size is None:
        batch_size = cfg.BATCH_SIZE
    
    train_dataset = CrackDataset(split='train')
    val_dataset = CrackDataset(split='val', use_augmentation=False)
    test_dataset = CrackDataset(split='test', use_augmentation=False)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试数据集
    dataset = CrackDataset(split='train')
    sample = dataset[0]
    print(f"图像尺寸: {sample['image'].shape}")
    print(f"掩码尺寸: {sample['mask'].shape}")
    print(f"掩码唯一值: {torch.unique(sample['mask'])}")