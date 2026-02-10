"""
辅助工具函数
"""
import os
import random
import numpy as np
import torch
import cv2


def set_seed(seed: int = 42):
    """设置随机种子，保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def apply_bilateral_filter(image, d=9, sigmaColor=75, sigmaSpace=75):
    """
    应用双边滤波 - 去除噪声同时保留边缘
    对裂纹检测很有用
    """
    return cv2.bilateralFilter(image, d, sigmaColor, sigmaSpace)


def crack_metrics_pixel(mask):
    """
    计算裂纹像素级指标
    
    Returns:
        length: 裂纹长度（像素）
        area: 裂纹面积（像素）
        max_width: 最大宽度
        avg_width: 平均宽度
    """
    # 骨架提取
    from skimage.morphology import skeletonize
    skeleton = skeletonize(mask > 0)
    
    # 计算长度
    length = np.sum(skeleton)
    
    # 面积
    area = np.sum(mask > 0)
    
    # 宽度估算（面积/长度）
    avg_width = area / (length + 1e-7)
    
    # 距离变换求最大宽度
    from scipy.ndimage import distance_transform_edt
    dist_transform = distance_transform_edt(mask > 0)
    max_width = np.max(dist_transform) * 2  # 直径
    
    return {
        'length': int(length),
        'area': int(area),
        'max_width': float(max_width),
        'avg_width': float(avg_width)
    }


def create_crack_overlay(image, mask, alpha=0.5, color=(0, 0, 255)):
    """创建裂纹叠加可视化"""
    overlay = image.copy()
    overlay[mask > 0] = color
    result = cv2.addWeighted(image, 1-alpha, overlay, alpha, 0)
    return result


if __name__ == "__main__":
    # 测试
    set_seed(42)
    print("随机种子设置完成")