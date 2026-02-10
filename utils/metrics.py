"""
分割评估指标 - IoU, Dice, Precision, Recall, F1
"""
import torch
import torch.nn as nn
import numpy as np


class SegmentationMetrics:
    """语义分割评估指标计算器"""
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()
    
    def reset(self):
        """重置所有指标"""
        self.tp = 0  # True Positive
        self.fp = 0  # False Positive
        self.fn = 0  # False Negative
        self.tn = 0  # True Negative
    
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        更新指标
        
        Args:
            preds: 预测概率 [B, 1, H, W] 或 [B, H, W]
            targets: 真实标签 [B, 1, H, W] 或 [B, H, W]
        """
        # 确保是二值
        preds = (preds > self.threshold).float()
        targets = targets.float()
        
        # 展平
        preds = preds.view(-1)
        targets = targets.view(-1)
        
        self.tp += (preds * targets).sum().item()
        self.fp += (preds * (1 - targets)).sum().item()
        self.fn += ((1 - preds) * targets).sum().item()
        self.tn += ((1 - preds) * (1 - targets)).sum().item()
    
    def get_iou(self) -> float:
        """计算IoU (Intersection over Union)"""
        intersection = self.tp
        union = self.tp + self.fp + self.fn
        return intersection / (union + 1e-7)
    
    def get_dice(self) -> float:
        """计算Dice系数 (F1-score)"""
        return 2 * self.tp / (2 * self.tp + self.fp + self.fn + 1e-7)
    
    def get_precision(self) -> float:
        """计算精确率"""
        return self.tp / (self.tp + self.fp + 1e-7)
    
    def get_recall(self) -> float:
        """计算召回率"""
        return self.tp / (self.tp + self.fn + 1e-7)
    
    def get_f1(self) -> float:
        """计算F1-score"""
        precision = self.get_precision()
        recall = self.get_recall()
        return 2 * (precision * recall) / (precision + recall + 1e-7)
    
    def get_accuracy(self) -> float:
        """计算像素准确率"""
        return (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + 1e-7)
    
    def get_results(self) -> dict:
        """获取所有指标结果"""
        return {
            'iou': self.get_iou(),
            'dice': self.get_dice(),
            'precision': self.get_precision(),
            'recall': self.get_recall(),
            'f1': self.get_f1(),
            'accuracy': self.get_accuracy()
        }
    
    def print_results(self):
        """打印指标"""
        results = self.get_results()
        print(f"IoU: {results['iou']:.4f}")
        print(f"Dice: {results['dice']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall: {results['recall']:.4f}")
        print(f"F1: {results['f1']:.4f}")
        print(f"Accuracy: {results['accuracy']:.4f}")


class CombinedLoss(nn.Module):
    """
    组合损失函数: BCE + Dice
    对类别不平衡的裂纹检测更有效
    """
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
    
    def dice_loss(self, pred, target, smooth=1.):
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        
        return 1 - dice
    
    def forward(self, pred, target):
        bce = self.bce(pred, target)
        dice = self.dice_loss(pred, target)
        
        return self.bce_weight * bce + self.dice_weight * dice


class FocalLoss(nn.Module):
    """
    Focal Loss - 处理类别不平衡，关注难分类样本
    对细小裂纹检测有帮助
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        bce = nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pred_prob = torch.sigmoid(pred)
        p_t = (target * pred_prob) + ((1 - target) * (1 - pred_prob))
        alpha_t = target * self.alpha + (1 - target) * (1 - self.alpha)
        
        loss = alpha_t * (1. - p_t) ** self.gamma * bce
        return loss.mean()


def test_metrics():
    """测试指标计算"""
    # 模拟数据
    preds = torch.tensor([0.8, 0.3, 0.9, 0.2]).unsqueeze(0).unsqueeze(0)
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0]).unsqueeze(0).unsqueeze(0)
    
    metrics = SegmentationMetrics()
    metrics.update(preds, targets)
    metrics.print_results()


if __name__ == "__main__":
    test_metrics()