"""
U-Net训练脚本 - 包含完整的训练、验证、保存逻辑
"""
import os
import time
import json
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from config import cfg
from models.unet import UNet
from dataset.crack_dataset import get_data_loaders
from utils.metrics import SegmentationMetrics, CombinedLoss


class Trainer:
    def __init__(self, model, device, config):
        self.model = model.to(device)
        self.device = device
        self.config = config
        
        # 损失函数 - 使用BCE+Dice组合，适合类别不平衡
        self.criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5)
        
        # 优化器 - AdamW通常比Adam更稳定
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # 学习率调度 - 余弦退火
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, 
            T_0=10, 
            T_mult=2
        )
        
        # 指标追踪
        self.metrics = SegmentationMetrics()
        self.best_val_iou = 0.0
        self.patience_counter = 0
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=config.LOG_DIR)
        
        # 训练状态
        self.epoch = 0
        self.global_step = 0
    
    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        epoch_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # 计算损失
            loss = self.criterion(outputs, masks)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪，防止爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # 记录
            epoch_loss += loss.item()
            self.global_step += 1
            
            # 每10步记录一次
            if batch_idx % 10 == 0:
                self.writer.add_scalar('train/loss_step', loss.item(), self.global_step)
                print(f"  Batch [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}")
        
        return epoch_loss / len(train_loader)
    
    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        self.metrics.reset()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                val_loss += loss.item()
                
                # 计算指标
                probs = torch.sigmoid(outputs)
                self.metrics.update(probs, masks)
        
        avg_loss = val_loss / len(val_loader)
        results = self.metrics.get_results()
        
        return avg_loss, results
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """保存模型检查点"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_iou': self.best_val_iou,
            'config': {
                'input_channels': self.config.INPUT_CHANNELS,
                'num_classes': self.config.NUM_CLASSES,
            }
        }
        
        path = os.path.join(self.config.CHECKPOINT_DIR, filename)
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = os.path.join(self.config.CHECKPOINT_DIR, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"保存最佳模型到: {best_path}")
        
        return path
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_iou = checkpoint['best_val_iou']
        
        print(f"从 epoch {self.epoch} 恢复训练，最佳IoU: {self.best_val_iou:.4f}")
    
    def train(self, train_loader, val_loader, num_epochs: int):
        """完整训练流程"""
        print(f"开始训练，总轮数: {num_epochs}")
        print(f"设备: {self.device}")
        print(f"训练样本: {len(train_loader.dataset)}")
        print(f"验证样本: {len(val_loader.dataset)}")
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            start_time = time.time()
            
            print(f"\nEpoch [{epoch+1}/{num_epochs}]")
            print("-" * 50)
            
            # 训练
            train_loss = self.train_epoch(train_loader)
            
            # 验证
            val_loss, val_metrics = self.validate(val_loader)
            
            # 学习率调整
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录到TensorBoard
            self.writer.add_scalar('train/loss_epoch', train_loss, epoch)
            self.writer.add_scalar('val/loss', val_loss, epoch)
            self.writer.add_scalar('val/iou', val_metrics['iou'], epoch)
            self.writer.add_scalar('val/dice', val_metrics['dice'], epoch)
            self.writer.add_scalar('train/lr', current_lr, epoch)
            
            # 打印结果
            epoch_time = time.time() - start_time
            print(f"  训练损失: {train_loss:.4f}")
            print(f"  验证损失: {val_loss:.4f}")
            print(f"  验证IoU: {val_metrics['iou']:.4f}")
            print(f"  验证Dice: {val_metrics['dice']:.4f}")
            print(f"  学习率: {current_lr:.6f}")
            print(f"  耗时: {epoch_time:.2f}s")
            
            # 保存检查点
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pth")
            
            # 保存最佳模型
            if val_metrics['iou'] > self.best_val_iou:
                self.best_val_iou = val_metrics['iou']
                self.save_checkpoint('best_model.pth', is_best=True)
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # 早停检查
            if self.patience_counter >= self.config.PATIENCE:
                print(f"\n早停触发！连续{self.config.PATIENCE}轮未改善")
                break
        
        self.writer.close()
        print(f"\n训练完成！最佳验证IoU: {self.best_val_iou:.4f}")


def main():
    parser = argparse.ArgumentParser(description='训练U-Net裂纹分割模型')
    parser.add_argument('--resume', type=str, default=None,
                      help='恢复训练的检查点路径')
    parser.add_argument('--epochs', type=int, default=cfg.NUM_EPOCHS)
    parser.add_argument('--batch-size', type=int, default=cfg.BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=cfg.LEARNING_RATE)
    args = parser.parse_args()
    
    # 设备
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据加载器
    train_loader, val_loader, _ = get_data_loaders(
        batch_size=args.batch_size,
        num_workers=4
    )
    
    # 模型
    model = UNet(
        n_channels=cfg.INPUT_CHANNELS,
        n_classes=cfg.NUM_CLASSES,
        bilinear=True
    )
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params/1e6:.2f}M")
    print(f"可训练参数量: {trainable_params/1e6:.2f}M")
    
    # 训练器
    trainer = Trainer(model, device, cfg)
    
    # 恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # 开始训练
    trainer.train(train_loader, val_loader, args.epochs)


if __name__ == "__main__":
    main()