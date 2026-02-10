"""
模型评估脚本 - 在测试集上评估并生成可视化结果
"""
import os
import argparse
import json

import torch
import numpy as np
import cv2
from tqdm import tqdm

from config import cfg
from models.unet import UNet
from dataset.crack_dataset import CrackDataset
from utils.metrics import SegmentationMetrics


class Evaluator:
    def __init__(self, model, device, save_dir: str = "./results"):
        self.model = model.to(device)
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        self.metrics = SegmentationMetrics()
        
        # 颜色映射
        self.color_crack = [0, 0, 255]  # 红色裂纹
        self.color_bg = [0, 0, 0]       # 黑色背景
    
    def evaluate(self, test_loader):
        """评估整个测试集"""
        self.model.eval()
        self.metrics.reset()
        
        all_results = []
        
        print("开始评估...")
        with torch.no_grad():
            for batch in tqdm(test_loader):
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                names = batch['name']
                
                # 推理
                outputs = self.model(images)
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                
                # 更新指标
                self.metrics.update(probs, masks)
                
                # 保存可视化结果（每10个保存一个）
                for i in range(len(names)):
                    if np.random.random() < 0.1:  # 10%采样保存
                        vis_result = self.visualize(
                            images[i], masks[i], preds[i], probs[i]
                        )
                        save_path = os.path.join(self.save_dir, f"pred_{names[i]}")
                        cv2.imwrite(save_path, vis_result)
        
        # 获取最终指标
        results = self.metrics.get_results()
        
        # 保存指标到JSON
        results_path = os.path.join(self.save_dir, "metrics.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # 打印结果
        print("\n测试集评估结果:")
        print("=" * 50)
        for key, value in results.items():
            print(f"{key.upper():12s}: {value:.4f}")
        
        return results
    
    def visualize(self, image, mask, pred, prob):
        """生成可视化对比图"""
        # 转换tensor到numpy
        img_np = image.cpu().numpy().transpose(1, 2, 0)  # CHW -> HWC
        img_np = (img_np * 255).astype(np.uint8)
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
        mask_np = mask.cpu().numpy().squeeze() * 255
        pred_np = pred.cpu().numpy().squeeze() * 255
        prob_np = (prob.cpu().numpy().squeeze() * 255).astype(np.uint8)
        
        # 创建彩色叠加图
        overlay = img_np.copy()
        overlay[pred_np > 127] = [0, 255, 0]  # 绿色预测
        
        # 创建对比图 (1x4布局)
        h, w = img_np.shape[:2]
        vis = np.zeros((h, w * 4, 3), dtype=np.uint8)
        
        # 原图
        vis[:, :w] = img_np
        
        # Ground Truth
        gt_color = np.zeros_like(img_np)
        gt_color[mask_np > 127] = self.color_crack
        vis[:, w:2*w] = gt_color
        
        # 预测结果
        pred_color = np.zeros_like(img_np)
        pred_color[pred_np > 127] = self.color_crack
        vis[:, 2*w:3*w] = pred_color
        
        # 叠加显示
        alpha = 0.5
        overlay_final = cv2.addWeighted(img_np, 1-alpha, overlay, alpha, 0)
        vis[:, 3*w:] = overlay_final
        
        return vis


def main():
    parser = argparse.ArgumentParser(description='评估裂纹分割模型')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_model.pth',
                      help='模型检查点路径')
    parser.add_argument('--save-dir', type=str, default='./evaluate',
                      help='结果保存目录')
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    
    # 设备
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    model = UNet(n_channels=cfg.INPUT_CHANNELS, n_classes=cfg.NUM_CLASSES)
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载模型: {args.checkpoint}")
    print(f"训练轮次: {checkpoint.get('epoch', 'unknown')}")
    
    # 测试数据集
    test_dataset = CrackDataset(split='test', use_augmentation=False)
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )
    
    # 评估
    evaluator = Evaluator(model, device, args.save_dir)
    results = evaluator.evaluate(test_loader)
    
    print(f"\n结果已保存到: {args.save_dir}")


if __name__ == "__main__":
    main()