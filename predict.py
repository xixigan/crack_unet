"""
单张图像推理脚本 - 用于实际应用
"""
import os
import argparse

import torch
import cv2
import numpy as np

from config import cfg
from models.unet import UNet


class CrackPredictor:
    def __init__(self, model_path: str, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 加载模型
        self.model = UNet(
            n_channels=cfg.INPUT_CHANNELS,
            n_classes=cfg.NUM_CLASSES
        ).to(self.device)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"模型加载成功: {model_path}")
    
    def preprocess(self, image_path: str):
        """预处理图像"""
        # 读取图像
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 保存原始尺寸
        self.original_size = (image.shape[1], image.shape[0])
        
        # 调整尺寸
        image_resized = cv2.resize(image, (cfg.IMAGE_WIDTH, cfg.IMAGE_HEIGHT))
        
        # 归一化
        image_norm = image_resized.astype(np.float32) / 255.0
        
        # 转为tensor [1, C, H, W]
        tensor = torch.from_numpy(image_norm).permute(2, 0, 1).unsqueeze(0)
        
        return tensor.to(self.device), image
    
    def postprocess(self, prediction, threshold: float = 0.5):
        """后处理预测结果"""
        # 转为numpy
        prob = torch.sigmoid(prediction).squeeze().cpu().numpy()
        
        # 调整回原始尺寸
        prob_resized = cv2.resize(prob, self.original_size)
        
        # 二值化
        mask = (prob_resized > threshold).astype(np.uint8) * 255
        
        return mask, prob_resized
    
    def predict(self, image_path: str, save_path: str = None, visualize: bool = True):
        """
        预测单张图像
        
        Returns:
            mask: 二值掩码
            prob: 概率图
            vis_image: 可视化图像（如果visualize=True）
        """
        # 预处理
        input_tensor, original_image = self.preprocess(image_path)
        
        # 推理
        with torch.no_grad():
            output = self.model(input_tensor)
        
        # 后处理
        mask, prob = self.postprocess(output)
        
        result = {
            'mask': mask,
            'probability': prob,
            'image_path': image_path
        }
        
        # 可视化
        if visualize:
            vis_image = self.visualize(original_image, mask, prob)
            result['visualization'] = vis_image
            
            if save_path:
                cv2.imwrite(save_path, vis_image)
                print(f"结果已保存: {save_path}")
        
        return result
    
    def visualize(self, image, mask, prob):
        """创建可视化结果"""
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # 创建彩色掩码
        mask_color = np.zeros_like(image_bgr)
        mask_color[mask > 127] = [0, 0, 255]  # 红色裂纹
        
        # 概率图热力图
        prob_color = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
        
        # 叠加
        overlay = cv2.addWeighted(image_bgr, 0.6, mask_color, 0.4, 0)
        
        # 拼接显示
        h, w = image.shape[:2]
        vis = np.zeros((h, w * 3, 3), dtype=np.uint8)
        vis[:, :w] = image_bgr
        vis[:, w:2*w] = overlay
        vis[:, 2*w:] = prob_color
        
        # 添加标签
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(vis, 'Original', (10, 30), font, 1, (255, 255, 255), 2)
        cv2.putText(vis, 'Prediction', (w + 10, 30), font, 1, (255, 255, 255), 2)
        cv2.putText(vis, 'Probability', (2*w + 10, 30), font, 1, (255, 255, 255), 2)
        
        return vis
    
    def predict_batch(self, image_paths: list, output_dir: str):
        """批量预测"""
        os.makedirs(output_dir, exist_ok=True)
        
        for img_path in image_paths:
            name = os.path.basename(img_path)
            save_path = os.path.join(output_dir, f"pred_{name}")
            self.predict(img_path, save_path=save_path)


def main():
    parser = argparse.ArgumentParser(description='裂纹分割推理')
    parser.add_argument('--model', type=str, default='./checkpoints/best_model.pth',
                      help='模型检查点路径')
    parser.add_argument('--input', type=str, default='./data/images/1.jpg',
                      help='输入图像路径或目录')
    parser.add_argument('--output', type=str, default='./predictions',
                      help='输出目录')
    parser.add_argument('--threshold', type=float, default=0.5,
                      help='二值化阈值')
    args = parser.parse_args()
    
    # 创建预测器
    predictor = CrackPredictor(args.model)
    
    # 处理输入
    if os.path.isfile(args.input):
        # 单张图像
        predictor.predict(args.input, save_path=os.path.join(args.output, 'result.jpg'))
    else:
        # 目录
        valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
        image_paths = [
            os.path.join(args.input, f) 
            for f in os.listdir(args.input)
            if f.lower().endswith(valid_ext)
        ]
        predictor.predict_batch(image_paths, args.output)
        print(f"批量预测完成，共处理 {len(image_paths)} 张图像")


if __name__ == "__main__":
    main()