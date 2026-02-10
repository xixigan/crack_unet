"""
数据集划分工具 - 将数据划分为训练集、验证集、测试集
支持保存划分索引，确保实验可复现
"""
import os
import json
import random
import shutil
from pathlib import Path
from typing import List, Tuple, Dict
import argparse

from config import cfg


class DatasetSplitter:
    def __init__(self, 
                 image_dir: str, 
                 mask_dir: str,
                 split_dir: str,
                 train_ratio: float = 0.7,
                 val_ratio: float = 0.15,
                 test_ratio: float = 0.15,
                 seed: int = 42):
        """
        初始化数据集划分器
        
        Args:
            image_dir: 图像目录路径
            mask_dir: 掩码目录路径
            split_dir: 划分索引保存目录
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            seed: 随机种子，保证可复现
        """
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.split_dir = Path(split_dir)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        
        # 验证比例总和
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "比例总和必须等于1.0"
        
        # 设置随机种子
        random.seed(seed)
        
        # 支持的图像格式
        self.valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    
    def _get_image_files(self) -> List[str]:
        """获取所有有效的图像文件名"""
        if not self.image_dir.exists():
            raise FileNotFoundError(f"图像目录不存在: {self.image_dir}")
        
        files = []
        for ext in self.valid_extensions:
            files.extend(self.image_dir.glob(f"*{ext}"))
            files.extend(self.image_dir.glob(f"*{ext.upper()}"))
        
        # 去重并排序
        files = sorted(list(set([f.name for f in files])))
        print(f"找到 {len(files)} 张图像")
        return files
    
    def _verify_pairs(self, image_files: List[str]) -> List[str]:
        """验证每个图像都有对应的掩码"""
        valid_pairs = []
        for img_name in image_files:
            # 假设掩码与图像同名，或有一些命名规则
            base_name = Path(img_name).stem
            
            # 尝试多种可能的掩码命名方式
            possible_masks = [
                f"{base_name}.png",
                f"{base_name}_mask.png",
                f"{base_name}_label.png",
                f"{base_name}.jpg",
            ]
            
            mask_found = False
            for mask_name in possible_masks:
                if (self.mask_dir / mask_name).exists():
                    valid_pairs.append(img_name)
                    mask_found = True
                    break
            
            if not mask_found:
                print(f"警告: 图像 {img_name} 没有找到对应的掩码文件")
        
        print(f"有效图像-掩码对: {len(valid_pairs)}")
        return valid_pairs
    
    def split(self) -> Dict[str, List[str]]:
        """
        执行数据集划分
        
        Returns:
            包含train/val/test文件列表的字典
        """
        # 获取并验证数据
        image_files = self._get_image_files()
        valid_files = self._verify_pairs(image_files)
        
        if len(valid_files) == 0:
            raise ValueError("没有找到有效的图像-掩码对，请检查路径和命名")
        
        # 随机打乱
        random.shuffle(valid_files)
        
        # 计算划分数量
        total = len(valid_files)
        train_num = int(total * self.train_ratio)
        val_num = int(total * self.val_ratio)
        # 测试集取剩余部分，避免舍入误差
        test_num = total - train_num - val_num
        
        # 划分数据集
        train_files = valid_files[:train_num]
        val_files = valid_files[train_num:train_num + val_num]
        test_files = valid_files[train_num + val_num:]
        
        split_dict = {
            'train': train_files,
            'val': val_files,
            'test': test_files,
            'metadata': {
                'total': total,
                'train_num': len(train_files),
                'val_num': len(val_files),
                'test_num': len(test_files),
                'seed': self.seed,
                'ratios': {
                    'train': self.train_ratio,
                    'val': self.val_ratio,
                    'test': self.test_ratio
                }
            }
        }
        
        return split_dict
    
    def save_split(self, split_dict: Dict, filename: str = "dataset_split.json"):
        """保存划分结果到JSON文件"""
        self.split_dir.mkdir(parents=True, exist_ok=True)
        save_path = self.split_dir / filename
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(split_dict, f, indent=2, ensure_ascii=False)
        
        print(f"划分结果已保存至: {save_path}")
        
        # 同时保存为txt格式，便于查看
        for split_name in ['train', 'val', 'test']:
            txt_path = self.split_dir / f"{split_name}.txt"
            with open(txt_path, 'w') as f:
                for fname in split_dict[split_name]:
                    f.write(f"{fname}\n")
            print(f"{split_name} 列表已保存: {txt_path}")
    
    def copy_split_files(self, split_dict: Dict, output_root: str):
        """
        将划分后的文件实际复制到对应目录（可选）
        用于需要物理分离数据集的场景
        """
        output_root = Path(output_root)
        
        for split_name in ['train', 'val', 'test']:
            # 创建目录
            img_out = output_root / split_name / "images"
            mask_out = output_root / split_name / "masks"
            img_out.mkdir(parents=True, exist_ok=True)
            mask_out.mkdir(parents=True, exist_ok=True)
            
            # 复制文件
            for fname in split_dict[split_name]:
                src_img = self.image_dir / fname
                # 查找对应的掩码文件
                base_name = Path(fname).stem
                possible_masks = [
                    f"{base_name}.png", f"{base_name}_mask.png", 
                    f"{base_name}_label.png", f"{base_name}.jpg"
                ]
                
                for mask_name in possible_masks:
                    src_mask = self.mask_dir / mask_name
                    if src_mask.exists():
                        # 统一复制为相同命名
                        dst_img = img_out / fname
                        dst_mask = mask_out / f"{base_name}.png"
                        
                        shutil.copy2(src_img, dst_img)
                        shutil.copy2(src_mask, dst_mask)
                        break
            
            print(f"{split_name} 文件已复制到: {output_root / split_name}")


def main():
    parser = argparse.ArgumentParser(description='划分裂纹分割数据集')
    parser.add_argument('--image-dir', type=str, default=cfg.IMAGE_DIR,
                      help='图像目录路径')
    parser.add_argument('--mask-dir', type=str, default=cfg.MASK_DIR,
                      help='掩码目录路径')
    parser.add_argument('--split-dir', type=str, default=cfg.SPLIT_DIR,
                      help='划分索引保存目录')
    parser.add_argument('--train-ratio', type=float, default=cfg.TRAIN_RATIO)
    parser.add_argument('--val-ratio', type=float, default=cfg.VAL_RATIO)
    parser.add_argument('--test-ratio', type=float, default=cfg.TEST_RATIO)
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--copy-files', action='store_true',
                      help='是否复制文件到新的目录结构')
    parser.add_argument('--output-root', type=str, default='./data_split',
                      help='复制文件时的输出根目录')
    
    args = parser.parse_args()
    
    # 创建划分器
    splitter = DatasetSplitter(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        split_dir=args.split_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )
    
    # 执行划分
    print("开始划分数据集...")
    split_dict = splitter.split()
    
    # 打印统计信息
    meta = split_dict['metadata']
    print(f"\n划分统计:")
    print(f"  总计: {meta['total']}")
    print(f"  训练集: {meta['train_num']} ({meta['ratios']['train']*100:.1f}%)")
    print(f"  验证集: {meta['val_num']} ({meta['ratios']['val']*100:.1f}%)")
    print(f"  测试集: {meta['test_num']} ({meta['ratios']['test']*100:.1f}%)")
    
    # 保存划分结果
    splitter.save_split(split_dict)
    
    # 可选：复制文件
    if args.copy_files:
        print("\n开始复制文件...")
        splitter.copy_split_files(split_dict, args.output_root)
    
    print("\n数据集划分完成!")


if __name__ == "__main__":
    main()