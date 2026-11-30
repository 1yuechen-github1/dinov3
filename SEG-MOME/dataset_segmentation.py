import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from typing import Dict, List, Tuple, Optional

class MaxillarySinusSegDataset(Dataset):
    def __init__(self, data_dir, transform=None, img_size=224, 
                 split_file=None, fold_id=None, split='train'):
        """
        Args:
            data_dir: 数据目录
            transform: 图像变换
            img_size: 图像大小
            split_file: 划分元数据文件路径
            fold_id: K-Fold ID (0-4)，None表示使用merged_splits
            split: 'train', 'val', 或 'test'
        """
        self.data_dir = data_dir
        self.transform = transform
        self.img_size = img_size
        
        self.class_names = ['nianmo', 'shanghedou', 'doudigu', 'cebigu']
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        
        # 获取所有图片和对应的JSON文件
        self.samples = []
        
        # 如果提供了split_file，使用元数据过滤样本
        valid_samples = None
        if split_file is not None and os.path.exists(split_file):
            with open(split_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            # 关键修改：test集始终从merged_splits读取，因为它是固定的
            if split == 'test':
                valid_samples = set(metadata['merged_splits']['test'])
            elif fold_id is not None:
                # 使用K-Fold划分 (train/val)
                fold_key = f'fold_{fold_id}'
                if fold_key in metadata['k_folds']:
                    valid_samples = set(metadata['k_folds'][fold_key][split])
                else:
                    raise ValueError(f"Fold {fold_id} not found in metadata")
            else:
                # 使用merged_splits (train/val)
                if split in metadata['merged_splits']:
                    valid_samples = set(metadata['merged_splits'][split])
                else:
                    raise ValueError(f"Split '{split}' not found in metadata")
        
        # 扫描数据目录
        for file in os.listdir(data_dir):
            if file.endswith('.json'):
                base_name = file.replace('.json', '')
                img_name = base_name + '.jpg'
                img_path = os.path.join(data_dir, img_name)
                json_path = os.path.join(data_dir, file)
                
                if os.path.exists(img_path):
                    # 如果指定了valid_samples，只保留在列表中的样本
                    if valid_samples is None or base_name in valid_samples:
                        self.samples.append((img_path, json_path))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, json_path = self.samples[idx]
        
        # 加载图片
        image = Image.open(img_path).convert('RGB')
        original_size = image.size
        filename = os.path.splitext(os.path.basename(img_path))[0]

        # 加载标注
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 生成掩码
        masks = self._generate_masks(data, original_size)

        orig_w, orig_h = image.size

        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        # 将掩码调整到目标尺寸
        masks = self._resize_masks(masks, original_size, (self.img_size, self.img_size))
        
        # 生成类别存在标签 - 基于JSON标注而非掩码像素
        cls_labels = torch.zeros(len(self.class_names))
        for shape in data.get('shapes', []):
            label = shape['label']
            if label in self.class_to_idx:
                cls_labels[self.class_to_idx[label]] = 1.0

        orig_image = np.array(image)  # ✅ 从 PIL → numpy
        orig_mask = np.stack([m.numpy() for m in masks])  # ✅ 统一成 numpy
        # return image, torch.stack(masks), cls_labels, filename,orig_image, orig_mask, (orig_h, orig_w)
        return image, torch.stack(masks), cls_labels, filename
    def _generate_masks(self, data, original_size):
        """根据JSON标注生成掩码"""
        width, height = original_size
        masks = []
        
        for class_name in self.class_names:
            mask = np.zeros((height, width), dtype=np.uint8)
            
            # 查找对应类别的标注
            for shape in data.get('shapes', []):
                if shape['label'] == class_name:
                    points = np.array(shape['points'], dtype=np.int32)
                    # 使用OpenCV或PIL绘制多边形
                    from PIL import Image, ImageDraw
                    mask_img = Image.new('L', (width, height), 0)
                    draw = ImageDraw.Draw(mask_img)
                    draw.polygon([tuple(p) for p in points], fill=1)
                    mask = np.array(mask_img)
                    break
            
            masks.append(torch.from_numpy(mask).float())
        
        return masks
    
    def _resize_masks(self, masks, original_size, target_size):
        """调整掩码尺寸"""
        resized_masks = []
        for mask in masks:
            mask_pil = Image.fromarray(mask.numpy().astype(np.uint8))
            mask_resized = mask_pil.resize(target_size, Image.NEAREST)
            resized_masks.append(torch.from_numpy(np.array(mask_resized)).float())
        
        return resized_masks


def build_segmentation_dataset(data_dir, is_train=True, img_size=224,
                               split_file=None, fold_id=None, split='train'):
    """
    构建数据集
    
    Args:
        data_dir: 数据目录
        is_train: 是否为训练集（决定数据增强）
        img_size: 图像大小
        split_file: 划分元数据文件路径
        fold_id: K-Fold ID
        split: 'train', 'val', 或 'test'
    """
    if is_train:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    dataset = MaxillarySinusSegDataset(
        data_dir, 
        transform=transform, 
        img_size=img_size,
        split_file=split_file,
        fold_id=fold_id,
        split=split
    )
    return dataset