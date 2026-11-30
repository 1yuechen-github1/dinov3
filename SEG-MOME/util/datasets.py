# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------

import os
import pandas as pd
import torch
from torchvision import transforms
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

class MaxillarySinusDataset(Dataset):
    def __init__(self, excel_path, img_dir, transform=None, train=True, split_tag=None, seed=42, label_mean=None, label_std=None):
        self.img_dir = img_dir
        self.transform = transform
        self.train = train

        df = pd.read_excel(excel_path)
        if split_tag is not None:
            if 'split_tag' not in df.columns:
                raise ValueError(f"数据文件 {excel_path} 缺少 split_tag 列")
            df = df[df['split_tag'] == split_tag]
        if 'center' not in df.columns:
            raise ValueError(f"数据文件 {excel_path} 缺少 center 列")
        if df.empty:
            raise ValueError(f"split_tag={split_tag} 过滤后数据为空: {excel_path}")

        self.img_names = df.iloc[:, 0].astype(str).values
        self.centers = df['center'].astype(str).values
        labels = df.iloc[:, 1:12].to_numpy(dtype=np.float32)
         

        self.label_mean = label_mean if label_mean is not None else np.mean(labels, axis=0)
        self.label_std = label_std if label_std is not None else np.std(labels, axis=0)
        
        # 防止除以 0
        self.label_std = np.where(self.label_std < 1e-6, 1.0, self.label_std)
        
        self.labels = (labels - self.label_mean) / self.label_std
        
        # 检查是否有 NaN
        if np.isnan(self.labels).any():
            print("⚠️ 警告：标签中存在 NaN！")
            print(f"NaN 位置: {np.argwhere(np.isnan(self.labels))}")
        self.label_mean = label_mean if label_mean is not None else np.mean(labels, axis=0)
        self.label_std = label_std if label_std is not None else np.std(labels, axis=0)
        self.labels = (labels - self.label_mean) / (self.label_std + 1e-6)

        self.indices = np.arange(len(self.img_names))
        if train:
            rng = np.random.default_rng(seed)
            rng.shuffle(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        true_idx = self.indices[idx]
        img_name = str(self.img_names[true_idx])
        center = str(self.centers[true_idx])
        img_path = os.path.join(self.img_dir, center, f"{img_name}")

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.labels[true_idx], dtype=torch.float32)
        return image, label


def build_dataset(excel_path, args, is_train, split_tag=None, label_stats=None):
    transform = build_transform(is_train, args)
    dataset = MaxillarySinusDataset(
        excel_path=excel_path,
        img_dir=args.data_path,
        transform=transform,
        train=is_train,
        split_tag=split_tag,
        seed=args.seed,
        label_mean=None if label_stats is None else label_stats.get('mean'),
        label_std=None if label_stats is None else label_stats.get('std')
    )
    return dataset

def build_transform(is_train, args):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    if is_train:
        transform = transforms.Compose([
            transforms.RandomResizedCrop(args.input_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(args.input_size),
            transforms.CenterCrop(args.input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
    return transform
