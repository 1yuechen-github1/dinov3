import os
import json
import random
import shutil
from pathlib import Path

def split_dataset(data_dir, train_ratio=0.7, seed=42):
    """
    将数据集按7:3划分为训练集和测试集
    
    Args:
        data_dir: 原始数据目录
        train_ratio: 训练集比例
        seed: 随机种子
    """
    random.seed(seed)
    
    # 获取所有样本
    samples = []
    for file in os.listdir(data_dir):
        if file.endswith('.json'):
            img_name = file.replace('.json', '.jpg')
            img_path = os.path.join(data_dir, img_name)
            json_path = os.path.join(data_dir, file)
            
            if os.path.exists(img_path):
                samples.append((img_path, json_path))
    
    # 随机打乱
    random.shuffle(samples)
    
    # 划分数据
    train_size = int(len(samples) * train_ratio)
    train_samples = samples[:train_size]
    test_samples = samples[train_size:]
    
    # 创建目录
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # 复制训练集文件
    print(f"复制训练集文件 ({len(train_samples)} 个样本)...")
    for img_path, json_path in train_samples:
        shutil.copy2(img_path, train_dir)
        shutil.copy2(json_path, train_dir)
    
    # 复制测试集文件
    print(f"复制测试集文件 ({len(test_samples)} 个样本)...")
    for img_path, json_path in test_samples:
        shutil.copy2(img_path, test_dir)
        shutil.copy2(json_path, test_dir)
    
    print(f"数据集划分完成:")
    print(f"  训练集: {len(train_samples)} 个样本")
    print(f"  测试集: {len(test_samples)} 个样本")
    print(f"  训练集目录: {train_dir}")
    print(f"  测试集目录: {test_dir}")
    
    return train_dir, test_dir

if __name__ == "__main__":
    data_dir = "./seg_label_modified"
    train_dir, test_dir = split_dataset(data_dir)