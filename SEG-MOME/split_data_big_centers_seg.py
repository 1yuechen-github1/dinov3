"""
数据划分脚本 - 多中心分割数据集
功能：
1. 从4个中心读取数据
2. 每个中心独立按6:2:2划分
3. 合并所有中心的数据
4. 固定test集，对train+val做5折交叉验证
5. 生成元数据文件
6. 复制文件到新目录
"""

import os
import json
import shutil
import random
import argparse
from collections import defaultdict
from tqdm import tqdm

def get_center_samples(data_root, center_name):
    """获取某个中心的所有样本"""
    center_path = os.path.join(data_root, center_name)
    samples = []
    
    for file in os.listdir(center_path):
        if file.endswith('.json'):
            base_name = file.replace('.json', '')
            jpg_file = base_name + '.jpg'
            
            if os.path.exists(os.path.join(center_path, jpg_file)):
                samples.append(base_name)
    
    return samples

def split_center_samples(samples, center_name, seed=42):
    """
    将单个中心的样本按6:2:2划分
    
    Returns:
        train_samples, val_samples, test_samples
    """
    random.seed(seed)
    samples_copy = samples.copy()
    random.shuffle(samples_copy)
    
    total = len(samples_copy)
    train_size = int(0.6 * total)
    val_size = int(0.2 * total)
    
    train_samples = samples_copy[:train_size]
    val_samples = samples_copy[train_size:train_size + val_size]
    test_samples = samples_copy[train_size + val_size:]
    
    # 添加中心前缀
    train_samples = [f"{center_name}_{s}" for s in train_samples]
    val_samples = [f"{center_name}_{s}" for s in val_samples]
    test_samples = [f"{center_name}_{s}" for s in test_samples]
    
    return train_samples, val_samples, test_samples

def create_k_folds(train_val_samples, centers_info, num_folds=5, seed=42):
    """
    对train+val样本创建K折划分
    保证每个fold都有所有中心的数据
    
    Args:
        train_val_samples: 所有train+val样本列表
        centers_info: 每个中心的train+val样本字典
        num_folds: 折数
        seed: 随机种子
        
    Returns:
        folds字典
    """
    random.seed(seed)
    folds = {}
    
    # 为每个中心单独划分fold
    center_folds = defaultdict(list)
    for center_name, samples in centers_info.items():
        samples_copy = samples.copy()
        random.shuffle(samples_copy)
        
        # 将样本分成num_folds份
        fold_size = len(samples_copy) // num_folds
        for i in range(num_folds):
            start_idx = i * fold_size
            end_idx = start_idx + fold_size if i < num_folds - 1 else len(samples_copy)
            center_folds[center_name].append(samples_copy[start_idx:end_idx])
    
    # 组合每个fold
    for fold_id in range(num_folds):
        # 收集当前fold的val样本（每个中心的第fold_id份）
        val_samples = []
        train_samples = []
        
        for center_name in centers_info.keys():
            val_samples.extend(center_folds[center_name][fold_id])
            
            # 其他fold的样本作为train
            for other_fold_id in range(num_folds):
                if other_fold_id != fold_id:
                    train_samples.extend(center_folds[center_name][other_fold_id])
        
        folds[f'fold_{fold_id}'] = {
            'train': sorted(train_samples),
            'val': sorted(val_samples)
        }
    
    return folds

def copy_files(data_root, centers, output_dir, all_samples):
    """
    复制所有文件到输出目录根目录（不分子目录）
    """
    print(f"\n复制文件到 {output_dir} ({len(all_samples)} 张)...")
    
    for sample in tqdm(all_samples):
        # 修改解析逻辑，支持复杂的中心名称
        full_center_name = None
        base_name = None
        
        # 找到匹配的中心名
        for center in centers:
            if sample.startswith(f"{center}_"):
                full_center_name = center
                base_name = sample[len(center)+1:]  # 去掉 "center1_" 前缀
                break
        
        if full_center_name is None or base_name is None:
            print(f"警告: 无法解析样本名称: {sample}")
            continue
        
        # 源文件路径
        src_jpg = os.path.join(data_root, full_center_name, base_name + '.jpg')
        src_json = os.path.join(data_root, full_center_name, base_name + '.json')
        
        # 目标文件路径（直接在根目录）
        dst_jpg = os.path.join(output_dir, sample + '.jpg')
        dst_json = os.path.join(output_dir, sample + '.json')
        
        # 复制文件
        if os.path.exists(src_jpg):
            shutil.copy2(src_jpg, dst_jpg)
        else:
            print(f"警告: 源文件不存在: {src_jpg}")
            
        if os.path.exists(src_json):
            shutil.copy2(src_json, dst_json)
        else:
            print(f"警告: 源文件不存在: {src_json}")
def main():
    parser = argparse.ArgumentParser(description="多中心数据集划分脚本")
    parser.add_argument('--data_root', type=str, 
                       default='./1多中心微调数据',
                       help='原始数据根目录')
    parser.add_argument('--output_dir', type=str,
                       default='seg_data_big_centers',
                       help='输出目录')
    parser.add_argument('--centers', nargs='+',
                       default=['center1', 'center2_dongyuanxin', 'center6_xinjiang', 'center9_chunzhihua'],
                       help='中心名称列表')
    parser.add_argument('--num_folds', type=int, default=5,
                       help='K折交叉验证的折数')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"数据根目录: {args.data_root}")
    print(f"输出目录: {args.output_dir}")
    print(f"中心列表: {args.centers}")
    print(f"随机种子: {args.seed}")
    
    # 收集每个中心的数据
    all_train = []
    all_val = []
    all_test = []
    
    centers_info = {}
    per_center_splits = {}
    
    print("\n=== 处理各中心数据 ===")
    for center_name in args.centers:
        print(f"\n处理中心: {center_name}")
        
        # 获取样本
        samples = get_center_samples(args.data_root, center_name)
        print(f"  总样本数: {len(samples)}")
        
        # 划分
        train, val, test = split_center_samples(samples, center_name, args.seed)
        print(f"  train: {len(train)}, val: {len(val)}, test: {len(test)}")
        
        # 合并
        all_train.extend(train)
        all_val.extend(val)
        all_test.extend(test)
        
        # 记录
        centers_info[center_name] = {
            'total': len(samples),
            'train': len(train),
            'val': len(val),
            'test': len(test)
        }
        
        per_center_splits[center_name] = {
            'train': sorted(train),
            'val': sorted(val),
            'test': sorted(test)
        }
    
    # 统计
    print(f"\n=== 合并后统计 ===")
    print(f"总样本数: {len(all_train) + len(all_val) + len(all_test)}")
    print(f"train: {len(all_train)}")
    print(f"val: {len(all_val)}")
    print(f"test: {len(all_test)} (固定)")
    
    # 创建K-Fold划分 (对train+val)
    print(f"\n=== 创建 {args.num_folds} 折交叉验证 ===")
    train_val_samples = all_train + all_val
    
    # 记录每个中心的train+val样本
    centers_train_val = {}
    for center_name in args.centers:
        centers_train_val[center_name] = (
            per_center_splits[center_name]['train'] + 
            per_center_splits[center_name]['val']
        )
    
    folds = create_k_folds(train_val_samples, centers_train_val, args.num_folds, args.seed)
    
    # 验证fold划分
    for fold_name, fold_data in folds.items():
        print(f"{fold_name}: train={len(fold_data['train'])}, val={len(fold_data['val'])}")
    
    # 构建元数据 - 修改这部分
    metadata = {
        'metadata': {
            'total_samples': len(all_train) + len(all_val) + len(all_test),
            'centers': args.centers,
            'split_ratio': [6, 2, 2],
            'num_folds': args.num_folds,
            'random_seed': args.seed
        },
        'centers_info': centers_info,
        'per_center_splits': per_center_splits,
        'merged_splits': {
            'train': sorted(all_train),    # 不加前缀
            'val': sorted(all_val),        # 不加前缀
            'test': sorted(all_test)       # 不加前缀
        },
        'k_folds': folds  # K-Fold也不加前缀
    }
    
    # 保存元数据
    metadata_file = os.path.join(args.output_dir, 'seg_data_big_centers_splits.json')
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"\n元数据已保存: {metadata_file}")
    
    # 复制文件 - 修改这部分
    print("\n=== 复制文件到新目录 ===")
    all_samples_merged = all_train + all_val + all_test
    copy_files(
        args.data_root,
        args.centers,
        args.output_dir,
        all_samples_merged  # 所有文件复制到根目录
    )
    
    print("\n=== 数据划分完成 ===")
    print(f"输出目录: {args.output_dir}")
    print(f"  - 所有文件在根目录 ({len(all_samples_merged)} 张)")
    print(f"  - seg_data_big_centers_splits.json")

if __name__ == '__main__':
    main()