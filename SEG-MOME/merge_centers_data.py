import os
import shutil
from pathlib import Path
import argparse
from tqdm import tqdm

def prepare_mae_dataset(src_base_dir, target_dir):
    """
    将各个中心的数据汇总为ImageFolder格式的预训练数据集
    
    Args:
        src_base_dir: 包含所有中心数据的基础目录路径
        target_dir: 输出的预训练数据集目录
    """
    # 创建输出目录结构 - ImageFolder需要每个类别一个子文件夹
    train_dir = os.path.join(target_dir, "train")
    os.makedirs(train_dir, exist_ok=True)
    
    # 为MAE预训练，我们只需要一个类别即可
    mae_class_dir = os.path.join(train_dir, "maxillary_sinus")
    os.makedirs(mae_class_dir, exist_ok=True)
    
    # 获取所有中心目录
    center_dirs = []
    for item in os.listdir(src_base_dir):
        if item.startswith("center") and os.path.isdir(os.path.join(src_base_dir, item)):
            center_dirs.append(os.path.join(src_base_dir, item))
    
    print(f"找到 {len(center_dirs)} 个中心目录")
    
    # 文件计数器
    total_files = 0
    skipped_files = 0
    
    # 处理每个中心的数据
    for center_dir in center_dirs:
        center_name = os.path.basename(center_dir)
        print(f"处理 {center_name} 的数据...")
        
        # 遍历中心下所有文件
        for file in tqdm(os.listdir(center_dir)):
            src_path = os.path.join(center_dir, file)
            
            # 跳过目录和失败的文件
            if os.path.isdir(src_path) or "failed" in file.lower():
                skipped_files += 1
                continue
            
            # 只处理图片文件
            if not file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                skipped_files += 1
                continue
            
            # 创建目标文件路径，添加中心前缀避免文件名冲突
            dest_filename = f"{center_name}_{file}"
            dest_path = os.path.join(mae_class_dir, dest_filename)
            
            # 复制文件
            shutil.copy2(src_path, dest_path)
            total_files += 1
    
    print(f"数据集准备完成!")
    print(f"总共复制了 {total_files} 个图像文件")
    print(f"跳过了 {skipped_files} 个文件(目录或failed标记文件)")
    print(f"数据集保存在 {target_dir}")
    
    # 创建一个简单的说明文件
    # with open(os.path.join(target_dir, "dataset_info.txt"), "w") as f:
    #     f.write(f"MAE预训练数据集\n")
    #     f.write(f"总共包含图像: {total_files}\n")
    #     f.write(f"数据来源: 多中心上颌窦CBCT数据\n")
    #     f.write(f"创建日期: {Path.ctime(Path(target_dir))}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="准备MAE预训练数据集")
    parser.add_argument("--src_dir", type=str, default=r'E:\CY\5.3D转2D\retrained_cropped_imgs_0.3',
                        help="包含所有中心数据的目录路径")
    parser.add_argument("--target_dir", type=str, default="./maxillary_sinus_dataset_multicenters",
                        help="输出的预训练数据集目录")
    
    args = parser.parse_args()
    
    prepare_mae_dataset(args.src_dir, args.target_dir)