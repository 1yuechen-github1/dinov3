"""
掩码可视化脚本
功能:
1. 读取五折交叉验证的测试结果，找出效果最好的一折
2. 使用最佳模型在固定测试集上生成分割掩码
3. 导出四个类别的掩码可视化（一行四列：原图/GT/预测/Overlay）
4. 绘制组合掩码图（四类叠加在原图上）
"""

import os
import json
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from models_segvit_MoME import create_mome_model
from dataset_segmentation import build_segmentation_dataset


def find_best_fold(output_base_dir, num_folds=5):
    """
    读取各fold的测试结果，找出效果最好的一折
    
    Args:
        output_base_dir: 模型输出基础目录 (不含_fold{id}后缀)
        num_folds: 折数，默认5
        
    Returns:
        best_fold_id: 最佳折的ID
        fold_results: 所有折的测试结果字典
    """
    fold_results = {}
    
    for fold_id in range(num_folds):
        fold_dir = f"{output_base_dir}_fold{fold_id}"
        result_file = os.path.join(fold_dir, 'test_results.json')
        
        if os.path.exists(result_file):
            with open(result_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            fold_results[fold_id] = results
            print(f"Fold {fold_id}: Test Dice = {results['test_dice']:.4f}")
        else:
            print(f"Fold {fold_id}: Result file not found: {result_file}")
    
    if not fold_results:
        raise ValueError("No fold results found!")
    
    # 找出最佳fold
    best_fold_id = max(fold_results.keys(), key=lambda k: fold_results[k]['test_dice'])
    print(f"\nBest Fold: {best_fold_id} (Test Dice = {fold_results[best_fold_id]['test_dice']:.4f})")
    
    return best_fold_id, fold_results


def save_single_class_visualization(image, gt_mask, pred_mask, filename, output_dir, class_name):
    """
    保存单类别的四列可视化图
    
    布局: Original | Ground Truth | Prediction | Overlay
    
    Overlay颜色:
    - 红色: 仅GT存在 (False Negative)
    - 黄色: 仅预测存在 (False Positive)
    - 绿色: GT和预测重叠 (True Positive)
    
    Args:
        image: 原图 numpy array (H, W, 3), 已反归一化, 范围[0,1]
        gt_mask: GT掩码 numpy array (H, W), 二值
        pred_mask: 预测掩码 numpy array (H, W), 二值
        filename: 文件名
        output_dir: 输出目录
        class_name: 类别名称 (英文)
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # 1. Original Image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=12)
    axes[0].axis('off')
    
    # 2. Ground Truth (黑白)
    axes[1].imshow(gt_mask, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title('Ground Truth', fontsize=12)
    axes[1].axis('off')
    
    # 3. Prediction (黑白)
    axes[2].imshow(pred_mask, cmap='gray', vmin=0, vmax=1)
    axes[2].set_title('Prediction', fontsize=12)
    axes[2].axis('off')
    
    # 4. Overlay
    H, W = gt_mask.shape
    overlay = np.zeros((H, W, 3), dtype=np.float32)
    
    gt_bool = gt_mask > 0.5
    pred_bool = pred_mask > 0.5
    
    # 红色: 仅GT存在 (False Negative - 漏检)
    fn_mask = gt_bool & (~pred_bool)
    overlay[fn_mask] = [1.0, 0.0, 0.0]  # Red
    
    # 黄色: 仅预测存在 (False Positive - 误检)
    fp_mask = (~gt_bool) & pred_bool
    overlay[fp_mask] = [1.0, 1.0, 0.0]  # Yellow
    
    # 绿色: GT和预测重叠 (True Positive - 正确)
    tp_mask = gt_bool & pred_bool
    overlay[tp_mask] = [0.0, 1.0, 0.0]  # Green
    
    axes[3].imshow(overlay)
    axes[3].set_title('Overlay (R:FN, Y:FP, G:TP)', fontsize=12)
    axes[3].axis('off')
    
    plt.suptitle(f'{class_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{filename}.png'), dpi=150, bbox_inches='tight')
    plt.close()


def save_combined_overlay(image, pred_masks, filename, output_dir):
    """
    保存组合掩码叠加图
    
    叠加顺序（从底层到顶层）:
    1. 上颌窦 (Maxillary Sinus) - 最底层
    2. 窦底骨 (Sinus Floor Bone)
    3. 侧壁骨 (Lateral Wall Bone)
    4. 黏膜 (Mucosa) - 最顶层
    
    Args:
        image: 原图 numpy array (H, W, 3), 已反归一化, 范围[0,1]
        pred_masks: 预测掩码 numpy array (4, H, W), 二值
        filename: 文件名
        output_dir: 输出目录
    """
    # 类别顺序和颜色 (参考用户提供的图片)
    # 原始顺序: 0=nianmo, 1=shanghedou, 2=doudigu, 3=cebigu
    # 叠加顺序: 上颌窦(1) -> 窦底骨(2) -> 侧壁骨(3) -> 黏膜(0)
    
    class_info = [
        # (原始索引, 英文名, RGB颜色)
        (1, 'Maxillary Sinus', (0, 200, 200)),      # 青色 Cyan
        (2, 'Sinus Floor Bone', (200, 0, 200)),     # 紫色 Magenta
        (3, 'Lateral Wall Bone', (255, 100, 50)),   # 橙红色 Orange-Red
        (0, 'Mucosa', (200, 50, 50)),               # 深红色 Dark Red
    ]
    
    alpha = 0.5  # 掩码透明度
    
    # 转换为uint8用于叠加
    overlay = (image * 255).astype(np.float32)
    
    # 按顺序叠加掩码（从底层到顶层）
    for idx, name, color in class_info:
        mask = pred_masks[idx] > 0.5
        color_arr = np.array(color, dtype=np.float32)
        
        for ch in range(3):
            overlay[:, :, ch] = np.where(
                mask,
                overlay[:, :, ch] * (1 - alpha) + color_arr[ch] * alpha,
                overlay[:, :, ch]
            )
    
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    
    # 保存图像
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(overlay)
    ax.axis('off')
    
    # 添加图例
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, color=np.array(color)/255, label=name)
        for _, name, color in class_info
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{filename}_combined.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()


def export_masks_and_visualize(model, dataloader, device, output_dir, 
                               cls_threshold=0.4, bin_threshold=0.5):
    """
    导出分割掩码并绘制可视化图
    
    Args:
        model: 训练好的模型
        dataloader: 测试集数据加载器
        device: 设备
        output_dir: 输出目录
        cls_threshold: 黏膜分类阈值
        bin_threshold: 分割二值化阈值
    """
    model.eval()
    
    # 类别名称 (英文)
    class_names = ['Mucosa', 'Maxillary_Sinus', 'Sinus_Floor_Bone', 'Lateral_Wall_Bone']
    class_names_folder = ['nianmo', 'shanghedou', 'doudigu', 'cebigu']
    
    # 创建输出目录
    mask_dirs = {}
    for i, name in enumerate(class_names_folder):
        mask_dir = os.path.join(output_dir, f'masks_{name}')
        os.makedirs(mask_dir, exist_ok=True)
        mask_dirs[name] = mask_dir
    
    combined_dir = os.path.join(output_dir, 'combined_masks')
    os.makedirs(combined_dir, exist_ok=True)
    
    # 反归一化参数
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    with torch.no_grad():
        for images, masks, cls_labels, filenames in tqdm(dataloader, desc="Generating masks"):
            images = images.to(device)
            gt_masks = masks.numpy()  # (B, 4, H, W)
            
            # 模型前向传播
            pred_masks, pred_cls, _ = model(
                images, return_intermediates=True,
                apply_gating=True, cls_threshold=cls_threshold
            )

            
            # 二值化预测掩码
            pred_masks_bin = (torch.sigmoid(pred_masks) > bin_threshold).float().cpu().numpy()

            # ================== 冲突消解（最新版） ==================
            # pred_masks_bin: (B, 4, H, W)

            nianmo = pred_masks_bin[:, 0]
            shanghedou = pred_masks_bin[:, 1]
            doudigu = pred_masks_bin[:, 2]
            cebigu = pred_masks_bin[:, 3]

            # ---------- 规则1 ----------
            # shanghedou 和 (doudigu 或 cebigu) 冲突 → 去掉 shanghedou
            conflict_shanghedou = shanghedou * (doudigu + cebigu)
            shanghedou[conflict_shanghedou > 0] = 0

            # ---------- 规则2 ----------
            # nianmo 和 (doudigu 或 cebigu) 冲突 → 去掉 nianmo
            conflict_nianmo = nianmo * (doudigu + cebigu)
            nianmo[conflict_nianmo > 0] = 0

            # ---------- 规则3 ----------
            # doudigu 和 cebigu 冲突 → 去掉 doudigu
            conflict_doudigu = doudigu * cebigu
            doudigu[conflict_doudigu > 0] = 0

            # ---------- 规则4 ----------
            # cebigu 和 cebigu 自身冲突 → 没实际影响，可保持不变
            # 如果需要，也可以留空或者写成 pass
            # conflict_cebigu = cebigu * cebigu
            # cebigu[conflict_cebigu > 0] = 0

            # ---------- 重新拼回去 ----------
            pred_masks_bin[:, 0] = nianmo
            pred_masks_bin[:, 1] = shanghedou
            pred_masks_bin[:, 2] = doudigu
            pred_masks_bin[:, 3] = cebigu
            # =====================================================
            
            # 处理每个样本
            for b in range(images.size(0)):
                filename = filenames[b]
                
                # 反归一化原图
                img = images[b].cpu().permute(1, 2, 0).numpy()
                img = std * img + mean
                img = np.clip(img, 0, 1)
                
                # 1. 为每个类别保存四列可视化图
                for c in range(4):
                    save_single_class_visualization(
                        image=img,
                        gt_mask=gt_masks[b, c],
                        pred_mask=pred_masks_bin[b, c],
                        filename=filename,
                        output_dir=mask_dirs[class_names_folder[c]],
                        class_name=class_names[c]
                    )
                
                # 2. 保存组合掩码叠加图
                save_combined_overlay(
                    image=img,
                    pred_masks=pred_masks_bin[b],
                    filename=filename,
                    output_dir=combined_dir
                )
    
    print(f"\nMasks exported to:")
    for name in class_names_folder:
        print(f"  - {mask_dirs[name]}")
    print(f"Combined overlays saved to: {combined_dir}")




def main():
    parser = argparse.ArgumentParser(description="Mask Visualization Script")
    
    # 数据和模型路径
    parser.add_argument('--data_dir', type=str, default=r'D:\CY-result\code\SEG_MOME\data\1multicenter_finetune_quant_data\data_wash\center1_split\split_data\test',
                        help='Data directory')
    parser.add_argument('--output_base', type=str, default=r'D:\CY-result\code\SEG_MOME\SEG_MOME\SEG_MOME',
                        help='Model output base directory (without _fold{id} suffix)')
    # parser.add_argument('--split_file', type=str,
    #                     default='./seg_data_big_centers/seg_data_big_centers_splits.json',
    #                     help='Data split metadata file path')
    
    # 输出设置
    parser.add_argument('--output_dir', type=str, default=r'D:\CY-result\code\SEG_MOME\vis\0325',
                        help='Visualization output directory')
    
    # 模型设置
    parser.add_argument('--device', type=str, 
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    
    # 推理设置
    parser.add_argument('--cls_threshold', type=float, default=0.4,
                        help='Mucosa classification threshold')
    parser.add_argument('--bin_threshold', type=float, default=0.5,
                        help='Segmentation binarization threshold')
    
    # 其他
    parser.add_argument('--num_folds', type=int, default=5, help='Number of folds')
    parser.add_argument('--force_fold', type=int, default=[1],
                        help='Force use specified fold (skip auto-selection)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Mask Visualization Script")
    print("=" * 60)
    
    # Step 1: 找出最佳fold
    if args.force_fold is not None:
        best_fold_id = args.force_fold
        print(f"\nForcing Fold {best_fold_id}")
        fold_results = {}
    else:
        print("\n[Step 1] Reading fold test results...")
        best_fold_id, fold_results = find_best_fold(args.output_base, args.num_folds)
    
    # 构建最佳模型路径
    best_fold_dir = f"{args.output_base}_fold{best_fold_id}"
    best_model_path = os.path.join(best_fold_dir, 'best_model.pth')
    
    if not os.path.exists(best_model_path):
        best_model_path = os.path.join(best_fold_dir,'stage1_best_model.pth')
    
    # Step 2: 加载最佳模型
    print(f"\n[Step 2] Loading best model: {best_model_path}")
    model = create_mome_model(base_model_path=best_model_path, 
                              device=args.device, 
                              inference_mode=True)
    checkpoint = torch.load(best_model_path, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded (Val Dice: {checkpoint.get('val_dice', 0):.4f})")
    
    # Step 3: 构建固定测试集
    print(f"\n[Step 3] Building fixed test set...")
    test_dataset = build_segmentation_dataset(
        data_dir=args.data_dir,
        is_train=False,
        img_size=args.img_size,
        # split_file=args.split_file,
        fold_id=best_fold_id,
        split='test'
    )
    print(f"Test set size: {len(test_dataset)}")
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Step 4: 创建输出目录
    output_dir = os.path.join(args.output_dir, f'best_fold{best_fold_id}')
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存fold比较结果
    comparison_file = os.path.join(output_dir, 'fold_comparison.json')
    with open(comparison_file, 'w', encoding='utf-8') as f:
        json.dump({
            'best_fold_id': best_fold_id,
            'fold_results': {str(k): v for k, v in fold_results.items()},
            'model_path': best_model_path
        }, f, indent=2, ensure_ascii=False)
    print(f"Fold comparison saved to: {comparison_file}")
    
    # Step 5: 导出掩码并生成可视化
    print(f"\n[Step 4] Exporting masks and generating visualizations...")
    export_masks_and_visualize(
        model, test_loader, args.device, output_dir,
        cls_threshold=args.cls_threshold,
        bin_threshold=args.bin_threshold
    )
    
    print("\n" + "=" * 60)
    print("Done!")
    print(f"Output directory: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
