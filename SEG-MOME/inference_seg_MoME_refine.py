import os
import torch
import numpy as np
from tqdm import tqdm
from models_segvit_MoME_refine import create_refiner_model
from dataset_segmentation import build_segmentation_dataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def calc_dice(pred, target, smooth=1e-6):
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2. * intersection + smooth) / (union + smooth)

def calc_iou(pred, target, smooth=1e-6):
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)

def evaluate(model, dataloader, device, save_vis_dir=None, vis_num=30, apply_cls_gate=True, cls_threshold=0.5, bin_threshold=0.5):
    model.eval()
    num_classes = 4
    dice_scores = [[] for _ in range(num_classes)]
    iou_scores = [[] for _ in range(num_classes)]
    exist_acc = [[], [], [], []]  # 黏膜、上颌窦、窦底骨、侧壁骨
    vis_count = 0
    processed_samples = 0
    
    # 为黏膜分类结果的混淆矩阵收集数据
    nianmo_true_labels = []
    nianmo_pred_labels = []

    with torch.no_grad():
        for images, masks, cls_labels, filenames in tqdm(dataloader, desc="Testing"):
            images = images.to(device)
            masks = masks.to(device)
            cls_labels = cls_labels.to(device)
            pred_masks, pred_cls, intermediates = model(
                images, return_intermediates=True,
                apply_gating=apply_cls_gate, cls_threshold=cls_threshold
            )
            pred_masks_bin = (pred_masks > bin_threshold).float()

            # 统计分割指标
            for b in range(images.size(0)):
                for c in range(num_classes):
                    gt = masks[b, c]
                    pred = pred_masks_bin[b, c]
                    
                    # 修改：对于黏膜（c==0），只在GT存在黏膜时计算Dice和IoU
                    if c == 0:  # 黏膜类别
                        if gt.sum() > 0:  # 只有GT中存在黏膜时才计算
                            dice = calc_dice(pred, gt)
                            iou = calc_iou(pred, gt)
                            dice_scores[c].append(dice.item())
                            iou_scores[c].append(iou.item())
                    else:  # 其他类别保持原有逻辑
                        if gt.sum() > 0:
                            dice = calc_dice(pred, gt)
                            iou = calc_iou(pred, gt)
                            dice_scores[c].append(dice.item())
                            iou_scores[c].append(iou.item())
                    
                    # 统计存在性预测准确率（所有样本都参与）
                    exist_pred = int(pred_cls[b, c] > 0.5)
                    exist_true = int(cls_labels[b, c])
                    exist_acc[c].append(int(exist_pred == exist_true))
                    
                    # 收集黏膜类别的分类结果（所有样本都参与）
                    if c == 0:  # 黏膜类别
                        nianmo_true_labels.append(exist_true)
                        nianmo_pred_labels.append(exist_pred)

            # 可选保存部分可视化
            if save_vis_dir and processed_samples < vis_num:
                # 计算本批次可视化的样本数
                batch_vis_num = min(images.size(0), vis_num - processed_samples)
                if batch_vis_num > 0:
                    # 只传递需要可视化的样本
                    save_visualization(
                        images[:batch_vis_num], 
                        masks[:batch_vis_num], 
                        pred_masks[:batch_vis_num], 
                        bin_threshold,
                        filenames[:batch_vis_num], 
                        save_vis_dir
                    )
                    processed_samples += batch_vis_num

    # 计算统计指标：均值、中位数和方差
    dice_stats = []
    iou_stats = []
    for c in range(num_classes):
        if dice_scores[c]:
            dice_stats.append({
                'mean': np.mean(dice_scores[c]),
                'median': np.median(dice_scores[c]),
                'std': np.std(dice_scores[c]),
                'count': len(dice_scores[c])  # 添加样本数量统计
            })
        else:
            dice_stats.append({
                'mean': 0.0, 
                'median': 0.0, 
                'std': 0.0,
                'count': 0
            })
            
        if iou_scores[c]:
            iou_stats.append({
                'mean': np.mean(iou_scores[c]),
                'median': np.median(iou_scores[c]),
                'std': np.std(iou_scores[c]),
                'count': len(iou_scores[c])  # 添加样本数量统计
            })
        else:
            iou_stats.append({
                'mean': 0.0, 
                'median': 0.0, 
                'std': 0.0,
                'count': 0
            })

    exist_acc_mean = [np.mean(a) if a else 0.0 for a in exist_acc]
    
    # 返回黏膜分类的真实标签和预测标签，用于绘制混淆矩阵
    return dice_stats, iou_stats, exist_acc_mean, nianmo_true_labels, nianmo_pred_labels

def plot_confusion_matrix(true_labels, pred_labels, save_path):
    """绘制黏膜类别的混淆矩阵"""
    # 计算混淆矩阵
    cm = confusion_matrix(true_labels, pred_labels)
    
    # 配置绘图
    fig, ax = plt.figure(figsize=(8, 6)), plt.axes()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                 display_labels=["无黏膜", "有黏膜"])
    disp.plot(cmap="Blues", values_format="d", ax=ax)
    
    # 设置标题和标签
    plt.title("黏膜存在性预测混淆矩阵", fontsize=15)
    plt.xlabel("预测标签", fontsize=12)
    plt.ylabel("真实标签", fontsize=12)
    
    # 保存图像
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    # 计算并返回精确率、召回率和F1分数
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'accuracy': accuracy
    }

def save_visualization(images, masks, pred_masks, bin_threshold, filenames, save_dir):
    """保存可视化结果，使用二值化掩码以显示清晰边界"""
    # 只保存前几个样本
    images = images.cpu()
    masks = masks.cpu().numpy()
    
    # 二值化处理，确保边界清晰
    pred_masks_prob = pred_masks.cpu().numpy()
    pred_masks_bin = (pred_masks_prob > bin_threshold).astype(np.float32)
    
    class_names = ['黏膜', '上颌窦', '窦底骨', '侧壁骨']

    # 反归一化图像
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    # 改为处理批次中的所有图像，而不是限制为2张
    for i in range(images.size(0)):
        # 修改为4行5列的布局
        fig, axes = plt.subplots(4, 5, figsize=(20, 12))
        
        # 处理图像以正确显示
        img = images[i].permute(1, 2, 0).numpy()
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        axes[0, 0].imshow(img)
        axes[0, 0].set_title('原图')
        axes[0, 0].axis('off')
        
        for c in range(4):
            # 计算当前样本每个类别的实际Dice和IoU值
            gt = masks[i, c]
            pred = pred_masks_bin[i, c]
            dice_val = calc_dice(torch.from_numpy(pred), torch.from_numpy(gt))
            iou_val = calc_iou(torch.from_numpy(pred), torch.from_numpy(gt))
            # 真实掩码
            axes[0, c+1].imshow(masks[i, c], cmap='gray', vmin=0, vmax=1)
            axes[0, c+1].set_title(f'{class_names[c]}\nDice: {dice_val:.3f}, IoU: {iou_val:.3f}')
            axes[0, c+1].axis('off')
            
            # GT标注
            axes[1, c+1].imshow(masks[i, c], cmap='gray', vmin=0, vmax=1)
            gt_exists = masks[i, c].sum() > 0
            axes[1, c+1].set_title(f'GT: {"Yes" if gt_exists else "No"}')
            axes[1, c+1].axis('off')
            
            # 预测掩码（二值化）
            axes[2, c+1].imshow(pred_masks_bin[i, c], cmap='gray', vmin=0, vmax=1)
            pred_prob = pred_masks_prob[i, c].mean()
            axes[2, c+1].set_title(f'Pred: {pred_prob:.3f} (Binary)')
            axes[2, c+1].axis('off')
            
            # 添加第四行: Overlay比较
            overlay_img = np.zeros((masks.shape[2], masks.shape[3], 3), dtype=np.float32)
            
            # 绿色 - 预测掩码（模型预测为真，实际为假）
            pred_only = np.logical_and(pred_masks_bin[i, c] > 0.5, masks[i, c] < 0.5)
            overlay_img[pred_only, 1] = 1.0  # 绿色通道
            
            # 红色 - Ground Truth（模型预测为假，实际为真）
            gt_only = np.logical_and(pred_masks_bin[i, c] < 0.5, masks[i, c] > 0.5)
            overlay_img[gt_only, 0] = 1.0  # 红色通道
            
            # 黄色 - 重叠区域（模型预测为真，实际也为真）
            overlap = np.logical_and(pred_masks_bin[i, c] > 0.5, masks[i, c] > 0.5)
            overlay_img[overlap, 0] = 1.0  # 红+绿=黄
            overlay_img[overlap, 1] = 1.0
            
            axes[3, c+1].imshow(overlay_img)
            axes[3, c+1].set_title('Overlay')
            axes[3, c+1].axis('off')
        
        # 填充其余位置
        axes[1, 0].imshow(np.zeros_like(masks[i, 0]), cmap='gray')
        axes[1, 0].set_title('Ground Truth')
        axes[1, 0].axis('off')
        
        axes[2, 0].imshow(np.zeros_like(masks[i, 0]), cmap='gray')
        axes[2, 0].set_title('Predictions')
        axes[2, 0].axis('off')
        
        # 第四行第一列 - 添加图例
        axes[3, 0].axis('off')
        legend_elements = [
            plt.Rectangle((0, 0), 1, 1, color='red', label='Ground Truth Only'),
            plt.Rectangle((0, 0), 1, 1, color='green', label='Prediction Only'),
            plt.Rectangle((0, 0), 1, 1, color='yellow', label='Overlap')
        ]
        axes[3, 0].legend(handles=legend_elements, loc='center')
        axes[3, 0].set_title('Overlay')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{filenames[i]}_mome_vis.png'), dpi=300)
        plt.close()

def main():
    import argparse
    parser = argparse.ArgumentParser(description="MoME-SegViT 测试脚本")
    parser.add_argument('--data_dir', type=str, default='./seg_label', help='数据目录')
    parser.add_argument('--model_path', type=str, default='./seg_output_mome_1k_refine_multicenters/best_refiner_model.pth', help='模型权重路径')
    parser.add_argument('--output_dir', type=str, default='./seg_output_mome_1k_refine_nulticenters/test_result', help='结果保存目录')
    parser.add_argument('--batch_size', type=int, default=8, help='批大小')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='设备')
    parser.add_argument('--img_size', type=int, default=224, help='图像大小')
    parser.add_argument('--vis_num', type=int, default=10, help='保存可视化样本数')
    parser.add_argument('--cls_threshold', type=float, default=0.4, help='黏膜分类阈值(降低提高召回)')
    parser.add_argument('--bin_threshold', type=float, default=0.5, help='分割二值化阈值')
    parser.add_argument('--cls_gate',default=False, action='store_true', help='禁用黏膜分类门控')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"加载精细化模型: {args.model_path}")
    model = create_refiner_model(
        refiner_weights_path=args.model_path,  # 修改参数名
        device=args.device,
        inference_mode=True  # 启用推理模式
    )

    # 加载精细化模型权重
    checkpoint = torch.load(args.model_path, map_location=args.device,weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    # 加载测试集
    test_dataset = build_segmentation_dataset(
        data_dir=os.path.join(args.data_dir, 'test'),
        is_train=False,
        img_size=args.img_size
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 推理与评估
    dice_stats, iou_stats, exist_acc_mean, nianmo_true, nianmo_pred = evaluate(
        model, test_loader, args.device, save_vis_dir=args.output_dir, vis_num=args.vis_num,
        apply_cls_gate=args.cls_gate, cls_threshold=args.cls_threshold
    )
    
    # 绘制黏膜混淆矩阵
    confusion_matrix_path = os.path.join(args.output_dir, 'nianmo_confusion_matrix.png')
    nianmo_metrics = plot_confusion_matrix(nianmo_true, nianmo_pred, confusion_matrix_path)
    
    class_names = ['黏膜', '上颌窦', '窦底骨', '侧壁骨']
    print("==== MoME-SegViT-refiner 测试结果 ====")
    for i, name in enumerate(class_names):
        print(f"{name}:")
        if i == 0:  # 黏膜类别特殊说明
            print(f"  Dice: 均值={dice_stats[i]['mean']:.4f}, 中位数={dice_stats[i]['median']:.4f}, 方差={dice_stats[i]['std']**2:.4f} (基于有黏膜的样本)")
            print(f"  IoU: 均值={iou_stats[i]['mean']:.4f}, 中位数={iou_stats[i]['median']:.4f}, 方差={iou_stats[i]['std']**2:.4f} (基于有黏膜的样本)")
        else:
            print(f"  Dice: 均值={dice_stats[i]['mean']:.4f}, 中位数={dice_stats[i]['median']:.4f}, 方差={dice_stats[i]['std']**2:.4f}")
            print(f"  IoU: 均值={iou_stats[i]['mean']:.4f}, 中位数={iou_stats[i]['median']:.4f}, 方差={iou_stats[i]['std']**2:.4f}")
        print(f"  存在性Acc={exist_acc_mean[i]:.4f}")
    
    # 显示黏膜分类的详细指标
    print("\n==== 黏膜分类指标 ====")
    print(f"精确率: {nianmo_metrics['precision']:.4f}")
    print(f"召回率: {nianmo_metrics['recall']:.4f}")
    print(f"F1分数: {nianmo_metrics['f1_score']:.4f}")
    print(f"准确率: {nianmo_metrics['accuracy']:.4f}")

    # 保存结果
    result_file = os.path.join(args.output_dir, 'test_metrics.txt')
    with open(result_file, 'w', encoding='utf-8') as f:
        for i, name in enumerate(class_names):
            f.write(f"{name}:\n")
            if i == 0:  # 黏膜类别特殊说明
                f.write(f"  Dice: 均值={dice_stats[i]['mean']:.4f}, 中位数={dice_stats[i]['median']:.4f}, 方差={dice_stats[i]['std']**2:.4f} (基于{dice_stats[i]['count']}个有黏膜的样本)\n")
                f.write(f"  IoU: 均值={iou_stats[i]['mean']:.4f}, 中位数={iou_stats[i]['median']:.4f}, 方差={iou_stats[i]['std']**2:.4f} (基于{iou_stats[i]['count']}个有黏膜的样本)\n")
            else:
                f.write(f"  Dice: 均值={dice_stats[i]['mean']:.4f}, 中位数={dice_stats[i]['median']:.4f}, 方差={dice_stats[i]['std']**2:.4f} (基于{dice_stats[i]['count']}个样本)\n")
                f.write(f"  IoU: 均值={iou_stats[i]['mean']:.4f}, 中位数={iou_stats[i]['median']:.4f}, 方差={iou_stats[i]['std']**2:.4f} (基于{iou_stats[i]['count']}个样本)\n")
            f.write(f"  存在性Acc={exist_acc_mean[i]:.4f}\n\n")
        
        # 写入黏膜分类的详细指标
        f.write("==== 黏膜分类指标 ====\n")
        f.write(f"精确率: {nianmo_metrics['precision']:.4f}\n")
        f.write(f"召回率: {nianmo_metrics['recall']:.4f}\n")
        f.write(f"F1分数: {nianmo_metrics['f1_score']:.4f}\n")
        f.write(f"准确率: {nianmo_metrics['accuracy']:.4f}\n")

if __name__ == '__main__':
    main()