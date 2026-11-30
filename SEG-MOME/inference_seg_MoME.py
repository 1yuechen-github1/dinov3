import os
import torch
import numpy as np
from tqdm import tqdm
from models_segvit_MoME import create_mome_model
from dataset_segmentation import build_segmentation_dataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from scipy.ndimage import distance_transform_edt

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

def calc_ppv(pred, target, smooth=1e-6):
    """Precision/PPV"""
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    return (tp + smooth) / (tp + fp + smooth)

def calc_sensitivity(pred, target, smooth=1e-6):
    """Recall/Sensitivity/SEN"""
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return (tp + smooth) / (tp + fn + smooth)

def calc_hd95(pred, target):
    """Hausdorff Distance 95th percentile"""
    pred_np = pred.cpu().numpy().astype(bool)
    target_np = target.cpu().numpy().astype(bool)
    
    if not pred_np.any() or not target_np.any():
        return float('inf')
    
    # 计算边界点的距离
    pred_dt = distance_transform_edt(~pred_np)
    target_dt = distance_transform_edt(~target_np)
    
    pred_border = pred_np & (pred_dt <= 1)
    target_border = target_np & (target_dt <= 1)
    
    if not pred_border.any() or not target_border.any():
        return float('inf')
    
    dist_pred_to_target = pred_dt[target_border]
    dist_target_to_pred = target_dt[pred_border]
    
    all_dists = np.concatenate([dist_pred_to_target, dist_target_to_pred])
    return np.percentile(all_dists, 95) if len(all_dists) > 0 else float('inf')

def calc_biou(pred, target, dilation_radius=3, smooth=1e-6):
    """
    Boundary IoU (Bolya et al.)
    在膨胀后的边界区域上计算IoU
    
    Args:
        pred: 预测掩码 (torch.Tensor)
        target: 真值掩码 (torch.Tensor)
        dilation_radius: 膨胀半径（像素），默认3
        smooth: 平滑项
    """
    from scipy.ndimage import binary_dilation
    
    pred_np = pred.cpu().numpy().astype(bool)
    target_np = target.cpu().numpy().astype(bool)
    
    # 如果预测或真值为空，返回0
    if not pred_np.any() or not target_np.any():
        return 0.0
    
    # 定义圆形结构元素
    struct_elem = np.ones((2*dilation_radius+1, 2*dilation_radius+1), dtype=bool)
    y, x = np.ogrid[-dilation_radius:dilation_radius+1, -dilation_radius:dilation_radius+1]
    mask = x*x + y*y <= dilation_radius*dilation_radius
    struct_elem = struct_elem & mask
    
    # 膨胀预测和真值掩码
    pred_dilated = binary_dilation(pred_np, structure=struct_elem)
    target_dilated = binary_dilation(target_np, structure=struct_elem)
    
    # 在膨胀区域上计算IoU
    intersection = (pred_dilated & target_dilated).sum()
    union = (pred_dilated | target_dilated).sum()
    
    return float((intersection + smooth) / (union + smooth))

def evaluate(model, dataloader, device, save_vis_dir=None, vis_num=30, apply_cls_gate=True, cls_threshold=0.5, bin_threshold=0.5):
    model.eval()
    num_classes = 4
    # 扩展指标收集列表
    dice_scores = [[] for _ in range(num_classes)]
    iou_scores = [[] for _ in range(num_classes)]
    ppv_scores = [[] for _ in range(num_classes)]
    sen_scores = [[] for _ in range(num_classes)]
    hd95_scores = [[] for _ in range(num_classes)]
    biou_scores = [[] for _ in range(num_classes)]
    exist_acc = [[], [], [], []]
    vis_count = 0
    processed_samples = 0
    
    nianmo_true_labels = []
    nianmo_pred_labels = []

    with torch.no_grad():
        # for images, masks, cls_labels, filenames in tqdm(dataloader, desc="Testing"):
        for images, masks, cls_labels, filenames in tqdm(dataloader,desc="Testing"):
            images = images.to(device)
            masks = masks.to(device)
            cls_labels = cls_labels.to(device)
            pred_masks, pred_cls, intermediates = model(
                images, return_intermediates=True,
                apply_gating=apply_cls_gate, cls_threshold=cls_threshold
            )
            pred_masks_bin = (torch.sigmoid(pred_masks) > bin_threshold).float()

            for b in range(images.size(0)):
                for c in range(num_classes):
                    gt = masks[b, c]
                    pred = pred_masks_bin[b, c]
                    
                    # 只在GT存在时计算分割指标
                    if gt.sum() > 0:  # GT存在
                        dice_scores[c].append(calc_dice(pred, gt).item())
                        iou_scores[c].append(calc_iou(pred, gt).item())
                        ppv_scores[c].append(calc_ppv(pred, gt).item())
                        sen_scores[c].append(calc_sensitivity(pred, gt).item())
                        hd95_scores[c].append(calc_hd95(pred, gt))
                        biou_scores[c].append(calc_biou(pred, gt))
                    
                    # 存在性预测准确率（所有样本都计算）
                    exist_pred = int(pred_cls[b, c] > 0.5)
                    exist_true = int(cls_labels[b, c])
                    exist_acc[c].append(int(exist_pred == exist_true))
                    if c == 0:
                        nianmo_true_labels.append(exist_true)
                        nianmo_pred_labels.append(exist_pred)

            if save_vis_dir and processed_samples < vis_num:
                batch_vis_num = min(images.size(0), vis_num - processed_samples)
                if batch_vis_num > 0:
                    save_visualization(
                        images[:batch_vis_num], 
                        masks[:batch_vis_num], 
                        pred_masks[:batch_vis_num], 
                        {k: v[:batch_vis_num] if isinstance(v, torch.Tensor) else v 
                         for k, v in intermediates.items()}, 
                        filenames[:batch_vis_num], 
                        save_vis_dir
                    )
                    processed_samples += batch_vis_num

    # 统一处理所有指标的统计
    def calc_stats(scores_list):
        stats = []
        for c in range(num_classes):
            # 过滤掉inf值
            valid_scores = [s for s in scores_list[c] if not np.isinf(s)]
            if valid_scores:
                stats.append({
                    'mean': np.mean(valid_scores),
                    'median': np.median(valid_scores),
                    'std': np.std(valid_scores),
                    'count': len(valid_scores)
                })
            else:
                stats.append({'mean': 0.0, 'median': 0.0, 'std': 0.0, 'count': 0})
        return stats

    dice_stats = calc_stats(dice_scores)
    iou_stats = calc_stats(iou_scores)
    ppv_stats = calc_stats(ppv_scores)
    sen_stats = calc_stats(sen_scores)
    hd95_stats = calc_stats(hd95_scores)
    biou_stats = calc_stats(biou_scores)
    exist_acc_mean = [np.mean(a) if a else 0.0 for a in exist_acc]
    
    return {
        'dice': dice_stats,
        'iou': iou_stats,
        'ppv': ppv_stats,
        'sen': sen_stats,
        'hd95': hd95_stats,
        'biou': biou_stats,
        'exist_acc': exist_acc_mean,
        'nianmo_true': nianmo_true_labels,
        'nianmo_pred': nianmo_pred_labels
    }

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

def save_visualization(images, masks, pred_masks, intermediates, filenames, save_dir):
    """保存可视化结果，使用二值化掩码以显示清晰边界"""
    # 只保存前几个样本
    images = images.cpu()
    masks = masks.cpu().numpy()
    
    # 二值化处理，确保边界清晰
    pred_masks_prob = torch.sigmoid(pred_masks).cpu().numpy()
    pred_masks_bin = (pred_masks_prob > 0.5).astype(np.float32)
    
    expert_masks_prob = torch.sigmoid(intermediates['expert_masks']).cpu().numpy()
    expert_masks_bin = (expert_masks_prob > 0.5).astype(np.float32)
    
    gate_weights = intermediates['gate_weights'].cpu().numpy()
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
    # parser.add_argument('--data_dir', type=str, default=r'D:\CY-result\code\SEG_MOME\data\1multicenter_finetune_quant_data\data_wash\center1_split\split_data622\test', help='数据目录')
    parser.add_argument('--data_dir', type=str, default=r'SEG_MOME1\data\data', help='数据目录')

    parser.add_argument('--model_path', type=str, default='./RandomInitialization_fold1/stage1_best_model.pth', help='MAE预训练模型路径')
    parser.add_argument('--output_dir', type=str, default=r'./RandomInitialization_fold1/', help='输出目录')
    parser.add_argument('--batch_size', type=int, default=8, help='批大小')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='设备')
    parser.add_argument('--img_size', type=int, default=224, help='图像大小')
    parser.add_argument('--vis_num', type=int, default=10, help='保存可视化样本数')
    parser.add_argument('--cls_threshold', type=float, default=0.4, help='黏膜分类阈值')
    parser.add_argument('--bin_threshold', type=float, default=0.5, help='分割二值化阈值')
    parser.add_argument('--cls_gate', default=True, action='store_true', help='启用黏膜分类门控')
    # parser.add_argument('--split_file', type=str, default='./seg_data_big_centers/seg_data_big_centers_splits.json',
    #                    help='数据划分元数据文件路径')
    parser.add_argument('--fold_id', type=int, default=None, help='K-Fold ID (0-4)，用于加载对应fold的模型')
    
    # 新增外部测试参数
    parser.add_argument('--external_test', default=False,action='store_true', help='使用外部小中心测试集')
    parser.add_argument('--external_data_dir', type=str, default='./2前瞻性数据/center2_dongyuanxin_前瞻性',
                       help='外部测试数据目录（合并的小中心数据）')
    
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载模型
    model = create_mome_model(base_model_path=args.model_path, device=args.device, inference_mode=True)
    checkpoint = torch.load(args.model_path, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载模型: {args.model_path}")
    print(f"模型训练时 Fold {checkpoint.get('fold_id', 'N/A')}, Val Dice: {checkpoint.get('val_dice', 0):.4f}")

    # 根据是否外部测试选择数据集
    center_list = [
        "test",
        "center6_xinjiang",
        "center9_chunzhihua"
    ]
    for data in center_list:
        os.makedirs(os.path.join(os.path.join(args.output_dir, data)), exist_ok=True)
        # os.makedirs(os.path.join(os.path.join(args.output_dir, data)), exist_ok=True)
        data_dir = os.path.join(args.data_dir, data)
        output_dir = os.path.join(args.output_dir, data)


        if args.external_test:
            # 外部测试: 使用合并的小中心数据，不使用split_file
            print(f"\n==== 外部测试模式 ====")
            print(f"数据目录: {args.external_data_dir}")
            test_dataset = build_segmentation_dataset(
                data_dir=args.external_data_dir,
                is_train=False,
                img_size=args.img_size,
                split_file=None,  # 不使用split文件，加载全部样本
                fold_id=None,
                split='test'
            )
        else:
            # 内部测试: 使用大中心的固定test split
            print(f"\n==== 内部测试模式 ====")
            print(f"数据目录: {data_dir}")
            test_dataset = build_segmentation_dataset(
                data_dir=data_dir,
                is_train=False,
                img_size=args.img_size,
                # split_file=args.split_file,
                fold_id=args.fold_id,
                split='test'
            )

        print(f"测试集大小: {len(test_dataset)}\n")

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # 评估模型
        results = evaluate(
            model, test_loader, args.device, save_vis_dir=output_dir, vis_num=args.vis_num,
            apply_cls_gate=args.cls_gate, cls_threshold=args.cls_threshold, bin_threshold=args.bin_threshold
        )

        # 绘制混淆矩阵
        confusion_matrix_path = os.path.join(output_dir, 'nianmo_confusion_matrix.png')
        nianmo_metrics = plot_confusion_matrix(results['nianmo_true'], results['nianmo_pred'], confusion_matrix_path)

        class_names = ['黏膜', '上颌窦', '窦底骨', '侧壁骨']
        metric_names = ['Dice', 'IoU', 'PPV', 'SEN', 'HD95', 'BIoU']

        # 根据测试模式显示不同标题
        test_mode_title = "外部测试集结果 (小中心)" if args.external_test else "内部测试集结果 (大中心)"
        print(f"\n==== MoME-SegViT {test_mode_title} ====")
        if not args.external_test:
            print(f"Fold ID: {args.fold_id}")
        print(f"测试样本数: {len(test_dataset)}")
        print()

        for i, name in enumerate(class_names):
            print(f"{name}:")
            for metric in metric_names:
                stats = results[metric.lower()][i]
                print(f"  {metric}: 均值={stats['mean']:.4f}, 中位数={stats['median']:.4f}, 标准差={stats['std']:.4f}")
            print(f"  存在性Acc={results['exist_acc'][i]:.4f}")
            print()

        print("==== 黏膜分类指标 ====")
        for key, value in nianmo_metrics.items():
            print(f"{key}: {value:.4f}")

        # 保存结果
        result_file = os.path.join(output_dir, 'test_metrics.txt')
        with open(result_file, 'w', encoding='utf-8') as f:
            test_mode_title = "外部测试集结果 (小中心)" if args.external_test else "内部测试集结果 (大中心)"
            f.write(f"==== MoME-SegViT {test_mode_title} ====\n")
            if args.external_test:
                f.write(f"数据目录: {args.external_data_dir}\n")
            else:
                f.write(f"Fold ID: {args.fold_id}\n")
                f.write(f"数据目录: {data_dir}\n")
            f.write(f"测试样本数: {len(test_dataset)}\n")
            f.write(f"模型路径: {args.model_path}\n\n")

            for i, name in enumerate(class_names):
                f.write(f"{name}:\n")
                for metric in metric_names:
                    stats = results[metric.lower()][i]
                    f.write(f"  {metric}: 均值={stats['mean']:.4f}, 中位数={stats['median']:.4f}, 标准差={stats['std']:.4f} (基于{stats['count']}个样本)\n")
                f.write(f"  存在性Acc={results['exist_acc'][i]:.4f}\n\n")

            f.write("==== 黏膜分类指标 ====\n")
            for key, value in nianmo_metrics.items():
                f.write(f"{key}: {value:.4f}\n")

        print(f"\n结果已保存到: {output_dir}")

if __name__ == '__main__':
    main()