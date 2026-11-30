import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from models_segvit import SegViT
from dataset_segmentation import build_segmentation_dataset
from torch.utils.data import DataLoader
import os
import json
from tqdm import tqdm
import pandas as pd
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows 上使用 SimHei 字体
# plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC']  # Linux/macOS 可使用 Noto Sans CJK
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题
def dice_coefficient(pred, target, threshold=0.5, smooth=1e-6):
    """计算Dice系数"""
    pred = (pred > threshold).float()
    target = target.float()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.item()

def iou_score(pred, target, threshold=0.5, smooth=1e-6):
    """计算IoU分数"""
    pred = (pred > threshold).float()
    target = target.float()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    return iou.item()

def load_model(model_path, device):
    """加载训练好的模型"""
    model = SegViT(mae_model_path=None, num_classes=4, inference_mode=True)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model

def evaluate_single_sample(model, image, gt_masks, device, class_names, apply_gating=True, threshold=0.5, cls_threshold=0.5):
    """评估单个样本"""
    with torch.no_grad():
        image = image.unsqueeze(0).to(device)
        gt_masks = gt_masks.unsqueeze(0).to(device)
        
        # 预测
        pred_masks, pred_cls = model(image, apply_gating=apply_gating, cls_threshold=cls_threshold)
        pred_masks = torch.sigmoid(pred_masks)
        
        # 仅黏膜需要转sigmoid，其他类别默认为1.0
        # pred_cls已经在模型forward中处理好了
        
        # 基于分类概率进一步过滤掩码 - 仅对黏膜应用
        if apply_gating:
            # 创建过滤掩码，只有黏膜受影响
            cls_mask = torch.ones_like(pred_cls)
            cls_mask[:, 0] = (pred_cls[:, 0] > cls_threshold).float()  # 仅黏膜受阈值影响
            pred_masks = pred_masks * cls_mask.unsqueeze(-1).unsqueeze(-1)
        
        # 计算每个类别的指标
        results = {}
        for i, class_name in enumerate(class_names):
            pred_mask = pred_masks[0, i]
            gt_mask = gt_masks[0, i]
            
            # 计算Dice和IoU，使用可配置的阈值
            dice = dice_coefficient(pred_mask, gt_mask, threshold=threshold)
            iou = iou_score(pred_mask, gt_mask, threshold=threshold)
            
            # 仅黏膜有真实分类概率，其他为1.0
            cls_filtered = True  # 默认其他类别都通过分类过滤
            if i == 0:  # 黏膜
                cls_filtered = (pred_cls[0, i] > cls_threshold).item()
            
            results[class_name] = {
                'dice': dice,
                'iou': iou,
                'pred_prob': pred_cls[0, i].item(),
                'gt_exists': (gt_mask.sum() > 0).item(),
                'cls_filtered': cls_filtered
            }
        
        return results, pred_masks.cpu().numpy(), pred_cls.cpu().numpy()

def plot_confusion_matrix(tp, tn, fp, fn, save_path=None):
    """
    绘制黏膜分类的混淆矩阵
    
    参数:
    - tp: 真阳性数量
    - tn: 真阴性数量
    - fp: 假阳性数量
    - fn: 假阴性数量
    - save_path: 保存路径，如果为None则显示图像
    """
    import seaborn as sns
    
    # 创建混淆矩阵
    cm = np.array([[tn, fp], [fn, tp]])
    
    # 计算分类指标
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=["无黏膜", "有黏膜"], 
                yticklabels=["无黏膜", "有黏膜"])
    
    plt.title(f"黏膜分类混淆矩阵\n准确率: {accuracy:.4f}, F1分数: {f1:.4f}\n精确率: {precision:.4f}, 召回率: {recall:.4f}")
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def visualize_sample_with_metrics(image, gt_masks, pred_masks, pred_cls, metrics, class_names, 
                                filename, save_dir=None, threshold=0.5):
    """可视化单个样本的结果和指标"""
    fig, axes = plt.subplots(4, len(class_names) + 1, figsize=(24, 12))
    
    # 反归一化图像用于显示
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image_denorm = image * std + mean
    image_denorm = torch.clamp(image_denorm, 0, 1)
    image_np = image_denorm.permute(1, 2, 0).numpy()
    
    # 显示原图
    axes[0, 0].imshow(image_np)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[1, 0].imshow(image_np)
    axes[1, 0].set_title('Ground Truth')
    axes[1, 0].axis('off')
    
    axes[2, 0].imshow(image_np)
    axes[2, 0].set_title('Predictions')
    axes[2, 0].axis('off')
     # 添加第4行第1列的标题，并隐藏坐标轴
    axes[3, 0].set_title('Overlay')
    axes[3, 0].axis('off')
    # 完全隐藏这个子图
    axes[3, 0].set_visible(False)
    colors = ['red', 'blue', 'green', 'yellow']
    
    for i, (class_name, color) in enumerate(zip(class_names, colors)):
        # 获取指标
        dice = metrics[class_name]['dice']
        iou = metrics[class_name]['iou']
        pred_prob = metrics[class_name]['pred_prob']
        gt_exists = metrics[class_name]['gt_exists']
        
        # 上排：原图
        axes[0, i+1].imshow(image_np)
        axes[0, i+1].set_title(f'{class_name}\nDice: {dice:.3f}, IoU: {iou:.3f}')
        axes[0, i+1].axis('off')
        
        # 中排：真实标签
        gt_mask = gt_masks[i].numpy()
        axes[1, i+1].imshow(gt_mask, cmap='gray', vmin=0, vmax=1)
        axes[1, i+1].set_title(f'GT: {"Yes" if gt_exists else "No"}')
        axes[1, i+1].axis('off')
        
        # 下排：预测结果
        pred_mask_raw = pred_masks[0, i]  # 原始预测掩码
        pred_mask_binary = (pred_mask_raw > threshold).astype(np.float32)  # 二值化
        
        # 为黏膜显示真实概率，其他类别显示为"Always"
        prob_display = f"{pred_prob:.3f}" if i == 0 else "Always"
        axes[2, i+1].imshow(pred_mask_binary, cmap='gray', vmin=0, vmax=1)
        axes[2, i+1].set_title(f'Pred: {prob_display} (Binary)')
        axes[2, i+1].axis('off')
         # 第4行：添加Overlay叠加显示
        # 创建RGB叠加掩码：绿色=GT只有，红色=预测只有，黄色=重叠部分
        overlay_img = np.zeros((pred_mask_binary.shape[0], pred_mask_binary.shape[1], 3), dtype=np.float32)
        
        # 绿色 - Ground Truth Only
        gt_only = np.logical_and(gt_mask == 1, pred_mask_binary == 0)
        overlay_img[gt_only, 1] = 1.0  # 绿色通道
        
        # 红色 - Prediction Only
        pred_only = np.logical_and(gt_mask == 0, pred_mask_binary == 1)
        overlay_img[pred_only, 0] = 1.0  # 红色通道
        
        # 黄色 - Overlap
        overlap = np.logical_and(gt_mask == 1, pred_mask_binary == 1)
        overlay_img[overlap, 0] = 1.0  # 红色+绿色=黄色
        overlay_img[overlap, 1] = 1.0
        
        axes[3, i+1].imshow(overlay_img)
        axes[3, i+1].set_title(f'Overlay')
        axes[3, i+1].axis('off')
        
        # 添加颜色图例到最后一个类别的overlay图
        if i == len(class_names) - 1:
            # 创建颜色图例
            legend_elements = [
                plt.Rectangle((0, 0), 1, 1, color='green', label='Ground Truth Only'),
                plt.Rectangle((0, 0), 1, 1, color='red', label='Prediction Only'),
                plt.Rectangle((0, 0), 1, 1, color='yellow', label='Overlap')
            ]
            axes[3, i+1].legend(handles=legend_elements, loc='lower right', 
                             bbox_to_anchor=(1.0, -0.15), ncol=3)
    
    plt.tight_layout()
    
    if save_dir:
        save_path = os.path.join(save_dir, f'{filename}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def batch_inference_and_evaluate(model, test_loader, device, class_names, 
                                save_visualizations=True, output_dir='./test_results', threshold=0.5, cls_threshold=0.5):
    """批量推理和评估"""
    
    # 创建输出目录
    if save_visualizations:
        os.makedirs(output_dir, exist_ok=True)
        vis_dir = os.path.join(output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
    
    all_results = []
    # 初始化黏膜分类的混淆矩阵
    nianmo_tp = nianmo_tn = nianmo_fp = nianmo_fn = 0
    print("开始批量推理和评估...")
    dataset = test_loader.dataset
    for batch_idx, (images, gt_masks, gt_cls,filenames) in enumerate(tqdm(test_loader)):
        batch_size = images.size(0)
        
        for i in range(batch_size):
            filename = filenames[i]
            
            # 评估单个样本
            metrics, pred_masks, pred_cls = evaluate_single_sample(
                model, images[i], gt_masks[i], device, class_names, 
                apply_gating=True, threshold=threshold, cls_threshold=cls_threshold
            )
            # 更新黏膜分类混淆矩阵
            gt_has_nianmo = metrics['nianmo']['gt_exists']
            pred_has_nianmo = metrics['nianmo']['cls_filtered']
            
            if gt_has_nianmo and pred_has_nianmo:
                nianmo_tp += 1
            elif gt_has_nianmo and not pred_has_nianmo:
                nianmo_fn += 1
            elif not gt_has_nianmo and pred_has_nianmo:
                nianmo_fp += 1
            else:  # not gt_has_nianmo and not pred_has_nianmo
                nianmo_tn += 1
            # 保存结果
            sample_result = {
                'sample_idx': filename,
                'batch_idx': batch_idx,
                'in_batch_idx': i
            }
            
            for class_name in class_names:
                sample_result[f'{class_name}_dice'] = metrics[class_name]['dice']
                sample_result[f'{class_name}_iou'] = metrics[class_name]['iou']
                sample_result[f'{class_name}_pred_prob'] = metrics[class_name]['pred_prob']
                sample_result[f'{class_name}_gt_exists'] = metrics[class_name]['gt_exists']
                sample_result[f'{class_name}_cls_filtered'] = metrics[class_name]['cls_filtered']  # 添加这一行
            
            all_results.append(sample_result)
            
            # 可视化部分样本
            if save_visualizations:
                visualize_sample_with_metrics(
                    images[i], gt_masks[i], pred_masks, pred_cls, 
                    metrics, class_names, filename, vis_dir
                )
     # 绘制并保存黏膜分类的混淆矩阵
    if save_visualizations:
        cm_path = os.path.join(output_dir, 'nianmo_classification_cm.png')
        plot_confusion_matrix(nianmo_tp, nianmo_tn, nianmo_fp, nianmo_fn, cm_path)

    return all_results

def calculate_summary_metrics(results, class_names):
    """计算汇总指标"""
    df = pd.DataFrame(results)
    
    summary = {}
    
    for i, class_name in enumerate(class_names):
        # 分割指标（只计算存在该类别的样本）
        class_exists = df[f'{class_name}_gt_exists'] == 1
        
        # 分类准确率（仅对黏膜计算）
        if i == 0:  # 黏膜
            gt_exists_all = df[f'{class_name}_gt_exists']
            pred_exists_all = df[f'{class_name}_cls_filtered']
            
            # 计算分类指标
            tp = ((gt_exists_all == 1) & (pred_exists_all == 1)).sum()
            tn = ((gt_exists_all == 0) & (pred_exists_all == 0)).sum()
            fp = ((gt_exists_all == 0) & (pred_exists_all == 1)).sum()
            fn = ((gt_exists_all == 1) & (pred_exists_all == 0)).sum()
            
            cls_accuracy = (tp + tn) / len(df) if len(df) > 0 else 0
            cls_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            cls_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            cls_f1 = 2 * cls_precision * cls_recall / (cls_precision + cls_recall) if (cls_precision + cls_recall) > 0 else 0
        else:
            # 非黏膜类别不计算分类指标
            cls_accuracy = None
            cls_precision = None
            cls_recall = None
            cls_f1 = None
        
        if class_exists.sum() > 0:
            dice_scores = df.loc[class_exists, f'{class_name}_dice']
            iou_scores = df.loc[class_exists, f'{class_name}_iou']
            
            summary[class_name] = {
                'count': class_exists.sum(),
                'dice_mean': dice_scores.mean(),
                'dice_std': dice_scores.std(),
                'dice_median': dice_scores.median(),
                'iou_mean': iou_scores.mean(),
                'iou_std': iou_scores.std(),
                'iou_median': iou_scores.median(),
            }
            
            # 只对黏膜添加分类指标
            if i == 0:
                summary[class_name].update({
                    'cls_accuracy': cls_accuracy,
                    'cls_precision': cls_precision,
                    'cls_recall': cls_recall,
                    'cls_f1': cls_f1
                })
        else:
            summary[class_name] = {
                'count': 0,
                'dice_mean': 0,
                'dice_std': 0,
                'dice_median': 0,
                'iou_mean': 0,
                'iou_std': 0,
                'iou_median': 0,
            }
            
            # 只对黏膜添加分类指标
            if i == 0:
                summary[class_name].update({
                    'cls_accuracy': cls_accuracy,
                    'cls_precision': cls_precision,
                    'cls_recall': cls_recall,
                    'cls_f1': cls_f1
                })
    
    return summary

def save_results(results, summary, output_dir):
    """保存结果到文件"""
    # 保存详细结果
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, 'detailed_results.csv'), index=False)
    
    # 保存汇总结果
    summary_df = pd.DataFrame(summary).T
    summary_df.to_csv(os.path.join(output_dir, 'summary_results.csv'))
    
    print(f"结果已保存到: {output_dir}")

def print_summary_results(summary, class_names):
    """打印汇总结果"""
    print("\n" + "="*80)
    print("批量评估结果汇总")
    print("="*80)
    
    for i, class_name in enumerate(class_names):
        metrics = summary[class_name]
        print(f"\n{class_name.upper()} 类别:")
        print(f"  样本数量: {metrics['count']}")
        if metrics['count'] > 0:
            print(f"  Dice系数: {metrics['dice_mean']:.4f} ± {metrics['dice_std']:.4f} (中位数: {metrics['dice_median']:.4f})")
            print(f"  IoU分数:  {metrics['iou_mean']:.4f} ± {metrics['iou_std']:.4f} (中位数: {metrics['iou_median']:.4f})")
            
            # 只对黏膜显示分类指标
            if i == 0 and 'cls_accuracy' in metrics:
                print(f"  分类准确率: {metrics['cls_accuracy']:.4f}")
                print(f"  分类精确率: {metrics['cls_precision']:.4f}")
                print(f"  分类召回率: {metrics['cls_recall']:.4f}")
                print(f"  分类F1分数: {metrics['cls_f1']:.4f}")
        else:
            print(f"  该类别在测试集中不存在")
    
    # 计算总体平均
    total_dice = np.mean([summary[name]['dice_mean'] for name in class_names if summary[name]['count'] > 0])
    total_iou = np.mean([summary[name]['iou_mean'] for name in class_names if summary[name]['count'] > 0])
    
    print(f"\n总体平均:")
    print(f"  平均Dice系数: {total_dice:.4f}")
    print(f"  平均IoU分数:  {total_iou:.4f}")
    print("="*80)

def main():
    # 配置参数
    model_path = './seg_output_gating/best_model.pth'
    test_data_dir = './seg_label/test'  # 测试集目录
    output_dir = './seg_output_gating/test_results'
    os.makedirs(output_dir, exist_ok=True)
    batch_size = 4
    # 黏膜特定的分类阈值 - 可以根据需要调整
    cls_threshold = 0.5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    class_names = ['nianmo', 'shanghedou', 'doudigu', 'cebigu']
    
    print(f"使用设备: {device}")
    print(f"测试数据目录: {test_data_dir}")
    print(f"输出目录: {output_dir}")
    
    try:
        # 加载模型
        print("加载模型...")
        model = load_model(model_path, device)
        print("模型加载成功")
        
        # 创建测试数据集
        print("创建测试数据集...")
        test_dataset = build_segmentation_dataset(
            data_dir=test_data_dir,
            is_train=False,
            img_size=224
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"测试集大小: {len(test_dataset)}")
        
        # 批量推理和评估
        results = batch_inference_and_evaluate(
            model, test_loader, device, class_names,
            save_visualizations=False,
            output_dir=output_dir,
            threshold=0.5,
            cls_threshold=cls_threshold
        )
        
        # 计算汇总指标
        summary = calculate_summary_metrics(results, class_names)
        
        # 打印结果
        print_summary_results(summary, class_names)
        
        # 保存结果
        save_results(results, summary, output_dir)
        
    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()