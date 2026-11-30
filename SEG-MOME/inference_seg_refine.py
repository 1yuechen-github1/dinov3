import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from models_segvit_refine import RefinedSegViT  # 修改1：导入精细化模型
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

def load_model(model_path, device, use_refinement=True):  # 修改2：添加use_refinement参数
    """加载训练好的模型"""
    model = RefinedSegViT(mae_model_path=None, num_classes=4, inference_mode=True, use_refinement=use_refinement)  # 修改3：使用RefinedSegViT
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model

def evaluate_single_sample(model, image, gt_masks, device, class_names, apply_gating=True, threshold=0.5, cls_threshold=0.5, use_refinement=True):  # 修改4：添加use_refinement参数
    """评估单个样本"""
    with torch.no_grad():
        image = image.unsqueeze(0).to(device)
        gt_masks = gt_masks.unsqueeze(0).to(device)
        
        # 预测 - 修改5：处理精细化模型的输出
        if use_refinement:
            pred_masks, pred_cls, initial_masks = model(image, apply_gating=apply_gating, cls_threshold=cls_threshold, use_refinement=True)
        else:
            pred_masks, pred_cls = model(image, apply_gating=apply_gating, cls_threshold=cls_threshold, use_refinement=False)
            initial_masks = None
        
        pred_masks = torch.sigmoid(pred_masks)
        
        # 基于分类概率进一步过滤掩码 - 仅对黏膜应用
        if apply_gating:
            cls_mask = torch.ones_like(pred_cls)
            cls_mask[:, 0] = (pred_cls[:, 0] > cls_threshold).float()
            pred_masks = pred_masks * cls_mask.unsqueeze(-1).unsqueeze(-1)
        
        # 计算每个类别的指标
        results = {}
        for i, class_name in enumerate(class_names):
            pred_mask = pred_masks[0, i]
            gt_mask = gt_masks[0, i]
            
            dice = dice_coefficient(pred_mask, gt_mask, threshold=threshold)
            iou = iou_score(pred_mask, gt_mask, threshold=threshold)
            
            cls_filtered = True
            if i == 0:  # 黏膜
                cls_filtered = (pred_cls[0, i] > cls_threshold).item()
            
            results[class_name] = {
                'dice': dice,
                'iou': iou,
                'pred_prob': pred_cls[0, i].item(),
                'gt_exists': (gt_mask.sum() > 0).item(),
                'cls_filtered': cls_filtered
            }
        
        # 修改6：返回初始分割结果（可选）
        if use_refinement and initial_masks is not None:
            return results, pred_masks.cpu().numpy(), pred_cls.cpu().numpy(), torch.sigmoid(initial_masks).cpu().numpy()
        else:
            return results, pred_masks.cpu().numpy(), pred_cls.cpu().numpy()

def visualize_sample_with_metrics(image, gt_masks, pred_masks, pred_cls, metrics, class_names, 
                                filename, save_dir=None, threshold=0.5, initial_masks=None):  # 修改7：添加initial_masks参数
    """可视化单个样本的结果和指标"""
    if initial_masks is not None:
        # 如果有初始分割结果，显示对比图
        fig, axes = plt.subplots(4, len(class_names) + 1, figsize=(24, 16))  # 4行：原图、GT、初始预测、精细化预测
    else:
        fig, axes = plt.subplots(3, len(class_names) + 1, figsize=(24, 12))
    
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
    if initial_masks is not None:
        axes[2, 0].set_title('Initial Predictions')
        axes[3, 0].imshow(image_np)
        axes[3, 0].set_title('Refined Predictions')
        axes[3, 0].axis('off')
    else:
        axes[2, 0].set_title('Predictions')
    axes[2, 0].axis('off')
    
    colors = ['red', 'blue', 'green', 'yellow']
    
    for i, (class_name, color) in enumerate(zip(class_names, colors)):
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
        
        prob_display = f"{pred_prob:.3f}" if i == 0 else "Always"
        
        if initial_masks is not None:
            # 第三排：初始预测
            initial_mask_binary = (initial_masks[0, i] > threshold).astype(np.float32)
            axes[2, i+1].imshow(initial_mask_binary, cmap='gray', vmin=0, vmax=1)
            axes[2, i+1].set_title(f'Initial: {prob_display}')
            axes[2, i+1].axis('off')
            
            # 第四排：精细化预测
            pred_mask_binary = (pred_masks[0, i] > threshold).astype(np.float32)
            axes[3, i+1].imshow(pred_mask_binary, cmap='gray', vmin=0, vmax=1)
            axes[3, i+1].set_title(f'Refined: {prob_display}')
            axes[3, i+1].axis('off')
        else:
            # 第三排：预测结果
            pred_mask_binary = (pred_masks[0, i] > threshold).astype(np.float32)
            axes[2, i+1].imshow(pred_mask_binary, cmap='gray', vmin=0, vmax=1)
            axes[2, i+1].set_title(f'Pred: {prob_display}')
            axes[2, i+1].axis('off')
    
    plt.tight_layout()
    
    if save_dir:
        save_path = os.path.join(save_dir, f'{filename}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def batch_inference_and_evaluate(model, test_loader, device, class_names, 
                                save_visualizations=True, output_dir='./test_results', threshold=0.5, cls_threshold=0.5, use_refinement=True):  # 修改8：添加use_refinement参数
    """批量推理和评估"""
    
    if save_visualizations:
        os.makedirs(output_dir, exist_ok=True)
        vis_dir = os.path.join(output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
    
    all_results = []
    
    print("开始批量推理和评估...")
    
    for batch_idx, (images, gt_masks, gt_cls, filenames) in enumerate(tqdm(test_loader)):
        batch_size = images.size(0)
        
        for i in range(batch_size):
            filename = filenames[i]  # 获取原始文件名
            
            # 评估单个样本 - 修改9：传递use_refinement参数
            result = evaluate_single_sample(
                model, images[i], gt_masks[i], device, class_names, 
                apply_gating=True, threshold=threshold, cls_threshold=cls_threshold, use_refinement=use_refinement
            )
            
            if use_refinement and len(result) == 4:
                metrics, pred_masks, pred_cls, initial_masks = result
            else:
                metrics, pred_masks, pred_cls = result
                initial_masks = None
            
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
                sample_result[f'{class_name}_cls_filtered'] = metrics[class_name]['cls_filtered']
            
            all_results.append(sample_result)
            
            # 可视化部分样本 - 修改10：传递initial_masks
            if save_visualizations :
                visualize_sample_with_metrics(
                    images[i], gt_masks[i], pred_masks, pred_cls, 
                    metrics, class_names, filename, vis_dir, threshold, initial_masks
                )
    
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
    # 配置参数 - 修改11：更新模型路径和参数
    model_path = './segmentation_output_1k_refined/best_model.pth'  # 精细化模型路径
    test_data_dir = './seg_label/train'
    output_dir = './seg_test_results_1k_refined_t'  # 精细化测试结果目录
    batch_size = 4
    cls_threshold = 0.5
    use_refinement = True  # 是否使用精细化功能
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    class_names = ['nianmo', 'shanghedou', 'doudigu', 'cebigu']
    
    print(f"使用设备: {device}")
    print(f"测试数据目录: {test_data_dir}")
    print(f"输出目录: {output_dir}")
    print(f"是否使用精细化: {use_refinement}")
    
    try:
        # 加载模型 - 修改12：传递use_refinement参数
        print("加载精细化模型...")
        model = load_model(model_path, device, use_refinement=use_refinement)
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
        
        # 批量推理和评估 - 修改13：传递use_refinement参数
        results = batch_inference_and_evaluate(
            model, test_loader, device, class_names,
            save_visualizations=True,
            output_dir=output_dir,
            threshold=0.5,
            cls_threshold=cls_threshold,
            use_refinement=use_refinement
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