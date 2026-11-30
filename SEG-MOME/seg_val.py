import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import cv2
import os
import json
from tqdm import tqdm
import argparse
from models_segvit import SegViT
from dataset_segmentation import build_segmentation_dataset
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')
from models_segvit_MoME import MoMESegViT, create_mome_model

class SegmentationMetrics:
    """分割评估指标"""
    
    @staticmethod
    def dice_coefficient(pred, target, smooth=1e-6):
        """Dice系数"""
        pred_flat = pred.flatten()
        target_flat = target.flatten()
        intersection = (pred_flat * target_flat).sum()
        return (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    @staticmethod
    def iou_score(pred, target, smooth=1e-6):
        """IoU分数"""
        pred_flat = pred.flatten()
        target_flat = target.flatten()
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection
        return (intersection + smooth) / (union + smooth)
    
    @staticmethod
    def pixel_accuracy(pred, target):
        """像素精度"""
        correct = (pred == target).sum()
        total = target.size
        return float(correct) / float(total)

class VisualizationEngine:
    """高级可视化引擎"""
    
    def __init__(self, class_names, save_dir):
        self.class_names = class_names
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # 专业配色
        self.colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']
        plt.rcParams.update({
            'font.size': 11,
            'font.family': 'Arial',
            'figure.dpi': 100
        })
    
    def plot_performance_overview(self, metrics, save_name='performance_overview.png'):
        """性能总览图"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. 整体指标条形图
        ax1 = axes[0, 0]
        categories = ['Mean Dice', 'Mean IoU', 'Pixel Accuracy']
        values = [metrics['overall']['dice'], metrics['overall']['iou'], 
                 metrics['overall']['pixel_acc']]
        
        bars = ax1.bar(categories, values, color=self.colors[:3], alpha=0.8)
        ax1.set_ylim(0, 1)
        ax1.set_title('Overall Performance', fontweight='bold', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, val in zip(bars, values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.3f}', ha='center', fontweight='bold')
        
        # 2. 各类别Dice分数
        ax2 = axes[0, 1]
        class_dice = [metrics['per_class'][cls]['dice'] for cls in self.class_names]
        bars = ax2.bar(self.class_names, class_dice, color=self.colors, alpha=0.8)
        ax2.set_ylim(0, 1)
        ax2.set_title('Class-wise Dice Scores', fontweight='bold', fontsize=14)
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        for bar, val in zip(bars, class_dice):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', fontsize=9)
        
        # 3. ROC曲线
        ax3 = axes[1, 0]
        for i, (class_name, (fpr, tpr)) in enumerate(metrics['roc_curves'].items()):
            roc_auc = auc(fpr, tpr)
            ax3.plot(fpr, tpr, label=f'{class_name} (AUC={roc_auc:.3f})',
                    color=self.colors[i], linewidth=2)
        
        ax3.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax3.set_xlabel('False Positive Rate', fontweight='bold')
        ax3.set_ylabel('True Positive Rate', fontweight='bold')
        ax3.set_title('ROC Curves', fontweight='bold', fontsize=14)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # 4. 混淆矩阵
        ax4 = axes[1, 1]
        cm = metrics['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4,
                   xticklabels=self.class_names, yticklabels=self.class_names)
        ax4.set_title('Confusion Matrix', fontweight='bold', fontsize=14)
        ax4.set_ylabel('True Label')
        ax4.set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ 性能总览图已保存: {save_name}")
    
    def plot_qualitative_results(self, samples, save_name='qualitative_results.png'):
        """定性结果对比图"""
        n_samples = min(4, len(samples))
        fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4*n_samples))
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i, sample in enumerate(samples[:n_samples]):
            # 原始图像
            image = sample['image']
            if image.max() > 1:
                image = image / 255.0
            axes[i, 0].imshow(np.clip(image, 0, 1))
            axes[i, 0].set_title('Original Image' if i == 0 else '', fontweight='bold')
            axes[i, 0].axis('off')
            
            # Ground Truth
            gt_vis = self._create_mask_overlay(image, sample['gt_mask'])
            axes[i, 1].imshow(gt_vis)
            axes[i, 1].set_title('Ground Truth' if i == 0 else '', fontweight='bold')
            axes[i, 1].axis('off')
            
            # Prediction
            pred_vis = self._create_mask_overlay(image, sample['pred_mask'])
            axes[i, 2].imshow(pred_vis)
            axes[i, 2].set_title('Prediction' if i == 0 else '', fontweight='bold')
            axes[i, 2].axis('off')
            
            # Error Analysis
            error_vis = self._create_error_map(sample['pred_mask'], sample['gt_mask'])
            axes[i, 3].imshow(error_vis)
            axes[i, 3].set_title('Error Analysis' if i == 0 else '', fontweight='bold')
            axes[i, 3].axis('off')
            
            # 添加Dice分数
            dice_score = self._compute_sample_dice(sample['pred_mask'], sample['gt_mask'])
            axes[i, 2].text(0.02, 0.98, f'Dice: {dice_score:.3f}', 
                           transform=axes[i, 2].transAxes,
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                           fontsize=10, va='top')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ 定性结果图已保存: {save_name}")
    
    def plot_error_analysis(self, samples, save_name='error_analysis.png'):
        """误差分析图"""
        n_samples = min(3, len(samples))
        fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4*n_samples))
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i, sample in enumerate(samples[:n_samples]):
            image = sample['image']
            if image.max() > 1:
                image = image / 255.0
            image = np.clip(image, 0, 1)
            
            # 轮廓对比
            contour_vis = self._create_contour_comparison(image, sample['pred_mask'], sample['gt_mask'])
            axes[i, 0].imshow(contour_vis)
            axes[i, 0].set_title('Contour Comparison' if i == 0 else '', fontweight='bold')
            axes[i, 0].axis('off')
            
            # 像素误差分析
            pixel_error = self._create_pixel_error_map(sample['pred_mask'], sample['gt_mask'])
            axes[i, 1].imshow(pixel_error)
            axes[i, 1].set_title('Pixel Error Map' if i == 0 else '', fontweight='bold')
            axes[i, 1].axis('off')
            
            # 重叠分析
            overlap_vis = self._create_overlap_analysis(image, sample['pred_mask'], sample['gt_mask'])
            axes[i, 2].imshow(overlap_vis)
            axes[i, 2].set_title('Overlap Analysis' if i == 0 else '', fontweight='bold')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ 误差分析图已保存: {save_name}")
    
    def _create_mask_overlay(self, image, masks):
        """创建掩码叠加可视化"""
        overlay = image.copy()
        for i, mask in enumerate(masks):
            if mask.sum() > 0:
                colored_mask = np.zeros_like(image)
                color = np.array(plt.cm.Set1(i)[:3])  # 获取颜色
                colored_mask[mask > 0.5] = color
                overlay = overlay * 0.7 + colored_mask * 0.3
        return np.clip(overlay, 0, 1)
    
    def _create_error_map(self, pred_masks, gt_masks):
        """创建误差图"""
        h, w = pred_masks[0].shape
        error_map = np.zeros((h, w, 3))
        
        for pred_mask, gt_mask in zip(pred_masks, gt_masks):
            pred_binary = pred_mask > 0.5
            gt_binary = gt_mask > 0.5
            
            # TP: 绿色, FP: 红色, FN: 蓝色
            tp = pred_binary & gt_binary
            fp = pred_binary & ~gt_binary
            fn = ~pred_binary & gt_binary
            
            error_map[tp, 1] = 1.0  # 绿色
            error_map[fp, 0] = 1.0  # 红色
            error_map[fn, 2] = 1.0  # 蓝色
        
        return error_map
    
    def _create_contour_comparison(self, image, pred_masks, gt_masks):
        """创建轮廓对比图"""
        overlay = image.copy()
        
        for pred_mask, gt_mask in zip(pred_masks, gt_masks):
            # 预测轮廓 (红色)
            pred_contours, _ = cv2.findContours((pred_mask > 0.5).astype(np.uint8), 
                                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in pred_contours:
                cv2.drawContours(overlay, [contour], -1, (1, 0, 0), 2)
            
            # 真值轮廓 (绿色)
            gt_contours, _ = cv2.findContours((gt_mask > 0.5).astype(np.uint8), 
                                            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in gt_contours:
                cv2.drawContours(overlay, [contour], -1, (0, 1, 0), 2)
        
        return overlay
    
    def _create_pixel_error_map(self, pred_masks, gt_masks):
        """创建像素级误差图"""
        return self._create_error_map(pred_masks, gt_masks)
    
    def _create_overlap_analysis(self, image, pred_masks, gt_masks):
        """创建重叠分析图"""
        overlay = image.copy()
        
        for i, (pred_mask, gt_mask) in enumerate(zip(pred_masks, gt_masks)):
            pred_binary = pred_mask > 0.5
            gt_binary = gt_mask > 0.5
            
            # 重叠区域用黄色高亮
            overlap = pred_binary & gt_binary
            if overlap.sum() > 0:
                overlay[overlap] = [1, 1, 0]  # 黄色
        
        return overlay
    
    def _compute_sample_dice(self, pred_masks, gt_masks):
        """计算样本Dice分数"""
        dice_scores = []
        for pred_mask, gt_mask in zip(pred_masks, gt_masks):
            dice = SegmentationMetrics.dice_coefficient(pred_mask > 0.5, gt_mask > 0.5)
            dice_scores.append(dice)
        return np.mean(dice_scores)

class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, model, device, class_names):
        self.model = model
        self.device = device
        self.class_names = class_names
        self.metrics = SegmentationMetrics()
        
    def evaluate(self, dataloader, save_dir, max_samples=50):
        """执行评估"""
        print("🔍 开始模型评估...")
        
        self.model.eval()
        all_predictions = []
        all_targets = []
        all_cls_pred = []
        all_cls_true = []
        sample_data = []
        
        with torch.no_grad():
            # for batch_idx, (images, masks, cls_labels) in enumerate(tqdm(dataloader)):
            for batch_idx, (images, masks, cls_labels, _) in enumerate(tqdm(dataloader)):
                if batch_idx * dataloader.batch_size >= max_samples:
                    break
                
                images = images.to(self.device)
                masks = masks.to(self.device)
                cls_labels = cls_labels.to(self.device)
                
                # 模型预测
                pred_masks, pred_cls = self.model(images)
                pred_masks = torch.sigmoid(pred_masks)
                pred_cls = torch.sigmoid(pred_cls)
                
                # 收集数据
                all_predictions.append(pred_masks.cpu().numpy())
                all_targets.append(masks.cpu().numpy())
                all_cls_pred.append(pred_cls.cpu().numpy())
                all_cls_true.append(cls_labels.cpu().numpy())
                
                # 收集样本用于可视化
                if len(sample_data) < 6:
                    sample_data.append({
                        'image': images[0].cpu().permute(1, 2, 0).numpy(),
                        'pred_mask': pred_masks[0].cpu().numpy(),
                        'gt_mask': masks[0].cpu().numpy()
                    })
        
        # 计算指标
        metrics = self._compute_metrics(
            np.concatenate(all_predictions, axis=0),
            np.concatenate(all_targets, axis=0),
            np.concatenate(all_cls_pred, axis=0),
            np.concatenate(all_cls_true, axis=0)
        )
        
        # 可视化
        visualizer = VisualizationEngine(self.class_names, save_dir)
        visualizer.plot_performance_overview(metrics)
        visualizer.plot_qualitative_results(sample_data)
        visualizer.plot_error_analysis(sample_data)
        
        # 保存结果
        self._save_metrics(metrics, os.path.join(save_dir, 'metrics.json'))
        
        return metrics
    
    def _compute_metrics(self, pred_masks, gt_masks, pred_cls, gt_cls):
        """计算评估指标"""
        metrics = {
            'overall': {},
            'per_class': {},
            'roc_curves': {},
            'confusion_matrix': None
        }
        
        # 计算各类别指标
        dice_scores = []
        iou_scores = []
        
        for i, class_name in enumerate(self.class_names):
            pred_binary = (pred_masks[:, i] > 0.5).astype(np.float32)
            gt_binary = gt_masks[:, i].astype(np.float32)
            
            dice = np.mean([self.metrics.dice_coefficient(p, g) for p, g in zip(pred_binary, gt_binary)])
            iou = np.mean([self.metrics.iou_score(p, g) for p, g in zip(pred_binary, gt_binary)])
            
            metrics['per_class'][class_name] = {'dice': dice, 'iou': iou}
            dice_scores.append(dice)
            iou_scores.append(iou)
            
            # ROC曲线
            if len(np.unique(gt_cls[:, i])) > 1:
                fpr, tpr, _ = roc_curve(gt_cls[:, i], pred_cls[:, i])
                metrics['roc_curves'][class_name] = (fpr, tpr)
        
        # 整体指标
        pixel_acc = np.mean([self.metrics.pixel_accuracy((pred_masks[i] > 0.5).astype(np.float32), 
                                                        gt_masks[i]) for i in range(len(pred_masks))])
        
        metrics['overall'] = {
            'dice': np.mean(dice_scores),
            'iou': np.mean(iou_scores),
            'pixel_acc': pixel_acc
        }
        
        # 混淆矩阵
        try:
            pred_labels = (pred_cls > 0.5).astype(int).argmax(axis=1)
            gt_labels = gt_cls.argmax(axis=1)
            metrics['confusion_matrix'] = confusion_matrix(gt_labels, pred_labels)
        except:
            metrics['confusion_matrix'] = np.eye(len(self.class_names))
        
        return metrics
    
    def _save_metrics(self, metrics, save_path):
        """保存指标"""
        # 转换为可序列化格式
        save_metrics = {
            'overall': metrics['overall'],
            'per_class': metrics['per_class']
        }
        
        with open(save_path, 'w') as f:
            json.dump(save_metrics, f, indent=2, default=str)
        
        print(f"📊 指标已保存到: {save_path}")

def main():
    parser = argparse.ArgumentParser(description="Segmentation Model Evaluation")
    parser.add_argument('--model_path', type=str, default=r'D:\CY-result\code\SEG_MOME\SEG_MOME\SEG_MOME_fold[1]\stage1_best_model.pth',
                        help='Path to the trained segmentation model checkpoint')
    parser.add_argument('--data_dir', type=str, default=r'D:\CY-result\code\SEG_MOME\data\1multicenter_finetune_quant_data\center1_前瞻性-50',
                        help='Directory containing the test dataset')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to run the evaluation on (cuda or cpu)')
    parser.add_argument('--save_dir', type=str, default='./0325/center1_前瞻性-50',
                        help='Directory to save evaluation results')
    args = parser.parse_args()
    
    print("🚀 分割模型性能评估")
    print("=" * 50)
    
    # 加载模型
    print(f"📁 加载模型: {args.model_path}")
    # model = SegViT(mae_model_path=None, num_classes=4, inference_mode=True)
    # checkpoint = torch.load(args.model_path, map_location=args.device)
    model = create_mome_model(base_model_path=args.model_path, device=args.device)
    checkpoint = torch.load(args.model_path, map_location=args.device)
    # if 'model_state_dict' in checkpoint:
    #     model.load_state_dict(checkpoint['model_state_dict'])
    # else:
    #     model.load_state_dict(checkpoint)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(args.device).eval()
    print(f"✅ 模型已加载到设备: {args.device}")
    
    # 加载数据
    print(f"📊 加载测试数据: {args.data_dir}")
    test_dataset = build_segmentation_dataset(data_dir=args.data_dir, is_train=False, img_size=224)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=2)
    print(f"📈 测试数据集大小: {len(test_dataset)}")
    
    # 评估
    class_names = ['nianmo', 'shanghedou', 'doudigu', 'cebigu']
    evaluator = ModelEvaluator(model, args.device, class_names)
    metrics = evaluator.evaluate(test_loader, args.save_dir)
    
    # 打印结果
    print("\n" + "=" * 50)
    print("🎯 评估结果")
    print("=" * 50)
    print(f"Mean Dice:     {metrics['overall']['dice']:.4f}")
    print(f"Mean IoU:      {metrics['overall']['iou']:.4f}")
    print(f"Pixel Acc:     {metrics['overall']['pixel_acc']:.4f}")
    
    print("\n📋 各类别Dice分数:")
    for class_name, class_metrics in metrics['per_class'].items():
        print(f"{class_name:12s}: {class_metrics['dice']:.4f}")
    
    print(f"\n✨ 评估完成！结果保存在: {args.save_dir}")

if __name__ == '__main__':
    main()