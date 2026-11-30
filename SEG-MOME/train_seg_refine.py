import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
import argparse
import os
from tqdm import tqdm
import numpy as np
from models_segvit_refine import RefinedSegViT, create_refined_model
from dataset_segmentation import build_segmentation_dataset

class RefinedSegmentationLoss(nn.Module):
    """精细化分割损失函数"""
    def __init__(self, auxiliary_loss_weight=0.4, alpha_classification_weight=0.3, gamma_focal=2.0):
        super().__init__()
        self.auxiliary_loss_weight = auxiliary_loss_weight  # 辅助损失权重
        self.alpha_classification_weight = alpha_classification_weight  # 分类损失权重
        self.gamma_focal = gamma_focal  # Focal Loss参数
        
        # 类别权重
        self.class_weights_tensor = torch.tensor([
            3.0,  # nianmo: 最稀缺
            1.0,  # shanghedou: 基准
            1.0,  # doudigu: 基准  
            1.5   # cebigu: 稍微稀缺
        ])
    
    def forward(self, final_predicted_masks, ground_truth_masks, predicted_class_logits, ground_truth_class_labels, initial_predicted_masks=None):
        device = final_predicted_masks.device
        self.class_weights_tensor = self.class_weights_tensor.to(device)
        
        # 1. 主要损失：基于最终输出计算所有类别的分割损失
        # 这是模型优化的主要目标 - 确保final_masks在所有类别上都准确
        main_segmentation_loss_value = self.compute_segmentation_loss(final_predicted_masks, ground_truth_masks)
        
        # 2. 分类损失（只针对黏膜）
        nianmo_classification_loss_value = F.binary_cross_entropy_with_logits(
            predicted_class_logits[:, 0], ground_truth_class_labels[:, 0],
            pos_weight=torch.tensor(2.5).to(device),
            reduction='mean'
        )
        
        # 计算总损失
        total_loss_value = main_segmentation_loss_value + self.alpha_classification_weight * nianmo_classification_loss_value
        
        # 3. 辅助损失（可选但推荐）：对初始掩码进行监督
        # 这有助于确保基础解码器不会退化，为其提供直接的梯度信号
        if self.auxiliary_loss_weight > 0 and initial_predicted_masks is not None:
            auxiliary_segmentation_loss_value = self.compute_segmentation_loss(initial_predicted_masks, ground_truth_masks)
            total_loss_value = total_loss_value + self.auxiliary_loss_weight * auxiliary_segmentation_loss_value
            
        return total_loss_value
    
    def compute_segmentation_loss(self, predicted_masks, ground_truth_masks):
        """计算分割损失"""
        # Focal Loss
        bce_loss_tensor = F.binary_cross_entropy_with_logits(predicted_masks, ground_truth_masks, reduction='none')
        pt_tensor = torch.exp(-bce_loss_tensor)  # 更稳定的计算方式
        focal_loss_tensor = 0.25 * (1 - pt_tensor) ** self.gamma_focal * bce_loss_tensor
        
        # Dice Loss
        predicted_masks_sigmoid = torch.sigmoid(predicted_masks)
        intersection_tensor = (predicted_masks_sigmoid * ground_truth_masks).sum(dim=[2, 3])
        union_tensor = predicted_masks_sigmoid.sum(dim=[2, 3]) + ground_truth_masks.sum(dim=[2, 3])
        dice_loss_tensor = 1 - (2 * intersection_tensor + 1e-8) / (union_tensor + 1e-8)
        
        # 类别加权
        focal_loss_weighted = focal_loss_tensor.mean(dim=[2, 3]) * self.class_weights_tensor.unsqueeze(0)
        dice_loss_weighted = dice_loss_tensor * self.class_weights_tensor.unsqueeze(0)
        
        # 只对存在的类别计算损失
        mask_exists = (ground_truth_masks.sum(dim=[2, 3]) > 0).float()
        segmentation_loss_value = (focal_loss_weighted * mask_exists).sum() / (mask_exists.sum() + 1e-8)
        dice_loss_final_value = (dice_loss_weighted * mask_exists).sum() / (mask_exists.sum() + 1e-8)
        
        return segmentation_loss_value + dice_loss_final_value
    
    def compute_refinement_loss(self, final_masks, gt_masks):
        """计算精细化损失（专注于黏膜）"""
        # 只对黏膜计算精细化损失
        nianmo_gt = gt_masks[:, 0:1, :, :]
        nianmo_pred = final_masks[:, 0:1, :, :]
        
        # 高质量黏膜损失
        nianmo_bce = F.binary_cross_entropy_with_logits(nianmo_pred, nianmo_gt)
        
        # Dice损失
        pred_sigmoid = torch.sigmoid(nianmo_pred)
        intersection = (pred_sigmoid * nianmo_gt).sum(dim=[2, 3])
        union = pred_sigmoid.sum(dim=[2, 3]) + nianmo_gt.sum(dim=[2, 3])
        nianmo_dice = 1 - (2 * intersection + 1e-8) / (union + 1e-8)
        
        # 边界损失
        boundary_loss = self.compute_boundary_loss(pred_sigmoid, nianmo_gt)
        
        return nianmo_bce + nianmo_dice.mean() + 0.1 * boundary_loss
    
    def compute_boundary_loss(self, pred, target):
        """计算边界损失"""
        # 简单的边界检测
        def detect_edges(x):
            # 使用Sobel算子检测边界
            sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                                 dtype=torch.float32, device=x.device).view(1, 1, 3, 3)
            sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                                 dtype=torch.float32, device=x.device).view(1, 1, 3, 3)
            
            edges_x = F.conv2d(x, sobel_x, padding=1)
            edges_y = F.conv2d(x, sobel_y, padding=1)
            edges = torch.sqrt(edges_x**2 + edges_y**2 + 1e-8)
            return edges
        
        pred_edges = detect_edges(pred)
        target_edges = detect_edges(target)
        
        return F.mse_loss(pred_edges, target_edges)

def train_epoch(model, dataloader, criterion, optimizer, device, use_refinement=True):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    for batch_idx, (images, masks, cls_labels) in enumerate(tqdm(dataloader)):
        images = images.to(device)
        masks = masks.to(device)
        cls_labels = cls_labels.to(device)
        
        optimizer.zero_grad()
        
        # 前向传播
        if use_refinement:
            final_masks, pred_cls, initial_masks = model(images, use_refinement=True)
            # 使用修正后的损失函数：聚焦于最终输出
            loss = criterion(
                final_predicted_masks=final_masks,
                ground_truth_masks=masks,
                predicted_class_logits=pred_cls,
                ground_truth_class_labels=cls_labels,
                initial_predicted_masks=initial_masks
            )
        else:
            final_masks, pred_cls = model(images, use_refinement=False)
            loss = criterion(
                final_predicted_masks=final_masks,
                ground_truth_masks=masks,
                predicted_class_logits=pred_cls,
                ground_truth_class_labels=cls_labels,
                initial_predicted_masks=None
            )
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item()
    
    return total_loss / len(dataloader)

def evaluate_model(model, dataloader, criterion, device, use_refinement=True):
    """评估模型"""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for images, masks, cls_labels in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            cls_labels = cls_labels.to(device)
            
            if use_refinement:
                final_masks, pred_cls, initial_masks = model(images, use_refinement=True)
                loss = criterion(initial_masks, final_masks, masks, pred_cls, cls_labels, use_refinement=True)
            else:
                initial_masks, pred_cls = model(images, use_refinement=False)
                loss = criterion(initial_masks, None, masks, pred_cls, cls_labels, use_refinement=False)
            
            total_loss += loss.item()
    
    return total_loss / len(dataloader)

def main():
    parser = argparse.ArgumentParser(description='训练精细化分割模型')
    parser.add_argument('--data_dir', default='./seg_label', type=str, help='数据目录')
    parser.add_argument('--base_model_path', default='./segmentation_output_1k_gating/best_model.pth', 
                       type=str, help='基础模型权重路径')
    parser.add_argument('--output_dir', default='./segmentation_output_1k_refined', type=str, help='输出目录')
    parser.add_argument('--batch_size', default=6, type=int, help='批次大小')
    parser.add_argument('--epochs', default=100, type=int, help='训练轮数')
    parser.add_argument('--lr', default=3e-4, type=float, help='学习率')
    parser.add_argument('--device', default='cuda', type=str, help='设备')
    parser.add_argument('--img_size', default=224, type=int, help='图像尺寸')
    parser.add_argument('--use_refinement', action='store_true', default=True, help='是否使用精细化')
    parser.add_argument('--freeze_base', action='store_true',default=True, help='是否冻结基础模型')
    parser.add_argument('--warmup_epochs', default=10, type=int, help='Warmup轮数')
    parser.add_argument('--eval_interval', default=5, type=int, help='评估间隔')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f'使用设备: {args.device}')
    print(f'数据目录: {args.data_dir}')
    print(f'基础模型路径: {args.base_model_path}')
    print(f'输出目录: {args.output_dir}')
    print(f'是否使用精细化: {args.use_refinement}')
    print(f'是否冻结基础模型: {args.freeze_base}')
    
    # 创建模型
    model = create_refined_model(
        base_model_path=args.base_model_path,
        device=args.device,
        use_refinement=args.use_refinement
    )
    
    # 冻结基础模型（如果指定）
    if args.freeze_base and args.use_refinement:
        model.freeze_base_model()
    
    # 创建数据集
    train_dataset = build_segmentation_dataset(
        data_dir=os.path.join(args.data_dir, 'train'),
        is_train=True,
        img_size=args.img_size
    )
    
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    
    print(f'训练集大小: {len(train_dataset)}')
    
    # 创建优化器
    if args.freeze_base and args.use_refinement:
        # 只优化精细化模块
        params_to_optimize = []
        if hasattr(model, 'topology_guide_gen'):
            params_to_optimize.extend(list(model.topology_guide_gen.parameters()))
        if hasattr(model, 'nianmo_refiner'):
            params_to_optimize.extend(list(model.nianmo_refiner.parameters()))
        optimizer = optim.AdamW(params_to_optimize, lr=args.lr, weight_decay=0.01)
    else:
        # 优化所有参数
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    # 创建损失函数
    criterion = RefinedSegmentationLoss( auxiliary_loss_weight=0.3,
        alpha_classification_weight=0.1  # 降低分类损失权重
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=1, eta_min=1e-6
    )
    
    # 训练循环
    best_train_loss = float('inf')
    
    # 在训练循环中添加监控
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        train_loss = train_epoch(model, train_loader, criterion, optimizer, args.device, args.use_refinement)
        scheduler.step()

        print(f"Train Loss: {train_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

        # 每20个epoch监控精细化效果
        if epoch % 20 == 0 and args.use_refinement:
            model.eval()
            with torch.no_grad():
                # 取一个批次测试精细化效果
                sample_images, sample_masks, sample_cls = next(iter(train_loader))
                sample_images = sample_images[:2].to(args.device)
                sample_masks = sample_masks[:2].to(args.device)
                
                # 获取初始和精细化结果
                final_masks, pred_cls, initial_masks = model(sample_images, use_refinement=True)
                
                # 计算各类别的Dice改善情况
                final_sigmoid = torch.sigmoid(final_masks)
                initial_sigmoid = torch.sigmoid(initial_masks)
                
                for class_idx, class_name in enumerate(['nianmo', 'shanghedou', 'doudigu', 'cebigu']):
                    gt_mask = sample_masks[:, class_idx]
                    final_pred = final_sigmoid[:, class_idx]
                    initial_pred = initial_sigmoid[:, class_idx]
                    
                    if gt_mask.sum() > 0:  # 只计算存在该类别的样本
                        initial_dice = 2 * (initial_pred * gt_mask).sum() / (initial_pred.sum() + gt_mask.sum() + 1e-8)
                        final_dice = 2 * (final_pred * gt_mask).sum() / (final_pred.sum() + gt_mask.sum() + 1e-8)
                        improvement = final_dice - initial_dice
                        print(f"  {class_name}: 初始Dice={initial_dice:.4f}, 最终Dice={final_dice:.4f}, 改善={improvement:+.4f}")
            model.train()

        # 保存“最佳验证模型”（以训练损失为准）
        if train_loss < best_train_loss:
            best_train_loss = train_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
                'train_loss': train_loss,
                'use_refinement': args.use_refinement
            }, os.path.join(args.output_dir, 'best_model.pth'))
            print(f"保存最佳模型 (Train Loss: {train_loss:.4f})")
    
    print(f'\n训练完成！')
    print(f'最佳训练损失: {best_train_loss:.4f}')
    print(f'模型保存在: {args.output_dir}')

if __name__ == '__main__':
    main()