import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F
from models_segvit import SegViT
from dataset_segmentation import build_segmentation_dataset

class SegmentationLoss(nn.Module):
    """分割损失函数"""
    def __init__(self, alpha=0.5, beta=0.3):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss()
        self.boundary_loss = BoundaryLoss()
        
    def forward(self, pred_masks, gt_masks, pred_cls, gt_cls):
        # 掩码损失组合
        mask_loss = (
            self.bce_loss(pred_masks, gt_masks) + 
            self.dice_loss(pred_masks, gt_masks) +
            self.focal_loss(pred_masks, gt_masks)  +
            self.beta * self.boundary_loss(pred_masks, gt_masks)
        )
        
        # 类别损失
        cls_loss = self.bce_loss(pred_cls, gt_cls)
        
        return mask_loss + self.alpha * cls_loss

class ClassBalancedFocalLoss(nn.Module):
    """类别平衡的Focal损失 - 最有效的改进"""
    def __init__(self,alpha=0.25,gamma=2.0, num_classes=4):
        super().__init__()
        self.num_classes = num_classes
        
        # 统一的类别权重（基于样本稀缺度）
        self.class_weights = torch.tensor([
            2.5,  # nianmo: 最稀缺
            1.0,  # shanghedou: 基准
            1.0,  # doudigu: 基准  
            1.2   # cebigu: 稍微稀缺
        ])
        
        # Focal Loss参数
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred_masks, gt_masks, pred_cls, gt_cls):
        device = pred_masks.device
        self.class_weights = self.class_weights.to(device)
        
        # 1. 分割损失（保持不变）
        bce_loss = F.binary_cross_entropy_with_logits(pred_masks, gt_masks, reduction='none')
        pt = torch.where(gt_masks == 1, 
                        torch.sigmoid(pred_masks), 
                        1 - torch.sigmoid(pred_masks))
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        focal_loss = focal_weight * bce_loss
        
        # Dice Loss
        pred_sigmoid = torch.sigmoid(pred_masks)
        intersection = (pred_sigmoid * gt_masks).sum(dim=[2, 3])
        union = pred_sigmoid.sum(dim=[2, 3]) + gt_masks.sum(dim=[2, 3])
        dice_loss = 1 - (2 * intersection + 1e-8) / (union + 1e-8)
        
        # 类别加权
        focal_loss_weighted = focal_loss.mean(dim=[2, 3]) * self.class_weights.unsqueeze(0)
        dice_loss_weighted = dice_loss * self.class_weights.unsqueeze(0)
        
        # 只对存在的类别计算损失
        mask_exists = (gt_masks.sum(dim=[2, 3]) > 0).float()
        seg_loss = (focal_loss_weighted * mask_exists).sum() / (mask_exists.sum() + 1e-8)
        dice_loss_final = (dice_loss_weighted * mask_exists).sum() / (mask_exists.sum() + 1e-8)
        
        # 2. 分类损失 - 只计算黏膜的分类损失
        nianmo_cls_loss = F.binary_cross_entropy_with_logits(
            pred_cls[:, 0], gt_cls[:, 0],  # 只对黏膜（索引0）计算分类损失
            pos_weight=torch.tensor(3).to(device),  # 黏膜的权重
            reduction='mean'
        )
        
        return seg_loss + dice_loss_final + 1.5 * nianmo_cls_loss

class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, pred, target):
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
        return focal_loss.mean()

class BoundaryLoss(nn.Module):
    """边界损失用于提高边界精度"""
    def __init__(self):
        super().__init__()
        # 使用 register_buffer 确保 Sobel 算子随模型移动到正确设备
        self.register_buffer('sobel_x', torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32))
        self.register_buffer('sobel_y', torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32))
        
    def forward(self, pred, target):
        # 边界检测
        pred_edges = self.detect_edges(torch.sigmoid(pred))
        target_edges = self.detect_edges(target)
        
        # 边界损失
        boundary_loss = F.mse_loss(pred_edges, target_edges)
        return boundary_loss
    
    def detect_edges(self, x):
        """
        Args:
            x: (B, C, H, W) - 多通道输入
        Returns:
            edges: (B, C, H, W) - 多通道边界
        """
        B, C, H, W = x.shape
        device = x.device  # 获取输入的设备
        
        # 确保 Sobel 算子在正确的设备上
        sobel_x = self.sobel_x.to(device).unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 3)
        sobel_y = self.sobel_y.to(device).unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 3)
        
        # 扩展到多通道
        sobel_x = sobel_x.expand(C, 1, 3, 3).contiguous()  # (C, 1, 3, 3)
        sobel_y = sobel_y.expand(C, 1, 3, 3).contiguous()  # (C, 1, 3, 3)
        
        # 使用分组卷积，每个通道独立处理
        edges_x = F.conv2d(x, sobel_x, padding=1, groups=C)  # (B, C, H, W)
        edges_y = F.conv2d(x, sobel_y, padding=1, groups=C)  # (B, C, H, W)
        
        edges = torch.sqrt(edges_x**2 + edges_y**2 + 1e-8)  # 添加小数值避免梯度问题
        return edges

class DiceLoss(nn.Module):
    """Dice损失"""
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
        
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0

    for batch_idx, (images, masks, cls_labels, _) in enumerate(tqdm(dataloader)):
        images = images.to(device)
        masks = masks.to(device)
        cls_labels = cls_labels.to(device)
        
        optimizer.zero_grad()
        
        # 前向传播
        pred_masks, pred_cls = model(images)
        
        # 计算损失
        loss = criterion(pred_masks, masks, pred_cls, cls_labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./seg_label', type=str)
    parser.add_argument('--mae_model_path', default='./output_dir/checkpoint-399.pth', type=str)
    parser.add_argument('--output_dir', default='./seg_output_gating', type=str)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--epochs', default=120, type=int)
    parser.add_argument('--lr', default=3e-4, type=float)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--img_size', default=224, type=int)
    parser.add_argument('--train_mode', default='frozen_encoder', type=str, choices=['frozen_encoder', 'full_finetune'])
    
    # 学习率调度相关参数
    parser.add_argument('--warmup_epochs', default=10, type=int, help='Warmup预热轮数')
    parser.add_argument('--cosine_restart_period', default=30, type=int, help='余弦退火重启周期')
    parser.add_argument('--min_lr', default=1e-6, type=float, help='最小学习率')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f'使用设备: {args.device}')
    print(f'数据目录: {args.data_dir}')
    print(f'MAE模型路径: {args.mae_model_path}')
    print(f'输出目录: {args.output_dir}')
    model = SegViT(mae_model_path=args.mae_model_path, num_classes=4)
    model.to(args.device)
    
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
    
    # 根据训练模式设置优化器
    if args.train_mode == 'frozen_encoder':
        # 只优化解码器参数
        optimizer = optim.AdamW(model.decoder.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        # 优化所有参数
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    # 创建损失函数
    criterion = ClassBalancedFocalLoss()
    
    # 优化的学习率调度器 - 使用余弦退火和warmup
    # warmup阶段：前N个epoch线性增加到目标学习率
    warmup_epochs = args.warmup_epochs
    
    # 主调度器：余弦退火，在整个训练过程中平滑降低学习率
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=args.cosine_restart_period,  # 第一个重启周期长度
        T_mult=1,  # 每次重启后周期长度的倍数
        eta_min=args.min_lr,  # 最小学习率
        last_epoch=-1
    )
    
    # Warmup调度器
    def warmup_lr_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        return 1.0
    
    warmup_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_lr_lambda)
    
    # 训练循环
    best_train_loss = float('inf')
    lr_history = []  # 记录学习率变化历史
    patience = 10  # 验证集性能不提升的容忍轮数
    patience_counter = 0
    for epoch in range(args.epochs):
        print(f'Epoch {epoch+1}/{args.epochs}')
        
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, args.device)
        
        # 学习率调度 - 使用改进的调度策略
        if epoch < warmup_epochs:
            # Warmup阶段
            warmup_scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            lr_history.append(current_lr)
            print(f'[Warmup] Train Loss: {train_loss:.4f}, Learning Rate: {current_lr:.2e}')
        else:
            # 余弦退火阶段
            cosine_scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            lr_history.append(current_lr)
            print(f'Train Loss: {train_loss:.4f}, Learning Rate: {current_lr:.2e}')
        
        # 保存最佳模型
        if train_loss < best_train_loss:
            best_train_loss = train_loss
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'cosine_scheduler_state_dict': cosine_scheduler.state_dict(),
                'warmup_scheduler_state_dict': warmup_scheduler.state_dict(),
                'epoch': epoch,
                'train_loss': train_loss,
                'lr_history': lr_history  # 保存学习率历史
            }, os.path.join(args.output_dir, 'best_model.pth'))
            print(f'保存最佳模型 (Train Loss: {train_loss:.4f})')
        
        # 早停策略
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"🛑 早停触发: 验证损失连续{patience}轮未改善")
                break
            
    
    print(f'训练完成！最佳训练损失: {best_train_loss:.4f}')

if __name__ == '__main__':
    main()