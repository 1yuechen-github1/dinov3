import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt
from models_segvit_MoME_refine import SegmentationRefiner, create_refiner_model
from dataset_segmentation import build_segmentation_dataset
import time
import datetime
import json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, class_weights=None):
        super().__init__()
        self.smooth = smooth
        self.register_buffer('class_weights',
            torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None)

    def forward(self, pred, target):
        pred = torch.sigmoid(pred) if pred.max() > 1 else pred  # 如果输入是logits则sigmoid
        B, C, H, W = pred.shape
        pred_flat = pred.reshape(B, C, -1)
        tgt_flat  = target.reshape(B, C, -1)
        inter = (pred_flat * tgt_flat).sum(dim=2)
        union = pred_flat.sum(dim=2) + tgt_flat.sum(dim=2)
        dice  = (2*inter + self.smooth) / (union + self.smooth)  # (B,C)
        per_class = 1.0 - dice  # (B,C)
        loss_c = per_class.mean(dim=0)  # (C,)
        if self.class_weights is not None:
            w = self.class_weights.to(pred.device)
            return (loss_c * w).sum() / w.sum()
        return loss_c.mean()

class FocalLoss(nn.Module):
    """Focal Loss - 用于处理类不平衡"""
    def __init__(self, alpha=0.85, gamma=1.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        """计算二分类Focal Loss"""
        bce_loss = F.binary_cross_entropy(pred, target, reduction='none')
        p_t = pred * target + (1 - pred) * (1 - target)
        alpha_weight = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_weight = (1 - p_t) ** self.gamma
        loss = alpha_weight * focal_weight * bce_loss
        return loss.mean()

class RefinerSegmentationLoss(nn.Module):
    """改进的精细化分割损失函数，借鉴原始MoME模型设计"""
    def __init__(self, alpha=0.5, beta=0.3, gamma=0.1, delta=0.3, class_weights=(2.5, 1.0, 1.0, 2.0)):
        super().__init__()
        self.alpha = alpha  # Dice损失权重
        self.beta = beta    # BCE损失权重
        self.gamma = gamma  # 边缘损失权重（降低到0.1）
        self.delta = delta  # 保留损失权重（新增）
        
        # 基础损失
        self.dice_loss = DiceLoss(class_weights=class_weights)
        self.bce_loss = nn.BCELoss(reduction='none')
        
        # 边缘损失 - 使用更平滑的Sobel算子替代Laplacian
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
        
        # 分类损失 - 从原始MoME模型借鉴
        self.cls_loss = FocalLoss(alpha=0.85, gamma=1.5)
    
    def edge_loss(self, pred, target):
        """使用Sobel算子计算梯度损失（更平滑）"""
        # 确保Sobel算子在正确的设备上
        sobel_x = self.sobel_x.to(pred.device)
        sobel_y = self.sobel_y.to(pred.device)
        # 计算梯度
        pred_edges_x = F.conv2d(pred, sobel_x, padding=1)
        pred_edges_y = F.conv2d(pred, sobel_y, padding=1)
        target_edges_x = F.conv2d(target, sobel_x, padding=1)
        target_edges_y = F.conv2d(target, sobel_y, padding=1)
        
        # 计算梯度幅值
        pred_grad = torch.sqrt(pred_edges_x**2 + pred_edges_y**2 + 1e-6)
        target_grad = torch.sqrt(target_edges_x**2 + target_edges_y**2 + 1e-6)
        
        # 使用L1损失而非MSE（对异常值更鲁棒）
        return F.l1_loss(pred_grad, target_grad)
    
    def preservation_loss(self, refined, original, target):
        """保留原始预测中正确的部分"""
        # 计算原始预测与GT的重叠区域
        correct_original = (original > 0.5).float() * target
        
        # 这些区域在精细化后应该保持为1
        preservation_mask = correct_original > 0.5
        if preservation_mask.sum() == 0:
            return torch.tensor(0.0, device=refined.device)
        
        # 在正确区域上的损失（鼓励保留）
        preserve_loss = F.binary_cross_entropy(
            refined[preservation_mask], 
            torch.ones_like(refined[preservation_mask])
        )
        return preserve_loss
    
    def forward(self, refined_masks, gt_masks, initial_masks=None, cls_probs=None, gt_cls=None):
        """
        计算精细化模型的损失
        
        Args:
            refined_masks: (B, 4, H, W) 精修后的掩码概率图
            gt_masks: (B, 4, H, W) 真实掩码
            initial_masks: (B, 4, H, W) 初始预测掩码
            cls_probs: (B, 4) 类别存在概率（可选）
            gt_cls: (B, 4) 类别存在真值（可选）
            
        Returns:
            total_loss: 总损失
            losses_dict: 包含各损失组件的字典
        """
        B, C, H, W = refined_masks.shape
        device = refined_masks.device
        
        # 1. 计算Dice损失
        dice_loss = self.dice_loss(refined_masks, gt_masks)
        
        # 2. 计算BCE损失（加权）- 借鉴原始MoME模型
        bce_loss = self.bce_loss(refined_masks, gt_masks)
        
        # 像素级权重：前景像素更重要（来自原始MoME设计）
        pos_weight = 2.0
        neg_weight = 0.5
        pixel_weights = gt_masks * (pos_weight - neg_weight) + neg_weight
        
        # 应用类别权重
        class_w = self.dice_loss.class_weights
        if class_w is not None:
            class_w = class_w.to(device).view(1, C, 1, 1)
            bce_loss = (bce_loss * class_w * pixel_weights).mean()
        else:
            bce_loss = (bce_loss * pixel_weights).mean()
        
        # 3. 计算边缘损失（只对黏膜和侧壁骨）
        edge_loss = 0
        for c in [0, 3]:  # 黏膜和侧壁骨
            if c == 0:  # 黏膜权重加倍
                edge_loss += 2.0 * self.edge_loss(refined_masks[:, c:c+1], gt_masks[:, c:c+1])
            else:
                edge_loss += self.edge_loss(refined_masks[:, c:c+1], gt_masks[:, c:c+1])
        
        # 4. 计算保留损失（鼓励保留原始预测中正确的部分）
        preservation_loss = 0
        if initial_masks is not None:
            for c in range(C):
                preservation_loss += self.preservation_loss(
                    refined_masks[:, c], initial_masks[:, c], gt_masks[:, c]
                )
        
        # 5. 计算分类损失（如果提供了分类输出）
        cls_loss = 0
        if cls_probs is not None and gt_cls is not None:
            cls_loss = self.cls_loss(cls_probs[:, 0], gt_cls[:, 0])  # 只关注黏膜分类
        
        # 计算总损失
        total_loss = (
            self.alpha * dice_loss + 
            self.beta * bce_loss + 
            self.gamma * edge_loss
        )
        
        if initial_masks is not None:
            total_loss += self.delta * preservation_loss
            
        if cls_probs is not None:
            total_loss += 0.2 * cls_loss  # 添加分类损失
        
        # 计算改进度
        improvement = 0
        if initial_masks is not None:
            initial_dice = self.dice_loss(initial_masks, gt_masks).item()
            improvement = initial_dice - dice_loss.item()
        
        # 损失字典
        losses_dict = {
            'total': total_loss.item(),
            'dice': dice_loss.item(),
            'bce': bce_loss.item(),
            'edge': edge_loss.item(),
            'preservation': preservation_loss.item() if initial_masks is not None else 0,
            'cls': cls_loss.item() if cls_probs is not None else 0,
            'improvement': improvement
        }
        
        return total_loss, losses_dict

def calc_dice(pred, target, smooth=1e-6):
    """计算Dice系数"""
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice

def calc_iou(pred, target, smooth=1e-6):
    """计算IoU系数"""
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou

def train_epoch(model, dataloader, criterion, optimizer, device, epoch, total_epochs, visualize_steps=0):
    """训练一个epoch"""
    model.train()
    # 只有精修部分需要训练，base_model保持冻结
    model.base_model.eval()
    
    total_loss = 0
    losses_dict = {'total': 0, 'dice': 0, 'bce': 0, 'edge': 0, 'preservation': 0, 'improvement': 0}
    
    # 分割指标
    num_classes = 4
    dice_scores = [[] for _ in range(num_classes)]
    iou_scores = [[] for _ in range(num_classes)]
    
    start_time = time.time()
    
    for batch_idx, (images, masks, cls_labels, _) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{total_epochs}")):
        images = images.to(device)
        masks = masks.to(device)
        cls_labels = cls_labels.to(device)
        
        optimizer.zero_grad()
        
        # 前向传播
        refined_masks_prob,_, intermediates = model(images, return_intermediates=True)
        initial_masks_prob = intermediates['initial_masks_prob']
        
        # 计算损失
        loss, batch_losses = criterion(refined_masks_prob, masks, initial_masks_prob)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 累加损失
        total_loss += loss.item()
        for k, v in batch_losses.items():
            if k in losses_dict:
                losses_dict[k] += v
        
        # 计算分割指标
        refined_binary = (refined_masks_prob > 0.5).float()
        for b in range(images.size(0)):
            for c in range(num_classes):
                gt = masks[b, c]
                pred = refined_binary[b, c]
                if gt.sum() > 0:  # 只在存在真值的样本上计算
                    dice = calc_dice(pred, gt)
                    iou = calc_iou(pred, gt)
                    dice_scores[c].append(dice.item())
                    iou_scores[c].append(iou.item())
        
        # 可视化训练过程
        if visualize_steps > 0 and (batch_idx + 1) % visualize_steps == 0:
            visualize_refiner_training(
                images, masks, refined_masks_prob, 
                initial_masks_prob, intermediates
            )
    
    # 计算平均损失和指标
    num_batches = len(dataloader)
    total_loss /= num_batches
    for k in losses_dict:
        losses_dict[k] /= num_batches
    
    # 计算平均Dice和IoU
    mean_dice = [np.mean(scores) if scores else 0.0 for scores in dice_scores]
    mean_iou = [np.mean(scores) if scores else 0.0 for scores in iou_scores]
    
    train_time = time.time() - start_time
    
    return total_loss, losses_dict, mean_dice, mean_iou, train_time

def validate(model, dataloader, criterion, device):
    """验证模型"""
    model.eval()
    
    total_loss = 0
    losses_dict = {'total': 0, 'dice': 0, 'bce': 0, 'edge': 0, 'preservation': 0, 'improvement': 0}
    
    # 分割指标
    num_classes = 4
    dice_scores = [[] for _ in range(num_classes)]
    iou_scores = [[] for _ in range(num_classes)]
    
    with torch.no_grad():
        for images, masks, cls_labels, _ in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            masks = masks.to(device)
            cls_labels = cls_labels.to(device)
            
            # 前向传播
            refined_masks_prob,_, intermediates = model(images, return_intermediates=True)
            initial_masks_prob = intermediates['initial_masks_prob']
            
            # 计算损失
            loss, batch_losses = criterion(refined_masks_prob, masks, initial_masks_prob)
            
            # 累加损失
            total_loss += loss.item()
            for k, v in batch_losses.items():
                if k in losses_dict:
                    losses_dict[k] += v
            
            # 计算分割指标
            refined_binary = (refined_masks_prob > 0.5).float()
            for b in range(images.size(0)):
                for c in range(num_classes):
                    gt = masks[b, c]
                    pred = refined_binary[b, c]
                    if gt.sum() > 0:  # 只在存在真值的样本上计算
                        dice = calc_dice(pred, gt)
                        iou = calc_iou(pred, gt)
                        dice_scores[c].append(dice.item())
                        iou_scores[c].append(iou.item())
    
    # 计算平均损失和指标
    num_batches = len(dataloader)
    total_loss /= num_batches
    for k in losses_dict:
        losses_dict[k] /= num_batches
    
    # 计算平均Dice和IoU
    mean_dice = [np.mean(scores) if scores else 0.0 for scores in dice_scores]
    mean_iou = [np.mean(scores) if scores else 0.0 for scores in iou_scores]
    
    return total_loss, losses_dict, mean_dice, mean_iou

def visualize_refiner_training(images, masks, refined_masks, initial_masks, intermediates, max_samples=2):
    """可视化精细化训练过程"""
    batch_size = min(max_samples, images.size(0))
    num_classes = 4
    class_names = ['黏膜', '上颌窦', '窦底骨', '侧壁骨']
    
    with torch.no_grad():
        # 转换为numpy
        images_np = images.detach().cpu()
        masks_np = masks.detach().cpu().numpy()
        refined_np = refined_masks.detach().cpu().numpy()
        initial_np = initial_masks.detach().cpu().numpy()
        
        # 反归一化图像
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        images_np = images_np * std + mean
        images_np = torch.clamp(images_np, 0, 1)
        
        # 获取引导图（如果有）
        guide_map = intermediates.get('guide_map', None)
        if guide_map is not None:
            guide_map_np = guide_map.detach().cpu().numpy()
        
        for b in range(batch_size):
            # 创建6行的可视化：原图、GT、初始预测、精修预测、拓扑引导、对比
            fig, axes = plt.subplots(6, num_classes + 1, figsize=(5 * (num_classes + 1), 24))
            
            # 原图
            image_np = images_np[b].permute(1, 2, 0).numpy()
            axes[0, 0].imshow(image_np)
            axes[0, 0].set_title('原始图像')
            axes[0, 0].axis('off')
            
            # 每个类别的可视化
            for c in range(num_classes):
                # 第1行：真实掩码
                axes[0, c+1].imshow(masks_np[b, c], cmap='gray', vmin=0, vmax=1)
                axes[0, c+1].set_title(f'{class_names[c]} GT')
                axes[0, c+1].axis('off')
                
                # 第2行：初始预测
                axes[1, c+1].imshow(initial_np[b, c], cmap='gray', vmin=0, vmax=1)
                initial_dice = calc_dice(
                    torch.tensor(initial_np[b, c] > 0.5).float(),
                    torch.tensor(masks_np[b, c]).float()
                ).item() if masks_np[b, c].sum() > 0 else 0
                axes[1, c+1].set_title(f'{class_names[c]} 初始\nDice: {initial_dice:.3f}')
                axes[1, c+1].axis('off')
                
                # 第3行：精修预测
                axes[2, c+1].imshow(refined_np[b, c], cmap='gray', vmin=0, vmax=1)
                refined_dice = calc_dice(
                    torch.tensor(refined_np[b, c] > 0.5).float(),
                    torch.tensor(masks_np[b, c]).float()
                ).item() if masks_np[b, c].sum() > 0 else 0
                axes[2, c+1].set_title(f'{class_names[c]} 精修\nDice: {refined_dice:.3f}')
                axes[2, c+1].axis('off')
                
                # 第4行：二值化对比
                binary_initial = (initial_np[b, c] > 0.5).astype(np.float32)
                binary_refined = (refined_np[b, c] > 0.5).astype(np.float32)
                axes[3, c+1].imshow(binary_refined - binary_initial, cmap='RdBu', vmin=-1, vmax=1)
                improvement = refined_dice - initial_dice
                axes[3, c+1].set_title(f'{class_names[c]} 改进\n{improvement:+.3f}')
                axes[3, c+1].axis('off')
                
                # 第5行：overlay比较（绿=预测，红=GT，黄=重叠）
                overlay = np.zeros((masks_np.shape[2], masks_np.shape[3], 3))
                gt_mask = masks_np[b, c] > 0.5
                pred_mask = refined_np[b, c] > 0.5
                
                overlay[gt_mask & ~pred_mask, 0] = 1.0  # 红色：只有GT
                overlay[~gt_mask & pred_mask, 1] = 1.0  # 绿色：只有预测
                overlay[gt_mask & pred_mask, 0] = 1.0   # 黄色：重叠
                overlay[gt_mask & pred_mask, 1] = 1.0
                
                axes[4, c+1].imshow(overlay)
                axes[4, c+1].set_title(f'{class_names[c]} Overlay')
                axes[4, c+1].axis('off')
            
            # 填充空位
            for row in range(1, 5):
                axes[row, 0].axis('off')
                if row == 1:
                    axes[row, 0].set_title('初始预测')
                elif row == 2:
                    axes[row, 0].set_title('精修预测')
                elif row == 3:
                    axes[row, 0].set_title('改进对比')
                elif row == 4:
                    axes[row, 0].set_title('Overlay')
            
            # 第6行：拓扑引导图
            if guide_map is not None:
                axes[5, 0].imshow(guide_map_np[b], cmap='hot')
                axes[5, 0].set_title('拓扑引导图')
                axes[5, 0].axis('off')
                
                # 引导图与黏膜的关系
                axes[5, 1].imshow(guide_map_np[b], cmap='hot', alpha=0.7)
                axes[5, 1].imshow(masks_np[b, 0], cmap='gray', alpha=0.3)
                axes[5, 1].set_title('引导图+黏膜GT')
                axes[5, 1].axis('off')
                
                for c in range(2, num_classes + 1):
                    axes[5, c].axis('off')
            else:
                for c in range(num_classes + 1):
                    axes[5, c].axis('off')
            
            plt.tight_layout()
            plt.show()

def main():
    parser = argparse.ArgumentParser(description="Train MoME-SegViT Refiner model")
    parser.add_argument('--data_dir', type=str, default='./seg_label_modified', help='数据目录')
    parser.add_argument('--trained_mome_path', type=str, default=r"./seg_output_mome_1k_multicenters\best_model.pth", help='训练好的MoME模型路径')
    parser.add_argument('--output_dir', type=str, default='./seg_output_mome_1k_refine_multicenters', help='输出目录')
    parser.add_argument('--batch_size', type=int, default=4, help='批大小（精修模型内存需求较大）')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=5e-5, help='学习率（精修阶段用较小学习率）')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='权重衰减')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='预热轮数')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='设备')
    parser.add_argument('--img_size', type=int, default=224, help='图像大小')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--visualize_steps', type=int, default=0, help='每多少步可视化一次训练, 0表示不可视化')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    
    # 创建数据集
    train_dataset = build_segmentation_dataset(
        data_dir=os.path.join(args.data_dir, 'train'),
        is_train=True,
        img_size=args.img_size
    )
    
    # 划分训练集和验证集
    dataset_size = len(train_dataset)
    train_size = int(0.7 * dataset_size)
    val_size = dataset_size - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    train_loader = DataLoader(
        train_subset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=4,  # 减少worker数量，因为精修模型内存需求大
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 创建精细化模型
    print(f"加载预训练的MoME模型: {args.trained_mome_path}")
    model = create_refiner_model(
        trained_mome_path=args.trained_mome_path,
        device=args.device
    )
    
    # 计算可训练参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
    
    # 损失函数 - 使用改进的权重配置
    criterion = RefinerSegmentationLoss(
        alpha=0.5,    # Dice损失权重
        beta=0.3,     # BCE损失权重  
        gamma=0.05,   # 边缘损失权重（进一步降低）
        delta=0.2,    # 保留损失权重
        class_weights=(2.5, 1.0, 1.0, 2.0)
    )
    
    # 只优化可训练的参数（精修模块）
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, 
        start_factor=0.1, 
        end_factor=1.0, 
        total_iters=args.warmup_epochs
    )
    
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs - args.warmup_epochs,
        eta_min=1e-7
    )
    
    # 训练日志
    log_file = os.path.join(args.output_dir, 'refiner_train_log.txt')
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"开始训练 MoME-SegViT 精细化模型，时间: {datetime.datetime.now()}\n")
        f.write(f"参数: {json.dumps(vars(args), indent=2, ensure_ascii=False)}\n\n")
    
    # 训练指标记录
    history = {
        'train_loss': [], 'train_dice': [], 'train_iou': [], 'train_improvement': [],
        'val_loss': [], 'val_dice': [], 'val_iou': [], 'val_improvement': [],
        'learning_rate': []
    }
    
    # 早停
    best_val_dice = 0
    best_epoch = 0
    patience_counter = 0
    
    class_names = ['黏膜', '上颌窦', '窦底骨', '侧壁骨']
    
    # 训练循环
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # 训练
        train_loss, train_losses_dict, train_dice, train_iou, train_time = train_epoch(
            model, train_loader, criterion, optimizer, args.device, 
            epoch, args.epochs, args.visualize_steps
        )
        
        # 验证
        val_loss, val_losses_dict, val_dice, val_iou = validate(
            model, val_loader, criterion, args.device
        )
        
        # 学习率调度
        current_lr = optimizer.param_groups[0]['lr']
        if epoch < args.warmup_epochs:
            warmup_scheduler.step()
        else:
            cosine_scheduler.step()
        
        # 计算平均Dice（用于早停）
        avg_train_dice = np.mean([d for d in train_dice if d > 0])
        avg_val_dice = np.mean([d for d in val_dice if d > 0])
        
        # 打印详细指标
        print(f"训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}")
        print(f"学习率: {current_lr:.2e}")
        
        print("训练Dice:")
        for i, (name, dice) in enumerate(zip(class_names, train_dice)):
            print(f"  {name}: {dice:.4f}")
        print(f"  平均: {avg_train_dice:.4f}")
        
        print("验证Dice:")
        for i, (name, dice) in enumerate(zip(class_names, val_dice)):
            print(f"  {name}: {dice:.4f}")
        print(f"  平均: {avg_val_dice:.4f}")
        
        if 'improvement' in train_losses_dict and 'improvement' in val_losses_dict:
            print(f"改进: 训练={train_losses_dict['improvement']:+.4f}, 验证={val_losses_dict['improvement']:+.4f}")
        
        # 更新历史记录
        history['train_loss'].append(train_loss)
        history['train_dice'].append(train_dice)
        history['train_iou'].append(train_iou)
        history['train_improvement'].append(train_losses_dict.get('improvement', 0))
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        history['val_iou'].append(val_iou)
        history['val_improvement'].append(val_losses_dict.get('improvement', 0))
        history['learning_rate'].append(current_lr)
        
        # 保存日志
        with open(log_file, 'a', encoding='utf-8') as f:
            log_entry = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_losses': train_losses_dict,
                'train_dice': train_dice,
                'train_iou': train_iou,
                'val_loss': val_loss,
                'val_losses': val_losses_dict,
                'val_dice': val_dice,
                'val_iou': val_iou,
                'lr': current_lr,
                'train_time': train_time
            }
            f.write(f"{json.dumps(log_entry, ensure_ascii=False)}\n")
        
        # 检查是否需要保存最佳模型
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            best_epoch = epoch
            patience_counter = 0
            
            # 保存最佳模型
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'warmup_scheduler_state_dict': warmup_scheduler.state_dict() if epoch < args.warmup_epochs else None,
                'cosine_scheduler_state_dict': cosine_scheduler.state_dict() if epoch >= args.warmup_epochs else None,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_dice': val_dice,
                'best_val_dice': best_val_dice,
                'history': history,
                'args': vars(args)
            }, os.path.join(args.output_dir, 'best_refiner_model.pth'))
            print(f"✅ 保存最佳精细化模型 (平均验证Dice: {avg_val_dice:.4f})")
        else:
            patience_counter += 1
            print(f"⏳ 验证Dice未改善: {patience_counter}/{args.patience}")
            
            # 早停
            if patience_counter >= args.patience:
                print(f"🛑 早停触发: 验证Dice连续{args.patience}轮未改善")
                break
        
        # 每个epoch保存检查点
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'warmup_scheduler_state_dict': warmup_scheduler.state_dict() if epoch < args.warmup_epochs else None,
            'cosine_scheduler_state_dict': cosine_scheduler.state_dict() if epoch >= args.warmup_epochs else None,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_dice': val_dice,
            'best_val_dice': best_val_dice,
            'history': history,
            'args': vars(args)
        }, os.path.join(args.output_dir, 'latest_refiner_checkpoint.pth'))
    
    # 保存训练历史图表
    plt.figure(figsize=(20, 12))
    
    # 损失曲线
    plt.subplot(2, 4, 1)
    plt.plot(history['train_loss'], label='训练损失')
    plt.plot(history['val_loss'], label='验证损失')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('损失曲线')
    
    # 每个类别的Dice曲线
    for i, name in enumerate(class_names):
        plt.subplot(2, 4, i+2)
        train_dice_class = [dice[i] for dice in history['train_dice']]
        val_dice_class = [dice[i] for dice in history['val_dice']]
        plt.plot(train_dice_class, label=f'训练Dice')
        plt.plot(val_dice_class, label=f'验证Dice')
        plt.legend()
        plt.xlabel('Epoch')
        plt.ylabel('Dice Score')
        plt.title(f'{name} Dice曲线')
    
    # 改进曲线
    plt.subplot(2, 4, 6)
    plt.plot(history['train_improvement'], label='训练改进')
    plt.plot(history['val_improvement'], label='验证改进')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Dice改进')
    plt.title('相对基础模型的改进')
    
    # 学习率
    plt.subplot(2, 4, 7)
    plt.plot(history['learning_rate'], label='学习率')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('学习率')
    plt.yscale('log')
    plt.title('学习率调度')
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'refiner_training_history.png'), dpi=300)
    
    print(f"\n训练完成！最佳平均验证Dice: {best_val_dice:.4f} (Epoch {best_epoch+1})")
    print(f"精细化模型保存在: {args.output_dir}")

if __name__ == '__main__':
    main()