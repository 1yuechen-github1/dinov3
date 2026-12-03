import os
import argparse
import numpy as np
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from models_segvit_MoME import MoMESegViT, create_mome_model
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
        pred = torch.sigmoid(pred)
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

class MoMESegmentationLoss(nn.Module):
    """MoME分割损失函数 - 支持课程学习"""
    def __init__(self, alpha=0.5, beta=0.3, gamma=0.2,
                 class_weights=(2.5, 1.0, 1.0, 1.8)):  # 强化黏膜与侧壁骨
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.dice_loss = DiceLoss(class_weights=class_weights)
        self.bce_loss  = nn.BCEWithLogitsLoss(reduction='none')

        # 分类损失 (黏膜存在性)
        self.cls_loss = FocalLoss(alpha=0.85, gamma=1.5)  # 黏膜往往是少数类

    def forward(self, pred_masks, gt_masks, pred_cls, gt_cls, expert_masks=None, curriculum_alpha=1.0):
        """
        计算损失 (支持课程学习权重)

        Args:
            pred_masks: (B, num_classes, H, W) 最终预测掩码
            gt_masks: (B, num_classes, H, W) 真实掩码
            pred_cls: (B, num_classes) 类别存在概率
            gt_cls: (B, num_classes) 类别存在真值
            expert_masks: (B, num_classes, H, W) 或 None, 专家预测掩码
            curriculum_alpha: 课程学习权重, 1.0表示专家训练，0.0表示协作训练

        Returns:
            total_loss: 总损失
            losses_dict: 包含各损失组件的字典
        """
        B, C, H, W = pred_masks.shape
        device = pred_masks.device

        # 计算最终分割掩码的损失 (协作损失)
        seg_dice_loss = self.dice_loss(pred_masks, gt_masks)

        # 计算每个像素的加权BCE损失
        seg_bce_loss = self.bce_loss(pred_masks, gt_masks)

        # 计算像素级重要性权重（对稀有类别加权）
        pos_weight = 1.0
        neg_weight = 0.1
        pixel_weights = gt_masks * (pos_weight - neg_weight) + neg_weight

        # 应用权重
        class_w = (self.dice_loss.class_weights.to(device)
                   if self.dice_loss.class_weights is not None
                   else torch.ones(C, device=device))
        class_w = class_w.view(1, C, 1, 1)
        seg_bce_loss = (seg_bce_loss * class_w * pixel_weights).mean()

        # 计算分类损失 (只对黏膜类别)
        nianmo_cls_loss = self.cls_loss(pred_cls[:, 0], gt_cls[:, 0])

        # 协作损失 = 分割损失 + 分类损失
        collaboration_loss = self.alpha * seg_dice_loss + self.beta * seg_bce_loss + self.gamma * nianmo_cls_loss

        # 专家损失 (如果提供了专家掩码)
        specialization_loss = 0.0
        if expert_masks is not None:
            expert_dice_loss = 0.0
            expert_bce_loss = 0.0

            # 计算每个专家的损失
            for c in range(C):
                expert_mask_c = expert_masks[:, c:c+1]  # (B, 1, H, W)
                gt_mask_c = gt_masks[:, c:c+1]          # (B, 1, H, W)

                # Dice损失
                expert_dice_loss += self.dice_loss(expert_mask_c, gt_mask_c)

                # BCE损失
                expert_c_bce = self.bce_loss(expert_mask_c, gt_mask_c)
                # 权重同上
                expert_c_bce = (expert_c_bce * (gt_mask_c * (pos_weight - neg_weight) + neg_weight)).mean()
                expert_bce_loss += expert_c_bce

            # 专家损失 = 专家分割损失 + 分类损失
            specialization_loss = self.alpha * expert_dice_loss + self.beta * expert_bce_loss + self.gamma * nianmo_cls_loss

        # 根据课程学习权重计算总损失
        total_loss = curriculum_alpha * specialization_loss + (1.0 - curriculum_alpha) * collaboration_loss

        # 收集所有损失组件
        losses_dict = {
            'total': total_loss.item(),
            'collaboration': collaboration_loss.item(),
            'specialization': specialization_loss.item() if expert_masks is not None else 0.0,
            'dice': seg_dice_loss.item(),
            'bce': seg_bce_loss.item(),
            'cls': nianmo_cls_loss.item()
        }

        return total_loss, losses_dict

class FocalLoss(nn.Module):
    """Focal Loss - 用于处理类不平衡"""
    def __init__(self, alpha=0.5, gamma=1.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        """
        计算二分类Focal Loss

        Args:
            pred: (B,) 预测概率
            target: (B,) 目标值 (0或1)

        Returns:
            loss: 标量损失
        """
        # 计算BCE损失
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')

        # 计算概率
        pred_prob = torch.sigmoid(pred)
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)

        # 计算alpha权重
        alpha_weight = self.alpha * target + (1 - self.alpha) * (1 - target)

        # 计算focal权重
        focal_weight = (1 - p_t) ** self.gamma

        # 应用权重
        loss = alpha_weight * focal_weight * bce_loss

        # 平均
        return loss.mean()

def train_epoch(model, dataloader, criterion, optimizer, device, epoch, total_epochs,
                use_expert_outputs=True, visualize_steps=0, stage1_ratio=0.5):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    losses_dict = {'total': 0, 'collaboration': 0, 'specialization': 0,
                   'dice': 0, 'bce': 0, 'cls': 0}

    # 计算当前课程学习的alpha值
    # 最低不小于0.3
    # 过渡点设置为总轮次的 60%
    transition_point = stage1_ratio * total_epochs
    # curriculum_alpha = max(0.5, min(1.0, 1.0 - (epoch / transition_point)))
    if epoch >= transition_point:
        curriculum_alpha = max(0.3, 1.0 - (epoch - transition_point) / (total_epochs - transition_point))
    else:
        curriculum_alpha = 1.0
    # 设置模型的课程学习alpha值
    model.set_curriculum_alpha(curriculum_alpha)

    # 记录起始时间
    start_time = time.time()

    for batch_idx, (images, masks, cls_labels, _) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{total_epochs}")):
    # for batch_idx, (images, masks, cls_labels, _),_,_,_,_,_ in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{total_epochs}")):
    # for images, masks, cls_labels, filenames, orig_images, orig_mask, orig_sizes in tqdm(dataloader,
    #                                                                                          desc="Validating"):
        # print(len(data), type(data))
        # print(data)
        # break
        images = images.to(device)
        masks = masks.to(device)
        cls_labels = cls_labels.to(device)

        optimizer.zero_grad()

        # 前向传播
        if use_expert_outputs:
            pred_masks, pred_cls, intermediates = model(images, return_intermediates=True)
            expert_masks = intermediates['expert_masks']
        else:
            pred_masks, pred_cls = model(images)
            expert_masks = None

        # 计算损失
        loss, batch_losses = criterion(pred_masks, masks, pred_cls, cls_labels, expert_masks, curriculum_alpha)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 累加损失
        total_loss += loss.item()
        for k, v in batch_losses.items():
            losses_dict[k] += v

        # 可选：可视化训练过程
        if visualize_steps > 0 and (batch_idx + 1) % visualize_steps == 0:
            visualize_training(images, masks, pred_masks, pred_cls, expert_masks=expert_masks)

    # 计算平均损失
    num_batches = len(dataloader)
    total_loss /= num_batches
    for k in losses_dict:
        losses_dict[k] /= num_batches

    # 计算训练时间
    train_time = time.time() - start_time

    return total_loss, losses_dict, curriculum_alpha, train_time

def validate(model, dataloader, criterion, device, epoch, use_expert_outputs=True):
    """验证模型"""
    model.eval()
    total_loss = 0
    losses_dict = {'total': 0, 'collaboration': 0, 'specialization': 0,
                   'dice': 0, 'bce': 0, 'cls': 0}

    # 修改：为每个类别单独记录Dice分数
    all_dice_scores = [[] for _ in range(4)]  # 4个类别

    with torch.no_grad():
        for images, masks, cls_labels, _ in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            masks = masks.to(device)
            cls_labels = cls_labels.to(device)

            # 前向传播
            if use_expert_outputs:
                pred_masks, pred_cls, intermediates = model(images, return_intermediates=True)
                expert_masks = intermediates['expert_masks']
            else:
                pred_masks, pred_cls = model(images)
                expert_masks = None

            # 计算损失
            loss, batch_losses = criterion(pred_masks, masks, pred_cls, cls_labels, expert_masks, curriculum_alpha=0.0)

            # 累加损失
            total_loss += loss.item()
            for k, v in batch_losses.items():
                losses_dict[k] += v

            # 计算每个类别的Dice系数
            pred_binary = (torch.sigmoid(pred_masks) > 0.5).float()
            for i in range(pred_binary.size(0)):  # 遍历batch
                for c in range(pred_binary.size(1)):  # 遍历类别
                    # 只在存在真值的样本上计算Dice
                    if masks[i, c].sum() > 0:
                        dice = calc_dice(pred_binary[i, c], masks[i, c])
                        all_dice_scores[c].append(dice.item())

    # 计算平均损失和Dice
    num_batches = len(dataloader)
    total_loss /= num_batches
    for k in losses_dict:
        losses_dict[k] /= num_batches

    # 修改：计算每个类别的平均Dice和总体平均Dice
    mean_dice_per_class = [np.mean(scores) if scores else 0.0 for scores in all_dice_scores]
    mean_dice_total = np.mean([d for d in mean_dice_per_class if d > 0])  # 计算有意义类别的平均值

    return total_loss, losses_dict, mean_dice_total, mean_dice_per_class

def calc_dice(pred, target, smooth=1e-6):
    """计算Dice系数"""
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice

def visualize_training(images, masks, pred_masks, pred_cls, expert_masks=None, max_samples=2):
    """可视化训练过程中的图像、掩码、预测"""
    batch_size = min(max_samples, images.size(0))
    num_classes = masks.size(1)

    with torch.no_grad():
        # 将tensors转换为numpy
        images_np = images.detach().cpu()
        masks_np = masks.detach().cpu().numpy()
        pred_masks_np = torch.sigmoid(pred_masks).detach().cpu().numpy()
        pred_binary = (pred_masks_np > 0.5).astype(np.float32)

        # 如果有专家掩码
        if expert_masks is not None:
            expert_masks_np = torch.sigmoid(expert_masks).detach().cpu().numpy()
            expert_binary = (expert_masks_np > 0.5).astype(np.float32)

        # 反归一化图像
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        images_np = images_np * std + mean
        images_np = torch.clamp(images_np, 0, 1)

        # 为每个样本创建可视化
        for b in range(batch_size):
            if expert_masks is not None:
                fig, axes = plt.subplots(3, num_classes + 1, figsize=(4 * (num_classes + 1), 10))
            else:
                fig, axes = plt.subplots(2, num_classes + 1, figsize=(4 * (num_classes + 1), 6))

            # 显示原图
            image_np = images_np[b].permute(1, 2, 0).numpy()
            axes[0, 0].imshow(image_np)
            axes[0, 0].set_title('Input Image')
            axes[0, 0].axis('off')

            # 每个类别显示真实掩码和预测掩码
            class_names = ['Nianmo', 'Shanghedou', 'Doudigu', 'Cebigu']
            for c in range(num_classes):
                # 真实掩码
                axes[0, c+1].imshow(masks_np[b, c], cmap='gray', vmin=0, vmax=1)
                axes[0, c+1].set_title(f'{class_names[c]} GT')
                axes[0, c+1].axis('off')

                # 预测掩码
                axes[1, c+1].imshow(pred_binary[b, c], cmap='gray', vmin=0, vmax=1)
                axes[1, c+1].set_title(f'{class_names[c]} Pred')
                axes[1, c+1].axis('off')

                # 专家掩码 (如果有)
                if expert_masks is not None:
                    axes[2, c+1].imshow(expert_binary[b, c], cmap='gray', vmin=0, vmax=1)
                    axes[2, c+1].set_title(f'{class_names[c]} Expert')
                    axes[2, c+1].axis('off')

            # 填充空白位置
            if expert_masks is not None:
                axes[1, 0].imshow(np.zeros_like(masks_np[b, 0]), cmap='gray')
                axes[1, 0].set_title('Predictions')
                axes[1, 0].axis('off')

                axes[2, 0].imshow(np.zeros_like(masks_np[b, 0]), cmap='gray')
                axes[2, 0].set_title('Expert Masks')
                axes[2, 0].axis('off')
            else:
                axes[1, 0].imshow(np.zeros_like(masks_np[b, 0]), cmap='gray')
                axes[1, 0].set_title('Predictions')
                axes[1, 0].axis('off')

            plt.tight_layout()
            plt.show()

def main():
    parser = argparse.ArgumentParser(description="Train MoME-SegViT model")
    parser.add_argument('--data_dir', type=str, default=r'/home/yongkang/CY-SPACE/code/Dinov3/dataset/finetune/Segmentation/json', help='数据目录')
    parser.add_argument('--mae_model', type=str, default='', help='MAE预训练模型路径')
    parser.add_argument('--output_dir', type=str, default='/home/yongkang/CY-SPACE/code/Dinov3/output/vitl16-2026-11-28/seg-mome', help='输出目录')
    parser.add_argument('--batch_size', type=int, default=1, help='批大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='权重衰减')
    parser.add_argument('--warmup_epochs', type=int, default=10, help='预热轮数')
    parser.add_argument('--patience', type=int, default=15, help='早停耐心值')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='设备')
    parser.add_argument('--img_size', type=int, default=224, help='图像大小')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--visualize_steps', type=int, default=0, help='每多少步可视化一次训练, 0表示不可视化')
    parser.add_argument('--expert_outputs', action='store_true', default=True, help='是否使用专家输出进行训练')
    parser.add_argument('--stage1_ratio', type=float, default=0.9, help='第一阶段训练的轮数比例')
    parser.add_argument('--finetune_lr_ratio', type=float, default=0.1, help='第二阶段学习率相对于初始学习率的比例')
    parser.add_argument('--resume', type=str, default='', help='断点文件路径；默认优先 latest_checkpoint.pth，其次 stage1_best_model.pth')

    # K-Fold参数
    parser.add_argument('--use_kfold', default=True,action='store_true', help='是否使用K-Fold交叉验证')
    parser.add_argument('--fold_id', type=int, nargs='*', default=[1], help='K-Fold ID (0-4)，可指定多个如 --fold_id 1 2 3 4，不指定则训练所有fold')
    # parser.add_argument('--split_file', type=str, default='./seg_data_big_centers/seg_data_big_centers_splits.json',
    #                    help='数据划分元数据文件路径')

    args = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    # 确定要训练的fold列表
    if args.use_kfold:
        if args.fold_id is not None and len(args.fold_id) > 0:
            fold_ids = args.fold_id  # 使用用户指定的fold列表
        else:
            fold_ids = list(range(5))  # 训练所有5折
        print(f"K-Fold训练模式: {fold_ids}")
    else:
        fold_ids = [None]  # 使用merged_splits
        print("标准训练模式: 使用merged_splits")

    # 遍历每个fold进行训练
    for fold_id in fold_ids:
        if fold_id is not None:
            print(f"\n{'='*60}")
            print(f"开始训练 Fold {fold_id}")
            print(f"{'='*60}\n")
            fold_output_dir = f"{args.output_dir}_fold{fold_id}"
        else:
            fold_output_dir = args.output_dir

        # 创建输出目录
        os.makedirs(fold_output_dir, exist_ok=True)

        # 创建数据集
        if args.use_kfold:
            # K-Fold模式：所有split都从同一个根目录加载，用元数据过滤
            train_dataset = build_segmentation_dataset(
                data_dir=args.data_dir + "/train",  # ./seg_data_big_centers (根目录)
                is_train=True,
                img_size=args.img_size,
                # split_file=args.split_file ,
                fold_id=fold_id,
                split='train'
            )

            val_dataset = build_segmentation_dataset(
                data_dir=args.data_dir + "/val",  # ./seg_data_big_centers (根目录)
                is_train=False,
                img_size=args.img_size,
                # split_file=args.split_file ,
                fold_id=fold_id,
                split='val'
            )

            # test_dataset = build_segmentation_dataset(
            #     data_dir=args.data_dir+'test',  # ./seg_data_big_centers (根目录)
            #     is_train=False,
            #     img_size=args.img_size,
            #     # split_file=args.split_file,
            #     fold_id=fold_id,
            #     split='test'
            # )

        # else:
        #     # 标准模式：同样从根目录加载，用merged_splits过滤
        #     train_dataset = build_segmentation_dataset(
        #         data_dir=args.data_dir,  # ./seg_data_big_centers (根目录)
        #         is_train=True,
        #         img_size=args.img_size,
        #         split_file=args.split_file,
        #         fold_id=None,
        #         split='train'
        #     )
        #
        #     val_dataset = build_segmentation_dataset(
        #         data_dir=args.data_dir,  # ./seg_data_big_centers (根目录)
        #         is_train=False,
        #         img_size=args.img_size,
        #         split_file=args.split_file,
        #         fold_id=None,
        #         split='val'
        #     )
        #
        #     test_dataset = build_segmentation_dataset(
        #         data_dir=args.data_dir,  # ./seg_data_big_centers (根目录)
        #         is_train=False,
        #         img_size=args.img_size,
        #         split_file=args.split_file,
        #         fold_id=None,
        #         split='test'
        #     )
        #
        print(f"数据集大小 - Train: {len(train_dataset)}, Val: {len(val_dataset)}")

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )

        # test_loader = DataLoader(
        #     test_dataset,
        #     batch_size=args.batch_size,
        #     shuffle=False,
        #     num_workers=4,
        #     pin_memory=True
        # )

        # 创建模型
        model = create_mome_model(base_model_path=args.mae_model, device=args.device)

        # 损失函数
        criterion = MoMESegmentationLoss(alpha=0.5, beta=0.3, gamma=0.2)

        # 计算两个阶段的轮数
        stage1_epochs = int(args.epochs * args.stage1_ratio)
        stage2_epochs = args.epochs - stage1_epochs
        print(f"两阶段训练设置: 第一阶段{stage1_epochs}轮 (冻结编码器), 第二阶段{stage2_epochs}轮 (微调编码器)")

        # 训练指标记录
        history = {
            'train_loss': [],
            'train_dice': [],
            'train_cls': [],
            'val_loss': [],
            'val_dice': [],
            'curriculum_alpha': [],
            'learning_rate': [],
            'stage': []  # 记录当前训练阶段
        }

        # 早停
        best_val_dice = 0
        best_epoch = 0
        patience_counter = 0
        resume_path = args.resume or os.path.join(fold_output_dir, 'latest_checkpoint.pth')
        if not args.resume and not os.path.isfile(resume_path):
            resume_path = os.path.join(fold_output_dir, 'stage1_best_model.pth')
        if args.resume and not os.path.isfile(resume_path):
            raise FileNotFoundError(f'指定的恢复文件不存在: {resume_path}')
        resume_state = None
        if os.path.isfile(resume_path):
            resume_state = torch.load(resume_path, map_location='cpu', weights_only=False)
            if resume_state.get('fold_id') != fold_id:
                raise ValueError(f"断点 fold_id={resume_state.get('fold_id')} 与当前 fold_id={fold_id} 不一致")
            print(f'从断点恢复: {resume_path}')
            model.load_state_dict(resume_state['model_state_dict'])
            history = resume_state.get('history', history)
            best_val_dice = resume_state.get('best_val_dice', 0.0)
            best_epoch = resume_state.get('best_epoch', resume_state.get('epoch', 0))
            patience_counter = resume_state.get('patience_counter', 0)

        # 第一阶段：冻结编码器训练
        print(f"\n=== 第一阶段训练开始 (冻结编码器) ===")
        model.freeze_encoder()

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=min(args.warmup_epochs, stage1_epochs)
        )

        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, stage1_epochs - min(args.warmup_epochs, stage1_epochs)),
            eta_min=args.lr * args.finetune_lr_ratio
        )
        start_stage = resume_state.get('stage', 1) if resume_state else 1
        start_epoch = resume_state.get('epoch', -1) + 1 if resume_state and start_stage == 1 else 0
        if resume_state and start_stage == 1:
            optimizer.load_state_dict(resume_state['optimizer_state_dict'])
            if resume_state.get('scheduler_state_dict'):
                (warmup_scheduler if resume_state.get('scheduler_name') == 'warmup' else cosine_scheduler).load_state_dict(resume_state['scheduler_state_dict'])
            else:
                # Legacy best checkpoints contain the post-step optimizer LR,
                # but no scheduler state. Reconstruct scheduler counters using
                # the unchanged original training schedule.
                completed = start_epoch
                warmup_steps = min(completed, min(args.warmup_epochs, stage1_epochs))
                cosine_steps = max(0, completed - min(args.warmup_epochs, stage1_epochs))
                for scheduler_obj, steps in ((warmup_scheduler, warmup_steps), (cosine_scheduler, cosine_steps)):
                    scheduler_obj.last_epoch = steps
                    scheduler_obj._step_count = steps + 1
                    scheduler_obj._last_lr = [group['lr'] for group in optimizer.param_groups]
                print('旧最佳模型无scheduler状态：按原训练参数重建学习率进度；请保持epochs、warmup_epochs、stage1_ratio不变。')

        # 第一阶段训练循环
        stage1_range = range(start_epoch, stage1_epochs) if start_stage == 1 else range(0, 0)
        class_names = ['黏膜', '上颌窦', '窦底骨', '侧壁骨']
        for epoch in stage1_range:
            print(f"第一阶段 Epoch {epoch+1}/{stage1_epochs}")

            train_loss, train_losses_dict, curriculum_alpha, train_time = train_epoch(
                model, train_loader, criterion, optimizer, args.device,
                epoch, args.epochs, args.expert_outputs, args.visualize_steps, args.stage1_ratio
            )

            val_loss, val_losses_dict, val_dice, val_dice_per_class = validate(
                model, val_loader, criterion, args.device, epoch, args.expert_outputs
            )

            current_lr = optimizer.param_groups[0]['lr']
            class_names = ['黏膜', '上颌窦', '窦底骨', '侧壁骨']
            dice_info = " | ".join([f"{class_names[i]}: {val_dice_per_class[i]:.3f}" for i in range(len(class_names))])

            if epoch < min(args.warmup_epochs, stage1_epochs):
                warmup_scheduler.step()
                print(f"[预热] 训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}, 验证Dice: {val_dice:.4f}, 学习率: {current_lr:.2e}, Alpha: {curriculum_alpha:.2f}")
                print(f"       各类别Dice: {dice_info}")
            else:
                cosine_scheduler.step()
                print(f"训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}, 验证Dice: {val_dice:.4f}, 学习率: {current_lr:.2e}, Alpha: {curriculum_alpha:.2f}")
                print(f"各类别Dice: {dice_info}")

            history['train_loss'].append(train_loss)
            history['train_dice'].append(train_losses_dict['dice'])
            history['train_cls'].append(train_losses_dict['cls'])
            history['val_loss'].append(val_loss)
            history['val_dice'].append(val_dice)
            history['curriculum_alpha'].append(curriculum_alpha)
            history['learning_rate'].append(current_lr)
            history['stage'].append(1)

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                best_epoch = epoch
                patience_counter = 0

                torch.save({
                    'stage': 1,
                    'epoch': epoch,
                    'fold_id': fold_id,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_dice': val_dice,
                    'val_dice_per_class': val_dice_per_class,
                    'best_val_dice': best_val_dice,
                    'history': history,
                }, os.path.join(fold_output_dir, 'stage1_best_model.pth'))
                print(f"保存第一阶段最佳模型 (Val Dice: {val_dice:.4f})")
            else:
                patience_counter += 1

            torch.save({
                'stage': 1, 'epoch': epoch, 'fold_id': fold_id,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': (warmup_scheduler if epoch < min(args.warmup_epochs, stage1_epochs) else cosine_scheduler).state_dict(),
                'scheduler_name': 'warmup' if epoch < min(args.warmup_epochs, stage1_epochs) else 'cosine',
                'best_val_dice': best_val_dice, 'best_epoch': best_epoch,
                'patience_counter': patience_counter, 'history': history,
            }, os.path.join(fold_output_dir, 'latest_checkpoint.pth'))

        print(f"第一阶段训练完成，最佳验证Dice: {best_val_dice:.4f}")

        # 第二阶段：解冻编码器微调
        if stage2_epochs > 0:
            print(f"\n=== 第二阶段训练开始 (微调编码器) ===")

            torch.cuda.empty_cache()

            stage2_batch_size = max(1, args.batch_size // 2)
            print(f"第二阶段批大小调整: {args.batch_size} -> {stage2_batch_size}")

            train_loader_stage2 = DataLoader(
                train_dataset,
                batch_size=stage2_batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=True,
                drop_last=True
            )

            val_loader_stage2 = DataLoader(
                val_dataset,
                batch_size=stage2_batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=True
            )

            model.unfreeze_encoder()
            patience_counter = 0

            finetune_lr = args.lr * args.finetune_lr_ratio
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=finetune_lr,
                weight_decay=args.weight_decay
            )

            finetune_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=stage2_epochs,
                eta_min=finetune_lr * 0.01
            )

            stage2_start_epoch = 0
            if resume_state and resume_state.get('stage') == 2:
                model.load_state_dict(resume_state['model_state_dict'])
                optimizer.load_state_dict(resume_state['optimizer_state_dict'])
                if resume_state.get('scheduler_state_dict'):
                    finetune_scheduler.load_state_dict(resume_state['scheduler_state_dict'])
                stage2_start_epoch = resume_state.get('epoch', stage1_epochs - 1) - stage1_epochs + 1
                patience_counter = resume_state.get('patience_counter', 0)

            print(f"第二阶段初始学习率: {finetune_lr:.2e}")

            for epoch in range(stage2_start_epoch, stage2_epochs):
                global_epoch = stage1_epochs + epoch
                print(f"第二阶段 Epoch {epoch+1}/{stage2_epochs} (Global: {global_epoch+1}/{args.epochs})")

                train_loss, train_losses_dict, curriculum_alpha, train_time = train_epoch(
                    model, train_loader_stage2, criterion, optimizer, args.device,
                    global_epoch, args.epochs, args.expert_outputs, args.visualize_steps, args.stage1_ratio
                )

                val_loss, val_losses_dict, val_dice, val_dice_per_class = validate(
                    model, val_loader_stage2, criterion, args.device, global_epoch, args.expert_outputs
                )

                finetune_scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
                dice_info = " | ".join([f"{class_names[i]}: {val_dice_per_class[i]:.3f}" for i in range(len(class_names))])
                print(f"[微调] 训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}, 验证Dice: {val_dice:.4f}, 学习率: {current_lr:.2e}, Alpha: {curriculum_alpha:.2f}")
                print(f"      各类别Dice: {dice_info}")

                history['train_loss'].append(train_loss)
                history['train_dice'].append(train_losses_dict['dice'])
                history['train_cls'].append(train_losses_dict['cls'])
                history['val_loss'].append(val_loss)
                history['val_dice'].append(val_dice)
                history['curriculum_alpha'].append(curriculum_alpha)
                history['learning_rate'].append(current_lr)
                history['stage'].append(2)

                if val_dice > best_val_dice:
                    best_val_dice = val_dice
                    best_epoch = global_epoch
                    patience_counter = 0

                    torch.save({
                        'stage': 2,
                        'epoch': global_epoch,
                        'fold_id': fold_id,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_dice': val_dice,
                        'val_dice_per_class': val_dice_per_class,
                        'best_val_dice': best_val_dice,
                        'history': history,
                    }, os.path.join(fold_output_dir, 'best_model.pth'))
                    print(f"保存第二阶段最佳模型 (Val Dice: {val_dice:.4f})")
                else:
                    patience_counter += 1
                    print(f"验证Dice未改善: {patience_counter}/{args.patience}")

                    if patience_counter >= args.patience:
                        print(f"早停触发: 验证Dice连续{args.patience}轮未改善")
                        break

                torch.save({
                    'stage': 2, 'epoch': global_epoch, 'fold_id': fold_id,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': finetune_scheduler.state_dict(),
                    'scheduler_name': 'finetune',
                    'best_val_dice': best_val_dice, 'best_epoch': best_epoch,
                    'patience_counter': patience_counter, 'history': history,
                }, os.path.join(fold_output_dir, 'latest_checkpoint.pth'))

                if current_lr < 1e-8:
                    print(f"学习率过小 ({current_lr:.2e})，停止训练")
                    break

        # 在固定test集上评估
        print(f"\n=== 在固定测试集上评估 Fold {fold_id if fold_id is not None else 'merged'} ===")
        # test_loss, test_losses_dict, test_dice, test_dice_per_class = validate(
        #     model, test_loader, criterion, args.device, 0, args.expert_outputs
        # )
        # test_dice_info = " | ".join([f"{class_names[i]}: {test_dice_per_class[i]:.3f}" for i in range(len(class_names))])
        # print(f"测试损失: {test_loss:.4f}, 测试Dice: {test_dice:.4f}")
        # print(f"各类别Dice: {test_dice_info}")
        #
        # # 保存测试结果
        # test_results = {
        #     'fold_id': fold_id,
        #     'test_dice': test_dice,
        #     'test_dice_per_class': test_dice_per_class,
        #     'test_loss': test_loss
        # }
        # with open(os.path.join(fold_output_dir, 'test_results.json'), 'w', encoding='utf-8') as f:
        #     json.dump(test_results, f, indent=2, ensure_ascii=False)

        # 保存训练历史图表
        plt.figure(figsize=(20, 12))

        plt.subplot(2, 3, 1)
        plt.plot(history['train_loss'], label='Train Loss')
        plt.plot(history['val_loss'], label='Val Loss')
        if stage1_epochs < len(history['train_loss']):
            plt.axvline(x=stage1_epochs-0.5, color='red', linestyle='--', alpha=0.7, label='Stage Transition')
        plt.legend()
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Loss History')

        plt.subplot(2, 3, 2)
        plt.plot(history['train_dice'], label='Train Dice Loss')
        plt.plot(history['val_dice'], label='Val Dice Score')
        if stage1_epochs < len(history['train_dice']):
            plt.axvline(x=stage1_epochs-0.5, color='red', linestyle='--', alpha=0.7, label='Stage Transition')
        plt.legend()
        plt.xlabel('Epoch')
        plt.ylabel('Dice')
        plt.title('Dice History')

        plt.subplot(2, 3, 3)
        plt.plot(history['curriculum_alpha'], label='Curriculum Alpha')
        if stage1_epochs < len(history['curriculum_alpha']):
            plt.axvline(x=stage1_epochs-0.5, color='red', linestyle='--', alpha=0.7, label='Stage Transition')
        plt.legend()
        plt.xlabel('Epoch')
        plt.ylabel('Alpha')
        plt.title('Curriculum Learning Weight')

        plt.subplot(2, 3, 4)
        plt.plot(history['learning_rate'], label='Learning Rate')
        if stage1_epochs < len(history['learning_rate']):
            plt.axvline(x=stage1_epochs-0.5, color='red', linestyle='--', alpha=0.7, label='Stage Transition')
        plt.legend()
        plt.xlabel('Epoch')
        plt.ylabel('LR')
        plt.yscale('log')
        plt.title('Learning Rate Schedule')

        plt.subplot(2, 3, 5)
        stage_colors = ['blue' if s == 1 else 'orange' for s in history['stage']]
        plt.scatter(range(len(history['stage'])), history['stage'], c=stage_colors, alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Stage')
        plt.title('Training Stage')
        plt.yticks([1, 2], ['Stage 1\n(Frozen)', 'Stage 2\n(Finetune)'])

        plt.subplot(2, 3, 6)
        plt.plot(history['val_dice'], 'g-', linewidth=2, label='Val Dice')
        plt.scatter([best_epoch], [best_val_dice], color='red', s=100, zorder=5, label=f'Best: {best_val_dice:.4f}')
        if stage1_epochs < len(history['val_dice']):
            plt.axvline(x=stage1_epochs-0.5, color='red', linestyle='--', alpha=0.7, label='Stage Transition')
        plt.legend()
        plt.xlabel('Epoch')
        plt.ylabel('Val Dice')
        plt.title('Validation Dice Score')

        plt.tight_layout()
        plt.savefig(os.path.join(fold_output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print(f"\nFold {fold_id if fold_id is not None else 'merged'} 训练完成！")
        print(f"最佳验证Dice: {best_val_dice:.4f} (Epoch {best_epoch+1})")
        # print(f"测试Dice: {test_dice:.4f}")
        print(f"模型保存在: {fold_output_dir}\n")

if __name__ == '__main__':
    main()
