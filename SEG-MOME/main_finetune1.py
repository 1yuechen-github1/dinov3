import argparse
import datetime
import json
import math
import numpy as np
import os
import time
from pathlib import Path
import torch.nn as nn
import torch
import torch.backends.cudnn as cudnn
import timm

assert timm.__version__ == "0.3.2"
from timm.models.layers import trunc_normal_

import util.lr_decay as lrd
import util.misc as misc
from util.datasets import build_dataset
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from util.MultiEpochsDataLoader import MultiEpochsDataLoader
from tqdm import tqdm
import models_vit
from engine_finetune1 import train_one_epoch, evaluate

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def get_args_parser():
    parser = argparse.ArgumentParser('MAE fine-tuning for image classification', add_help=False)
    
    # 基础训练参数
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--epochs', default=120, type=int)
    parser.add_argument('--accum_iter', default=1, type=int)

    # 模型参数
    parser.add_argument('--model', default='vit_large_patch16', type=str, metavar='MODEL')
    parser.add_argument('--input_size', default=224, type=int)
    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT')
    parser.add_argument('--regression_head_type', default='multi_scale', type=str,
                        choices=['multi_scale', 'residual'],
                        help='回归头类型: multi_scale(多尺度融合,推荐) 或 residual(残差网络)')

    # 优化器参数
    parser.add_argument('--clip_grad', type=float, default=1.0, metavar='NORM') # 稍微放宽裁剪
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--lr', type=float, default=None, metavar='LR')
    parser.add_argument('--blr', type=float, default=1e-4, metavar='LR') # 基准LR提高
    parser.add_argument('--layer_decay', type=float, default=0.65)
    parser.add_argument('--min_lr', type=float, default=1e-7, metavar='LR') # 最小LR也提高
    parser.add_argument('--max_lr', type=float, default=8e-5, metavar='LR')  # 
    parser.add_argument('--warmup_epochs', type=int, default=10, metavar='N')  # 缩短warmup，让模型更快进入状态

    # 数据增强参数
    parser.add_argument('--color_jitter', type=float, default=None, metavar='PCT')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME')
    parser.add_argument('--smoothing', type=float, default=0.0)
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT')
    parser.add_argument('--remode', type=str, default='pixel')
    parser.add_argument('--recount', type=int, default=1)
    parser.add_argument('--resplit', action='store_true', default=False)

    # Mixup参数
    parser.add_argument('--mixup', type=float, default=0)
    parser.add_argument('--cutmix', type=float, default=0)
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None)
    parser.add_argument('--mixup_prob', type=float, default=1.0)
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5)
    parser.add_argument('--mixup_mode', type=str, default='batch')

    # 微调参数
    parser.add_argument('--finetune', default=r'output_dir_1k_multicenters\checkpoint-398.pth')
    parser.add_argument('--global_pool', action='store_true')
    parser.set_defaults(global_pool=True)
    parser.add_argument('--cls_token', action='store_false', dest='global_pool')

    # 数据集参数
    parser.add_argument('--data_path', default=r'./1multicenter_finetune_quant_data', type=str)
    parser.add_argument('--excel_path', default=None, type=str)  # 兼容旧参数,不再使用

    parser.add_argument('--train_excel', type=str,default=r'./data\prepared_quant_data\major_train.xlsx',
                        help='大中心8份训练数据Excel')
    parser.add_argument('--val_excel', type=str, default=r'./data\prepared_quant_data\major_val.xlsx',
                        help='大中心8份验证数据Excel')
    parser.add_argument('--internal_test_excel', type=str, default=r'./data\prepared_quant_data\major_internal_test.xlsx',
                        help='大中心2份内部测试Excel')
    parser.add_argument('--external_test_excel', type=str, default=r'./data\prepared_quant_data\minor_external_test.xlsx',
                        help='小中心外部测试Excel')
    parser.add_argument('--prospective_test_excel', type=str, default=r'./data\prepared_quant_data\prospective_test.xlsx',
                        help='前瞻性测试Excel')

    parser.add_argument('--train_split_tag', type=str, default=None,
                        help='可选split_tag,仅加载指定标记的数据')
    parser.add_argument('--val_split_tag', type=str, default=None)
    parser.add_argument('--internal_split_tag', type=str, default=None)
    parser.add_argument('--external_split_tag', type=str, default=None)
    parser.add_argument('--prospective_split_tag', type=str, default=None)

    parser.add_argument('--nb_classes', default=11, type=int)

    # 输出和设备参数
    parser.add_argument('--output_dir', default='./cv_results_multicenters')
    parser.add_argument('--log_dir', default='./cv_results_multicenters2')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--dist_eval', action='store_true', default=False)
    parser.add_argument('--num_workers', default=2, type=int)
    parser.add_argument('--pin_mem', action='store_true')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # 分布式训练参数 - 添加缺失的参数
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')  # 这是缺失的参数
    parser.add_argument('--dist_url', default='env://')

    # 交叉验证参数
    parser.add_argument('--k_folds', default=5, type=int)
    parser.add_argument('--fold_idx', default=0, type=int)
    parser.add_argument('--cross_validation', action='store_true', default=False)

    return parser

def get_lr(epoch, args):
    """针对回归任务优化的学习率调度策略"""
    if epoch < args.warmup_epochs:
        # ✅ 从 min_lr 预热到 max_lr (避免从 blr 跳跃到 max_lr)
        warmup_lr = args.min_lr + (args.max_lr - args.min_lr) * (epoch / args.warmup_epochs)
        return warmup_lr
    else:
        progress = (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)
        base_lr = args.min_lr + 0.5 * (args.max_lr - args.min_lr) * (1 + math.cos(math.pi * progress))
        
        if progress < 0.3:
            lr = base_lr
        elif progress < 0.6:
            lr = base_lr * 0.5
        elif progress < 0.8:
            lr = base_lr * 0.2
        else:
            lr = base_lr * 0.05
        
        return max(lr, args.min_lr)

def generate_detailed_results(fold_results, save_dir):
    """生成详细的评估结果和可视化"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['mathtext.fontset'] = 'stix'
    
    import pandas as pd
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    os.makedirs(save_dir, exist_ok=True)
    
    predictions = fold_results['predictions']
    targets = fold_results['targets']
    feature_names = fold_results['feature_names']
    
    # 计算每个特征的评估指标
    metrics = []
    for i in range(len(feature_names)):
        true_values = targets[:, i]
        pred_values = predictions[:, i]
        
        mae = mean_absolute_error(true_values, pred_values)
        rmse = np.sqrt(mean_squared_error(true_values, pred_values))
        r2 = r2_score(true_values, pred_values)
        
        mask = np.abs(true_values) > 1e-10
        mape = np.mean(np.abs((true_values[mask] - pred_values[mask]) / true_values[mask])) * 100 if np.sum(mask) > 0 else 0
        
        metrics.append({
            'Feature': feature_names[i],
            'MAE': mae,
            'RMSE': rmse,
            'R²': r2,
            'MAPE(%)': mape
        })
    
    # 保存详细结果
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(os.path.join(save_dir, 'detailed_results.csv'), index=False, encoding='utf-8-sig')
    
    # 创建可视化
    plt.figure(figsize=(16, 10))
    metric_names = ['MAE', 'RMSE', 'R²', 'MAPE(%)']
    colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold']
    
    for i, metric in enumerate(metric_names):
        values = metrics_df[metric].values
        plt.subplot(2, 2, i+1)
        bars = plt.bar(range(len(values)), values, color=colors[i])
        
        if metric == 'R²':
            plt.title(r'$R^2$ (决定系数)', fontsize=14)
            plt.ylabel(r'$R^2$', fontsize=12)
        else:
            plt.title(f'{metric} 各特征对比', fontsize=14)
            plt.ylabel(metric, fontsize=12)
            
        plt.xlabel('特征', fontsize=12)
        plt.xticks(range(len(values)), feature_names, rotation=45, ha='right', fontsize=10)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}' if metric != 'MAPE(%)' else f'{height:.2f}',
                    ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'performance_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 计算总体指标
    overall_mae = mean_absolute_error(targets, predictions)
    overall_rmse = np.sqrt(mean_squared_error(targets, predictions))
    r2 = r2_score(targets.flatten(), predictions.flatten())
    
    mask = np.abs(targets) > 1e-10
    overall_mape = np.mean(np.abs((targets[mask] - predictions[mask]) / targets[mask])) * 100 if np.sum(mask) > 0 else 0
    
    return {
        'mae': overall_mae,
        'rmse': overall_rmse,
        'r2': r2,
        'mape': overall_mape
    }

class HuberLoss(nn.Module):
    """Huber损失，对异常值更robust"""
    def __init__(self, delta=1.0):
        super().__init__()
        self.delta = delta
        
    def forward(self, pred, target):
        error = pred - target
        abs_error = torch.abs(error)
        
        quadratic = torch.min(abs_error, torch.full_like(abs_error, self.delta))
        linear = abs_error - quadratic
        loss = 0.5 * quadratic ** 2 + self.delta * linear
        
        return loss.mean()

def train_and_evaluate_fold(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    device = torch.device(args.device)

    # 固定随机种子
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # === 构建训练/验证数据 ===
    dataset_train = build_dataset(
        excel_path=args.train_excel,
        args=args,
        is_train=True,
        split_tag=args.train_split_tag
    )
    train_label_stats = {
        'mean': dataset_train.label_mean,
        'std': dataset_train.label_std
    }

    dataset_val = build_dataset(
        excel_path=args.val_excel,
        args=args,
        is_train=False,
        split_tag=args.val_split_tag,
        label_stats=train_label_stats
    )

    # 数据采样器
    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    # 创建数据加载器
    data_loader_train = MultiEpochsDataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = MultiEpochsDataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    # print(f"创建模型参数:")
    # print(f"  模型类型: {args.model}")
    # print(f"  输出维度: {args.nb_classes}")
    # print(f"  全局池化: {args.global_pool}")

    model = models_vit.__dict__[args.model](
        num_classes=0,
        drop_path_rate=args.drop_path,
        global_pool=args.global_pool,
        num_regression_outputs=args.nb_classes,
        normalize_outputs=True,
        regression_head_type=args.regression_head_type
    )
    print(f"模型创建完成 - 使用回归头类型: {args.regression_head_type}")

    # # 验证模型的输出维度
    # print("验证模型初始化...")
    # if hasattr(model, 'output_mean'):
    #     print(f"模型内部output_mean形状: {model.output_mean.shape}")
    # if hasattr(model, 'output_std'):
    #     print(f"模型内部output_std形状: {model.output_std.shape}")

    print("模型创建完成")
    # 加载预训练权重
    if args.finetune:
        print("Load pre-trained checkpoint from: %s" % args.finetune)
        checkpoint = torch.load(args.finetune, map_location='cpu', weights_only=False)
        checkpoint_model = checkpoint['model']
        # 仅加载encoder部分的权重
        encoder_keys = [k for k in checkpoint_model.keys() 
                       if not k.startswith(('decoder_', 'mask_token', 'decoder_blocks'))]
        checkpoint_model = {k: checkpoint_model[k] for k in encoder_keys}
        
        # 移除不匹配的head权重
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        # 插值位置嵌入并加载权重
        interpolate_pos_embed(model, checkpoint_model)
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)

    # 冻结部分层 - 只冻结前12层以保留更多表达能力
    for param in model.patch_embed.parameters():
        param.requires_grad = False
    
    for i in range(12):  # 冻结前12个Transformer块(共24层)
        for param in model.blocks[i].parameters():
            param.requires_grad = False

    # 统计参数
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100.0 * trainable / total:.1f}%)")
    
    model.to(device)
    model_without_ddp = model

    # 设置学习率
    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    # 创建优化器
    param_groups = lrd.param_groups_lrd(model_without_ddp, args.weight_decay,
        no_weight_decay_list=model_without_ddp.no_weight_decay(),
        layer_decay=args.layer_decay
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, eps=1e-5)
    loss_scaler = NativeScaler()

    # 计算目标值统计信息并设置归一化参数
    all_targets = []
    for _, targets in data_loader_train:
        all_targets.append(targets)
    all_targets = torch.cat(all_targets, dim=0)

    target_mean = all_targets.mean(dim=0)
    target_std = all_targets.std(dim=0)

    model.set_normalization_params(target_mean.to(device), target_std.to(device))
    print(f"Target normalization - Mean: {target_mean}, Std: {target_std}")

    # 损失函数
    criterion = HuberLoss(delta=1.0)
    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    # 训练循环
    print(f"Start training for {args.epochs} epochs")
    best_mae = float('inf')
    best_epoch = -1

    # 创建进度条
    pbar = tqdm(range(args.epochs), desc=f"Fold {args.fold_idx+1}", ncols=100, ascii=True)

    for epoch in pbar:
        # 设置学习率
        current_lr = get_lr(epoch, args)
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr

        if hasattr(data_loader_train.sampler, 'set_epoch'):
            data_loader_train.sampler.set_epoch(epoch)
            
        # 训练一个epoch
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, None,
            log_writer=None,
            args=args
        )
        
        # 验证
        test_stats = evaluate(data_loader_val, model, device)
        
        # 更新进度条描述
        pbar.set_postfix({
            'MAE': f'{test_stats["mae"]:.4f}',
            'Best': f'{best_mae:.4f}',
            'LR': f'{current_lr:.2e}'
        })
        
        # 只在发现更好的模型时显示详细信息
        if test_stats['mae'] < best_mae:
            best_mae = test_stats['mae']
            best_epoch = epoch
            
            # 暂停进度条显示详细信息
            pbar.clear()
            print(f"*** Epoch {epoch}: 发现更好的模型! ***")
            print(f"    MAE: {test_stats['mae']:.4f}")
            if 'rmse' in test_stats:
                print(f"    RMSE: {test_stats['rmse']:.4f}")
            if 'r2' in test_stats:
                print(f"    R²: {test_stats['r2']:.4f}")
            print(f"    学习率: {current_lr:.2e}")
            
            if args.output_dir:
                misc.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp, 
                    optimizer=optimizer, loss_scaler=loss_scaler, 
                    epoch="best"
                )
            
            # 刷新进度条
            pbar.refresh()

    # 关闭进度条
    pbar.close()

    # 训练完成后显示最终结果
    print(f"\n训练完成!")
    print(f"最佳MAE: {best_mae:.4f} (Epoch {best_epoch})")
    
    # 收集最终预测结果
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for samples, targets in data_loader_val:
            samples = samples.to(device)
            targets = targets.to(device)
            outputs = model(samples)
            
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    # === 额外评估数据集预构建 ===
    extra_eval_configs = [
        ("内部测试", args.internal_test_excel, args.internal_split_tag),
        ("外部测试", args.external_test_excel, args.external_split_tag),
        ("前瞻性测试", args.prospective_test_excel, args.prospective_split_tag),
    ]
    extra_eval_loaders = []
    for name, excel_path, split_tag in extra_eval_configs:
        if not excel_path:
            continue
        dataset_extra = build_dataset(
            excel_path=excel_path,
            args=args,
            is_train=False,
            split_tag=split_tag,
            label_stats=train_label_stats
        )
        sampler_extra = torch.utils.data.SequentialSampler(dataset_extra)
        loader_extra = MultiEpochsDataLoader(
            dataset_extra,
            sampler=sampler_extra,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False
        )
        extra_eval_loaders.append((name, loader_extra))
        print(f"✅ 加载 {name} 数据集: {len(dataset_extra)} 张")

    # === 额外评估并生成详细结果 ===
    feature_names = [
        '窦底骨高度', '黏膜厚度', '5mm处窦宽度', '10mm处窦宽度', '15mm处窦宽度',
        '5mm处骨壁厚度', '10mm处骨壁厚度', '15mm处骨壁厚度', 
        '窦底-5mm外壁线角度', '窦底-5mm内壁线角度', 'LFM角（两线交角）'
    ]
    
    extra_results = {}
    for split_name, loader in extra_eval_loaders:
        # 收集预测和真实值
        model.eval()
        preds_list = []
        targets_list = []
        with torch.no_grad():
            for samples, targets in loader:
                samples = samples.to(device)
                targets = targets.to(device)
                outputs = model(samples)
                preds_list.append(outputs.cpu().numpy())
                targets_list.append(targets.cpu().numpy())
        
        preds = np.vstack(preds_list)
        targets = np.vstack(targets_list)
        
        # 生成详细报告
        save_dir = os.path.join(args.output_dir, split_name.replace(" ", "_"))
        fold_results = {
            'predictions': preds,
            'targets': targets,
            'feature_names': feature_names
        }
        stats = generate_detailed_results(fold_results, save_dir)
        extra_results[split_name] = stats
        
        print(f"\n{split_name} 结果:")
        print(f"  MAE: {stats['mae']:.4f}")
        print(f"  RMSE: {stats['rmse']:.4f}")
        print(f"  R²: {stats['r2']:.4f}")
        print(f"  MAPE: {stats['mape']:.2f}%")
        print(f"  详细结果已保存至: {save_dir}")

    return {
        'predictions': all_preds,
        'targets': all_targets,
        'feature_names': feature_names,
        'best_mae': best_mae,
        'best_epoch': best_epoch,
        'model': model_without_ddp,
        'extra_results': extra_results
    }

def main(args):
    start_time = time.time()

    if args.cross_validation:
        raise NotImplementedError("当前配置已改为固定训练/测试划分,请勿启用 --cross_validation。")
    else:
        train_and_evaluate_fold(args)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)