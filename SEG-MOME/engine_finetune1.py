# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import math
import sys
from typing import Iterable, Optional

import torch

from timm.data import Mixup
from timm.utils import accuracy

import util.misc as misc
import util.lr_sched as lr_sched
from nan_detector import NaNDetector

def check_tensor_values(tensor, name):
    """检查张量的数值范围"""
    if torch.isnan(tensor).any():
        print(f"{name} contains NaN values!")
    if torch.isinf(tensor).any():
        print(f"{name} contains Inf values!")
    print(f"{name} stats:")
    print(f"  Min: {tensor.min().item():.6f}")
    print(f"  Max: {tensor.max().item():.6f}")
    print(f"  Mean: {tensor.mean().item():.6f}")
    print(f"  Std: {tensor.std().item():.6f}")


def train_one_epoch(model, criterion, data_loader, optimizer, device, epoch, loss_scaler, clip_grad=None, mixup_fn=None, log_writer=None, args=None):
    # ❌ [修改] 注释掉异常检测，提高训练速度
    # torch.autograd.set_detect_anomaly(True)
    
    # ❌ [修改] 注释掉 NaN 检测器，停止刷屏
    # detector = NaNDetector(model, print_freq=20)
    
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    try:
        for batch_idx, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)  # targets 现在是 (batch_size, 11)

            # 如果需要进行归一化处理，可以在这里进行
            if hasattr(model, 'normalize_outputs') and model.normalize_outputs:
                # 使用模型中存储的均值和标准差对目标值进行标准化
                targets_normalized = (targets - model.output_mean) / torch.clamp(model.output_std, min=1e-8)
                targets_to_use = targets_normalized
            else:
                targets_to_use = targets

            outputs = model(samples)  # outputs 形状为 (batch_size, 10)
            loss = criterion(outputs, targets_to_use)  # 计算 MSE 损失
            # print(f"Loss value before item(): {loss}")  # 检查原始损失值
                
            # ❌ [修改] 注释掉检测器逻辑
            # if detector.nan_detected:
            #     print(f"警告: 在批次 {batch_idx} 的前向传播中检测到NaN!")
            #     # 可以在这里添加保存当前模型状态的代码，用于调试
            #     if args and args.output_dir:
            #         checkpoint_path = f"{args.output_dir}/model_nan_detected_epoch{epoch}_batch{batch_idx}.pth"
            #         torch.save({
            #             'model': model.state_dict(),
            #             'optimizer': optimizer.state_dict(),
            #             'epoch': epoch,
            #             'batch': batch_idx,
            #         }, checkpoint_path)
            #         print(f"保存NaN检测点到: {checkpoint_path}")
            #     break
                
            # 更新检测器步数计数
            # detector.step()
                
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                print(f"Loss is {loss_value}, stopping training")
                sys.exit(1)

            optimizer.zero_grad()
            # 添加梯度裁剪
            loss_scaler(loss, optimizer, clip_grad=clip_grad, parameters=model.parameters())
            
            # ❌ [修改] 注释掉梯度检查循环，提高速度
            # for name, param in model.named_parameters():
            #     if param.requires_grad:
            #         if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
            #             print(f"梯度出现NaN/Inf: {name}")
            #             param.grad = torch.zeros_like(param.grad)  # 替换为零梯度
            
            optimizer.step()

            # 记录指标
            metric_logger.update(loss=loss_value)
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    finally:
        # ❌ [修改] 注释掉清理代码
        # 确保无论如何都移除钩子，防止内存泄漏
        # detector.remove_hooks()
        # 在训练结束时禁用异常检测，以免影响评估阶段的性能
        # torch.autograd.set_detect_anomaly(False)
        pass

    metric_logger.synchronize_between_processes()
    print(f"Averaged stats: {metric_logger}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device):
    criterion = torch.nn.MSELoss()
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'

    # 添加收集所有预测和真实值的列表
    all_preds = []
    all_targets = []

    # switch to evaluation mode
    model.eval()

    for batch in metric_logger.log_every(data_loader, 10, header):
        images = batch[0]
        target = batch[1]
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # 处理评估过程中的归一化/反归一化
        if hasattr(model, 'normalize_outputs') and model.normalize_outputs:
            target_normalized = (target - model.output_mean) / torch.clamp(model.output_std, min=1e-8)
            target_to_use = target_normalized
        else:
            target_to_use = target

        # compute output
        output = model(images)
        loss = criterion(output, target_to_use)

        # 计算MAE并反归一化
        if hasattr(model, 'normalize_outputs') and model.normalize_outputs:
            output_denorm = output * model.output_std + model.output_mean
            # 收集所有预测和真实值用于后续计算
            all_preds.append(output_denorm.cpu())
            all_targets.append(target.cpu())
        else:
            all_preds.append(output.cpu())
            all_targets.append(target.cpu())
            
        # 仍然计算整体MAE用于实时显示
        mae = torch.mean(torch.abs(output_denorm - target))
        
        metric_logger.update(loss=loss.item())
        metric_logger.update(mae=mae.item())
        
    # 合并所有批次的预测和真实值
    all_preds = torch.cat(all_preds, dim=0)  # [num_samples, 10]
    all_targets = torch.cat(all_targets, dim=0)  # [num_samples, 10]
    
    # 计算每个指标单独的MAE
    per_feature_mae = torch.abs(all_preds - all_targets).mean(dim=0)  # [10]
    
    # 计算其他评价指标
    mse = torch.mean((all_preds - all_targets) ** 2, dim=0)
    rmse = torch.sqrt(mse)
    
    # R² 决定系数
    target_var = torch.var(all_targets, dim=0, unbiased=False)
    r_squared = 1 - mse / torch.clamp(target_var, min=1e-8)
    
    # 平均绝对百分比误差 (MAPE)
    mape = torch.mean(torch.abs((all_targets - all_preds) / torch.clamp(torch.abs(all_targets), min=1e-8)), dim=0) * 100
    
    # 打印各个指标的评价结果
    # print("\n===== 每个指标单独的评价结果 =====")
    # for i in range(per_feature_mae.shape[0]):
    #     print(f"指标 {i+1}: MAE={per_feature_mae[i]:.4f}, RMSE={rmse[i]:.4f}, R²={r_squared[i]:.4f}, MAPE={mape[i]:.2f}%")
    
    # 打印整体评价结果
    overall_mae = torch.mean(per_feature_mae).item()
    overall_rmse = torch.mean(rmse).item()
    overall_r2 = torch.mean(r_squared).item()
    overall_mape = torch.mean(mape).item()
    
    # print("\n===== 总体评价结果 =====")
    # print(f"总体 MAE: {overall_mae:.4f}")
    # print(f"总体 RMSE: {overall_rmse:.4f}")
    # print(f"总体 R²: {overall_r2:.4f}")
    # print(f"总体 MAPE: {overall_mape:.2f}%")
    
    # 原有的输出
    metric_logger.synchronize_between_processes()
    print('* mae {mae.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(mae=metric_logger.mae, losses=metric_logger.loss))

    # 在返回结果中添加各个评价指标
    results = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    results.update({
        'per_feature_mae': per_feature_mae.tolist(),
        'rmse': overall_rmse,
        'r2': overall_r2,
        'mape': overall_mape
    })
    
    return results