# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import json
import math
import sys
from typing import Iterable, Optional

import cv2
import torchvision
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
# from pytorch_grad_cam import GradCAM
# from pytorch_grad_cam.utils.image import show_cam_on_image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
import torch
import numpy as np
from timm.data import Mixup
from timm.utils import accuracy
import PIL.Image
from PIL import Image
from torchcam.utils import overlay_mask
from torchvision.transforms.functional import to_pil_image

import util.misc as misc
import util.lr_sched as lr_sched
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torchvision.transforms as transforms
# from torchcam.utils import overlay_mask



# -----------------------------------------------
# 用做评估模型
#
# -----------------------------------------------


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    mixup_fn: Optional[Mixup] = None, log_writer=None,
                    args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        with torch.cuda.amp.autocast():
            outputs = model(samples)
            loss = criterion(outputs, targets)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

import os


@torch.no_grad()
def evaluate(data_loader, model, device):
    criterion = torch.nn.CrossEntropyLoss()

    output_dir = "./finetune_dir/opt/"
    os.makedirs(output_dir, exist_ok=True)

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()
    predictions = []  # 存储模型预测结果的概率值
    targets = []
    outputs=[]
    res_preds=[]
    for batch in metric_logger.log_every(data_loader, 10, header):
        images = batch[0]
        target = batch[-1]
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # compute output
        with torch.cuda.amp.autocast():
            output = model(images)
            loss = criterion(output, target)

            # 计算概率值并添加到 predictions 中
            probabilities = torch.softmax(output, dim=1)
            predictions.extend(probabilities.cpu().numpy()[:, 1])  # 仅存储正类的概率值
            targets.extend(target.cpu().numpy())
            outputs.extend(images.cpu().numpy())

        acc1, acc5 = accuracy(output, target, topk=(1, 2))

        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))

    # 计算混淆矩阵和其他指标
    confusion_mat = confusion_matrix(targets, np.round(predictions))  # 使用四舍五入处理预测结果
    print(confusion_mat)
    tp = confusion_mat[1, 1]  # True Positives
    fp = confusion_mat[0, 1]  # False Positives
    tn = confusion_mat[0, 0]  # True Negatives
    fn = confusion_mat[1, 0]  # False Negatives

    with open(os.path.join(output_dir, "res.txt"), "w") as f:
        f.write(f"tp: {tp}\n")
        f.write(f"fp: {fp}\n")
        f.write(f"tn: {tn}\n")
        f.write(f"fn: {fn}\n")

    # print("结果已写入到 res.txt 文件中。")

    # 计算 F1 Score
    f1 = f1_score(targets, np.round(predictions))

    precision = tp / (tp + fp) if (tp + fp) != 0 else 0
    recall = tp / (tp + fn) if (tp + fn) != 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0  # 计算 Sensitivity

    metrics = {
         "Recall": recall,
         "Precision": precision,
         "Sensitivity": sensitivity,
         "Specificity": specificity,
         "F1 Score": f1
    }

    # 将字典序列化为 JSON 字符串
    json_str = json.dumps(metrics)  # indent=4 使得 JSON 格式更易读
    # 将 JSON 字符串写入文件
    with open(os.path.join(output_dir, "metrics.txt"), 'a') as file:
        file.write(json_str + "\n")

    # 计算 Precision-Recall 曲线
    precision, recall, thresholds = precision_recall_curve(targets, predictions)

    # 计算平均精确率和宏平均精确率
    average_precision = average_precision_score(targets, predictions)
    macro_average_precision = np.mean(average_precision)

    # 写入 Precision、Recall、F1 Score 和阈值到文件
    with open(os.path.join(output_dir, "resprt.txt"), 'w+') as file:
        file.write("pre                           	recall                        	f1                            	thre\n")
        for i in range(len(thresholds)):
            f1 = f1_score(targets, predictions >= thresholds[i])
            file.write('{:<30}\t{:<30}\t{:<30}\t{:<30}\n'.format(str(precision[i]), str(recall[i]), str(f1),
                                                                 str(thresholds[i])))

    # 计算分类报告
    classfication_rep = classification_report(targets, np.round(predictions), digits=4)

    # 写入到文件
    with open(os.path.join(output_dir, "repo.txt"), 'w') as classfication_rep_txt:
        classfication_rep_txt.write(classfication_rep)

        # 绘制 ROC 曲线
        fpr, tpr, _ = roc_curve(targets, predictions)
        roc_auc = auc(fpr, tpr)

        plt.figure()
        lw = 2
        plt.plot(fpr, tpr, color='cornflowerblue', lw=lw, label='ROC curve (area = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC curve')
        plt.legend(loc="lower right")

        # 保存 ROC 曲线图像到指定路径
        plt.savefig(os.path.join(output_dir, "roc.png"))

        # 绘制 Precision-Recall 曲线
        plt.clf()
        plt.figure("P-R Curve")
        plt.title('Precision/Recall Curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.plot(recall, precision, label='PR curve (area = {0:0.3f})'.format(average_precision))
        plt.legend(loc='best')
        plt.savefig(os.path.join(output_dir, "pr_curve.png"))

        # 创建热力图
        # 定义标签
        labels = ["0", "1"]
        plt.figure(figsize=(8, 6))
        sns.set(font_scale=1.2)  # 设置字体大小
        sns.heatmap(confusion_mat, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.title("Confusion Matrix")

        # 保存混淆矩阵图像到指定路径
        plt.savefig(os.path.join(output_dir, "cm.jpg"))

        # 模型在验证集上的预测结果predictions
        res_preds.extend(predictions)
        res_preds2 = pd.DataFrame(res_preds)
        resppath = os.path.join(output_dir, "resps.txt")
        res_preds2.to_csv(resppath, header=None, sep=' ', index=False)

        # 返回指标结果
        return {k: meter.global_avg for k, meter in metric_logger.meters.items()}




# 接下来，我们需要定义一个函数来将 ViT 的输出层从三维张量转换为二维张量，以便 Grad-CAM 能够处理
def reshape_transform(tensor, height=14, width=14):
    # 去掉cls token
    result = tensor[:, 1:, :].reshape(tensor.size(0),
    height, width, tensor.size(2))

    # 将通道维度放到第一个位置
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def gt_cam(model,target_layers,inputs_tensor,img):
    # 判断是否使用 GPU 加速
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        model = model.cuda()

    # 创建 GradCAM 对象
    cam = GradCAM(model=model,
                  target_layers=[model.blocks[-1].norm1],
                  # 这里的target_layer要看模型情况，
                  # 比如还有可能是：target_layers = [model.blocks[-1].ffn.norm]
                  use_cuda=use_cuda,
                  reshape_transform=reshape_transform)
    grayscale_cam = cam(input_tensor=inputs_tensor)
    grayscale_cam = grayscale_cam[0,:]
    visualization = show_cam_on_image(img,grayscale_cam,use_rgb=True)
    # cv2.imwrite('../gt_camm/'+tname+'_'+f'{label}'+'_'+ f'{flag}.png',cv2.cvtColor(visualization,cv2.COLOR_BGR2RGB))
    return visualization


def grad_cam(model, input, target, layer_name):
    # 设置模型为评估模式
    model.eval()

    # 获取目标层的特征图和梯度
    features, grads = None, None
    for name, module in model.named_modules():
        if name == layer_name:
            features = module.features
            grads = module.grads
            break

    # 前向传播
    output = model(input)
    loss = torch.nn.CrossEntropyLoss()(output, target)
    loss.backward()

    # 计算梯度权重
    weights = torch.mean(grads, dim=(2, 3))
    weights = torch.relu(weights)

    # 计算特征图加权和
    cam = torch.sum(weights[:, :, None, None] * features, dim=1)
    cam = torch.relu(cam)

    # 归一化
    cam = cam - torch.min(cam)
    cam = cam / torch.max(cam)

    return cam

def get_last_conv(m):
    """
    Get the last conv layer in an Module.
    """
    convs = filter(lambda k: isinstance(k, torch.nn.Conv2d), m.modules())
    return list(convs)[-1]


def gt_vis(data_loader, model, device):
    # switch to evaluation mode
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'
    model.eval()
    predictions = []  # 存储模型预测结果的概率值
    targets = []
    outputs = []
    res_preds = []
    for batch in metric_logger.log_every(data_loader, 10, header):
        images = batch[0]
        target = batch[-1]
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # 进行模型预测
        output = model(images)
        prediction = output.argmax(1)

        # 记录预测结果和真实标签
        predictions.extend(prediction.cpu().numpy())
        targets.extend(target.cpu().numpy())
        outputs.extend(output.detach().cpu().numpy())  # 修改这里

        # 判断TP TN FN FP 并保存图片
        for w in range(len(target)):
            true_label = target[w].item()
            pred_label = prediction[w].item()
            origin_img = images[w].permute(1, 2, 0).cpu().numpy()  # 转换为 numpy 数组
            origin_img = (origin_img * 255).astype(np.uint8)  # 转换为 uint8 类型
            if true_label == 1:
                if true_label == pred_label:
                    cv2.imwrite(
                        f"./finetune_dir/visual/TP/original_batch_{w}_NO_true.png",
                        cv2.cvtColor(origin_img, cv2.COLOR_RGB2BGR)
                    )
                else:
                    cv2.imwrite(
                        f"./finetune_dir/visual/TN/original_batch_{w}_NO.png",
                        cv2.cvtColor(origin_img, cv2.COLOR_RGB2BGR)
                    )
            if true_label == 0:
                if true_label == pred_label:
                    cv2.imwrite(
                        f"./finetune_dir/visual/FP/original_batch_{w}_NO.png",
                        cv2.cvtColor(origin_img, cv2.COLOR_RGB2BGR)
                    )
                else:
                    cv2.imwrite(
                        f"./finetune_dir/visual/FN/original_batch_{w}_NO.png",
                        cv2.cvtColor(origin_img, cv2.COLOR_RGB2BGR)
                    )





