# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import argparse
import copy
import random
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path

# Required by deterministic CUDA matrix multiplication; set before CUDA initialization.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import timm

assert timm.__version__ == "1.0.27" # version check
from timm.models.layers import trunc_normal_
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

import util.lr_decay as lrd
import util.misc as misc
from util.datasets import build_dataset, build_transform
from torchvision.datasets import ImageFolder
from torch.utils.data import Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler

import models_vit
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_curve)

from engine_finetune import train_one_epoch, evaluate


def metric_report(y_true, y_pred, y_prob, class_names, output_dir, prefix,
                  make_plots=True, write_files=True):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names,
                                   output_dict=True, zero_division=0)
    metrics = {'accuracy': accuracy_score(y_true, y_pred),
               'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
               'weighted_f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
               'per_class': report, 'confusion_matrix': cm.tolist()}
    ranking = {}
    for c, name in enumerate(class_names):
        binary = (y_true == c).astype(int)
        valid = len(np.unique(binary)) == 2
        ranking[name] = {
            'roc_auc': float(roc_auc_score(binary, y_prob[:, c])) if valid else None,
            'average_precision': float(average_precision_score(binary, y_prob[:, c])) if valid else None}
    metrics['ranking_metrics'] = ranking
    valid_auc = [v['roc_auc'] for v in ranking.values() if v['roc_auc'] is not None]
    metrics['macro_auc'] = float(np.mean(valid_auc)) if valid_auc else None
    if write_files:
        (output_dir / f'{prefix}_metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        if not make_plots: raise ImportError
        import matplotlib.pyplot as plt; import seaborn as sns
        plt.figure(figsize=(max(6, len(class_names)), max(5, len(class_names)*.7)))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted'); plt.ylabel('True'); plt.tight_layout(); plt.savefig(output_dir / f'{prefix}_confusion_matrix.png', dpi=180); plt.close()
        plt.figure(figsize=(7, 6))
        for c, name in enumerate(class_names):
            if len(np.unique(y_true == c)) == 2:
                fpr, tpr, _ = roc_curve((y_true == c).astype(int), y_prob[:, c]); plt.plot(fpr, tpr, label=f'{name} (AUC={auc(fpr,tpr):.3f})')
        plt.plot([0,1],[0,1],'k--'); plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.legend(); plt.tight_layout(); plt.savefig(output_dir / f'{prefix}_roc.png', dpi=180); plt.close()
        plt.figure(figsize=(7, 6))
        for c, name in enumerate(class_names):
            if ranking[name]['average_precision'] is None:
                continue
            precision, recall, _ = precision_recall_curve((y_true == c).astype(int), y_prob[:, c]); plt.plot(recall, precision, label=f'{name} (AP={ranking[name]["average_precision"]:.3f})')
        plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(); plt.tight_layout(); plt.savefig(output_dir / f'{prefix}_pr.png', dpi=180); plt.close()
    except ImportError: print('未安装 matplotlib/seaborn，跳过图像生成', flush=True)
    print(f'[{prefix}] Accuracy={metrics["accuracy"]:.4f} Macro-F1={metrics["macro_f1"]:.4f} Weighted-F1={metrics["weighted_f1"]:.4f}', flush=True)
    print(classification_report(y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, zero_division=0), flush=True)
    return metrics


@torch.no_grad()
def collect_predictions(data_loader, model, device):
    model.eval(); ys, ps, probs = [], [], []
    for batch in data_loader:
        images, target = batch[0].to(device, non_blocking=True), batch[-1].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(): output = model(images)
        ys.append(target.cpu().numpy()); ps.append(output.argmax(1).cpu().numpy()); probs.append(torch.softmax(output, dim=1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(probs)


def merge_prediction_batches(batches):
    targets, predictions, probabilities = batches
    return np.concatenate(targets), np.concatenate(predictions), np.concatenate(probabilities)


def get_args_parser():
    parser = argparse.ArgumentParser('MAE fine-tuning for image classification', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='vit_large_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')

    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=0.75,
                        help='layer-wise lr decay from ELECTRA/BEiT')

    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR')

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=None, metavar='PCT',
                        help='Color jitter factor (enabled only when not using Auto/RandAug)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.1,
                        help='Label smoothing (default: 0.1)')

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # * Finetuning params
    parser.add_argument('--finetune', default='',
                        help='finetune from checkpoint')
    parser.add_argument('--global_pool', action='store_true')
    parser.set_defaults(global_pool=True)
    parser.add_argument('--cls_token', action='store_false', dest='global_pool',
                        help='Use class token instead of global pool for classification')

    # Dataset parameters
    parser.add_argument('--data_path', default='/datasets01/imagenet_full_size/061417/', type=str,
                        help='dataset path')
    parser.add_argument('--nb_classes', default=1000, type=int,
                        help='number of the classification types')

    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_dir',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation (recommended during training for faster monitor')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--fold', type=int, default=0, help='0=all folds; otherwise 1-based fold')
    parser.add_argument('--split_seed', type=int, default=42)
    return parser


def train_fold(args):

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cudnn.benchmark = False
    cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    augmented = build_dataset(is_train=True, args=args)
    clean = ImageFolder(Path(args.data_path) / 'train', transform=build_transform(False, args))
    dataset_train = Subset(augmented, args.train_indices)
    dataset_val = Subset(clean, args.val_indices)
    for subset in (dataset_train, dataset_val):
        subset.classes = clean.classes
        subset.class_to_idx = clean.class_to_idx

    if True:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True, seed=args.seed
        )
        print("Sampler_train = %s" % str(sampler_train))
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)

    if global_rank == 0 and args.log_dir is not None and not args.eval:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        persistent_workers=False,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
    )

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)
    
    model = models_vit.__dict__[args.model](
        num_classes=args.nb_classes,
        drop_path_rate=args.drop_path,
        global_pool=args.global_pool,
    )

    if args.finetune and not args.eval:
        checkpoint = torch.load(args.finetune, map_location='cpu', weights_only=False)

        print("Load pre-trained checkpoint from: %s" % args.finetune)
        checkpoint_model = checkpoint['model']
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        # interpolate position embedding
        interpolate_pos_embed(model, checkpoint_model)

        # load pre-trained model
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)

        if args.global_pool:
            assert set(msg.missing_keys) == {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}
        else:
            assert set(msg.missing_keys) == {'head.weight', 'head.bias'}

        # manually initialize fc layer
        trunc_normal_(model.head.weight, std=2e-5)

    model.to(device)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # build optimizer with layer-wise lr decay (lrd)
    param_groups = lrd.param_groups_lrd(model_without_ddp, args.weight_decay,
        no_weight_decay_list=model_without_ddp.no_weight_decay(),
        layer_decay=args.layer_decay
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler()

    if mixup_fn is not None:
        # smoothing is handled with mixup label transform
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    print("criterion = %s" % str(criterion))

    if args.resume:
        resume = torch.load(args.resume, map_location='cpu', weights_only=False)
        saved = resume['args']
        if (saved.train_indices != args.train_indices or saved.val_indices != args.val_indices
                or saved.seed != args.seed):
            raise ValueError('Resume checkpoint split or training seed differs')
        model_without_ddp.load_state_dict(resume['model'])
        optimizer.load_state_dict(resume['optimizer'])
        loss_scaler.load_state_dict(resume['scaler'])
        args.start_epoch = resume['epoch'] + 1
        del resume

    class_names = dataset_val.classes
    if dataset_train.class_to_idx != dataset_val.class_to_idx or len(class_names) != args.nb_classes:
        raise ValueError('Train/val class mappings and nb_classes must agree')
    # Full validation data avoids duplicate/padded samples from distributed samplers.
    report_loader = torch.utils.data.DataLoader(
        dataset_val, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=args.pin_mem,
        persistent_workers=False,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed), drop_last=False)
    best_f1 = -1.0
    if args.resume:
        if args.resume.startswith('https'):
            resume_state = torch.hub.load_state_dict_from_url(args.resume, map_location='cpu')
        else:
            resume_state = torch.load(args.resume, map_location='cpu', weights_only=False)
        best_f1 = resume_state.get('best_macro_f1', -1.0)
        del resume_state

    if args.eval:
        test_stats, prediction_batches = evaluate(
            report_loader, model_without_ddp, device, return_predictions=True)
        y_true, y_pred, y_prob = merge_prediction_batches(prediction_batches)
        if misc.is_main_process():
            metric_report(y_true, y_pred, y_prob, class_names, args.output_dir or '.',
                          'eval', make_plots=bool(args.output_dir), write_files=bool(args.output_dir))
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        exit(0)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0
    for epoch in range(args.start_epoch, args.epochs):
        data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, mixup_fn,
            log_writer=log_writer,
            args=args
        )
        test_stats, prediction_batches = evaluate(
            report_loader, model_without_ddp, device, return_predictions=True)
        y_true, y_pred, y_prob = merge_prediction_batches(prediction_batches)
        current_f1 = f1_score(y_true, y_pred, labels=list(range(len(class_names))),
                              average='macro', zero_division=0)
        is_best = current_f1 > best_f1
        best_f1 = max(best_f1, current_f1)
        if misc.is_main_process():
            if args.output_dir:
                checkpoint = {'model': model_without_ddp.state_dict(),
                              'optimizer': optimizer.state_dict(), 'epoch': epoch,
                              'scaler': loss_scaler.state_dict(), 'args': args,
                              'best_macro_f1': best_f1, 'val_macro_f1': current_f1}
                torch.save(checkpoint, Path(args.output_dir) / 'checkpoint-latest.pth')
                if is_best:
                    torch.save(checkpoint, Path(args.output_dir) / 'checkpoint-best-f1.pth')
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        max_accuracy = max(max_accuracy, test_stats["acc1"])
        print(f'Max accuracy: {max_accuracy:.2f}%')

        if log_writer is not None:
            log_writer.add_scalar('perf/test_acc1', test_stats['acc1'], epoch)
            log_writer.add_scalar('perf/test_acc5', test_stats['acc5'], epoch)
            log_writer.add_scalar('perf/test_loss', test_stats['loss'], epoch)
            log_writer.add_scalar('perf/val_macro_f1', current_f1, epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'test_{k}': v for k, v in test_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

        if args.output_dir and misc.is_main_process():
            log_stats['val_macro_f1'] = current_f1
            log_stats['best_macro_f1'] = best_f1
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    if args.output_dir:
        best_path = Path(args.output_dir) / 'checkpoint-best-f1.pth'
        if args.distributed:
            torch.distributed.barrier()
        best = torch.load(best_path, map_location='cpu', weights_only=False)
        model_without_ddp.load_state_dict(best['model'])
        del best
    results = {}
    for prefix, dataset in [('internal_val', dataset_val),
                            ('external_test', build_dataset(is_train=False, args=args))]:
        if dataset.class_to_idx != dataset_val.class_to_idx:
            raise ValueError('External test classes differ from training classes')
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=args.pin_mem, worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed))
        y_true, y_pred, y_prob = collect_predictions(loader, model_without_ddp, device)
        if misc.is_main_process():
            results[prefix] = metric_report(
                y_true, y_pred, y_prob, class_names, args.output_dir, prefix)
            np.savez(Path(args.output_dir) / f'{prefix}_predictions.npz',
                     y_true=y_true, y_pred=y_pred, y_prob=y_prob)
    if log_writer is not None:
        log_writer.close()
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))
    return results


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def main(args):
    misc.init_distributed_mode(args)
    if not args.output_dir:
        raise ValueError('K-fold requires --output_dir to save best models and split manifests')
    if args.eval:
        raise ValueError('Use this entry point for cross-validation training; reports are generated automatically')
    if args.resume and args.fold == 0:
        raise ValueError('--resume requires a specific --fold')
    if args.n_splits < 2 or not 0 <= args.fold <= args.n_splits:
        raise ValueError('Invalid n_splits/fold')
    base = ImageFolder(Path(args.data_path) / 'train')
    if len(base.classes) != args.nb_classes:
        raise ValueError('--nb_classes must match training class count')
    if min(np.bincount(base.targets)) < args.n_splits:
        raise ValueError('Each class needs at least n_splits images')
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    splitter = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.split_seed)
    folds = list(splitter.split(np.zeros(len(base)), base.targets))
    manifest = {'split_seed': args.split_seed, 'classes': base.classes,
                'samples': [str(Path(p).relative_to(Path(args.data_path) / 'train')) for p, _ in base.samples],
                'targets': base.targets,
                'folds': [{'train': tr.tolist(), 'val': va.tolist()} for tr, va in folds]}
    manifest_path = root / 'splits.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Existing splits.json differs; use a new output directory')
    if misc.is_main_process():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {}
    for number, (train_idx, val_idx) in enumerate(folds, 1):
        if args.fold and number != args.fold:
            continue
        fold_args = copy.deepcopy(args)
        fold_args.train_indices, fold_args.val_indices = train_idx.tolist(), val_idx.tolist()
        fold_args.output_dir = str(root / f'fold_{number}')
        fold_args.log_dir = str(Path(args.log_dir or root) / f'fold_{number}')
        destination = Path(fold_args.output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        if not args.resume and (destination / 'log.txt').exists():
            raise ValueError(f'Existing fold results: {destination}; use --resume or a new output directory')
        summary[str(number)] = train_fold(fold_args)
        if args.distributed:
            torch.distributed.barrier()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if misc.is_main_process():
        # Include already completed folds when running folds separately.
        for number in range(1, args.n_splits + 1):
            path = root / f'fold_{number}' / 'external_test_metrics.json'
            if path.exists():
                summary.setdefault(str(number), {})['external_test'] = json.loads(path.read_text(encoding='utf-8'))
        aggregate = {}
        for key in ('accuracy', 'macro_f1', 'weighted_f1', 'macro_auc'):
            values = [r['external_test'][key] for r in summary.values()
                      if 'external_test' in r and r['external_test'].get(key) is not None]
            aggregate[key] = {'mean': float(np.mean(values)), 'std': float(np.std(values)),
                              'fold_count': len(values)} if values else None
        (root / 'kfold_summary.json').write_text(
            json.dumps({'folds': summary, 'external_test_summary': aggregate,
                        'std_definition': 'population (ddof=0)'}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    main(args)
