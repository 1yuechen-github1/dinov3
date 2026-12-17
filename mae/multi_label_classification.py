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
import csv
from PIL import Image
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import timm

assert timm.__version__ == "1.0.27" # version check
from timm.models.layers import trunc_normal_

import util.lr_decay as lrd
import util.misc as misc
from util.datasets import build_transform
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler

import models_vit
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_curve)

from engine_finetune import train_one_epoch


class MultiLabelDataset(torch.utils.data.Dataset):
    """CSV: image,label_a,label_b,...; paths relative to data_path."""
    def __init__(self, csv_path, root, transform):
        self.root, self.transform = Path(root), transform
        with open(csv_path, newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            if not fields or fields[0] != 'image' or len(fields) < 2:
                raise ValueError(f'{csv_path}: expected image,label_a,label_b,...')
            if len(set(fields)) != len(fields):
                raise ValueError('CSV column names must be unique')
            self.classes = fields[1:]
            self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
            self.samples = []
            for row in reader:
                labels = [float(row[name]) for name in self.classes]
                if any(value not in (0., 1.) for value in labels):
                    raise ValueError('Multi-label targets must be 0 or 1')
                path = self.root / row['image']
                if not path.is_file():
                    raise FileNotFoundError(path)
                self.samples.append((path, labels))
        if not self.samples:
            raise ValueError(f'Empty dataset: {csv_path}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, labels = self.samples[index]
        with Image.open(path) as image:
            image = self.transform(image.convert('RGB'))
        return image, torch.tensor(labels, dtype=torch.float32)


def plot_label_font(class_names):
    """Find a font containing the label glyphs; allow a server-side override."""
    from matplotlib import font_manager, ft2font
    required = {ord(char) for name in class_names for char in name if not char.isspace()}
    override = os.environ.get('MAE_PLOT_FONT')
    if override:
        candidates = [override]
    else:
        preferred = ('noto sans cjk', 'source han sans', 'microsoft yahei',
                     'simhei', 'wenquanyi', 'arial unicode')
        fonts = font_manager.fontManager.ttflist
        candidates = [f.fname for f in fonts
                      if any(name in f.name.lower() for name in preferred)]
        candidates += [f.fname for f in fonts if f.fname not in candidates]
    for path in candidates:
        try:
            if required.issubset(ft2font.FT2Font(path).get_charmap()):
                return font_manager.FontProperties(fname=path)
        except (OSError, RuntimeError):
            continue
    if override:
        raise ValueError(f'MAE_PLOT_FONT cannot render all label characters: {override}')
    return None


def metric_report(y_true, y_pred, y_prob, class_names, output_dir, prefix,
                  make_plots=True, write_files=True):
    from sklearn.metrics import multilabel_confusion_matrix, average_precision_score, roc_auc_score
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    per_label = {}
    for c, name in enumerate(class_names):
        valid = len(np.unique(y_true[:, c])) == 2
        per_label[name] = {
            'roc_auc': float(roc_auc_score(y_true[:, c], y_prob[:, c])) if valid else None,
            'average_precision': float(average_precision_score(y_true[:, c], y_prob[:, c])) if valid else None}
    metrics = {'subset_accuracy': accuracy_score(y_true, y_pred),
               'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
               'micro_f1': f1_score(y_true, y_pred, average='micro', zero_division=0),
               'per_class': report, 'ranking_metrics': per_label,
               'confusion_matrices': multilabel_confusion_matrix(y_true, y_pred).tolist()}
    output_dir = Path(output_dir)
    if write_files:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f'{prefix}_metrics.json').write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    if make_plots:
        try:
            import matplotlib.pyplot as plt
            output_dir.mkdir(parents=True, exist_ok=True)
            label_font = plot_label_font(class_names)
            # A minimal Linux server may have no Chinese fonts. Use stable IDs
            # and save the original names rather than producing unreadable text.
            plot_names = class_names if label_font else [f'Label {i + 1}' for i in range(len(class_names))]
            if label_font is None:
                (output_dir / f'{prefix}_label_mapping.json').write_text(
                    json.dumps(dict(zip(plot_names, class_names)), ensure_ascii=False, indent=2),
                    encoding='utf-8')
                print('No font covers label names; using Label IDs. Set MAE_PLOT_FONT to a CJK font file.')
            for kind in ('roc', 'pr'):
                fig, ax = plt.subplots(figsize=(7, 6))
                for c, name in enumerate(class_names):
                    if len(np.unique(y_true[:, c])) != 2:
                        continue
                    if kind == 'roc':
                        x, y, _ = roc_curve(y_true[:, c], y_prob[:, c])
                    else:
                        y, x, _ = precision_recall_curve(y_true[:, c], y_prob[:, c])
                    score_key = 'roc_auc' if kind == 'roc' else 'average_precision'
                    score_name = 'AUC' if kind == 'roc' else 'AP'
                    score = per_label[name][score_key]
                    ax.plot(x, y, label=f'{plot_names[c]} ({score_name}={score:.3f})')
                ax.set_xlabel('False positive rate' if kind == 'roc' else 'Recall')
                ax.set_ylabel('True positive rate' if kind == 'roc' else 'Precision')
                if ax.lines:
                    ax.legend(prop=label_font)
                fig.tight_layout()
                fig.savefig(output_dir / f'{prefix}_{kind}.png', dpi=180)
                plt.close(fig)
        except ImportError:
            print('matplotlib unavailable; skipping plots')
    print(f'[{prefix}] Macro-F1={metrics["macro_f1"]:.4f} Micro-F1={metrics["micro_f1"]:.4f}')
    return metrics


@torch.no_grad()
def evaluate(data_loader, model, device, threshold=0.5):
    model.eval()
    targets, probabilities = [], []
    loss_sum, count = 0., 0
    for images, target in data_loader:
        images, target = images.to(device, non_blocking=True), target.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            output = model(images)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(output, target)
        loss_sum += loss.item() * len(target)
        count += len(target)
        targets.append(target.cpu().numpy())
        probabilities.append(output.sigmoid().float().cpu().numpy())
    y_true, y_prob = np.concatenate(targets), np.concatenate(probabilities)
    y_pred = (y_prob >= threshold).astype(np.int64)
    stats = {'loss': loss_sum / count,
             'subset_accuracy': accuracy_score(y_true, y_pred),
             'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
             'micro_f1': f1_score(y_true, y_pred, average='micro', zero_division=0)}
    return stats, (y_true, y_pred, y_prob)


def get_args_parser():
    parser = argparse.ArgumentParser('MAE multi-label classification', add_help=False)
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
    parser.add_argument('--nb_classes', default=None, type=int,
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

    parser.add_argument('--train_csv', default=None, help='Default: data_path/train.csv')
    parser.add_argument('--val_csv', default=None, help='Default: data_path/val.csv')
    parser.add_argument('--threshold', default=0.5, type=float)
    parser.set_defaults(smoothing=0.)
    return parser


def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    if args.eval and not args.resume:
        raise ValueError('--eval requires --resume with a multi-label checkpoint')
    if args.resume and args.finetune:
        raise ValueError('Use --resume or --finetune, not both')
    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    if not 0 < args.threshold < 1:
        raise ValueError('--threshold must be between 0 and 1')
    if args.mixup or args.cutmix or args.cutmix_minmax is not None or args.smoothing:
        raise ValueError('This multi-label entry point requires mixup/cutmix/smoothing disabled')
    dataset_val = MultiLabelDataset(
        args.val_csv or Path(args.data_path) / 'val.csv', args.data_path,
        build_transform(False, args))
    dataset_train = dataset_val if args.eval else MultiLabelDataset(
        args.train_csv or Path(args.data_path) / 'train.csv', args.data_path,
        build_transform(True, args))
    if dataset_train.classes != dataset_val.classes:
        raise ValueError('Train/val CSV label columns must match in name and order')
    num_classes = len(dataset_val.classes)
    if num_classes < 2:
        raise ValueError('Provide at least two label columns')
    if args.nb_classes is not None and args.nb_classes != num_classes:
        raise ValueError('--nb_classes disagrees with CSV label count')
    args.nb_classes = num_classes
    print(f'Label mapping: {dataset_val.class_to_idx}', flush=True)

    if True:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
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
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )

    mixup_fn = None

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

    criterion = torch.nn.BCEWithLogitsLoss()

    print("criterion = %s" % str(criterion))


    class_names = dataset_val.classes
    if dataset_train.class_to_idx != dataset_val.class_to_idx or len(class_names) != args.nb_classes:
        raise ValueError('Train/val class mappings and nb_classes must agree')
    # Full validation data avoids duplicate/padded samples from distributed samplers.
    report_loader = torch.utils.data.DataLoader(
        dataset_val, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=args.pin_mem,
        persistent_workers=args.num_workers > 0, drop_last=False)
    best_f1 = -1.0
    if args.resume:
        if args.resume.startswith('https'):
            resume_state = torch.hub.load_state_dict_from_url(args.resume, map_location='cpu')
        else:
            resume_state = torch.load(args.resume, map_location='cpu', weights_only=False)
        if resume_state.get('class_names', dataset_val.classes) != dataset_val.classes:
            raise ValueError('Checkpoint label order differs from CSV columns')
        model_without_ddp.load_state_dict(resume_state['model'])
        if not args.eval:
            optimizer.load_state_dict(resume_state['optimizer'])
            args.start_epoch = resume_state['epoch'] + 1
            if 'scaler' in resume_state:
                loss_scaler.load_state_dict(resume_state['scaler'])
        best_f1 = resume_state.get('best_macro_f1', -1.0)
        del resume_state

    if args.eval:
        test_stats, prediction_batches = evaluate(
            report_loader, model_without_ddp, device, threshold=args.threshold)
        y_true, y_pred, y_prob = prediction_batches
        if misc.is_main_process():
            metric_report(y_true, y_pred, y_prob, class_names, args.output_dir or '.',
                          'eval', make_plots=bool(args.output_dir), write_files=bool(args.output_dir))
        print(f'Multi-label validation: {test_stats}', flush=True)
        exit(0)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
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
            report_loader, model_without_ddp, device, threshold=args.threshold)
        y_true, y_pred, y_prob = prediction_batches
        current_f1 = test_stats['macro_f1']
        is_best = current_f1 > best_f1
        best_f1 = max(best_f1, current_f1)
        if misc.is_main_process():
            if args.output_dir:
                checkpoint = {'model': model_without_ddp.state_dict(),
                              'optimizer': optimizer.state_dict(), 'epoch': epoch,
                              'scaler': loss_scaler.state_dict(), 'args': args,
                              'best_macro_f1': best_f1, 'val_macro_f1': current_f1,
                              'class_names': class_names, 'threshold': args.threshold}
                torch.save(checkpoint, Path(args.output_dir) / 'checkpoint-latest.pth')
                if is_best:
                    torch.save(checkpoint, Path(args.output_dir) / 'checkpoint-best-f1.pth')
        print(f'Multi-label validation: {test_stats}', flush=True)


        if log_writer is not None:
            log_writer.add_scalar('perf/micro_f1', test_stats['micro_f1'], epoch)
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

    # Run the full validation report once, using the model from the final epoch.
    if args.start_epoch >= args.epochs:
        _, (y_true, y_pred, y_prob) = evaluate(report_loader, model_without_ddp, device, args.threshold)
    if misc.is_main_process():
        final_metrics = metric_report(
            y_true, y_pred, y_prob, class_names, args.output_dir or '.', 'val_final',
            make_plots=bool(args.output_dir), write_files=bool(args.output_dir))
        if args.output_dir:
            print(f"Final validation metrics saved to {Path(args.output_dir) / 'val_final_metrics.json'}", flush=True)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
