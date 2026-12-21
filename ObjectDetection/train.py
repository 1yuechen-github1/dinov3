"""LabelMe bounding-box detection with fully trainable MAE/DINOv3 ViT backbones."""
import argparse
import importlib.util
import json
import random
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor, hflip
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def collate(batch):
    return tuple(zip(*batch))


class LabelMeDataset(Dataset):
    def __init__(self, directory, classes=None, augment=False):
        self.files = sorted(Path(directory).rglob('*.json'))
        if not self.files:
            raise ValueError(f'No LabelMe JSON files in {directory}')
        self.records = [json.loads(p.read_text(encoding='utf-8-sig')) for p in self.files]
        found = sorted({s['label'] for r in self.records for s in r.get('shapes', [])})
        self.classes = found if classes is None else classes
        unknown = set(found) - set(self.classes)
        if unknown:
            raise ValueError(f'Unknown validation labels: {unknown}')
        self.mapping = {name: i + 1 for i, name in enumerate(self.classes)}
        self.augment = augment
        self.paths = []
        for path, record in zip(self.files, self.records):
            name = record.get('imagePath')
            image = path.parent / str(name).replace('\\', '/') if name else path.with_suffix('.png')
            if not image.is_file():
                candidates = [p for p in path.parent.glob(path.stem + '.*')
                              if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')]
                if len(candidates) != 1:
                    raise FileNotFoundError(f'{path}: cannot locate image; fix imagePath')
                image = candidates[0]
            self.paths.append(image.resolve())

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            image = to_tensor(im.convert('RGB'))
        height, width = image.shape[-2:]
        boxes, labels = [], []
        for shape in self.records[index].get('shapes', []):
            kind = shape.get('shape_type', 'polygon')
            if kind not in ('rectangle', 'polygon'):
                raise ValueError(f'{self.files[index]}: unsupported shape_type={kind}')
            points = np.asarray(shape['points'], dtype=np.float32)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < (2 if kind == 'rectangle' else 3):
                raise ValueError(f'Invalid points in {self.files[index]}')
            lo, hi = points.min(0), points.max(0)
            box = [max(0., float(lo[0])), max(0., float(lo[1])),
                   min(float(width), float(hi[0])), min(float(height), float(hi[1]))]
            if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f'Degenerate box in {self.files[index]}')
            boxes.append(box)
            labels.append(self.mapping[shape['label']])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.augment and random.random() < 0.5:
            image = hflip(image)
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        return image, {'boxes': boxes, 'labels': torch.tensor(labels, dtype=torch.int64),
                       'image_id': torch.tensor(index),
                       'area': (boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1]),
                       'iscrowd': torch.zeros(len(labels), dtype=torch.int64)}


def load_helper():
    spec = importlib.util.spec_from_file_location('dino_checkpoint_helpers', ROOT / 'full_finetun.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ViTBackbone(nn.Module):
    out_channels = 256

    def __init__(self, args, load_pretrained=True):
        super().__init__()
        self.kind = args.backbone
        checkpoint = torch.load(args.weights, map_location='cpu', weights_only=False) if load_pretrained else None
        if self.kind == 'mae':
            sys.path.insert(0, str(ROOT / 'mae'))
            import models_vit
            from util.pos_embed import interpolate_pos_embed
            self.encoder = models_vit.vit_large_patch16(img_size=args.image_size, num_classes=0, global_pool=False)
            state = checkpoint.get('model', checkpoint) if load_pretrained else {}
            state = {k.removeprefix('module.'): v for k, v in state.items()}
            state = {k: v for k, v in state.items() if not k.startswith(('decoder_', 'head.', 'fc_norm.')) and k != 'mask_token'}
            if load_pretrained:
                interpolate_pos_embed(self.encoder, state)
        else:
            from omegaconf import OmegaConf
            from dinov3.models import build_model
            helper = load_helper()
            config = Path(args.config) if args.config else next(
                (p/'config.yaml' for p in Path(args.weights).resolve().parents if (p/'config.yaml').is_file()),
                ROOT/'dinov3/configs/train/pretrain_vitl16.yaml')
            cfg = OmegaConf.merge(OmegaConf.load(ROOT/'dinov3/configs/ssl_default_config.yaml'), OmegaConf.load(config))
            cfg.student.fp8_enabled = False
            self.encoder, _ = build_model(cfg.student, only_teacher=True, img_size=args.image_size, device='meta')
            self.encoder.to_empty(device='cpu')
            state = helper.extract_backbone_state(checkpoint) if load_pretrained else {}
        if load_pretrained:
            self.encoder.load_state_dict(state, strict=True)
        self.encoder.requires_grad_(True)
        self.proj = nn.Conv2d(self.encoder.embed_dim, self.out_channels, 1)

    def forward(self, x):
        if self.kind == 'dinov3':
            tokens = self.encoder.forward_features(x)['x_norm_patchtokens']
        else:
            enc = self.encoder
            tokens = enc.patch_embed(x)
            cls = enc.cls_token.expand(x.shape[0], -1, -1)
            tokens = enc.pos_drop(torch.cat((cls, tokens), 1) + enc.pos_embed)
            for block in enc.blocks:
                tokens = block(tokens)
            tokens = enc.norm(tokens)[:, 1:]
        features = tokens.transpose(1, 2).reshape(x.shape[0], -1, x.shape[-2]//16, x.shape[-1]//16)
        return OrderedDict([('0', self.proj(features))])


def build_detector(args, num_classes, load_pretrained=True):
    backbone = ViTBackbone(args, load_pretrained=load_pretrained)
    return FasterRCNN(backbone, num_classes=num_classes + 1,
        min_size=args.image_size, max_size=args.image_size,
        fixed_size=(args.image_size, args.image_size), size_divisible=16,
        rpn_anchor_generator=AnchorGenerator(((16, 32, 64, 128, 256),), ((0.5, 1., 2.),)),
        box_roi_pool=MultiScaleRoIAlign(['0'], output_size=7, sampling_ratio=2))


@torch.inference_mode()
def evaluate(model, loader, device):
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox', class_metrics=True)
    model.eval()
    for images, targets in tqdm(loader, desc='Validation', unit='batch', dynamic_ncols=True):
        outputs = model([im.to(device) for im in images])
        metric.update([{k: v.cpu() for k, v in out.items()} for out in outputs],
                      [{k: v for k, v in target.items() if k in ('boxes', 'labels', 'area', 'iscrowd')} for target in targets])
    return {k: v.tolist() for k, v in metric.compute().items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='Root containing train/ and val/ LabelMe files')
    p.add_argument('--backbone', choices=['mae', 'dinov3'], required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--config', help='DINOv3 training YAML')
    p.add_argument('--output', default='ObjectDetection/output')
    p.add_argument('--image-size', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--head-lr', type=float, default=1e-4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume')
    p.add_argument('--eval', action='store_true')
    args = p.parse_args()
    if args.image_size % 16 or args.image_size < 32 or args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        p.error('image-size must be >=32 and divisible by 16; epochs/batch-size positive; workers nonnegative')
    if args.eval and not args.resume:
        p.error('--eval requires --resume')
    # Fail before allocating the large model if metric dependencies are absent.
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    MeanAveragePrecision()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    train = LabelMeDataset(Path(args.data)/'train', augment=True)
    if not train.classes:
        raise ValueError('Training annotations contain no objects')
    val = LabelMeDataset(Path(args.data)/'val', classes=train.classes)
    if set(train.paths) & set(val.paths):
        raise ValueError('Train and validation reference overlapping image paths')
    options = dict(batch_size=args.batch_size, num_workers=args.workers,
                   pin_memory=True, persistent_workers=args.workers > 0, collate_fn=collate)
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(val, shuffle=False, **options)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_detector(args, len(train.classes)).to(device)
    optimizer = torch.optim.AdamW([
        {'params': model.backbone.encoder.parameters(), 'lr': args.lr},
        {'params': [param for name, param in model.named_parameters() if not name.startswith('backbone.encoder.')], 'lr': args.head_lr}], weight_decay=0.05)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    start, best = 0, -1.
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        if checkpoint['classes'] != train.classes or checkpoint['args']['backbone'] != args.backbone or checkpoint['args']['image_size'] != args.image_size:
            raise ValueError('Checkpoint classes/backbone/image-size differ')
        model.load_state_dict(checkpoint['model'])
        if not args.eval:
            optimizer.load_state_dict(checkpoint['optimizer']); scaler.load_state_dict(checkpoint['scaler'])
            start, best = checkpoint['epoch'] + 1, checkpoint['best_map']
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    (out/'classes.json').write_text(json.dumps(train.mapping, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.eval:
        metrics = evaluate(model, val_loader, device)
        (out/'eval_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        print(metrics); return
    for epoch in range(start, args.epochs):
        model.train(); total = 0.
        progress = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{args.epochs}',
                        unit='batch', dynamic_ncols=True)
        for step, (images, targets) in enumerate(progress, start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                losses = model([im.to(device, non_blocking=True) for im in images],
                               [{k: v.to(device) for k, v in t.items()} for t in targets])
                loss = sum(losses.values())
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite loss: {losses}')
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer); scaler.update(); total += loss.item()
            progress.set_postfix(loss=f'{loss.item():.4f}', avg_loss=f'{total / step:.4f}')
        metrics = evaluate(model, val_loader, device)
        improved = metrics['map'] > best; best = max(best, metrics['map'])
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                          epoch=epoch, best_map=best, classes=train.classes, args=vars(args))
        torch.save(checkpoint, out/'latest.pth')
        if improved: torch.save(checkpoint, out/'best.pth')
        record = dict(epoch=epoch, train_loss=total/len(train_loader), **metrics)
        with (out/'log.jsonl').open('a', encoding='utf-8') as f: f.write(json.dumps(record)+'\n')
        print(f'Epoch {epoch+1}: loss={record["train_loss"]:.4f} mAP={metrics["map"]:.4f} AP50={metrics["map_50"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
