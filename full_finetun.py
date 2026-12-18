# -*- coding: utf-8 -*-
"""DINOv3 full fine-tuning: train backbone and classification head jointly.

Input: ImageFolder root with one subdirectory per class.
Supports local HuggingFace models or official teacher checkpoints.
"""

import argparse
import faulthandler
import platform
import random
from pathlib import Path

# 在导入原生扩展之前启用，Windows 访问冲突时尽量输出 Python 调用栈。
faulthandler.enable(all_threads=True)

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, roc_curve, auc)
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def extract_backbone_state(checkpoint):
    """Unwrap training checkpoints and prefer the EMA teacher backbone."""
    state = checkpoint
    for _ in range(8):
        if not isinstance(state, dict):
            raise ValueError('Checkpoint model state must be a dictionary')
        child = next((key for key in ('teacher', 'model', 'state_dict', 'backbone', 'student')
                      if isinstance(state.get(key), dict)), None)
        if child is None:
            break
        print(f'[model] unwrap checkpoint[{child}]', flush=True)
        state = state[child]
    state = {k.removeprefix('module.').removeprefix('_orig_mod.'): v
             for k, v in state.items() if isinstance(v, torch.Tensor)}
    for prefix in ('teacher.backbone.', 'teacher.', 'student.backbone.', 'student.', 'backbone.'):
        selected = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if selected:
            print(f'[model] selected prefix: {prefix}', flush=True)
            state = selected
            break
    state = {k.removeprefix('module.').removeprefix('backbone.'): v for k, v in state.items()}
    if 'patch_embed.proj.weight' not in state:
        raise ValueError(f'No compatible ViT backbone found; example keys: {list(state)[:12]}')
    return materialize_checkpoint_tensors(state)


def materialize_checkpoint_tensors(state):
    """Unwrap only DTensors whose local value is the complete global tensor.

    A standalone shard cannot be reconstructed without the other ranks. Do not
    call full_tensor() here: this single-process loader has no matching mesh.
    """
    from torch.distributed.tensor import DTensor
    result = {}
    converted = 0
    for name, value in state.items():
        if isinstance(value, DTensor):
            placements = value.placements
            mesh_shape = tuple(value.device_mesh.mesh.shape)
            complete = all(
                placement.is_replicate() or mesh_shape[axis] == 1
                for axis, placement in enumerate(placements)
            )
            if not complete:
                raise RuntimeError(
                    f'Checkpoint tensor {name} is distributed across multiple ranks: '
                    f'placements={placements}, mesh={mesh_shape}. '
                    'Export a full, ordinary-Tensor teacher/backbone state_dict '
                    'from the original distributed training environment first; '
                    'a single shard cannot be loaded safely for single-GPU fine-tuning.'
                )
            local = value.to_local()
            if tuple(local.shape) != tuple(value.shape):
                raise RuntimeError(f'Incomplete local checkpoint tensor: {name}')
            value = local
            converted += 1
        result[name] = value.detach().cpu()
    print(f'[model] converted {converted} complete DTensors to ordinary tensors', flush=True)
    return result


class FullClassifier(nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()
        self.backbone = backbone
        dim = backbone.embed_dim if hasattr(backbone, 'embed_dim') else backbone.config.hidden_size
        self.head = nn.Linear(dim, num_classes)

    def forward(self, images):
        out = (self.backbone.forward_features(images) if hasattr(self.backbone, 'embed_dim')
               else self.backbone(pixel_values=images))
        features = out['x_norm_clstoken'] if isinstance(out, dict) else out.last_hidden_state[:, 0]
        return self.head(features)


def stratified_split(dataset, val_ratio: float, seed: int):
    """按类别做分层划分，保证每个类别在训练/验证集里都有。"""
    labels = torch.tensor(dataset.targets)
    classes = labels.unique().tolist()
    train_idx, val_idx = [], []
    for c in classes:
        idx = (labels == c).nonzero(as_tuple=False).view(-1).tolist()
        random.Random(seed).shuffle(idx)
        if len(idx) < 2:
            raise ValueError(f"类别 {c} 至少需要两张图片以划分训练/验证集")
        n_val = min(len(idx) - 1, max(1, int(len(idx) * val_ratio)))
        val_idx += idx[:n_val]
        train_idx += idx[n_val:]
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


@torch.no_grad()
def collect_predictions(head, loader, device):
    head.eval(); ys_all, pred_all, prob_all = [], [], []
    for feats, ys in loader:
        logits = head(feats.to(device)); prob = logits.softmax(1).cpu()
        ys_all.append(ys); pred_all.append(prob.argmax(1)); prob_all.append(prob)
    return torch.cat(ys_all).numpy(), torch.cat(pred_all).numpy(), torch.cat(prob_all).numpy()


@torch.no_grad()
def collect_loss(head, loader, device, criterion):
    head.eval(); total_loss = 0.0; total = 0
    for feats, ys in loader:
        ys = ys.to(device)
        loss = criterion(head(feats.to(device)), ys)
        total_loss += loss.item() * ys.numel(); total += ys.numel()
    return total_loss / max(total, 1)


def metric_report(y_true, y_pred, y_prob, class_names, output_dir, prefix, make_plots=True, write_files=True):
    output_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "per_class": report,
        "confusion_matrix": cm.tolist(),
    }
    import json
    if write_files:
        (output_dir / f"{prefix}_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        if not make_plots:
            raise ImportError
        import matplotlib.pyplot as plt
        import seaborn as sns
        plt.figure(figsize=(max(6, len(class_names)), max(5, len(class_names) * .7)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
        plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout(); plt.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=180); plt.close()
        plt.figure(figsize=(7, 6))
        for c, name in enumerate(class_names):
            if len(np.unique(y_true == c)) == 2:
                fpr, tpr, _ = roc_curve((y_true == c).astype(int), y_prob[:, c]); plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr,tpr):.3f})")
        plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.legend(); plt.tight_layout(); plt.savefig(output_dir / f"{prefix}_roc.png", dpi=180); plt.close()
        plt.figure(figsize=(7, 6))
        for c, name in enumerate(class_names):
            precision, recall, _ = precision_recall_curve((y_true == c).astype(int), y_prob[:, c]); plt.plot(recall, precision, label=name)
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(); plt.tight_layout(); plt.savefig(output_dir / f"{prefix}_pr.png", dpi=180); plt.close()
    except ImportError:
        print("未安装 matplotlib/seaborn，跳过图像生成", flush=True)
    print(f"[{prefix}] Accuracy={metrics['accuracy']:.4f} Macro-F1={metrics['macro_f1']:.4f} Weighted-F1={metrics['weighted_f1']:.4f}", flush=True)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0), flush=True)
    return metrics


def save_error_cases(y_true, y_pred, dataset, val_indices, class_names, output_dir, prefix):
    rows = []
    for i, (y, p) in enumerate(zip(y_true, y_pred)):
        path, _ = dataset.samples[val_indices[i]]
        if y == p:
            kind = "TP"
        else:
            # In multiclass classification a wrong sample is FN for its true
            # class and FP for the predicted class; TN is the remaining
            # one-vs-rest population and cannot be assigned to one image.
            kind = "FN+FP"
        rows.append(f"{kind}\t{class_names[y]}\t{class_names[p]}\t{path}")
    (output_dir / f"{prefix}_samples.tsv").write_text("type\ttrue\tpredicted\tpath\n" + "\n".join(rows), encoding="utf-8")


def train_full_model(model, train_loader, val_loader, device, args, classes, output_dir):
    import json
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': args.lr},
        {'params': model.head.parameters(), 'lr': args.head_lr},
    ], weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_macro_f1': []}
    best_score = -1.
    for epoch in range(args.epochs):
        model.train()
        total, loss_sum = 0, 0.
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == 'cuda'):
                loss = criterion(model(images), labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite training loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * labels.numel()
            total += labels.numel()
        y, pred, prob = collect_predictions(model, val_loader, device)
        score = f1_score(y, pred, average='macro', zero_division=0)
        val_loss = collect_loss(model, val_loader, device, criterion)
        for key, value in zip(history, (epoch + 1, loss_sum / total, val_loss, score)):
            history[key].append(value)
        scheduler.step()
        checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                      'epoch': epoch, 'classes': classes, 'args': vars(args),
                      'train_indices': train_loader.dataset.indices,
                      'val_indices': val_loader.dataset.indices,
                      'best_macro_f1': max(best_score, score), 'val_macro_f1': score}
        if score > best_score:
            best_score = score
            torch.save(checkpoint, output_dir / 'best_model.pth')
        torch.save(checkpoint, output_dir / 'final_model.pth')
        (output_dir / 'training_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        print(f'Epoch {epoch+1}/{args.epochs}: train_loss={loss_sum/total:.4f} '
              f'val_loss={val_loss:.4f} macro_f1={score:.4f}', flush=True)
    return best_score, history


@torch.no_grad()
def evaluate(head, loader, device):
    head.eval()
    correct, total = 0, 0
    for feats, ys in loader:
        feats, ys = feats.to(device), ys.to(device)
        correct += (head(feats).argmax(1) == ys).sum().item()
        total += ys.numel()
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="标注图片根目录（ImageFolder 结构）")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="HuggingFace 模型目录")
    source.add_argument("--weights", help="官方 teacher_checkpoint.pth")
    parser.add_argument("--config", help="预训练 yaml；默认查找权重上级目录的 config.yaml，否则使用仓库 ViT-L 配置")
    parser.add_argument("--output", default="full_finetuned.pth", help="分类头输出路径")
    parser.add_argument("--metrics-dir", default="classification_metrics", help="评估报告和图像输出目录")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5, help="backbone learning rate")
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--attn-implementation", choices=["eager", "sdpa"], default=None,
                        help="排查 attention 原生算子崩溃时使用 eager")
    parser.add_argument("--debug-cuda", action="store_true",
                        help="在数据传输和模型前向后同步 CUDA，缩小崩溃位置范围")
    args = parser.parse_args()
    if not 0 < args.val_ratio < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error("val-ratio 必须在 0 到 1 之间，epochs 和 batch-size 必须为正数")

    print(f"Python: {platform.python_version()}, torch: {torch.__version__}, "
          f"torch CUDA: {torch.version.cuda}", flush=True)
    print("[startup] checking CUDA", flush=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"using device: {device}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    set_seed(args.seed)

    # 1. 图片预处理（与官方一致：resize 224 + 归一化）
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 2. 加载数据集
    print("[data] scanning images", flush=True)
    data_root = Path(args.data)
    has_splits = (data_root / 'train').is_dir() or (data_root / 'val').is_dir()
    if has_splits:
        if not all((data_root / split).is_dir() for split in ('train', 'val')):
            raise ValueError('Split dataset requires both train/ and val/ directories')
        train_root = data_root / 'train'
        train_base = datasets.ImageFolder(train_root, transform=transform)
        dataset = datasets.ImageFolder(data_root / 'val', transform=transform)
        if train_base.class_to_idx != dataset.class_to_idx:
            raise ValueError('Train/val class names and mappings must agree')
        train_ds = Subset(train_base, list(range(len(train_base))))
        val_ds = Subset(dataset, list(range(len(dataset))))
        print(f'[data] using existing splits: train={len(train_ds)}, val={len(val_ds)}; test untouched')
    else:
        train_root = data_root
        dataset = datasets.ImageFolder(data_root, transform=transform)
        train_ds, val_ds = stratified_split(dataset, args.val_ratio, args.seed)
    if len(dataset.classes) < 2:
        raise ValueError('At least two image classes are required')
    print(f"共 {len(dataset)} 张图片，{len(dataset.classes)} 个类别：{dataset.classes}")

    # 3. 加载冻结的 backbone
    print("[model] loading weights on CPU", flush=True)
    model_kwargs = {}
    if args.attn_implementation is not None:
        model_kwargs["attn_implementation"] = args.attn_implementation
    config_path = None
    if args.weights:
        from omegaconf import OmegaConf
        from dinov3.models import build_model
        repo_root = Path(__file__).resolve().parent
        config_path = Path(args.config) if args.config else next(
            (p / "config.yaml" for p in Path(args.weights).resolve().parents if (p / "config.yaml").is_file()),
            repo_root / "dinov3/configs/train/pretrain_vitl16.yaml",
        )
        print(f"[model] config: {config_path}", flush=True)
        cfg = OmegaConf.merge(
            OmegaConf.load(repo_root / "dinov3/configs/ssl_default_config.yaml"),
            OmegaConf.load(config_path),
        )
        cfg.student.fp8_enabled = False
        model, _ = build_model(cfg.student, only_teacher=True, img_size=224, device="meta")
        model.to_empty(device="cpu")
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        state = extract_backbone_state(checkpoint)
        # Training checkpoints may contain auxiliary storage-token and
        # qkv bias-mask buffers that are not needed for frozen CLS features.
        # Load the backbone compatibly and fail only on real tensor shape errors.
        msg = model.load_state_dict(state, strict=False)
        unexpected = [k for k in msg.unexpected_keys
                      if k != "storage_tokens" and not k.endswith(".bias_mask")]
        if unexpected or msg.missing_keys:
            raise RuntimeError(
                "预训练权重与当前 ViT 配置结构不匹配。\n"
                f"missing keys: {msg.missing_keys[:20]}\n"
                f"unexpected keys: {unexpected[:20]}"
            )
        print(f"[model] ignored auxiliary checkpoint keys: {len(msg.unexpected_keys)}", flush=True)
        del checkpoint, state
    else:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(args.model, **model_kwargs)
    model.requires_grad_(True)
    print(f"[model] moving weights to {device}", flush=True)
    model.to(device)
    if args.debug_cuda and device == "cuda":
        torch.cuda.synchronize()
    print("[model] ready", flush=True)

    train_images = datasets.ImageFolder(train_root, transform=transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]))
    train_ds = Subset(train_images, train_ds.indices)
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                   pin_memory=device == 'cuda', persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, **options)
    val_loader = DataLoader(val_ds, shuffle=False, **options)
    classifier = FullClassifier(model, len(dataset.classes)).to(device)
    classifier.requires_grad_(True)
    print(f'Trainable parameters: {sum(p.numel() for p in classifier.parameters() if p.requires_grad):,}')
    metrics_dir = Path(args.metrics_dir)
    best_score, history = train_full_model(
        classifier, train_loader, val_loader, device, args, dataset.classes, metrics_dir)
    for prefix in ('best', 'final'):
        checkpoint = torch.load(metrics_dir / f'{prefix}_model.pth', map_location='cpu', weights_only=False)
        classifier.load_state_dict(checkpoint['model'])
        y, pred, prob = collect_predictions(classifier, val_loader, device)
        metric_report(y, pred, prob, dataset.classes, metrics_dir, prefix)
        save_error_cases(y, pred, dataset, val_ds.indices, dataset.classes, metrics_dir, prefix)
        if prefix == 'final':
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, out_path)
        del checkpoint
    print(f'Best validation Macro-F1: {best_score:.4f}; full model saved to {args.output}')


if __name__ == "__main__":
    main()
