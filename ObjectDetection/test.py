"""Evaluate a trained detector on independent LabelMe test data and draw boxes."""
import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm.auto import tqdm

from train import LabelMeDataset, build_detector, collate


def match_detections(pred, target, iou_threshold):
    """Score-ordered, class-aware, one-to-one matching within one image."""
    from torchvision.ops import box_iou
    order = pred['scores'].argsort(descending=True)
    used = torch.zeros(len(target['labels']), dtype=torch.bool)
    matches = []
    overlaps = box_iou(pred['boxes'][order], target['boxes'])
    for row, idx in enumerate(order):
        candidates = (~used) & (target['labels'] == pred['labels'][idx])
        valid = torch.where(candidates)[0]
        matched = False
        if len(valid):
            value, local = overlaps[row, valid].max(0)
            if value >= iou_threshold:
                used[valid[local]] = True
                matched = True
        matches.append((float(pred['scores'][idx]), int(pred['labels'][idx]), int(matched)))
    return matches


def detection_curves(records, gt_counts, classes, output, iou, threshold):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Include the requested operating threshold exactly, plus a regular grid.
    thresholds = np.unique(np.r_[np.linspace(0.001, 1., 201), threshold])
    curves = {}
    for label in [0] + list(range(1, len(classes) + 1)):
        selected = [r for r in records if label == 0 or r[1] == label]
        scores = np.array([r[0] for r in selected])
        correct = np.array([r[2] for r in selected], dtype=int)
        n_gt = sum(gt_counts) if label == 0 else gt_counts[label-1]
        rows = []
        for cutoff in thresholds:
            keep = scores >= cutoff
            tp = int(correct[keep].sum()); fp = int(keep.sum()) - tp
            fn = n_gt - tp
            precision = tp / (tp + fp) if tp + fp else 0.
            recall = tp / n_gt if n_gt else 0.
            f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
            rows.append([float(cutoff), precision, recall, f1, tp, fp, fn])
        curves[label] = np.asarray(rows)
    with (output/'confidence_curves.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['class_id','class','threshold','precision','recall','f1','tp','fp','fn'])
        for label, rows in curves.items():
            for row in rows:
                writer.writerow([label, 'micro_all' if label == 0 else classes[label-1], *row])
    for col, name in [(1,'Precision'), (2,'Recall'), (3,'F1')]:
        fig, ax = plt.subplots(figsize=(8,6))
        for label, rows in curves.items():
            if label == 0 and len(classes) == 1:
                continue
            if label and not gt_counts[label-1]:
                continue
            display = 'All (micro)' if label == 0 else f'Class {label}'
            ax.plot(rows[:,0], rows[:,col], label=display, linewidth=2 if label == 0 else 1)
        ax.set(xlabel='Confidence threshold', ylabel=name, ylim=(0,1.02),
               title=f'{name} vs confidence (IoU={iou:g})')
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
        fig.savefig(output/f'{name.lower()}_confidence.png',dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,6))
    for label, rows in curves.items():
        if label == 0 and len(classes) == 1:
            continue
        if label and not gt_counts[label-1]: continue
        ax.plot(rows[:,2], rows[:,1], label='All (micro)' if label == 0 else f'Class {label}')
    ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1.02),ylim=(0,1.02),title=f'PR (IoU={iou:g})')
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(output/'precision_recall.png',dpi=180); plt.close(fig)
    micro = curves[0]
    fixed = micro[np.argmin(abs(micro[:,0]-threshold))]
    return {'iou_threshold':iou, 'score_threshold':threshold,
            'precision':float(fixed[1]), 'recall':float(fixed[2]), 'f1':float(fixed[3]),
            'tp':int(fixed[4]), 'fp':int(fixed[5]), 'fn':int(fixed[6]),
            'averaging':'micro', 'zero_division':0}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help='Detection best.pth or latest.pth')
    p.add_argument('--data', required=True, help='Directory containing test/ LabelMe annotations')
    p.add_argument('--split', default='test', choices=['test', 'val'])
    p.add_argument('--output', required=True)
    p.add_argument('--config', help='Override DINO YAML path if moved')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--score-threshold', type=float, default=0.5, help='Visualization only; mAP uses all detector outputs')
    p.add_argument('--max-images', type=int, default=100, help='Visualization count; -1 saves all; 0 skips')
    p.add_argument('--match-iou', type=float, default=0.5, help='IoU for P/R/F1 matching')
    p.add_argument('--metric-threshold', type=float, default=0.5, help='Fixed P/R/F1 threshold; select on validation data')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()
    if args.batch_size < 1 or args.workers < 0 or not 0 <= args.score_threshold <= 1 or args.max_images < -1:
        p.error('Invalid batch size, workers, threshold or max-images')
    if not 0 < args.match_iou <= 1 or not 0.001 <= args.metric_threshold <= 1:
        p.error('match-iou must be in (0,1]; metric-threshold in [0.001,1]')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    classes = checkpoint['classes']
    config = argparse.Namespace(**checkpoint['args'])
    if args.config:
        config.config = args.config
    dataset = LabelMeDataset(Path(args.data)/args.split, classes=classes)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate, shuffle=False)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    model = build_detector(config, len(classes), load_pretrained=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.to(device).eval()
    # Keep low-score detections for ranking metrics. Visualization has its own cutoff.
    model.roi_heads.score_thresh = 0.001
    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox', class_metrics=True)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    visual = output/'visualizations'
    if args.max_images != 0:
        visual.mkdir(exist_ok=True)
    index = 0
    matched_records = []
    gt_counts = [0] * len(classes)
    with (output/'predictions.jsonl').open('w', encoding='utf-8') as f:
        for images, targets in tqdm(loader, desc=f'Evaluating {args.split}', unit='batch'):
            predictions = [{k: v.cpu() for k,v in pred.items()} for pred in model([im.to(device) for im in images])]
            metric.update(predictions, [{k:v for k,v in t.items() if k in ('boxes','labels','area','iscrowd')} for t in targets])
            for pred, target in zip(predictions, targets):
                matched_records.extend(match_detections(pred, target, args.match_iou))
                for label in target['labels'].tolist():
                    gt_counts[label-1] += 1
                path = dataset.paths[index]
                f.write(json.dumps({'image':str(path), 'prediction':{k:v.tolist() for k,v in pred.items()},
                                    'target':{k:target[k].tolist() for k in ('boxes','labels')}}, ensure_ascii=False)+'\n')
                if args.max_images == -1 or index < args.max_images:
                    with Image.open(path) as im:
                        canvas = im.convert('RGB')
                    draw = ImageDraw.Draw(canvas)
                    # ASCII IDs render reliably on headless servers; classes.json maps Chinese names.
                    for box, label in zip(target['boxes'], target['labels']):
                        draw.rectangle(box.tolist(), outline='lime', width=3)
                        draw.text((float(box[0]), float(box[1])), f'GT {int(label)}', fill='lime')
                    for box, label, score in zip(pred['boxes'], pred['labels'], pred['scores']):
                        if score < args.score_threshold:
                            continue
                        draw.rectangle(box.tolist(), outline='red', width=2)
                        draw.text((float(box[0]), max(0.,float(box[1])-12)), f'Pred {int(label)} {float(score):.2f}', fill='red')
                    canvas.save(visual/f'{index:06d}_{path.stem}.png')
                index += 1
    metrics = {k:v.tolist() for k,v in metric.compute().items()}
    ids = metrics.get('classes', [])
    if isinstance(ids, int): ids = [ids]
    aps = metrics.get('map_per_class', [])
    recalls = metrics.get('mar_100_per_class', [])
    if isinstance(aps, (float,int)): aps = [aps]
    if isinstance(recalls, (float,int)): recalls = [recalls]
    with (output/'per_class_metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f); writer.writerow(['id','class','AP_50_95','AR_100'])
        for label, ap, recall in zip(ids, aps, recalls):
            writer.writerow([label,classes[label-1],ap,recall])
    metrics['operating_point'] = detection_curves(
        matched_records, gt_counts, classes, output, args.match_iou, args.metric_threshold)
    print('Precision/Recall/F1:', metrics['operating_point'])
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (output/'classes.json').write_text(json.dumps({i+1:c for i,c in enumerate(classes)},ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'evaluation_config.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    print(f"Images={index}, mAP={metrics['map']:.4f}, AP50={metrics['map_50']:.4f}, AP75={metrics['map_75']:.4f}")


if __name__ == '__main__':
    main()
