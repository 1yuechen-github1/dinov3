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
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()
    if args.batch_size < 1 or args.workers < 0 or not 0 <= args.score_threshold <= 1 or args.max_images < -1:
        p.error('Invalid batch size, workers, threshold or max-images')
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
    with (output/'predictions.jsonl').open('w', encoding='utf-8') as f:
        for images, targets in tqdm(loader, desc=f'Evaluating {args.split}', unit='batch'):
            predictions = [{k: v.cpu() for k,v in pred.items()} for pred in model([im.to(device) for im in images])]
            metric.update(predictions, [{k:v for k,v in t.items() if k in ('boxes','labels','area','iscrowd')} for t in targets])
            for pred, target in zip(predictions, targets):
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
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (output/'classes.json').write_text(json.dumps({i+1:c for i,c in enumerate(classes)},ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'evaluation_config.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    print(f"Images={index}, mAP={metrics['map']:.4f}, AP50={metrics['map_50']:.4f}, AP75={metrics['map_75']:.4f}")


if __name__ == '__main__':
    main()
