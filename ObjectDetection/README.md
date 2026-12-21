# DINOv3 / MAE LabelMe object detection

This is a fully trainable ViT-L/16 + 256-channel projection + single-scale
Faster R-CNN baseline, NOT a full ViTDet/FPN implementation. The detector head
is randomly initialized. MAE reconstruction decoder is not used.

## Data

Prepare independent patient-level train/val splits (test stays untouched):

```
data/
  train/
    001.png
    001.json
  val/
    101.png
    101.json
```

Subfolders are searched recursively. LabelMe `imagePath` locates each image;
if unavailable, an image with the same stem beside the JSON is used.
Supported shapes: rectangle, polygon. Polygons become axis-aligned bounding
boxes. Other shapes raise errors. Empty `shapes` is a negative image.
Each shape is an object; group_id does not merge multiple shapes.
Embedded imageData without an external image file is not supported.
All training labels form the class mapping (background=0, objects start at 1).
Validation cannot introduce new classes. Inspect labels for spelling differences.
Images are converted to RGB; DICOM/HU inputs are not supported.

## Environment

Use compatible GPU torch/torchvision builds, plus:

```
pip install timm==1.0.27 omegaconf pillow numpy scikit-learn matplotlib seaborn torchmetrics pycocotools
```

DINO uses this repository's model code and checkpoint extraction helpers in
`full_finetun.py`. Keep the repository files together. DTensor checkpoints are
supported only when each stored local tensor is complete; multi-rank shards
must be exported to full ordinary tensors first. Supply the matching DINO YAML
via --config when auto-detected configuration is not correct.
MAE accepts original MAE ViT-L/16 pretraining checkpoints, including continued
MAE pretraining. Classification-head checkpoints are not interchangeable with
pretraining checkpoints without additional adaptation.

## Train (from repository root)

```bash
python ObjectDetection/train.py --data /path/to/data \
  --backbone mae --weights /path/to/mae_pretrain_vit_large.pth \
  --image-size 512 --batch-size 2 --epochs 50 \
  --lr 1e-5 --head-lr 1e-4 --output /path/to/results/mae

python ObjectDetection/train.py --data /path/to/data \
  --backbone dinov3 --weights /path/to/dinov3-1k_shanghedou.pth \
  --image-size 512 --batch-size 2 --epochs 50 \
  --output /path/to/results/dino
```

The detection transform resizes images to a fixed square and transforms boxes
with them. Image size must be divisible by 16. MAE positional embeddings are
interpolated at load time. Input normalization is ImageNet mean/std for both.
Training augmentation is horizontal flip (disable in code if side-specific
classes make flipping invalid). Batch size 2 is a starting point, not a memory
guarantee. Reduce batch/image size on OOM; small image sizes may hide small lesions.
All encoder parameters are trainable; backbone and detection layers use separate
learning rates. AMP and gradient clipping are enabled on CUDA. No LR scheduler
is applied in this baseline. Compare weights with identical settings and splits.

## Resume / evaluate

Repeat the original options and append --resume /path/to/latest.pth.
Add --eval to evaluate the resumed detection model on val annotations without
training. Original --weights is still required to build the encoder.
Resume restores model, optimizer, scaler, epoch and best metric, but not RNG or
worker states, so it is not bitwise identical to uninterrupted training.
Evaluation currently also requires the train annotations to establish classes.

Outputs: latest.pth, best.pth (validation mAP), log.jsonl, classes.json,
and eval_metrics.json in evaluation mode. COCO mAP averages IoU 0.50:0.95;
AP50 uses IoU 0.50. Per-class metric ordering is given by the `classes` metric
and classes.json. Metrics use original image coordinates after postprocessing.
This entry point trains/evaluates boxes, not segmentation masks or deployment
visualizations. No GPU performance or model-quality claim is made before running
on the server.
