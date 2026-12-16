# MAE multi-label classification

One image can have multiple positive labels. Use CSV annotations rather than
one-class-per-folder ImageFolder datasets.

Default files: DATA_PATH/train.csv and DATA_PATH/val.csv (UTF-8).
Both CSV files must contain identical label columns in identical order:

```csv
image,thickening,fluid,cyst
images/001.png,1,0,1
images/002.png,0,1,0
images/003.png,0,0,0
```

Image paths are relative to `--data_path` (absolute paths also work).
`1` means present, `0` means absent; missing/unknown labels are not supported.
The label count is inferred automatically. If provided, `--nb_classes` must match.

```bash
python multi_label_classification.py \
  --data_path /path/to/data \
  --finetune /path/to/mae_pretrain_vit_large.pth \
  --model vit_large_patch16 --batch_size 64 --epochs 200 \
  --output_dir /path/to/run --log_dir /path/to/run --threshold 0.5
```

Override annotation paths with `--train_csv` and `--val_csv`.
Mixup, CutMix and label smoothing are disabled for this entry point.
Training uses BCEWithLogitsLoss on multi-hot targets. Evaluation uses sigmoid
and an independent probability threshold per output (default 0.5 for all).
Reports contain macro/micro F1, subset accuracy (all labels must match),
per-label classification scores, binary confusion matrices and ROC/AP scores.
Undefined per-label ROC/AP scores are saved as null. ROC/PR plots are optional
when matplotlib is installed. No multiclass top-1/top-5 metrics are used.

Best checkpoint: checkpoint-best-f1.pth, selected by validation macro-F1.
Final report describes the final epoch, not necessarily the best checkpoint.

Resume with the same training options and `--resume checkpoint-latest.pth`
instead of `--finetune`. Optimizer, scaler and epoch are restored. RNG/worker
states are not restored, so continuation is not bitwise identical.

Evaluation only needs val.csv and its images:

```bash
python multi_label_classification.py --eval \
  --data_path /path/to/data --model vit_large_patch16 \
  --resume /path/to/run/checkpoint-best-f1.pth \
  --output_dir /path/to/eval --threshold 0.5
```

Choose the threshold on validation data; keep it fixed for test evaluation.
The saved checkpoint records label names/order and the training threshold.
Specify the desired threshold explicitly when evaluating.
