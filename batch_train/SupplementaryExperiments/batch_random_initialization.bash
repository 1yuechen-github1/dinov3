
#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT="/home/yongkang/CY-SPACE/code/Dinov3"
TRAIN_DIR="${PROJECT}/output/2026-12-11-ControlTest/finetune"

# 是否启用 MoME Expert Outputs
EXPERT_OUTPUTS=""

# 创建日志和输出目录
mkdir -p "${TRAIN_DIR}"

run_task() {
    local TASK_NAME="$1"
    local OUTPUT_DIR="$2"

    shift 2

    mkdir -p "${OUTPUT_DIR}"

    echo ""
    echo "============================================================"
    echo "开始任务: ${TASK_NAME}"
    echo "输出目录: ${OUTPUT_DIR}"
    echo "开始时间: $(date)"
    echo "============================================================"

    "$@" 2>&1 | tee "${OUTPUT_DIR}/train.log"

    echo ""
    echo "任务完成: ${TASK_NAME}"
    echo "结束时间: $(date)"
}

# ============================================================
# 1. MAE 多分类：Random Initialization
# ============================================================
run_task "MAE MultiClass RandomInitialization" \
"${TRAIN_DIR}/MultiClass/RandomInitialization" \
python "${PROJECT}/dinov3/mae/main_finetune.py" \
    --model vit_large_patch16 \
    --input_size 224 \
    --batch_size 64 \
    --epochs 200 \
    --num_workers 10 \
    --data_path "${PROJECT}/dataset/finetune/MultiClass" \
    --nb_classes 5 \
    --finetune "" \
    --output_dir "${TRAIN_DIR}/MultiClass/RandomInitialization" \
    --log_dir "${TRAIN_DIR}/MultiClass/RandomInitialization" \
    --dist_eval

# ============================================================
# 2. SEG-MOME：Random Initialization
# ============================================================
run_task "SEG-MOME RandomInitialization" \
"${TRAIN_DIR}/SEG/RandomInitialization" \
python "${PROJECT}/dinov3/SEG-MOME/train_seg_MoME.py" \
    --data_dir "${PROJECT}/dataset/finetune/Segmentation/json" \
    --mae_model "" \
    --output_dir "${TRAIN_DIR}/SEG/RandomInitialization" \
    --batch_size 8 \
    --epochs 100 \
    --lr 1e-4 \
    --weight_decay 0.05 \
    --warmup_epochs 10 \
    --patience 20 \
    --device cuda \
    --img_size 224 \
    --seed 42 \
    --visualize_steps 100 \
    --stage1_ratio 0.9 \
    --finetune_lr_ratio 1.0 \
    ${EXPERT_OUTPUTS}

# ============================================================
# 3. Multi-label Classification：Random Initialization
# ============================================================
run_task "MultiLabel Classification RandomInitialization" \
"${TRAIN_DIR}/multi_label_classification/RandomInitialization" \
python "${PROJECT}/dinov3/mae/multi_label_classification.py" \
    --model vit_large_patch16 \
    --input_size 224 \
    --batch_size 64 \
    --epochs 200 \
    --num_workers 10 \
    --data_path "${PROJECT}/dataset/finetune/multi_label_classification" \
    --nb_classes 5 \
    --finetune "" \
    --output_dir "${TRAIN_DIR}/multi_label_classification/RandomInitialization" \
    --log_dir "${TRAIN_DIR}/multi_label_classification/RandomInitialization" \
    --dist_eval

echo ""
echo "============================================================"
echo "所有训练任务执行完成！"
echo "结束时间: $(date)"
echo "============================================================"
