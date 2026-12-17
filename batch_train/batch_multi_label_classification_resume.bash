#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# 训练脚本路径（改成你的入口文件）
# ============================================================
TRAIN_SCRIPT="/home/yongkang/CY-SPACE/code/Dinov3/dinov3/mae/multi_label_classification.py"

# ============================================================
# 公共参数（所有实验共用，按需修改）
# ============================================================
DATA_PATH="/home/yongkang/CY-SPACE/code/Dinov3/dataset/finetune/multi_label_classification"
OUTPUT_ROOT="/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/finetune/multi_label_classification"
NB_CLASSES=5
BATCH_SIZE=64
EPOCHS=200
MODEL="vit_large_patch16"
INPUT_SIZE=224
NUM_WORKERS=10

# 多卡时用 torchrun；单卡就用 python
LAUNCHER="python"
# 例：LAUNCHER="torchrun --nproc_per_node=8"

# ============================================================
# 要 finetune 的 checkpoint 列表（每行一个）
# ============================================================
CKPTS=(
    "/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/finetune/multi_label_classification/mae_pretrain_vit_large/checkpoint-latest.pth"
    "code/Dinov3/output/2026-12-11-ControlTest/finetune/multi_label_classification/pretrain_1k_shanghedou/checkpoint-latest.pth"
    "/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/finetune/multi_label_classification/shanghedou/checkpoint-latest.pth"
    # 继续加...
)

mkdir -p "${OUTPUT_ROOT}"

# ============================================================
# 循环执行
# ============================================================
for CKPT in "${CKPTS[@]}"; do
    if [[ ! -f "${CKPT}" ]]; then
        echo "[WARN] checkpoint not found, skip: ${CKPT}"
        continue
    fi

    # 用 checkpoint 文件名（去路径和扩展名）生成 run 名
    CKPT_NAME="$(basename "${CKPT}")"
    CKPT_NAME="${CKPT_NAME%.*}"
    RUN_DIR="${OUTPUT_ROOT}/${CKPT_NAME}"

    mkdir -p "${RUN_DIR}"

    echo "============================================================"
    echo "Finetune from : ${CKPT}"
    echo "Output dir    : ${RUN_DIR}"
    echo "============================================================"

    ${LAUNCHER} "${TRAIN_SCRIPT}" \
        --model "${MODEL}" \
        --input_size "${INPUT_SIZE}" \
        --batch_size "${BATCH_SIZE}" \
        --num_workers "${NUM_WORKERS}" \
        --data_path "${DATA_PATH}" \
        --nb_classes "${NB_CLASSES}" \
        --resume "${CKPT}" \
        --output_dir "${RUN_DIR}" \
        --log_dir "${RUN_DIR}" \
        --dist_eval \
        --eval \
        2>&1 | tee "${RUN_DIR}/train.log"

    echo "Done: ${CKPT}"
    echo
done

echo "All finetune runs finished."