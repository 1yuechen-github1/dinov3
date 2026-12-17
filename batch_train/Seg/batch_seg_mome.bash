
#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# 训练脚本
# ============================================================
TRAIN_SCRIPT="/home/yongkang/CY-SPACE/code/Dinov3/dinov3/SEG-MOME/train_seg_MoME.py"

# ============================================================
# 数据及输出路径
# ============================================================
DATA_PATH="/home/yongkang/CY-SPACE/code/Dinov3/dataset/finetune/Segmentation/json"
OUTPUT_ROOT="/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/finetune/SEG"

# ============================================================
# 训练参数
# ============================================================
BATCH_SIZE=8
EPOCHS=100
LR=1e-4
WEIGHT_DECAY=0.05
WARMUP_EPOCHS=10
PATIENCE=20

IMG_SIZE=224
SEED=42

# MoME 参数
EXPERT_OUTPUTS="--expert_outputs"
STAGE1_RATIO=0.9

# 全量微调学习率比例
FINETUNE_LR_RATIO=1.0

# ============================================================
# 运行设备
# ============================================================
DEVICE="cuda"

# 单卡
LAUNCHER="python"

# 多卡示例：
# LAUNCHER="torchrun --nproc_per_node=4"

# ============================================================
# Checkpoint 列表
# ============================================================
CKPTS=(
    "/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/pretrain/mae_pretrain_vit_large.pth"
    "/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/pretrain/pretrain_1k_shanghedou.pth"
    "/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/pretrain/shanghedou.pth"
)

# ============================================================
# 检查
# ============================================================
if [[ ! -f "${TRAIN_SCRIPT}" ]]; then
    echo "[ERROR] Training script not found: ${TRAIN_SCRIPT}"
    exit 1
fi

if [[ ! -d "${DATA_PATH}" ]]; then
    echo "[ERROR] Dataset not found: ${DATA_PATH}"
    exit 1
fi

mkdir -p "${OUTPUT_ROOT}"

# ============================================================
# 开始训练
# ============================================================
for CKPT in "${CKPTS[@]}"; do

    if [[ ! -f "${CKPT}" ]]; then
        echo "[WARN] checkpoint not found, skip: ${CKPT}"
        continue
    fi

    CKPT_NAME="$(basename "${CKPT}")"
    CKPT_NAME="${CKPT_NAME%.*}"

    RUN_DIR="${OUTPUT_ROOT}/${CKPT_NAME}"

    mkdir -p "${RUN_DIR}"

    echo "============================================================"
    echo "Finetune from : ${CKPT}"
    echo "Output dir    : ${RUN_DIR}"
    echo "Batch size    : ${BATCH_SIZE}"
    echo "Epochs        : ${EPOCHS}"
    echo "Learning rate : ${LR}"
    echo "Finetune ratio: ${FINETUNE_LR_RATIO}"
    echo "============================================================"

    ${LAUNCHER} "${TRAIN_SCRIPT}" \
        --data_dir "${DATA_PATH}" \
        --mae_model "${CKPT}" \
        --output_dir "${RUN_DIR}" \
        --batch_size "${BATCH_SIZE}" \
        --epochs "${EPOCHS}" \
        --lr "${LR}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --warmup_epochs "${WARMUP_EPOCHS}" \
        --patience "${PATIENCE}" \
        --device "${DEVICE}" \
        --img_size "${IMG_SIZE}" \
        --seed "${SEED}" \
        --visualize_steps 100 \
        --stage1_ratio "${STAGE1_RATIO}" \
        --finetune_lr_ratio "${FINETUNE_LR_RATIO}" \
        ${EXPERT_OUTPUTS} \
        2>&1 | tee "${RUN_DIR}/train.log"

    echo "Done: ${CKPT}"
    echo

done

echo "============================================================"
echo "All finetune runs finished."
echo "Output root: ${OUTPUT_ROOT}"
echo "============================================================"
