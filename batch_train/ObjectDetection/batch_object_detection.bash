#!/usr/bin/env bash
set -euo pipefail

# Run from any directory; use the training entry point in this checkout.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
TRAIN_SCRIPT="/home/yongkang/CY-SPACE/code/Dinov3/dinov3/ObjectDetection/train.py"

# Edit DATA_PATH to your LabelMe dataset root containing train/ and val/.
DATA_PATH="/home/yongkang/CY-SPACE/code/Dinov3/dataset/finetune/ObjectDetection"
PRETRAIN_ROOT="/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/pretrain"
OUTPUT_ROOT="/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/finetune/ObjectDetection"
PYTHON_BIN="${PYTHON_BIN:-python}"

IMAGE_SIZE=512
BATCH_SIZE=2
EPOCHS=100
LR=1e-5
HEAD_LR=1e-4
WORKERS=4
SEED=0
# Optional: matching DINOv3 training YAML; empty uses automatic discovery.
DINO_CONFIG="${DINO_CONFIG:-}"

# Paired entries: backbone type and checkpoint path at the same index.
BACKBONES=(mae mae dinov3 mae)
CKPTS=(
    "${PRETRAIN_ROOT}/mae_pretrain_vit_large.pth"
    "${PRETRAIN_ROOT}/pretrain_1k_shanghedou.pth"
    "${PRETRAIN_ROOT}/dinov3-1k_shanghedou.pth"
    "${PRETRAIN_ROOT}/shanghedou.pth"
)

[[ ${#BACKBONES[@]} -eq ${#CKPTS[@]} ]] || { echo 'BACKBONES/CKPTS lengths differ' >&2; exit 1; }
[[ -f "${TRAIN_SCRIPT}" ]] || { echo "Missing entry point: ${TRAIN_SCRIPT}" >&2; exit 1; }
[[ -d "${DATA_PATH}/train" && -d "${DATA_PATH}/val" ]] || { echo "Set DATA_PATH to a LabelMe dataset with train/ and val/: ${DATA_PATH}" >&2; exit 1; }
[[ -z "${DINO_CONFIG}" || -f "${DINO_CONFIG}" ]] || { echo "Missing DINO_CONFIG: ${DINO_CONFIG}" >&2; exit 1; }

# Validate every checkpoint before starting any long-running experiment.
for CKPT in "${CKPTS[@]}"; do
    [[ -f "${CKPT}" ]] || { echo "Missing checkpoint: ${CKPT}" >&2; exit 1; }
done

# A new group directory prevents reruns from mixing logs/checkpoints.
mkdir -p "${OUTPUT_ROOT}"
BATCH_DIR="$(mktemp -d "${OUTPUT_ROOT}/batch_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
echo "Batch results: ${BATCH_DIR}"
for i in "${!CKPTS[@]}"; do
    BACKBONE="${BACKBONES[$i]}"
    CKPT="${CKPTS[$i]}"
    NAME="$(basename -- "${CKPT}")"
    RUN_DIR="${BATCH_DIR}/$(printf '%02d' "${i}")_${BACKBONE}_${NAME%.*}"
    mkdir -p "${RUN_DIR}"
    CMD=("${PYTHON_BIN}" -u "${TRAIN_SCRIPT}"
        --data "${DATA_PATH}" --backbone "${BACKBONE}" --weights "${CKPT}"
        --image-size "${IMAGE_SIZE}" --batch-size "${BATCH_SIZE}" --epochs "${EPOCHS}"
        --lr "${LR}" --head-lr "${HEAD_LR}" --workers "${WORKERS}" --seed "${SEED}"
        --output "${RUN_DIR}")
    if [[ "${BACKBONE}" == dinov3 && -n "${DINO_CONFIG}" ]]; then
        CMD+=(--config "${DINO_CONFIG}")
    fi
    printf '%q ' "${CMD[@]}" > "${RUN_DIR}/command.bash"
    printf '\n' >> "${RUN_DIR}/command.bash"
    echo "Training ${BACKBONE}: ${CKPT}"
    "${CMD[@]}" 2>&1 | tee "${RUN_DIR}/train.log"
done
echo "All detection runs finished: ${BATCH_DIR}"
