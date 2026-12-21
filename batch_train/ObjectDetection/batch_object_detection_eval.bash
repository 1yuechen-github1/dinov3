#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_PATH="${DATA_PATH:-/home/yongkang/CY-SPACE/code/Dinov3/dataset/finetune/ObjectDetection}"
# Set this to ONE batch training result directory (containing run subdirectories).
RUN_ROOT="${RUN_ROOT:-/path/to/detection/batch_results}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUN_ROOT}/evaluation}"
BATCH_SIZE=2
WORKERS=4
SCORE_THRESHOLD=0.5
MAX_IMAGES=100
DINO_CONFIG="${DINO_CONFIG:-}"
# Auto-discover best.pth below RUN_ROOT. Alternatively replace with explicit paths.
mapfile -d '' CKPTS < <(find "${RUN_ROOT}" -type f -name best.pth -print0 | sort -z)
[[ -d "${DATA_PATH}/test" ]] || { echo "Missing test dataset: ${DATA_PATH}/test" >&2; exit 1; }
[[ ${#CKPTS[@]} -gt 0 ]] || { echo "No best.pth found: ${RUN_ROOT}" >&2; exit 1; }
mkdir -p "${OUTPUT_ROOT}"
BATCH_DIR="$(mktemp -d "${OUTPUT_ROOT}/eval_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
for i in "${!CKPTS[@]}"; do
    CKPT="${CKPTS[$i]}"
    NAME="$(basename -- "$(dirname -- "${CKPT}")")"
    RUN_DIR="${BATCH_DIR}/$(printf '%02d' "${i}")_${NAME}"
    mkdir -p "${RUN_DIR}"
    CMD=("${PYTHON_BIN}" -u "${REPO_ROOT}/ObjectDetection/test.py"
        --checkpoint "${CKPT}" --data "${DATA_PATH}" --split test
        --output "${RUN_DIR}" --batch-size "${BATCH_SIZE}" --workers "${WORKERS}"
        --score-threshold "${SCORE_THRESHOLD}" --max-images "${MAX_IMAGES}")
    [[ -z "${DINO_CONFIG}" ]] || CMD+=(--config "${DINO_CONFIG}")
    printf '%q ' "${CMD[@]}" > "${RUN_DIR}/command.bash"
    printf '\n' >> "${RUN_DIR}/command.bash"
    "${CMD[@]}" 2>&1 | tee "${RUN_DIR}/test.log"
done
echo "Evaluation finished: ${BATCH_DIR}"
