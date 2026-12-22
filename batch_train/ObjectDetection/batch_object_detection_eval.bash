
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

TEST_SCRIPT="/home/yongkang/CY-SPACE/code/Dinov3/dinov3/ObjectDetection/test.py"

PYTHON_BIN="${PYTHON_BIN:-python}"

DATA_PATH="/home/yongkang/CY-SPACE/code/Dinov3/dataset/finetune/ObjectDetection"

# 第一个训练脚本生成的批次结果目录
RUN_ROOT="/home/yongkang/CY-SPACE/code/Dinov3/output/2026-12-11-ControlTest/finetune/ObjectDetection"

OUTPUT_ROOT="${RUN_ROOT}/evaluation"

BATCH_SIZE=2
WORKERS=4
SCORE_THRESHOLD=0.5
MAX_IMAGES=100
DEVICE="auto"

DINO_CONFIG="${DINO_CONFIG:-}"

# 检查测试入口
[[ -f "${TEST_SCRIPT}" ]] || {
    echo "Missing test script: ${TEST_SCRIPT}" >&2
    exit 1
}

# 检查测试数据
[[ -d "${DATA_PATH}/test" ]] || {
    echo "Missing test dataset: ${DATA_PATH}/test" >&2
    exit 1
}

# 自动搜索所有 best.pth
mapfile -d '' CKPTS < <(
    find "${RUN_ROOT}" -type f -name best.pth \
        ! -path "*/evaluation/*" -print0 | sort -z
)

[[ ${#CKPTS[@]} -gt 0 ]] || {
    echo "No best.pth found: ${RUN_ROOT}" >&2
    exit 1
}

mkdir -p "${OUTPUT_ROOT}"

# 创建独立测试批次目录
BATCH_DIR="$(mktemp -d "${OUTPUT_ROOT}/eval_$(date +%Y%m%d_%H%M%S)_XXXXXX")"

echo "Evaluation results: ${BATCH_DIR}"
echo "Found ${#CKPTS[@]} checkpoints"

for i in "${!CKPTS[@]}"; do

    CKPT="${CKPTS[$i]}"
    RUN_NAME="$(basename -- "$(dirname -- "${CKPT}")")"

    # 根据训练目录名称识别 backbone
    if [[ "${RUN_NAME}" == *dinov3* ]]; then
        BACKBONE="dinov3"
    else
        BACKBONE="mae"
    fi

    RUN_DIR="${BATCH_DIR}/$(printf '%02d' "${i}")_${RUN_NAME}"

    mkdir -p "${RUN_DIR}"

    CMD=(
        "${PYTHON_BIN}" -u "${TEST_SCRIPT}"
        --checkpoint "${CKPT}"
        --data "${DATA_PATH}"
        --split test
        --output "${RUN_DIR}"
        --batch-size "${BATCH_SIZE}"
        --workers "${WORKERS}"
        --score-threshold "${SCORE_THRESHOLD}"
        --max-images "${MAX_IMAGES}"
        --device "${DEVICE}"
    )

    # 仅 DINOv3 使用配置文件
    if [[ "${BACKBONE}" == "dinov3" && -n "${DINO_CONFIG}" ]]; then
        CMD+=(--config "${DINO_CONFIG}")
    fi

    printf '%q ' "${CMD[@]}" > "${RUN_DIR}/command.bash"
    printf '\n' >> "${RUN_DIR}/command.bash"

    echo
    echo "=========================================="
    echo "Testing ${BACKBONE}: ${CKPT}"
    echo "Output: ${RUN_DIR}"
    echo "=========================================="

    "${CMD[@]}" 2>&1 | tee "${RUN_DIR}/test.log"

done

echo
echo "All evaluations finished!"
echo "Results: ${BATCH_DIR}"
