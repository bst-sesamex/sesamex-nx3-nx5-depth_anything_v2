#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAMPLE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

detect_chip() {
    if [[ -r /proc/device-tree/compatible ]]; then
        local compat
        compat="$(tr '\000' '\n' < /proc/device-tree/compatible | tr '[:upper:]' '[:lower:]')"
        if echo "${compat}" | grep -q "a1000"; then
            echo "a1000"
            return
        fi
    fi
    echo "c1200"
}

CHIP=""
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -C1200|-c1200|c1200|C1200) CHIP="c1200"; shift ;;
        -A1000|-a1000|a1000|A1000) CHIP="a1000"; shift ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done
if [[ -z "${CHIP}" ]]; then
    CHIP="$(detect_chip)"
fi

BIN="${SAMPLE_ROOT}/runtime/prebuild/depth_anything_v2-${CHIP}"
MODEL_ROOT="${SAMPLE_ROOT}/model/${CHIP}"
IMG="${SAMPLE_ROOT}/test_data/demo01.jpg"
OUT="${SAMPLE_ROOT}/test_data/depth_anything_v2_vits_${CHIP}_result.jpg"

if [[ ! -x "${BIN}" ]]; then
    echo "Binary not found: ${BIN}. Build it first with: bash build.sh ${CHIP}" >&2
    exit 1
fi

export LD_LIBRARY_PATH="/usr/lib:/userdata/new_bsnn/lib:${SCRIPT_DIR}/usr/lib64:${LD_LIBRARY_PATH:-}"

exec "${BIN}" \
    --part1 "${MODEL_ROOT}/depth-anything-v2-vits-part1-${CHIP}" \
    --part2 "${MODEL_ROOT}/depth-anything-v2-vits-part2-${CHIP}" \
    --patch-embed "${MODEL_ROOT}/depth_anything_v2_vits_patch_embed.bin" \
    --image "${IMG}" \
    --output "${OUT}" \
    "${EXTRA_ARGS[@]}"
