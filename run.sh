#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

default_output=outputs/gf16m_sat_s42
evaluation_split=test
preset_args=()
if [ "${1:-}" = "--low-lr" ]; then
    default_output=outputs/gf16m_sat_lr2e4_s42
    evaluation_split=val
    preset_args=(--learning-rate 2e-4)
    shift
fi

if [ "$#" -lt 2 ]; then
    echo "Usage: bash run.sh [--low-lr] DATA_ROOT SAT_WEIGHTS [OUTPUT_DIR] [TRAIN_OPTIONS...]" >&2
    exit 2
fi
data_root=$1
weights=$2
shift 2
output_dir=$default_output
if [[ "$#" -gt 0 && "$1" != --* ]]; then
    output_dir=${1:-$default_output}
    shift
fi

python train.py --data-root "$data_root" --weights "$weights" --output-dir "$output_dir" "$@" "${preset_args[@]}"
python evaluate.py --data-root "$data_root" --weights "$weights" \
    --checkpoint "$output_dir/checkpoints/best.pt" --split "$evaluation_split"
