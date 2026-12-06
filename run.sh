#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ "$#" -lt 2 ]; then
    echo "Usage: bash run.sh DATA_ROOT SAT_WEIGHTS [OUTPUT_DIR] [TRAIN_OPTIONS...]" >&2
    exit 2
fi
data_root=$1
weights=$2
output_dir=${3:-outputs/gf16m_sat_s42}
if [ "$#" -ge 3 ]; then shift 3; else shift 2; fi

python train.py --data-root "$data_root" --weights "$weights" --output-dir "$output_dir" "$@"
python evaluate.py --data-root "$data_root" --weights "$weights" \
    --checkpoint "$output_dir/checkpoints/best.pt" --split test
