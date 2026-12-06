#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

python -c 'import sys; assert sys.version_info[:2] == (3, 11), "Activate the Python 3.11 environment first"'

META_REVISION=6876159a11b4df116f30f667f8c9888617df0751
META_DIR=vendor/dinov3
mkdir -p vendor
if [ ! -e "$META_DIR" ]; then
    git init "$META_DIR"
    git -C "$META_DIR" remote add origin https://github.com/facebookresearch/dinov3.git
fi
if [ "$(git -C "$META_DIR" rev-parse --verify HEAD 2>/dev/null || true)" != "$META_REVISION" ]; then
    if git -C "$META_DIR" rev-parse --verify HEAD >/dev/null 2>&1; then
        echo "Expected Meta DINOv3 revision $META_REVISION in $META_DIR." >&2
        exit 1
    fi
    (
        unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
        timeout --verbose 120s git -C "$META_DIR" -c http.proxy= -c http.version=HTTP/1.1 \
            fetch --depth 1 origin "$META_REVISION"
    )
    git -C "$META_DIR" checkout --detach FETCH_HEAD
fi

python -m pip install "pip>=24.3" "typing-extensions==4.15.0"
python -m pip install "torch==2.7.1+cu118" "torchvision==0.22.1+cu118" \
    --extra-index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python - <<'PY'
import torch

from model import _use_local_meta_source

_use_local_meta_source()
from dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check that AutoDL is running in GPU mode and inspect nvidia-smi.")
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}")
print(f"BF16 support: {torch.cuda.is_bf16_supported()}")
print(f"Meta Adapter loaded: {DINOv3_Adapter.__name__}")
PY
