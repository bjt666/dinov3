#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

python - <<'PY'
import re
import sys

if sys.version_info < (3, 11):
    raise SystemExit("Python 3.11 or newer is required. On AutoDL select PyTorch 2.8.0 / Python 3.12 / CUDA 12.8.")

try:
    import torch
    import torchvision
except (ImportError, OSError, RuntimeError) as error:
    raise SystemExit(f"The image needs working PyTorch and torchvision: {error}") from error

version = re.match(r"(\d+)\.(\d+)\.(\d+)", torch.__version__)
if version is None or tuple(map(int, version.groups())) < (2, 7, 1):
    raise SystemExit(f"PyTorch 2.7.1 or newer is required. Found {torch.__version__}.")

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Start the AutoDL instance in GPU mode and check nvidia-smi.")

print(f"Using image runtime: Python {sys.version.split()[0]}, PyTorch {torch.__version__}, "
      f"torchvision {torchvision.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}")
print(f"BF16 support: {torch.cuda.is_bf16_supported()}")
PY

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

# requirements.txt lists the needed packages outside the image runtime.
# Keep dependency resolution from fetching or replacing the image's PyTorch stack.
python -m pip install --no-deps -r requirements.txt
python - <<'PY'
from model import _use_local_meta_source

_use_local_meta_source()
from dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter

print(f"Meta Adapter loaded: {DINOv3_Adapter.__name__}")
PY
