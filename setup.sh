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
META_ENTRY="$META_DIR/dinov3/hub/backbones.py"
if [ -d "$META_DIR/.git" ]; then
    checked_out=$(git -C "$META_DIR" rev-parse --verify HEAD 2>/dev/null || true)
else
    checked_out=
fi
if [ -f "$META_ENTRY" ] && {
    [ "$checked_out" = "$META_REVISION" ] ||
    { [ -f "$META_DIR/.source-revision" ] && [ "$(cat "$META_DIR/.source-revision")" = "$META_REVISION" ]; }
}; then
    echo "Using Meta DINOv3 source at $META_REVISION"
elif [ -n "$checked_out" ]; then
    echo "Expected a complete Meta DINOv3 checkout at $META_REVISION in $META_DIR." >&2
    exit 1
else
    python - "$META_DIR" "$META_REVISION" "${META_DINOV3_ARCHIVE:-}" <<'PY'
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

target = Path(sys.argv[1])
revision, local_archive = sys.argv[2:]
if target.is_symlink() or not target.resolve().is_relative_to(Path.cwd().resolve()):
    raise SystemExit(f"Expected the Meta source folder inside this project: {target}")
target = target.resolve()
if target.exists() and (not target.is_dir() or any(p.name != ".git" for p in target.iterdir())):
    raise SystemExit(f"Cannot replace existing source directory {target}. Move it aside and rerun setup.sh.")
target.parent.mkdir(parents=True, exist_ok=True)

with TemporaryDirectory(prefix=".dinov3-", dir=target.parent) as temp_dir:
    stage = Path(temp_dir)
    archive = Path(local_archive).expanduser() if local_archive else stage / "source.tar.gz"
    if local_archive and not archive.is_file():
        raise SystemExit(f"Local Meta source archive not found: {archive}")
    if not local_archive:
        print(f"Downloading Meta DINOv3 source archive at {revision}", flush=True)
        download = subprocess.run([
            "curl", "--fail", "--location", "--retry", "2",
            "--connect-timeout", "15", "--max-time", "120", "--retry-max-time", "150",
            "--output", str(archive),
            f"https://codeload.github.com/facebookresearch/dinov3/tar.gz/{revision}",
        ])
        if download.returncode:
            raise SystemExit("Download failed. See README.md for using a local META_DINOV3_ARCHIVE.")
    archive_root = f"dinov3-{revision}"
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        if bundle.pax_headers.get("comment") != revision:
            raise SystemExit(f"Expected a GitHub source archive at revision {revision}.")
        for member in members:
            parts = PurePosixPath(member.name).parts
            if (not parts or parts[0] != archive_root or ".." in parts or "\\" in member.name or ":" in member.name
                    or not (member.isfile() or member.isdir())):
                raise SystemExit(f"Unexpected archive member: {member.name}")
        if hasattr(tarfile, "data_filter"):
            bundle.extractall(stage, members, filter="data")
        else:
            bundle.extractall(stage, members)
    source = stage / archive_root
    if not (source / "dinov3" / "hub" / "backbones.py").is_file():
        raise SystemExit("The source archive does not contain the Meta backbone implementation.")
    (source / ".source-revision").write_text(revision + "\n", encoding="utf-8")
    if target.exists():
        target.rename(stage / "incomplete")
    source.rename(target)
PY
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
