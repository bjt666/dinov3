"""Training and evaluation helpers shared by the GF 16 m entry points."""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from gf16_data.lovasz import foreground_lovasz_loss
from gf16_data.metrics import METRIC_POLICY, confusion_matrix, metrics_from_confusion


METRIC_GRID = "native"
CHECKPOINT_VERSION = 1


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def select_device(choice: str) -> torch.device:
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the AutoDL image and GPU state, or pass --device cpu.")
    return torch.device(choice)


def select_precision(choice: str, device: torch.device) -> str:
    if device.type != "cuda":
        return "off"
    if choice == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16. Pass --amp fp16 or --amp off.")
    return choice


def build_loader(dataset, batch_size: int, workers: int, device: torch.device, seed: int,
                 shuffle: bool = False) -> DataLoader:
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda",
    )


def predict_logits(model, images: torch.Tensor, device: torch.device, precision: str,
                   input_scale: int, output_size: torch.Size) -> torch.Tensor:
    if input_scale != 1:
        images = F.interpolate(images, scale_factor=input_scale, mode="bilinear", align_corners=False)
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    with torch.autocast(device.type, dtype=dtype, enabled=precision != "off"):
        scores = model(images)
    scores = scores.float()
    if scores.shape[-2:] != output_size:
        scores = F.interpolate(scores, size=output_size, mode="bilinear", align_corners=False)
    return scores


def forward_scores(model, images: torch.Tensor, masks: torch.Tensor, device: torch.device,
                   precision: str, input_scale: int) -> torch.Tensor:
    return predict_logits(model, images, device, precision, input_scale, masks.shape[-2:])


def segmentation_loss(scores: torch.Tensor, masks: torch.Tensor, lovasz_weight: float) -> torch.Tensor:
    loss = F.cross_entropy(scores, masks)
    if lovasz_weight:
        lovasz = foreground_lovasz_loss(scores, masks)
        if lovasz is not None:
            loss = loss + lovasz_weight * lovasz
    return loss


@torch.inference_mode()
def evaluate_loader(model, loader: DataLoader, device: torch.device, precision: str,
                    input_scale: int, lovasz_weight: float, split: str) -> tuple[dict, list[dict]]:
    model.eval()
    overall = np.zeros((2, 2), dtype=np.int64)
    rows = []
    loss_total = 0.0
    for batch in tqdm(loader, desc=f"Evaluate {split}", disable=not sys.stderr.isatty()):
        masks = batch["mask"].to(device, non_blocking=True)
        images = batch["image"].to(device, non_blocking=True)
        scores = forward_scores(model, images, masks, device, precision, input_scale)
        loss = segmentation_loss(scores, masks, lovasz_weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite evaluation loss on {batch['name']}.")
        loss_total += loss.item() * len(images)
        for name, target, predicted in zip(batch["name"], batch["mask"].numpy(),
                                            scores.argmax(dim=1).cpu().numpy()):
            sample = confusion_matrix(target, predicted)
            overall += sample
            rows.append({"name": name, **metrics_from_confusion(sample)})
    return {
        "split": split,
        "num_images": len(rows),
        "loss": loss_total / len(rows),
        **metrics_from_confusion(overall),
        "confusion_matrix": overall.tolist(),
        "metric_policy": METRIC_POLICY,
        "metric_grid": METRIC_GRID,
    }, rows


@contextmanager
def atomic_destination(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, record: dict) -> None:
    with atomic_destination(path) as temporary:
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with atomic_destination(path) as temporary, temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def adapter_state(model) -> dict[str, torch.Tensor]:
    """Capture every parameter and buffer except the separately verified frozen backbone."""
    prefixes = tuple(f"{name}." for name, module in model.named_modules(remove_duplicate=False)
                     if module is model.backbone)
    if not prefixes or "." in prefixes:
        raise RuntimeError("Expected a frozen backbone registered as a model submodule.")
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise RuntimeError("Cannot omit trainable backbone parameters from the checkpoint.")
    return {key: value for key, value in model.state_dict().items() if not key.startswith(prefixes)}


def restore_adapter_state(model, state: dict[str, torch.Tensor]) -> None:
    expected = set(adapter_state(model))
    supplied = set(state)
    if supplied != expected:
        raise ValueError(f"Checkpoint state mismatch: missing {sorted(expected - supplied)}, "
                         f"unexpected {sorted(supplied - expected)}.")
    model.load_state_dict(state, strict=False)


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    with atomic_destination(path) as temporary:
        torch.save(checkpoint, temporary)


def load_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return checkpoint


def load_inference_model(weights: Path, checkpoint: dict, device: torch.device):
    from model import build_model

    config = checkpoint["config"]
    model = build_model(weights, fusion_channels=config["fusion_channels"])
    if model.backbone_sha256 != config["weights_sha256"]:
        raise ValueError("The SAT-493M weight file differs from the one recorded at training time.")
    restore_adapter_state(model, checkpoint["adapter_state"])
    return model.to(device).eval()
