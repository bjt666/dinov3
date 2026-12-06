"""Evaluate a DINOv3 adapter checkpoint on the GF 16 m validation or test split."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiment import (
    build_loader, evaluate_loader, load_checkpoint, restore_adapter_state, select_device,
    select_precision, write_csv, write_json,
)
from gf16_data.dataset import PairedTiffDataset, build_manifest, file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="The same local SAT-493M .pth used for training.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--amp", choices=["bf16", "fp16", "off"], help="Defaults to the checkpoint precision.")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative.")
    return args


def main() -> None:
    args = parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Missing local Meta SAT-493M checkpoint: {args.weights}")
    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint["config"]

    device = select_device(args.device)
    precision = select_precision(args.amp or config["amp"], device)
    stats = checkpoint["normalization"]
    channels = tuple(config["input_channels"])
    dataset = PairedTiffDataset(args.data_root, args.split, stats["mean"], stats["std"], channels)
    manifest = build_manifest(args.data_root, (args.split,))
    loader = build_loader(dataset, 1, args.workers, device, config["seed"])

    from model import build_model

    model = build_model(args.weights, fusion_channels=config["fusion_channels"])
    if model.backbone_sha256 != config["weights_sha256"]:
        raise ValueError("The SAT-493M weight file differs from the one recorded at training time.")
    restore_adapter_state(model, checkpoint["adapter_state"])
    model.to(device)
    metrics, rows = evaluate_loader(model, loader, device, precision, config["input_scale"],
                                    config["lovasz_weight"], args.split)
    output = args.output_dir or args.checkpoint.resolve().parent.parent / "evaluation" / args.split
    write_csv(output / "per_image_metrics.csv", rows)
    write_json(output / "dataset_manifest.json", manifest)
    write_json(output / "metrics.json", {
        **metrics,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_selected_by": config["selected_by"],
        "weights_sha256": config["weights_sha256"],
        "dataset_fingerprint": manifest["fingerprint"],
        "seed": config["seed"],
        "input_bands": config["input_bands"],
        "input_channels": config["input_channels"],
        "input_scale": config["input_scale"],
        "amp": precision,
        "loss_name": config["loss"],
        "lovasz_weight": config["lovasz_weight"],
    })
    iou = metrics["foreground_iou"]
    iou_text = f"{iou:.4f}" if iou is not None else "undefined"
    print(f"{args.split}: {metrics['num_images']} images | foreground IoU {iou_text}")
    print(f"Metrics: {output / 'metrics.json'}")


if __name__ == "__main__":
    main()
