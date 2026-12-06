"""Train the frozen SAT-493M DINOv3 baseline for GF 16 m segmentation."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
from tqdm import tqdm

from experiment import (
    CHECKPOINT_VERSION,
    METRIC_GRID,
    adapter_state,
    build_loader,
    evaluate_loader,
    forward_scores,
    load_checkpoint,
    restore_adapter_state,
    save_checkpoint,
    seed_everything,
    segmentation_loss,
    select_device,
    select_precision,
    write_csv,
    write_json,
)
from gf16_data.dataset import DEFAULT_BANDS, DEFAULT_CHANNELS, PairedTiffDataset, build_manifest
from gf16_data.dataset import compute_train_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Local Meta SAT-493M .pth.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume this run from checkpoints/last.pt.")
    parser.add_argument("--check", action="store_true", help="Run one batch with forward, backward and an optimizer step.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--amp", choices=["bf16", "fp16", "off"], default="bf16")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-scale", type=int, choices=[1, 2], default=1)
    parser.add_argument("--fusion-channels", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lovasz-weight", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation_steps, args.fusion_channels) < 1:
        parser.error("Epochs, batch size, accumulation steps and fusion channels must be positive.")
    if args.workers < 0 or not 0 <= args.seed < 2**32 - args.epochs:
        parser.error("Workers must be nonnegative and seed and epochs must fit a 32-bit seed range.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")
    if any(not math.isfinite(value) or value < 0 for value in [args.weight_decay, args.lovasz_weight]):
        parser.error("Weight decay and Lovasz weight must be finite and nonnegative.")
    if args.check and args.resume:
        parser.error("--check and --resume cannot be combined.")
    if args.resume and (args.resume.name != "last.pt" or args.resume.parent.name != "checkpoints"):
        parser.error("--resume must point to the run's checkpoints/last.pt.")
    return args


def train_epoch(model, loader, optimizer, scaler, device, precision: str, args, epoch: int) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    samples = 0
    group_samples = 0
    group_capacity = args.accumulation_steps * args.batch_size
    progress = tqdm(loader, desc=f"Train {epoch}/{args.epochs}", disable=not sys.stderr.isatty())
    for step, batch in enumerate(progress, 1):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        scores = forward_scores(model, images, masks, device, precision, args.input_scale)
        loss = segmentation_loss(scores, masks, args.lovasz_weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss at epoch {epoch}, batch {step}: {batch['name']}.")
        count = len(images)
        scaler.scale(loss * (count / group_capacity)).backward()
        group_samples += count
        if step % args.accumulation_steps == 0 or step == len(loader):
            if group_samples != group_capacity:
                correction = group_capacity / group_samples
                for group in optimizer.param_groups:
                    for parameter in group["params"]:
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            group_samples = 0
        total_loss += loss.item() * count
        samples += count
        if step % 20 == 0:
            progress.set_postfix(loss=f"{total_loss / samples:.4f}")
    return total_loss / samples


def check_training(model, dataset, optimizer, scaler, device, precision: str, args) -> None:
    model.train()
    batch = next(iter(build_loader(dataset, args.batch_size, 0, device, args.seed)))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    images = batch["image"].to(device)
    masks = batch["mask"].to(device)
    scores = forward_scores(model, images, masks, device, precision, args.input_scale)
    loss = segmentation_loss(scores, masks, args.lovasz_weight)
    if not torch.isfinite(loss):
        raise RuntimeError("Smoke test produced nonfinite loss.")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    for name, module in [("adapter", model.adapter), ("fusion head", model.head)]:
        grads = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        if not grads or not all(torch.isfinite(grad).all() for grad in grads):
            raise RuntimeError(f"Smoke test produced absent or nonfinite gradients in the {name}.")
        if not any(torch.count_nonzero(grad).item() for grad in grads):
            raise RuntimeError(f"Smoke test produced zero gradients in the {name}.")
    if any(parameter.grad is not None for parameter in model.backbone.parameters()):
        raise RuntimeError("Expected no gradients in the frozen DINOv3 backbone.")
    scaler.step(optimizer)
    scaler.update()
    print(f"CHECK OK: input {tuple(images.shape)}, model grid "
          f"{images.shape[-2] * args.input_scale}×{images.shape[-1] * args.input_scale}, "
          f"aligned scores {tuple(scores.shape)}, loss {loss.item():.6f}", flush=True)
    if device.type == "cuda":
        gib = torch.cuda.max_memory_allocated(device) / 1024**3
        print(f"CUDA memory peak: {gib:.2f} GiB allocated", flush=True)


def _metric_text(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "undefined"


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    precision = select_precision(args.amp, device)
    seed_everything(args.seed)
    resume_run = args.resume.resolve().parent.parent if args.resume else None
    output = (args.output_dir or resume_run or Path(f"outputs/gf16m_sat_s{args.seed}")).resolve()
    if resume_run and output != resume_run:
        raise ValueError("--output-dir must refer to the same run as --resume.")
    last_path = output / "checkpoints" / "last.pt"
    best_path = output / "checkpoints" / "best.pt"
    if not args.resume and not args.check and (last_path.exists() or best_path.exists()):
        raise FileExistsError(f"Run already has a checkpoint: {output}. Resume it or choose a new --output-dir.")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Missing local Meta SAT-493M checkpoint: {args.weights}")
    resumed = load_checkpoint(last_path) if args.resume else None
    from model import build_model

    model = build_model(args.weights, fusion_channels=args.fusion_channels)

    config = {
        "model": "DINOv3 ViT-L/16 SAT-493M + Meta DINOv3_Adapter + four-scale convolution head",
        "weights_sha256": model.backbone_sha256,
        "backbone_frozen": True,
        "input_bands": list(DEFAULT_BANDS),
        "input_channels": list(DEFAULT_CHANNELS),
        "patch_projection_initialization": ["mean(R,G,B)", "R", "G"],
        "input_scale": args.input_scale,
        "metric_grid": METRIC_GRID,
        "epochs": args.epochs,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "amp": precision,
        "fusion_channels": args.fusion_channels,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "loss": "cross_entropy" if args.lovasz_weight == 0 else "cross_entropy_lovasz",
        "lovasz_weight": args.lovasz_weight,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "selected_by": "val_foreground_iou",
        "augmentation": "horizontal and vertical flips, each p=0.5; uniform quarter turns",
    }
    if resumed:
        changed = sorted(key for key in config if config[key] != resumed["config"].get(key))
        if changed:
            raise ValueError(f"Resume settings differ from the checkpoint: {', '.join(changed)}.")
        mean, std = resumed["normalization"]["mean"], resumed["normalization"]["std"]
    else:
        mean_array, std_array = compute_train_stats(args.data_root, DEFAULT_CHANNELS)
        mean, std = mean_array.tolist(), std_array.tolist()

    train_data = PairedTiffDataset(args.data_root, "train", mean, std, augment=True)
    val_data = PairedTiffDataset(args.data_root, "val", mean, std)
    print(f"{device} / {precision} / images: {len(train_data)} train, {len(val_data)} val", flush=True)
    print(f"Train normalization: mean={mean}, std={std}", flush=True)
    manifest = None if args.check else build_manifest(args.data_root, ("train", "val"))
    if resumed and resumed["dataset_fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Cannot resume because the train or validation image/mask contents changed.")

    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,} total, "
          f"{sum(p.numel() for p in trainable):,} trainable", flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    if args.check:
        check_training(model, train_data, optimizer, scaler, device, precision, args)
        return

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    val_loader = build_loader(val_data, 1, args.workers, device, args.seed)
    history = []
    best_score = None
    best_epoch = None
    first_epoch = 1
    if resumed:
        restore_adapter_state(model, resumed["adapter_state"])
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        scaler.load_state_dict(resumed["scaler"])
        history = resumed["history"]
        first_epoch = resumed["epoch"] + 1
        best_score = resumed["best_foreground_iou"]
        best_epoch = resumed["best_epoch"]
        if best_epoch == resumed["epoch"]:
            # Recover best.pt if interrupted between the two durable checkpoint writes.
            save_checkpoint(best_path, _evaluation_checkpoint(resumed))
        elif best_epoch is not None and not best_path.is_file():
            raise FileNotFoundError(f"Earlier best checkpoint is missing: {best_path}")

    write_json(output / "dataset_manifest.json", manifest)
    write_json(output / "config.json", config)
    write_json(output / "preprocessing.json", {
        "input_bands": list(DEFAULT_BANDS), "input_channels": list(DEFAULT_CHANNELS),
        "mean": mean, "std": std, "input_scale": args.input_scale,
    })
    write_json(output / "model_summary.json", {
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "parameters_trainable": sum(p.numel() for p in trainable),
    })
    write_json(output / "environment.json", {
        "device": str(device), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    })
    write_csv(output / "metrics.csv", history)
    if resumed:
        write_summary(output, resumed["epoch"], best_epoch, best_score)
    for epoch in range(first_epoch, args.epochs + 1):
        seed_everything(args.seed + epoch)
        loader = build_loader(train_data, args.batch_size, args.workers, device, args.seed + epoch, shuffle=True)
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_epoch(model, loader, optimizer, scaler, device, precision, args, epoch)
        metrics, _ = evaluate_loader(model, val_loader, device, precision, args.input_scale,
                                     args.lovasz_weight, "val")
        score = metrics["foreground_iou"]
        improved = score is not None and (best_score is None or score > best_score)
        if improved:
            best_score, best_epoch = score, epoch
        history.append({
            "epoch": epoch, "train_loss": train_loss, "learning_rate": lr,
            **{f"val_{key}": metrics[key] for key in
               ("loss", "foreground_iou", "background_iou", "miou", "foreground_f1", "precision",
                "recall", "pixel_accuracy", "tn", "fp", "fn", "tp")},
        })
        scheduler.step()
        base_checkpoint = {
            "version": CHECKPOINT_VERSION, "epoch": epoch, "config": config,
            "dataset_fingerprint": manifest["fingerprint"],
            "normalization": {"mean": mean, "std": std},
            "adapter_state": adapter_state(model),
            "best_epoch": best_epoch, "best_foreground_iou": best_score,
        }
        save_checkpoint(last_path, {
            **base_checkpoint, "history": history, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        })
        if improved:
            save_checkpoint(best_path, base_checkpoint)
        write_csv(output / "metrics.csv", history)
        write_summary(output, epoch, best_epoch, best_score)
        print(f"Epoch {epoch:03d}/{args.epochs} | train loss {train_loss:.4f} | "
              f"val foreground IoU {_metric_text(score)} | best {_metric_text(best_score)}", flush=True)
    if best_epoch is None:
        raise RuntimeError("Validation foreground IoU was undefined throughout training. Check the masks.")
    print(f"Best validation epoch {best_epoch}: {best_path}", flush=True)


def _evaluation_checkpoint(checkpoint: dict) -> dict:
    training_keys = {"optimizer", "scheduler", "scaler", "history"}
    return {key: value for key, value in checkpoint.items() if key not in training_keys}


def write_summary(output: Path, epoch: int, best_epoch: int | None, best_score: float | None) -> None:
    write_json(output / "summary.json", {
        "last_completed_epoch": epoch, "best_epoch": best_epoch,
        "best_foreground_iou": best_score, "selected_by": "val_foreground_iou",
    })


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Training stopped. Resume from the last completed epoch using --resume checkpoints/last.pt.",
              file=sys.stderr)
        raise SystemExit(130)
