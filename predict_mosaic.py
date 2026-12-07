"""Predict a full GF scene with a trained DINOv3 segmentation checkpoint."""

from pathlib import Path

from experiment import (
    load_checkpoint, load_inference_model, predict_logits, select_device, select_precision,
)
from mosaic import mosaic_parser, predict_raster


def main() -> None:
    parser = mosaic_parser()
    parser.add_argument("--weights", type=Path, required=True, help="The local SAT-493M .pth used for training.")
    parser.add_argument("--amp", choices=["bf16", "fp16", "off"], help="Defaults to the checkpoint precision.")
    args = parser.parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint["config"]
    input_scale = config["input_scale"]
    if args.tile_size < 1 or args.tile_size * input_scale % 32:
        parser.error("Model input size (tile-size × training input scale) must be a positive multiple of 32.")
    stats = checkpoint["normalization"]
    device = select_device(args.device)
    precision = select_precision(args.amp or config["amp"], device)
    model = load_inference_model(args.weights, checkpoint, device)
    del checkpoint

    def forward(images):
        return predict_logits(model, images, device, precision, input_scale, images.shape[-2:])

    for path in predict_raster(args, config["input_channels"], stats["mean"], stats["std"], device, forward):
        print(path)


if __name__ == "__main__":
    main()
