"""Local Meta DINOv3 SAT backbone, official Adapter, and a binary fusion head."""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


SAT_CHECKPOINT_NAME = "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
SAT_SHA256_PREFIX = "eadcf0ff"
VIT_FEATURE_BLOCKS = (4, 11, 17, 23)
META_SOURCE = Path(__file__).resolve().parent / "vendor" / "dinov3"


def _use_local_meta_source() -> None:
    if not (META_SOURCE / "dinov3" / "hub" / "backbones.py").is_file():
        raise FileNotFoundError(f"Meta DINOv3 source is missing at {META_SOURCE}. Run setup.sh first.")
    if str(META_SOURCE) not in sys.path:
        sys.path.insert(0, str(META_SOURCE))


def _validate_checkpoint(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing SAT-493M weights at {path}. Download {SAT_CHECKPOINT_NAME} from Meta.")
    with path.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if not digest.startswith(SAT_SHA256_PREFIX):
        raise ValueError(
            f"Expected Meta SAT-493M checkpoint {SAT_CHECKPOINT_NAME} with SHA-256 starting with "
            f"{SAT_SHA256_PREFIX}. Received {path} ({digest})."
        )
    return digest


@torch.no_grad()
def remap_patch_projection_to_nir(backbone: nn.Module) -> None:
    """Replace RGB input kernels by [RGB mean, R, G] while retaining the original bias."""
    projection = backbone.patch_embed.proj
    rgb = projection.weight.detach().clone()
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"Expected a three-channel RGB patch projection; got {tuple(rgb.shape)}.")
    projection.weight.copy_(torch.cat((rgb.mean(dim=1, keepdim=True), rgb[:, :2]), dim=1))


class _AutogradDeformableAttention:
    """Use Meta's grid-sampling forward with native autograd on one GPU or CPU."""

    @staticmethod
    def apply(value, spatial_shapes, _level_indices, sampling_locations, attention_weights, _im2col_step):
        from dinov3.eval.segmentation.models.utils.ms_deform_attn import ms_deform_attn_core_pytorch

        # Meta's upstream CUDA-autocast forward evaluates this operator in FP32.
        with torch.autocast(device_type=value.device.type, enabled=False):
            return ms_deform_attn_core_pytorch(
                value.float(), spatial_shapes, sampling_locations.float(), attention_weights.float()
            )


class FourScaleFusionHead(nn.Module):
    """Project and align the feature pyramid at stride four, then predict two classes."""

    def __init__(self, in_channels: int, fusion_channels: int) -> None:
        super().__init__()
        if fusion_channels < 1:
            raise ValueError("fusion_channels must be positive.")
        self.projections = nn.ModuleList(
            nn.Conv2d(in_channels, fusion_channels, kernel_size=1) for _ in range(4)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(4 * fusion_channels, fusion_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(math.gcd(32, fusion_channels), fusion_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(fusion_channels, 2, kernel_size=1),
        )

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        pyramid = [features[key] for key in ("1", "2", "3", "4")]
        stride_four = pyramid[0].shape[-2:]
        aligned = []
        for feature, projection in zip(pyramid, self.projections, strict=True):
            projected = projection(feature)
            if projected.shape[-2:] != stride_four:
                projected = F.interpolate(projected, size=stride_four, mode="bilinear", align_corners=False)
            aligned.append(projected)
        return self.fusion(torch.cat(aligned, dim=1))


class DinoSegmentationModel(nn.Module):
    def __init__(self, backbone: nn.Module, fusion_channels: int = 128) -> None:
        super().__init__()
        _use_local_meta_source()
        from dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter
        from dinov3.eval.segmentation.models.utils import ms_deform_attn

        # The official custom function's backward requires a compiled extension.
        # Replace only that operator entry point; the upstream Adapter is unchanged.
        ms_deform_attn.MSDeformAttnFunction = _AutogradDeformableAttention
        self.adapter = DINOv3_Adapter(backbone, interaction_indexes=list(VIT_FEATURE_BLOCKS))
        self.head = FourScaleFusionHead(backbone.embed_dim, fusion_channels)
        self.backbone.requires_grad_(False).eval()

    @property
    def backbone(self) -> nn.Module:
        return self.adapter.backbone

    def train(self, mode: bool = True) -> DinoSegmentationModel:
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3 or any(size % 32 for size in images.shape[-2:]):
            raise ValueError("Use B×3×H×W NIR/R/G inputs with H and W divisible by 32.")
        logits = self.head(self.adapter(images))
        return F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)


def build_model(backbone_weights: str | Path, *, fusion_channels: int = 128) -> DinoSegmentationModel:
    """Load the official SAT .pth file offline and establish the downstream NIR/R/G model."""
    path = Path(backbone_weights).expanduser().resolve()
    digest = _validate_checkpoint(path)
    _use_local_meta_source()
    from dinov3.hub.backbones import Weights, dinov3_vitl16

    backbone = dinov3_vitl16(pretrained=False, weights=Weights.SAT493M)
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    backbone.load_state_dict(weights, strict=True)
    del weights
    remap_patch_projection_to_nir(backbone)
    model = DinoSegmentationModel(backbone, fusion_channels)
    model.backbone_sha256 = digest
    return model
