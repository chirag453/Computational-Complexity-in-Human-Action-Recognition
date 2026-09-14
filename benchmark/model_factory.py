"""
Model factory for the controlled HAR model-forward microbenchmark.

Supports the five backbones reported in Table 7 of the survey:
    R3D-18, MC3-18, R(2+1)D-18 (torchvision), S3D (PyTorchVideo), Swin3D-T (timm).

All models are instantiated with randomly initialized weights (pretrained=False)
so that the benchmark characterizes implementation cost, not recognition quality.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _build_torchvision(name: str) -> nn.Module:
    import torchvision.models.video as tv_video

    builders: Dict[str, Callable[..., nn.Module]] = {
        "r3d_18": tv_video.r3d_18,
        "mc3_18": tv_video.mc3_18,
        "r2plus1d_18": tv_video.r2plus1d_18,
    }
    if name not in builders:
        raise ValueError(f"Unknown torchvision video model: {name}")
    return builders[name](pretrained=False)


def _build_pytorchvideo(name: str) -> nn.Module:
    from pytorchvideo.models.hub import s3d as s3d_hub

    if name != "s3d":
        raise ValueError(f"Unknown PyTorchVideo model: {name}")
    return s3d_hub(pretrained=False)


def _build_timm(name: str) -> nn.Module:
    import timm

    if name != "swin3d_tiny":
        raise ValueError(f"Unknown timm model: {name}")
    return timm.create_model(name, pretrained=False, num_classes=400)


def build_model(package: str, identifier: str) -> nn.Module:
    """Instantiate a randomly initialized video backbone.

    Parameters
    ----------
    package : str
        One of {"torchvision", "pytorchvideo", "timm"}.
    identifier : str
        Model identifier within the package.

    Returns
    -------
    nn.Module
        The constructed model, in eval mode, on CPU.
    """
    package = package.lower()
    if package == "torchvision":
        model = _build_torchvision(identifier)
    elif package == "pytorchvideo":
        model = _build_pytorchvideo(identifier)
    elif package == "timm":
        model = _build_timm(identifier)
    else:
        raise ValueError(f"Unsupported package: {package}")

    model.eval()
    logger.info("Built %s/%s (%s parameters)",
                package, identifier, sum(p.numel() for p in model.parameters()))
    return model


def to_precision(model: nn.Module, precision: str, device: torch.device) -> nn.Module:
    """Move model to device and cast to the requested precision.

    FP16 uses native half-precision weights and inputs, matching Listing 1.
    """
    model = model.to(device)
    if precision == "fp16":
        model = model.half()
    elif precision == "fp32":
        model = model.float()
    else:
        raise ValueError(f"Unsupported precision: {precision}")
    model.eval()
    return model


def make_input(batch_size: int, channels: int, num_frames: int,
               resolution: int, precision: str, device: torch.device,
               seed: int = 42) -> torch.Tensor:
    """Create a synthetic input tensor with a fixed seed.

    Shape: (B, C, T, H, W) — the layout expected by torchvision video models.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(batch_size, channels, num_frames, resolution, resolution,
                    generator=gen, dtype=torch.float32)
    if precision == "fp16":
        x = x.half()
    return x.to(device)