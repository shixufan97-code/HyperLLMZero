# -*- coding: utf-8 -*-
"""Encoder registry and factory."""

from __future__ import annotations

from typing import Callable, Dict

import torch.nn as nn

from config import EncoderConfig
from models.ss_cae import LongKou3DCVAE


EncoderBuilder = Callable[[EncoderConfig], nn.Module]


def _build_longkou_3d_cvae(config: EncoderConfig) -> nn.Module:
    return LongKou3DCVAE(
        in_channels=config.input_channels,
        num_bands=config.model_bands,
        latent_dim=config.latent_dim,
        spectral_bands=config.physical_bands,
        patch_size=config.patch_size,
    )


ENCODER_REGISTRY: Dict[str, EncoderBuilder] = {
    "LongKou3DCVAE": _build_longkou_3d_cvae,
    # The implementation is parameterized by band count and patch size.  The
    # generic alias avoids making other datasets pretend to be LongKou while
    # preserving the exact encoder behavior.
    "SpectralSpatial3DCVAE": _build_longkou_3d_cvae,
}


def build_encoder(config: EncoderConfig) -> nn.Module:
    if config.type not in ENCODER_REGISTRY:
        available = ", ".join(sorted(ENCODER_REGISTRY))
        raise ValueError(f"Unknown encoder {config.type!r}. Available: {available}")
    return ENCODER_REGISTRY[config.type](config)
