"""Omni-HWA: Unified Multimodal Holographic Wave Automaton."""

from .model import OmniHWAConfig, OmniHWACore, OmniHWACell, HolographicHopfieldPool
from .baselines import (
    Transformer1DBaseline,
    ViT2DBaseline,
    SpatioTemporalTransformerBaseline,
    CrossModalTransformerBaseline,
    count_parameters,
)

__all__ = [
    "OmniHWAConfig",
    "OmniHWACore",
    "OmniHWACell",
    "HolographicHopfieldPool",
    "Transformer1DBaseline",
    "ViT2DBaseline",
    "SpatioTemporalTransformerBaseline",
    "CrossModalTransformerBaseline",
    "count_parameters",
]
