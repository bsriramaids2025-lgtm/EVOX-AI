"""Mask-aware fusion interfaces and modules for EVOX-AI."""

from evox.fusion.modules import (
    BaseFusion,
    ConcatenationFusion,
    LateFusionHead,
    MaskedMeanFusion,
    NormalizedConcatFusion,
    WeightedFusion,
)

__all__ = [
    "BaseFusion",
    "ConcatenationFusion",
    "LateFusionHead",
    "MaskedMeanFusion",
    "NormalizedConcatFusion",
    "WeightedFusion",
]
