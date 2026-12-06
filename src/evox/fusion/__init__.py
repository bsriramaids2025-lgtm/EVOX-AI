"""Mask-aware fusion interfaces and modules for EVOX-AI."""

from evox.fusion.advanced import (
    AdvancedFusionConfig,
    CrossAttentionFusion,
    GatedMultimodalFusion,
    TransformerMultimodalFusion,
)
from evox.fusion.modules import (
    BaseFusion,
    ConcatenationFusion,
    LateFusionHead,
    MaskedMeanFusion,
    NormalizedConcatFusion,
    WeightedFusion,
)

__all__ = [
    "AdvancedFusionConfig",
    "BaseFusion",
    "ConcatenationFusion",
    "CrossAttentionFusion",
    "GatedMultimodalFusion",
    "LateFusionHead",
    "MaskedMeanFusion",
    "NormalizedConcatFusion",
    "TransformerMultimodalFusion",
    "WeightedFusion",
]
