"""Mask-aware fusion interfaces and modules for EVOX-AI."""

from evox.fusion.modules import BaseFusion, ConcatenationFusion, MaskedMeanFusion

__all__ = ["BaseFusion", "ConcatenationFusion", "MaskedMeanFusion"]
