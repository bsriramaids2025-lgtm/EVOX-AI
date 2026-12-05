"""Model architecture interfaces for EVOX-AI."""

from evox.models.config import ModelConfig, ModelConfigError
from evox.models.multimodal import ModalityProjection, MultimodalModel, MultimodalOutput

__all__ = [
    "ModelConfig",
    "ModelConfigError",
    "ModalityProjection",
    "MultimodalModel",
    "MultimodalOutput",
]
