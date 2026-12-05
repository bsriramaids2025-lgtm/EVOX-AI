# Data Architecture

The data path has four layers:

1. Dataset adapters in `evox.data.adapters` turn local benchmark layouts into
   validated Phase 05 `MultimodalSample` records and explicit split mappings.
2. Modality loaders in `evox.data.loaders` decode images, WAV audio, text, and
   optional OpenCV video frames without embedding model-specific transforms.
3. `MultimodalDataset` in `evox.data.pipeline` lazily resolves the records,
   applies configured CPU preprocessing, and returns `PipelineSample` values.
4. `MultimodalCollator` pads variable-length sequences, constructs masks, and
   retains sample provenance in a PyTorch-compatible batch mapping.

`MultimodalSample` is intentionally one modality per record for compatibility
with existing manifests and adapters. `PipelineSample` supports composite
records when an upstream data source has actual paired/aligned modalities. The
pipeline does not join independent CIFAR-10, Speech Commands, AG News, or UCF101
records and does not infer cross-modal relationships. Dataset labels remain
task-specific; batching rejects differing dataset/task names and mixed integer
and string label representations.

Dataset split selection stays in the Sprint 05 adapter API and `configs/data.yaml`.
Preprocessing and batching are configured separately in `configs/pipeline.yaml`.
This separation preserves official split membership and existing Phase 05
interfaces while letting the unified layer focus on model-ready tensors.

Phase 07 adds configurable modality encoders, projections into a common
embedding dimension, and mask-aware fusion. `MultimodalModel` consumes the
Phase 06 batch mapping and retains compact per-modality features with source
batch indices. It encodes only rows marked present and fuses only available
modalities. See [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) for the model
contracts and limitations. No training objective or cross-modal semantic
alignment is implemented.
