# Phase 07 Model Architecture

Phase 07 adds a configurable PyTorch model architecture. It implements encoders,
projections, and fusion only; it does not implement training, a task head, loss,
or benchmark claims.

## Model components

- **Image:** `ImageEncoder` is a small strided 2D CNN with adaptive spatial
  pooling. It accepts float32 `(B,C,H,W)` and returns `(B,image_feature_dim)`.
  Input channels and exact spatial size are checked against model configuration.
- **Audio:** `AudioEncoder` applies strided 1D convolutions to float32
  `(B,C,T)`. It requires or accepts a bool `(B,T)` valid-sample mask. Right
  padding is masked after each convolution and excluded from temporal pooling.
  It returns `(B,audio_feature_dim)`.
- **Text:** `TextEncoder` embeds int64 token IDs `(B,L)`, adds learned position
  embeddings, runs a small Transformer encoder, and masked-mean-pools to
  `(B,text_feature_dim)`. A bool `(B,L)` attention mask is required by the
  multimodal model. Tokenization remains external to the model.
- **Video:** `VideoEncoder` accepts float32 `(B,F,C,H,W)` and bool `(B,F)` valid
  frame masks. One image CNN is reused for the frames; invalid frames are not
  passed to it. Valid frame features are mean-pooled to
  `(B,video_feature_dim)`; a clip with no valid frames fails.
- **Projection:** each enabled modality has its own linear feature projection
  into the configured shared `embedding_dim`, with optional dropout and
  LayerNorm.
- **Fusion:** `concat` masks absent vectors, concatenates projected vectors and
  presence bits, and learns a shared-dimension projection. `masked_mean`
  averages only present projected vectors. The `BaseFusion` contract allows
  additional fusion strategies to be added separately.

## Phase 06 input and output

The model accepts the mapping from `MultimodalCollator`:

```python
from evox.data import UnifiedDataPipeline, load_benchmark_samples
from evox.models import ModelConfig, MultimodalModel

benchmark = load_benchmark_samples("cifar10")
data = UnifiedDataPipeline.from_yaml("configs/pipeline.yaml")
batch = next(iter(data.build_dataloader(benchmark, split="train")))
model = MultimodalModel(ModelConfig.from_yaml("configs/model.yaml"))
output = model(batch)
fused = output.fused_embedding  # (B, 128)
```

Phase 06 batches contain `modalities: dict[str, Tensor]`, `masks`, and
`modality_presence: dict[str, bool Tensor]`. Images/video are float32,
channel-first; audio is float32 `(B,C,T)`; text IDs are int64. Audio/text/video
masks are bool and mark valid sequence positions. Model parameters and media
tensors must be on the same device. Boolean masks and presence indicators may
remain on CPU; the model moves them to the media device.

`MultimodalOutput` contains:

- `modality_embeddings[name]`: unprojected `(N_present, feature_dim)` features.
- `projected_embeddings[name]`: `(N_present, shared_dim)` projected features.
- `modality_indices[name]`: original batch row indices for each compact feature.
- `modality_presence`: bool `(B,M)` in `output.modalities` order.
- `fused_embedding`: float32 `(B,shared_dim)`.
- `embedding_dim`, the configured shared dimension, and diagnostic present counts.

Only present samples are sent through each modality encoder. Absent modalities
produce no encoder feature entries. Internal zero buffers are used only to form
the masked fusion input and are never returned as modality embeddings. Samples
with no available enabled modality, missing required presence information, bad
masks, incompatible batch dimensions, or invalid values are rejected.

## Configuration

`configs/model.yaml` configures the shared dimension, optional modality set,
fusion strategy, normalization/dropout, and per-modality encoder dimensions.
Image/video `input_size` must match the dimensions produced by the data pipeline;
audio `input_channels`, text vocabulary/pad/max-length settings must match the
preprocessed data. For example, Phase 06's default tokenizer vocabulary and max
length are 30,000 and 128, matching this model config.

Disable a modality by removing it from `model.modalities`. A batch containing a
disabled modality is rejected rather than silently discarded. The architecture
does not infer labels from batch metadata; task heads can consume the returned
fused or per-modality features in a later phase.

## Limits

- This phase implements model architecture, not model training or optimization.
- The four independent benchmark datasets are not automatically semantically
  aligned; fusion does not create valid image/audio/text/video pairs.
- Phase 06 hashed text token IDs are categorical IDs, not pretrained semantic
  representations. The learned text encoder does not establish meaning by
  itself.
- No cross-modal understanding or benchmark improvement has been demonstrated.
- The encoders are intentionally small and are starting points for later
  controlled research, not production pretrained models.
