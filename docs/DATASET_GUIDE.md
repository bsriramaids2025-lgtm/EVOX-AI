# EVOX-AI Dataset Guide

## 1. Unified Data Schema

EVOX-AI uses a single `MultimodalSample` schema (`evox.data.schemas`) with an extensible `metadata` dictionary rather than four unrelated per-modality schemas. This keeps dataset registration, manifest validation, deterministic splitting, and evaluation pipelines modality-agnostic while allowing each modality to store lightweight modality-specific attributes in `metadata`.

### Fields
- `sample_id` (`str`, required): Unique non-empty identifier.
- `modality` (`str`, required): One of `"image"`, `"audio"`, `"text"`, `"video"`.
- `data_ref` (`str | None`): Relative path to the media/text file (required for `image`, `audio`, `video`).
- `text` (`str | None`): Inline text payload (valid for `text` when `data_ref` is omitted).
- `label` (`int | str | None`): Optional target label.
- `timestamp` (`float | None`): Optional timestamp.
- `source` (`str | None`): Optional dataset/source identifier.
- `group_id` (`str | None`): Optional group/conversation/video ID for leakage-safe splitting.
- `metadata` (`dict[str, Any]`): Extensible lightweight metadata (do not store large binary arrays).

## 2. Manifest Format

```json
{"sample_id": "img_001", "modality": "image", "data_ref": "data/raw/images/img_001.png", "label": 0, "source": "synthetic"}
{"sample_id": "aud_001", "modality": "audio", "data_ref": "data/raw/audio/aud_001.wav", "label": 1, "source": "synthetic"}
{"sample_id": "txt_001", "modality": "text", "text": "Sample inline text", "label": 2, "group_id": "conv_01"}
{"sample_id": "vid_001", "modality": "video", "data_ref": "data/raw/videos/vid_001.mp4", "label": 3, "group_id": "vid_001"}
```

## 3. Dataset Registry

Use `DatasetRegistry` and `DatasetEntry` (`evox.data.registry`) to register dataset definitions without downloading files or assuming local availability:

```python
from evox.data import DatasetEntry, DatasetRegistry

registry = DatasetRegistry()
registry.register(
    DatasetEntry(
        name="my_image_ds",
        modality="image",
        source="local",
        local_path="data/raw/images",
    )
)
entry = registry.get("my_image_ds")
```

## 4. Modality Loaders

- **Image (`evox.data.loaders.load_image`):** Loads image files as RGB `torch.Tensor` `(3, H, W)` (`uint8`) without arbitrary resizing or normalization.
- **Audio (`evox.data.loaders.load_audio`):** Returns `(waveform, sample_rate)` as `torch.float32` `(channels, num_samples)`, preserving original sample rate unless `target_sample_rate` is specified.
- **Text (`evox.data.loaders.load_text`):** Loads UTF-8 text files or validates inline text, rejecting empty/whitespace-only content.
- **Video (`evox.data.loaders.load_video_frames`, `inspect_video_metadata`):** Uses OpenCV (`cv2`) lazily if installed; raises `VideoBackendError` if unavailable without breaking `evox` imports.

## 5. Candidate Datasets & Licensing

The following datasets are **candidates only** and have **not** been downloaded, integrated, or validated:
- **CIFAR-10** (image)
- **Speech Commands** (audio)
- **AG News** (text)
- **UCF101** (video)

Before any dataset is downloaded or used, its license, terms of use, and attribution requirements must be verified.
