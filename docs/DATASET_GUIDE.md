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

## 5. Selected Benchmark Datasets (Sprint 05 and Phase 10)

The benchmark loaders consume local datasets. Phase 10 adds the separate
`scripts/acquire_datasets.py` workflow for CIFAR-10, AG News, Speech Commands,
and UCF101; acquisition instructions and executed experiment results are in
[REAL_DATA_EXPERIMENTS.md](REAL_DATA_EXPERIMENTS.md). Other compatible exports
can be placed under the configured `root_dir`. Do not redistribute dataset
files unless the applicable source terms permit it.

| Dataset | Source and acquisition | Input format expected by adapter | Official split source | Label representation |
|---|---|---|---|---|
| CIFAR-10 | [Official dataset page](https://www.cs.toronto.edu/~kriz/cifar.html); download the Python archive and extract its six batch files into the configured root | Python pickle archive: `data_batch_1` … `data_batch_5`, `test_batch` | Batch filenames | Integer labels 0–9 |
| Speech Commands v0.02 | [Google dataset card](https://huggingface.co/datasets/google/speech_commands) and [official archive](https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz); extract and set the root to the directory containing the split lists | Class folders containing WAV clips, plus `validation_list.txt` and `testing_list.txt` | Those two lists; remaining clips are train | Word-folder names; `_background_noise_` excluded by default |
| AG News | [Hugging Face dataset card and files](https://huggingface.co/datasets/fancyzhx/ag_news); obtain the train and test Parquet exports | `text` and `label` shards; split is identified by a `train` / `test` filename prefix or matching split directory | Parquet filename or parent directory | Integer labels 0–3: World, Sports, Business, Sci/Tech |
| UCF101 | [UCF101 source page](https://www.crcv.ucf.edu/research/data-sets/ucf101/); obtain the videos and official split lists from the dataset page | Class folders of `.avi` files, plus `trainlist0N.txt` and `testlist0N.txt` | Protocol 1, 2, or 3 split files | Class folder names; train list IDs checked against class ordering |

### Acquisition notes and task definitions

- CIFAR-10: extract `cifar-10-python.tar.gz` so `data_batch_1` through `data_batch_5` and `test_batch` are directly under `root_dir`. The adapter consumes the Python archive format, not the binary archive or a class-folder image export.
- Speech Commands: use the v0.02 archive. Point `root_dir` at the extracted `speech_commands_v0.02` directory that contains `validation_list.txt`, `testing_list.txt`, and the word folders. The adapter preserves the provided lists. It keeps each word folder as its own label (35 spoken-word labels in the full v0.02 release); this is a word-classification variant, not the common 12-label task that aggregates auxiliary words as `unknown` and creates silence examples. Long `_background_noise_` files are excluded by default and are not segmented into silence examples.
- AG News: the Hub repository stores Parquet files under `data/`; the Hub's generated exports can also put shards in `train/` and `test/` directories. The adapter accepts both layouts and flat prefix-named exports. Keep the original official split assignment when copying or exporting files.
- UCF101: preserve the original class directory names and official split-list files. The source page describes 25 source groups per action and warns that related group videos must stay on one side of a train/test boundary; EVOX uses class-scoped group IDs for this check.

### Directory layouts

```text
data/raw/images/cifar10/
  data_batch_1 ... data_batch_5
  test_batch

data/raw/audio/speech_commands/
  validation_list.txt
  testing_list.txt
  yes/*.wav
  no/*.wav
  _background_noise_/*.wav

data/raw/text/ag_news/
  data/
    train-00000-of-00001.parquet
    test-00000-of-00001.parquet
  # The generated split-directory form is also supported:
  train/0000.parquet
  test/0000.parquet

data/raw/videos/ucf101/
  trainlist01.txt ... trainlist03.txt
  testlist01.txt ... testlist03.txt
  ApplyEyeMakeup/*.avi
  ...
```

The configured root must point directly at the indicated archive/shards or extracted dataset directory. For UCF101, the configured `split_files` paths are relative to the dataset root and must remain inside it.

### Optional dependencies

AG News uses `pandas.read_parquet`; install the declared extra, which includes PyArrow:

```bash
pip install -e ".[ag_news]"
```

Video decoding stays optional. Install it only when extracting frames:

```bash
pip install -e ".[video]"
```

### Configuration and split behavior

`load_benchmark_samples(name, config_path="configs/data.yaml")` reads each dataset root, subset limit, seed, ratios, `group_aware`, and UCF101 protocol/split-file paths. It returns a `BenchmarkLoadResult` whose `splits` are explicit.
`BenchmarkLoadResult.load_inputs(split)` lazily decodes that split through the modality loaders and applies supported settings from `loaders.*` (audio resampling rate, text-file encoding, and video frame count; images are always RGB).

For a full official test partition, set that benchmark's limit to `null`:

```yaml
benchmarks:
  cifar10:
    root_dir: data/raw/images/cifar10
    subset_limit: null
```

- CIFAR-10 and AG News keep official train and test membership separate. Validation is carved only from official train using the configured train/validation ratio. `subset_limit` caps selected official partitions as before. An optional `test_subset_limit` overrides the test cap independently; it defaults to `subset_limit` for backward compatibility and can be set to `null` to use the full test partition with a smaller training subset.
- Speech Commands uses its official train/validation/test assignments. Speaker IDs are recorded and cross-split speaker overlap is rejected.
- UCF101 uses the selected official train/test protocol files, checks that action groups do not cross partitions, and carves validation from official train with group-aware splitting. `group_aware` must be true when a validation split is requested.
- `subset_limit` is applied independently to each official partition before any train/validation carve. Selection is deterministic for the configured seed and round-robins across labels. When the limit is smaller than the number of classes, not every class can be represented.
- The configured ratios are validated. `test_ratio` does not resample official test membership; `subset_limit` may reduce the returned test count reproducibly.

Example:

```python
from evox.data import load_benchmark_samples

result = load_benchmark_samples("cifar10")
train_samples = result.splits["train"]
validation_samples = result.splits["val"]
test_samples = result.splits["test"]
sample, image_tensor = result.load_inputs("train")[0]
```

For CIFAR image tensors, use the specialized adapter input path. CIFAR `data_ref` points to an archive batch and is not a standalone image file:

```python
from evox.data import CIFAR10Adapter

image_samples = CIFAR10Adapter("data/raw/images/cifar10").load_tensors(split="train", limit=100)
sample, image_tensor = image_samples[0]  # uint8, RGB, (3, 32, 32)
```

### Provenance manifests

Loaded results can save a JSON manifest containing dataset source/revision, split protocol, seed, label mapping, preprocessing settings, subset policy, license status, paths, and group IDs. Unversioned local archives are recorded as unversioned rather than assigned an invented release tag.

```python
result.save_manifest("data/manifests/cifar10.json", include_checksums=True)
```

SHA-256 checksums are optional because calculating them for every audio/video file can be I/O intensive. Dataset contents and manifest outputs are not committed to Git by default.

### License status

- The [Speech Commands v0.02 dataset card](https://huggingface.co/datasets/google/speech_commands) declares CC BY 4.0. Preserve attribution and review the card's use considerations.
- The [CIFAR-10 creator page](https://www.cs.toronto.edu/~kriz/cifar.html) describes the data and requests citation but does not state a license. Treat its reuse and redistribution terms as unverified.
- The [AG News dataset card](https://huggingface.co/datasets/fancyzhx/ag_news) currently marks the license as unknown. That card does not establish redistribution permission for the included article text.
- The [official UCF101 page](https://www.crcv.ucf.edu/research/data-sets/ucf101/) describes the benchmark and its split protocol but does not state a dataset license. Do not infer permission from academic usage or from terms for a different UCF dataset.

Verify authoritative terms before use, publication, or redistribution. The
Phase 10 acquisition and smoke experiments are documented separately; they do
not establish dataset redistribution rights or cross-modal alignment.

### Separate training and test subset limits

Existing configurations still apply `subset_limit` to both development and
test partitions unless an explicit test limit is configured. Benchmark
experiments use a bounded training subset and keep the complete official test
split for comparable evaluations:

```yaml
benchmarks:
  cifar10:
    subset_limit: 1000
    test_subset_limit: null
```

The Python API can also set these values without editing the base YAML:

```python
result = load_benchmark_samples(
    "cifar10",
    overrides={"subset_limit": 1000, "test_subset_limit": None, "seed": 42},
)
```

### Colab / Kaggle

The GPU requirements file omits PyTorch packages. Keep the runtime’s preinstalled CUDA build and install the remaining dependencies and package with:

```bash
pip install -r requirements-gpu.txt
pip install -e . --no-deps
pip install -e ".[ag_news]"
```
