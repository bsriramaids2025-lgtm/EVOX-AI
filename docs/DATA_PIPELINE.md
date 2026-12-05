# Unified Data Pipeline

Phase 06 connects the Phase 05 file-backed loaders to PyTorch `Dataset` and
`DataLoader` interfaces. It performs CPU preprocessing lazily at `__getitem__`
time, so constructing a dataset does not decode the whole corpus. Existing
`MultimodalSample` values represent one modality each. `PipelineSample` allows
one record to carry several modalities only when the producer has actually
established that they belong together. Combining unrelated benchmark datasets
does not create semantic alignment.

## Minimal use

```python
from evox.data import UnifiedDataPipeline, load_benchmark_samples

benchmark = load_benchmark_samples("cifar10")
pipeline = UnifiedDataPipeline.from_yaml("configs/pipeline.yaml")
loader = pipeline.build_dataloader(benchmark, split="train")
batch = next(iter(loader))
```

`BenchmarkLoadResult` supplies its own dataset root and named split. With a
file-backed sample list, pass `root_dir=` or configure it under `pipeline.root_dir`.
Already in-memory `PipelineSample` records need no root. Phase 05 records must
carry a dataset `source` or `metadata.dataset_name`, so unrelated unidentified
records cannot silently share a task batch. The
optional `dataset_name` and `modalities` fields filter/validate the requested
input. Dataset membership, labels, and official splits remain the responsibility
of `load_benchmark_samples()` and the adapters in `configs/data.yaml`.

## Tensor contract

All tensors are CPU tensors when yielded. Image/video pixel bytes are converted
to float32 in `[0,1]` before channel-wise normalization. Input color order is
RGB and channel-first.

| Modality | Batched shape | dtype | Mask |
| --- | --- | --- | --- |
| image | `(B, 3, H, W)` | float32 | none; image shapes must match |
| audio | `(B, C, T)` | float32 | `masks["audio"]`: bool `(B,T)`, true for waveform samples |
| text | `(B,L)` | int64 token IDs | `masks["text"]`: bool attention mask, true for tokens |
| video | `(B,F,3,H,W)` | float32 | `masks["video"]`: bool `(B,F)`, true for decoded frames |

`modality_presence[name]` is a bool vector `(B,)`. Missing values, when allowed,
are zero-filled for tensors and false in presence/sequence masks. This is padding,
not fabricated input. `missing_modality_policy: reject` rejects a batch with an
absent modality. Labels are an int64 tensor if every label is an integer;
otherwise they remain a Python list to preserve string labels and nulls. The
batch also retains IDs, groups, splits, sources, per-sample metadata, and
preprocessing metadata. A batch mixing dataset names or task names is rejected.

## Preprocessing

- **Image:** existing loader converts source files to RGB uint8 `(3,H,W)`,
  including indexed CIFAR-10 Python batches. Pipeline resizes bilinearly and
  returns normalized float32 `(3,H,W)`.
- **Audio:** existing WAV loader returns float32 `(C,T)` and performs configured
  resampling. Pipeline supports `preserve`, `mono` (channel average), or `first`
  channel. Direct tensor audio passed in a `PipelineSample` must include
  `metadata.audio_sample_rate` or `metadata.sample_rate` when a target sample
  rate is configured; resampling uses torchaudio's functional resampler. Known
  audio sample rates must agree within a batch; configure a target rate to batch
  clips recorded at different rates. With no rate configured, inputs without
  sample-rate metadata are treated as caller-supplied same-rate audio.
  Set audio.max_duration_seconds to crop longer waveforms deterministically
  after configured resampling; a known effective sample rate is required.
- **Text:** text is stripped, optionally lowercased, split into Unicode word and
  punctuation tokens, then hashed into stable IDs by a lightweight default
  tokenizer. It is deterministic, but is not a pretrained or semantically
  meaningful vocabulary. A custom object implementing `encode(text,
  max_length=...)` can be injected.
- **Video:** existing optional OpenCV loader uniformly samples up to the
  configured frame count. Pipeline resizes and normalizes frames. Missing
  OpenCV, corrupt files, and invalid media raise loader errors; samples are not
  silently skipped. Sampling again in preprocessing is deterministic and
  preserves ordered endpoints.

The pipeline fails on invalid/empty text, missing or corrupt file-backed data,
invalid tensor shapes, incompatible batch dimensions, and invalid configuration.
It has no skip-invalid policy. Dataset and split selection should be performed
before DataLoader construction. Seeded DataLoader shuffling is reproducible for
new loaders built with the same configuration and framework version. Exact
floating point reproducibility across hardware/software stacks is not promised.

## Configuration and workers

`configs/pipeline.yaml` is a complete example. It can be loaded with
`UnifiedDataPipeline.from_yaml()`. `num_workers=0` is the portable default;
positive worker counts use top-level, pickle-safe collator and worker-seeding
functions for Windows spawn workers. `pin_memory` is optional and the pipeline
does not require CUDA. Use `drop_last` to control incomplete training batches.

Phase 05 dataset-specific roots, official partitions, and deterministic subset
limits remain in `configs/data.yaml`. The two configs are intentionally
separate: pass the `BenchmarkLoadResult` to `build_dataloader()` to carry its
root and choose a split. There is no cross-dataset semantic alignment or
cross-modal benchmark claim in this pipeline.

The downstream Phase 07 encoders and fusion layer are documented in
[`MODEL_ARCHITECTURE.md`](MODEL_ARCHITECTURE.md).
