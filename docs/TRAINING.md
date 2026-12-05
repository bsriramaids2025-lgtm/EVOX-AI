# Training (Phase 08)

Phase 08 adds a small supervised classification layer over the Phase 07
`MultimodalModel`. `TrainingEngine` owns the optimizer and training state;
`ClassificationTaskModel` owns a task-local linear head. Each experiment names
one dataset, one task, one label space, and one prediction source. Independent
CIFAR-10, Speech Commands, AG News, and UCF101 records are not paired examples
and do not demonstrate cross-modal semantic understanding.

## Supported tasks and configuration

Image, audio, text, and video classification can each be trained independently
by setting `target_source` to the matching modality and enabling that modality
in `model.modalities`. Use a separate config, classifier, and checkpoint
directory for each dataset/task. Never reuse a class mapping across unrelated
benchmarks without an explicit task definition. Integer labels are accepted
directly; string labels require a complete `class_to_index` mapping whose IDs
are contiguous from zero.

`configs/training.yaml` is a CIFAR-10 image-classification example. It
illustrates epochs, batch size, workers, optimizer, scheduler, loss, gradient
clipping, mixed precision, early stopping, checkpoint directory, seed, device,
and model architecture. Dataset acquisition and official split policy are
separate in `configs/data.yaml`; tensor preprocessing is separate in
`configs/pipeline.yaml`. Set model input sizes and vocabulary settings to match
the pipeline configuration you use.

Supported optimizer names are `adam`, `adamw`, and `sgd`. Schedulers are
`none`, `step`, `cosine`, and `plateau`. The supported loss is multiclass
cross entropy. Accuracy, precision, recall, and F1 use the existing evaluation
metrics implementation and the configured macro, micro, or weighted averaging.
Validation is used for model selection and optional early stopping. The test
split is evaluated separately and cannot be passed as a validation split.

## Start an experiment

```python
from evox.data import UnifiedDataPipeline, load_benchmark_samples
from evox.training import (
    TrainingConfig,
    TrainingEngine,
    build_task_model,
    build_training_dataloader,
)

config = TrainingConfig.from_yaml("configs/training.yaml")
benchmark = load_benchmark_samples(config.dataset_name)
pipeline = UnifiedDataPipeline.from_yaml("configs/pipeline.yaml")
train_loader = build_training_dataloader(
    benchmark, pipeline, config, split="train", training=True
)
validation_loader = build_training_dataloader(
    benchmark, pipeline, config, split="val", training=False
)
test_loader = build_training_dataloader(
    benchmark, pipeline, config, split="test", training=False
)

engine = TrainingEngine(config, build_task_model(config))
history = engine.fit(train_loader, validation_loader)
test_metrics = engine.evaluate(test_loader)
```

The configured data adapter determines what `train`, `val`, and `test` mean.
Where the benchmark has no official validation set, its configured validation
partition must be carved from the official training data. Do not tune on test
metrics. The engine checks dataset identity and rejects sample IDs that occur
in both the train and validation/test passes.

## Resume and inference

`fit()` writes an immutable epoch checkpoint, `latest.json`, `best.json` when
validation improves, and structured `history.json` under `checkpoint_dir`.
Resume with a newly constructed engine using the same compatible task/model/
optimizer configuration:

```python
engine = TrainingEngine(config, build_task_model(config))
next_epoch = engine.resume("latest")
history = engine.fit(train_loader, validation_loader)
```

Resume restores model, optimizer, scheduler, AMP scaler when active, history,
Python/NumPy/PyTorch random states, and DataLoader generator states. Keep the
same data and loader construction for reproducible continuation. A model-only
checkpoint can be created with
`CheckpointManager.save_model_only(model, "inference.pt")` and loaded with
`CheckpointManager.load_model(model, path)`; model-only files cannot resume an
optimizer run.

## CPU, CUDA, and limits

CPU is supported and uses full precision. `mixed_precision: true` enables
autocast and gradient scaling only when CUDA is selected and available; on CPU
it safely falls back to full precision. The project does not install or select
a PyTorch wheel. Preserve the CUDA-enabled PyTorch build supplied by Colab or
Kaggle when installing other project dependencies.

Fused supervision is guarded more strictly than independent modality
classification: the config must set `target_source: fused` and
`aligned_multimodal: true`; every configured modality must be present for each
sample; and each sample must carry `metadata.alignment_verified: true` plus a
nonempty `alignment_id`. These fields are provenance assertions supplied by
the data producer. The engine cannot independently prove that the asserted
pairs or labels are semantically correct. The four independent benchmark
adapters do not satisfy this condition by themselves.

This phase provides reusable supervised classification infrastructure, not
large neural-network architectures, distributed training, regression,
multi-label objectives, or an experiment-tracking service. Reproducibility is
bounded by the same software, data, device, and deterministic-kernel support.
