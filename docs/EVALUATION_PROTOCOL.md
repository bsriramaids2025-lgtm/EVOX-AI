# EVOX-AI Evaluation Protocol

## 1. Train / Validation / Test Split Policy

- Default ratios (`configs/data.yaml`): `0.70` train / `0.15` validation / `0.15` test. Values are validated as finite numbers in `[0.0, 1.0]` and must sum to `1.0` (within `1e-6`).
- `load_benchmark_samples()` keeps official partition membership. For CIFAR-10, AG News, and UCF101 it derives validation only from official training data; Speech Commands uses the source-provided train/validation/test lists. The configured `subset_limit` can cap every official partition, including test; use `null` for a full official test set.
- A derived split uses the configured train-to-validation ratio and seed. `test_ratio` does not move examples across official boundaries or set the official test count.
- `split_samples()` remains available for custom datasets and is deterministic for a fixed seed.

## 2. Leakage Prevention

- Custom splitting with `group_aware=True` groups samples by `sample.group_id` before splitting. Speech Commands speaker groups and UCF101 source groups are checked across returned partitions; UCF101 requires group-aware validation splitting.
- Official split lists are treated as authoritative. If a speaker or UCF101 source group appears across official partitions, loading fails rather than silently accepting leakage.
- **Small dataset limitation:** When the number of samples or groups is `< 3`, one or more splits may be empty because each indivisible unit is assigned to a single split.

## 3. Metrics Definitions

`evox.evaluation.metrics.compute_classification_metrics` computes:
- **Accuracy:** Fraction of exact label matches.
- **Precision, Recall, F1:** Computed via `sklearn.metrics.precision_recall_fscore_support` with `zero_division=0`.
- **Averaging:** Defaults to `"macro"` (unweighted mean across classes); `"micro"` and `"weighted"` are also supported.

## 4. Reproducibility & Protocol Interface

`ClassificationEvaluationProtocol` (`evox.evaluation.protocol`) requires `EvaluationMetadata` (`dataset_name`, `split_name`, `seed`, `average`) and returns an `EvaluationResult` containing `metrics`, `metadata`, and `num_samples`.

## 5. Initial Research Benchmark Plan (Sprint 05)

- **Per-Modality Evaluation:** Each modality is evaluated independently on its own benchmark task (CIFAR-10 image classification, Speech Commands v0.02 spoken-word folder classification, AG News topic classification, UCF101 action recognition) using `ClassificationEvaluationProtocol`.
- **Speech Commands task variant:** EVOX preserves the v0.02 word-folder labels and excludes long background-noise recordings by default. It does not map auxiliary words to `unknown` or synthesize one-second `silence` examples, so results must not be compared directly with the common 12-label keyword-spotting benchmark unless those transformations are explicitly added and recorded.
- **Cross-Modal Limits:** These four datasets come from unrelated domains and are **not** semantically aligned. Cross-modal fusion experiments must not claim semantic alignment across unaligned datasets; future aligned multimodal benchmarks will be introduced separately.
- **Reproducibility:** `BenchmarkLoadResult.save_manifest()` can record dataset source/revision, official split protocol, seed, label mapping, subset policy, preprocessing settings, file paths, groups, license status, and optional SHA-256 checksums. `EvaluationMetadata` and `set_seed()` should also be recorded for each experiment.

## 6. Limitations & Known Gaps

- Label stratification is not implemented for derived train/validation splits. Subset selection is class-balanced where the subset limit permits, but that does not guarantee each derived split contains every class.
- Only classification metrics are included in Sprint 04–05; retrieval, continual-learning forgetting, and multimodal alignment metrics will be added in later sprints.
- The four selected datasets are independently labeled tasks and do not provide cross-modal semantic alignment. No cross-modal fusion evaluation is implied.
