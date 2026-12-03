# EVOX-AI Evaluation Protocol

## 1. Train / Validation / Test Split Policy

- Default ratios (`configs/data.yaml`): `0.70` train / `0.15` validation / `0.15` test.
- Ratios must be in `[0.0, 1.0]` and sum to `1.0` (within `1e-6`).
- Splitting (`evox.data.splits.split_samples`) is deterministic for a fixed `seed`.

## 2. Leakage Prevention

- `group_aware=True` (default) groups samples by `sample.group_id` before splitting so related samples (e.g., frames from the same video or turns from the same conversation) never appear in multiple splits.
- **Small dataset limitation:** When the number of samples or groups is `< 3`, one or more splits may be empty because each indivisible unit is assigned to a single split.

## 3. Metrics Definitions

`evox.evaluation.metrics.compute_classification_metrics` computes:
- **Accuracy:** Fraction of exact label matches.
- **Precision, Recall, F1:** Computed via `sklearn.metrics.precision_recall_fscore_support` with `zero_division=0`.
- **Averaging:** Defaults to `"macro"` (unweighted mean across classes); `"micro"` and `"weighted"` are also supported.

## 4. Reproducibility & Protocol Interface

`ClassificationEvaluationProtocol` (`evox.evaluation.protocol`) requires `EvaluationMetadata` (`dataset_name`, `split_name`, `seed`, `average`) and returns an `EvaluationResult` containing `metrics`, `metadata`, and `num_samples`.

## 5. Limitations & Known Gaps

- Label stratification is not yet implemented.
- Only classification metrics are included in Sprint 04; retrieval, continual-learning forgetting, and multimodal alignment metrics will be added in later sprints.
