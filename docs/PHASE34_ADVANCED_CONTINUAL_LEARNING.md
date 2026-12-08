# Phase 34: Advanced Continual Learning and Catastrophic Forgetting Prevention

## 1. Implemented Methods
- Reused from Phase 15 (`src/evox/learning/continual.py`): `ReplayBuffer` (reservoir sampling), `EWC`, `lwf_distillation_loss`, and `RetentionMetrics`.
- Added in Phase 34 (`src/evox/learning/continual_advanced.py`):
  - `ClassBalancedReplayBuffer`: Per-class bounded reservoir replay buffer preventing class imbalance across sequential tasks.
  - `OnlineEWC`: Exponential moving average Fisher accumulation (`gamma * prev_fisher + new_fisher`) across sequential tasks.
- Benchmark script: `scripts/run_phase34_continual.py` (configured for 5-task Split CIFAR-10 quick mode: 500 train / 100 test per task, 2 epochs per task, seed 42).

## Benchmark Status
- **INCOMPLETE.** The configured CIFAR-10 benchmark was not completed, and no Phase 34 benchmark metrics are claimed. Phase 35 did not retry the prior dataset download, per instruction.

## 2. Test Results
- `tests/test_phase34_continual.py`: `3 passed` (class-balanced replay buffer, Online EWC penalty & EMA update, retention metrics matrix).
- Full suite (`pytest -q`): `187 passed, 2 skipped`.

## 3. Limitations
- The quick-benchmark settings are 500 train / 100 test samples per task and 2 epochs on CPU; these are configuration values, not completed benchmark results.

## Phase 38 completion record
- The prior benchmark status above is historical for Phase 34. Phase 38 completed a corrected offline CIFAR-10 comparison of all six methods; see [Phase 38 benchmark report](PHASE38_CONTINUAL_LEARNING_BENCHMARK.md) for the actual measurements, splits, checksums, and limitations.
- The Phase 38 runner does not use `download=True`; it verifies locally available official pickle batches and fails closed if they are missing or invalid.
