# Phase 34: Advanced Continual Learning and Catastrophic Forgetting Prevention

## 1. Implemented Methods
- Reused from Phase 15 (`src/evox/learning/continual.py`): `ReplayBuffer` (reservoir sampling), `EWC`, `lwf_distillation_loss`, and `RetentionMetrics`.
- Added in Phase 34 (`src/evox/learning/continual_advanced.py`):
  - `ClassBalancedReplayBuffer`: Per-class bounded reservoir replay buffer preventing class imbalance across sequential tasks.
  - `OnlineEWC`: Exponential moving average Fisher accumulation (`gamma * prev_fisher + new_fisher`) across sequential tasks.
- Benchmark script: `scripts/run_phase34_continual.py` (5-task Split CIFAR-10 quick mode: 500 train / 100 test per task, 2 epochs per task, seed 42).

## 2. Test Results
- `tests/test_phase34_continual.py`: `3 passed` (class-balanced replay buffer, Online EWC penalty & EMA update, retention metrics matrix).
- Full suite (`pytest -q`): `187 passed, 2 skipped`.

## 3. Limitations
- Quick-benchmark mode uses 500 train / 100 test samples per task and 2 epochs on CPU for practical execution time; results are not full-scale CIFAR-10 performance.
