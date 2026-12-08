# Phase 38 — Continual Learning Benchmark Completion

**Baseline:** `89d2c8a72f264ba98b65f5e237b576adab220f64`
**Dataset:** existing official CIFAR-10 Python batches; no download path used
**Mode:** full, CPU, seed 42; 600-second execution cap; all six methods completed

## Methodology

The experiment reuses `EWC`, `OnlineEWC`, `lwf_distillation_loss`,
`RetentionMetrics`, and `ClassBalancedReplayBuffer`. The existing `SmallCNN`
architecture and five two-class tasks are retained: `(0,1)`, `(2,3)`, `(4,5)`,
`(6,7)`, `(8,9)`. One fixed class order is used by every method.

The full run uses all 5,000 official training examples per class and all 1,000
official test examples per class. Per-task minibatch order and per-class subset
selection are deterministic from seed 42. Each method receives the same task
data and starts from the same seed-controlled initialization. Test data is used
only for per-task evaluation after training stages; there is no validation-based
model selection in this benchmark.

Full configuration: 5 epochs per task, batch size 128, Adam learning rate
0.003, EWC strength 20, Online EWC gamma 0.9, LwF temperature 2.0, replay
capacity 200 and replay minibatch up to 16. The timeout is checked during
minibatch training; partial runs retain completed method output and report an
incomplete status.

## Dataset verification and provenance

The runner reads only `data/raw/images/cifar10/data_batch_1..5` and
`test_batch` using the local Python pickle format. It rejects missing files,
unexpected shapes, non-`uint8` image arrays and invalid labels; it does not
import a download-enabled dataset API. SHA-256 checksums for each batch, dataset
counts and path are in `experiments/phase38/dataset_provenance.json`.

## Full-run results

Accuracy and retention metrics are means over the five task evaluations at the
final stage. The learning curve is current-task accuracy after each task.
Training time includes optimizer work plus replay and Fisher updates, and
excludes test evaluation. Method time includes training, model-copy/setup and
between-task evaluation. Inference time is average wall time for one task's
full test-set evaluation. Replay bytes count float32 image payload only, not
Python/object overhead.

| Method | Avg. final accuracy | Avg. forgetting | BWT | Training time (s) | Method time (s) | Inference / task eval (ms) | Replay items | Replay payload bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive sequential | 10.01% | 51.36% | -51.36% | 25.23 | 26.59 | 90.18 | 0 | 0 |
| EWC | 10.03% | 57.87% | -57.87% | 24.90 | 26.26 | 90.12 | 0 | 0 |
| Online EWC | 15.49% | 58.70% | -58.70% | 26.20 | 27.62 | 94.77 | 0 | 0 |
| LwF | 15.19% | 34.98% | -34.98% | 36.26 | 37.69 | 94.89 | 0 | 0 |
| Class-balanced replay | 11.22% | 54.36% | -54.36% | 27.98 | 29.43 | 96.35 | 200 | 2,457,600 |
| Hybrid (Online EWC + replay) | 16.10% | 50.92% | -50.92% | 29.43 | 30.89 | 96.79 | 200 | 2,457,600 |

The summed training time was 170.00 seconds and summed method time was 178.48
seconds. The complete run status is `complete`; all six methods finished
within the 600-second cap.
Per-stage accuracy matrices, task-learning accuracy, loss, exact method times,
inference timings and replay counts are in `per_method_metrics.json` and
`experiment_summary.json`; `comparison.csv` and `learning_curves.png` provide
the comparison views.

## Smoke and quick runs

Separate corrected artifacts are under `experiments/phase38/smoke/` (20 train
and 20 test examples per class, one epoch) and `experiments/phase38/quick/`
(500 train and 500 test examples per class, two epochs). These are pipeline
smoke/quick results and are not the full benchmark results above.

## Bug fix and tests

`ClassBalancedReplayBuffer` now enforces its total capacity even when the
number of labels exceeds the number of slots. In that impossible-to-represent-
all-classes boundary it retains at most `capacity` label buckets; equal quotas
and deterministic remainder allocation are used for represented classes.
Boundary tests cover capacities 0, 1 and 3 with more labels than slots.

Validation performed: Phase 34 tests **7 passed**; complete pytest suite
**207 passed, 2 skipped** (CUDA-only), and Python compilation passed. The
benchmark runs were CPU-only.

## Limitations

- This is a small CNN baseline and a short five-epoch-per-task experiment, not
  a modern CIFAR-10 continual-learning state-of-the-art comparison.
- The global 10-class output is evaluated without task identity or class
  masking. Final average accuracies are low (10.01–16.10%); retention metrics
  show substantial forgetting in every method.
- Results are one seed and one task order; run multiple seeds/orders before
  drawing general conclusions.
- Replay memory reports tensor payload only. Total process memory was not
  measured.
- Metrics are experiment outputs, not a deployment-quality model evaluation.

## Reproduction

From repository root with the local environment already installed:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase34_continual.py -q
.\.venv\Scripts\python.exe scripts/run_phase34_continual.py --mode smoke --timeout-seconds 180
.\.venv\Scripts\python.exe scripts/run_phase34_continual.py --mode quick --timeout-seconds 180
.\.venv\Scripts\python.exe scripts/run_phase34_continual.py --mode full --timeout-seconds 600
```

The experiment fails closed when the local CIFAR-10 batches are missing or
invalid; it never downloads or substitutes synthetic data.
