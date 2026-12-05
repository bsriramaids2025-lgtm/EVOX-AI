# Phase 10: Real Dataset Experiments

Phase 10 adds a local acquisition command and records small, independent
real-data experiments for CIFAR-10, AG News, Speech Commands v0.02, and UCF101
when their data and decoder are available. The command never uploads data.
Raw data, acquisition records, experiment reports, and checkpoints stay local
and are ignored by Git. Do not redistribute the datasets.

## Dataset terms and acquisition sources

| Dataset | Source and input layout | Terms recorded for this project |
|---|---|---|
| CIFAR-10 | [Creator page](https://www.cs.toronto.edu/~kriz/cifar.html); official Python archive with five `data_batch_*` files and `test_batch` | The creator page requests citation and publishes the archive, but does not state a dataset license. Local research acquisition only; do not infer commercial or redistribution rights. |
| AG News | [Hugging Face dataset](https://huggingface.co/datasets/fancyzhx/ag_news); separate train and test Parquet files with `text` and `label` columns | Dataset card labels the license `unknown`. Use only for the authorized local research experiment; do not redistribute article text or claim a permissive license. |
| Speech Commands v0.02 | [Google dataset card](https://huggingface.co/datasets/google/speech_commands) and official [archive](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz); word folders, `validation_list.txt`, and `testing_list.txt` | Dataset card declares CC BY 4.0. Retain attribution and review the terms for any reuse. `_background_noise_` is excluded; silence is not synthesized. |
| UCF101 | [Official UCF page](https://www.crcv.ucf.edu/research/data-sets/ucf101/); RAR videos plus official recognition split ZIP | The official page describes research use and asks users to follow three splits and keep source groups separate, but does not display a license. Keep use local and research-only under this task authorization; no redistribution or unrestricted rights are claimed. |

Acquisition manifests record source URLs, acquisition time, observed archive
size, SHA-256, official CIFAR MD5 where published, expected layout, and the
local raw root. Unknown/unstated terms remain marked as such in benchmark
records. An archive being downloadable is not treated as a license grant.

## Storage and compute planning

The acquisition command runs a free-space preflight before each dataset. Its
conservative peak estimates include the archive and extracted copy:

| Dataset | Approximate peak disk |
|---|---:|
| CIFAR-10 | 0.4 GiB |
| AG News | 0.3 GiB |
| Speech Commands v0.02 | 5.6 GiB |
| UCF101 | 14 GiB |
| All four | about 20.3 GiB |

The small CPU smoke profile uses batch sizes 32–64 for image/audio/text and 4
for video at four sampled frames and 112-pixel resolution. Activation and
decoder overhead vary by backend; use a GPU for larger video profiles. No
CUDA GPU was available in the local Phase 10 run. `configs/phase10_smoke.yaml`
sets explicit sample limits and epoch counts; it does not change the standard
small/medium/full profiles in `configs/benchmarking.yaml`.

## Environment setup

Keep the environment's existing PyTorch installation. The acquisition command
uses `requests`; AG News needs PyArrow and video decoding needs OpenCV:

```powershell
pip install -e . --no-deps
pip install pyarrow opencv-python-headless
```

Install the optional video decoder only if it is not already available. UCF101
RAR extraction also requires 7-Zip on PATH (or in the standard Windows
Program Files location). The acquisition script does not install system
software automatically.

For Colab/Kaggle, select a GPU runtime first, preserve its CUDA PyTorch wheel,
then install non-Torch project dependencies:

```bash
pip install -r requirements-gpu.txt
pip install -e . --no-deps
pip install pyarrow opencv-python-headless
```

The commands work from a notebook cell with `!` prefixes. Mount persistent
storage and set `--raw-root` and `--plan` paths to that storage before data
acquisition or a long run.

## Acquire and validate

Check storage manually as well as using the script's preflight. Acquire one
dataset at a time or request all four:

```powershell
python scripts/acquire_datasets.py cifar10
python scripts/acquire_datasets.py ag_news
python scripts/acquire_datasets.py speech_commands
python scripts/acquire_datasets.py ucf101
```

Use `all` only when the preflight's combined estimate is available. An
alternate directory can be selected with `--raw-root D:\datasets`, which
creates one dataset directory per name. Interrupted downloads retain `.part`
files and resume with HTTP Range when the source supports it. Existing
archives are reused; checksums and required directories are checked. The
official UCF extraction is normalized to class directories plus
`classInd.txt` and `trainlist0*.txt`/`testlist0*.txt` at the configured root.

Acquisition metadata is written under `data/manifests/acquisition_*.json`.
The benchmark runner writes a selected-sample manifest and hashes it inside
each experiment output. Raw files remain under `data/raw`; processed datasets
belong under `data/processed` and are not created by these classification
experiments.

## Run experiments

The Phase 10 smoke plan evaluates bounded, deterministic samples from each
dataset's official test partition. The selected test examples are not used
for model selection. Validation is drawn from official training data except
Speech Commands, whose official validation list is retained. UCF101 uses
official split 1 and group-aware validation. Run each task independently:

```powershell
python scripts/run_benchmark.py run --dataset cifar10 --scale small --plan configs/phase10_smoke.yaml --device cpu
python scripts/run_benchmark.py run --dataset ag_news --scale small --plan configs/phase10_smoke.yaml --device cpu
python scripts/run_benchmark.py run --dataset speech_commands --scale small --plan configs/phase10_smoke.yaml --device cpu
python scripts/run_benchmark.py run --dataset ucf101 --scale small --plan configs/phase10_smoke.yaml --device cpu
```

For CUDA, use `--device auto` or `--device cuda`. Increase scale explicitly
with `configs/benchmarking.yaml` when resources permit. Do not tune on the
official test results. To resume a segmented run, pass the checkpoint from its
previous record:

```powershell
python scripts/run_benchmark.py run --dataset cifar10 --scale small --plan configs/phase10_smoke.yaml --max-epochs-this-call 1
python scripts/run_benchmark.py run --dataset cifar10 --scale small --plan configs/phase10_smoke.yaml --resume-checkpoint experiments/phase10-smoke/<run>/checkpoints/epoch_000001.pt
```

## Reports and interpretation

Each run creates `experiment.json`, the selected sample manifest, training
curves, error analysis, and immutable checkpoints under
`experiments/phase10-smoke/`. The record captures source/version, split
counts, subset selection, label map, effective model and training settings,
seed, hardware, training/inference timing, metrics, parameter count, and
checkpoint bytes. Regular profiles fail strictly on corrupt media. The Phase
10 UCF smoke profile explicitly sets
`decode_failure_policy: exclude_and_report`: each failed sample ID, split, path, and decoder error is
stored in `experiment.json`, and filtered split counts are reported. No decode
failure is silently dropped.

Compare unrelated tasks descriptively after all runs complete:

```powershell
python scripts/run_benchmark.py compare --independent experiments/phase10-smoke/<image-run>/experiment.json experiments/phase10-smoke/<text-run>/experiment.json experiments/phase10-smoke/<audio-run>/experiment.json experiments/phase10-smoke/<video-run>/experiment.json --output experiments/phase10-smoke/comparison.json
```

Accuracy/F1 across different datasets, class vocabularies, and test samples do
not measure which modality is inherently better. These independent tasks are
not paired and provide no evidence of cross-modal learning or alignment. The
AG News baseline uses EVOX's deterministic hash tokenizer; hash IDs do not
encode pretrained word semantics.

## Actual Phase 10 results

These are completed real-data **small smoke experiments**, not full-scale
benchmarks. All used seed 2026, 3 epochs, and learning rate 0.0003. Test data
was drawn from each dataset's official test partition using the deterministic
class-balanced selector. Results below are from the final best-validation
checkpoint, not the last epoch.

| Dataset | Full official data / split counts | Experiment train/val/test | Batch | Best val accuracy / macro-F1 | Test accuracy | Test precision / recall / macro-F1 | Train / test-inference seconds | Parameters / checkpoint bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 60,000; 50,000 train / 10,000 test | 824 / 176 / 1,000 | 64 | 0.05682 / 0.01918 | 0.10300 | 0.04694 / 0.10300 / 0.03479 | 2.47 / 0.52 | 16,490 / 242,583 |
| AG News | 127,600; 120,000 train / 7,600 test | 824 / 176 / 1,000 | 32 | 0.30682 / 0.29660 | 0.32800 | 0.33228 / 0.32800 / 0.32263 | 6.18 / 0.36 | 2,037,252 / 24,539,146 |
| Speech Commands v0.02 | 105,829; 84,843 train / 9,981 validation / 11,005 test | 1,000 / 1,000 / 1,000 | 32 | 0.02900 / 0.00161 | 0.02800 | 0.00080 / 0.02857 / 0.00156 | 12.02 / 1.69 | 12,707 / 266,903 |
| UCF101 split 1 | 13,320; 9,537 train / 3,783 test | 823 / 183 / 1,005 | 4 | 0.00546 / 0.00014 | 0.00995 | 0.00010 / 0.00990 / 0.00020 | 71.29 / 22.34 | 17,685 / 278,679 |

All tasks ran on Windows 10, Python 3.11.15, PyTorch 2.15.0+cpu, and 12
reported CPU threads. CUDA was unavailable. Video decoding used
opencv-python-headless 5.1.0.95. The AG News text baseline uses deterministic
hashed token IDs without pretrained semantics. The very low CIFAR-10, Speech
Commands, and UCF101 scores (near their random-class baselines) show that these
small runs verify ingestion and the training/report path; they are not
competitive trained baselines. No medium or full profile was run.

The UCF smoke selection had 9 decode failures out of 2,020 selected train,
validation, and test candidates. The configured `exclude_and_report` policy
removed them before training, preserving the remaining official memberships;
the final split counts are shown above. Every path and decoder error is in the
UCF `experiment.json`. The failed strict preflight is also retained as a
separate `failed` record. The affected paths were:

- Train: `JumpingJack/v_JumpingJack_g20_c01.avi`,
  `TrampolineJumping/v_TrampolineJumping_g14_c01.avi`, and
  `WalkingWithDog/v_WalkingWithDog_g13_c05.avi`.
- Validation: `GolfSwing/v_GolfSwing_g22_c01.avi`.
- Test: `BaseballPitch/v_BaseballPitch_g07_c04.avi`,
  `SoccerJuggling/v_SoccerJuggling_g01_c02.avi`,
  `GolfSwing/v_GolfSwing_g05_c07.avi`,
  `SoccerJuggling/v_SoccerJuggling_g05_c06.avi`, and
  `GolfSwing/v_GolfSwing_g07_c05.avi`.

The independent-task comparison is at
`experiments/phase10-smoke/comparison.json`. These accuracy and F1 values are
not directly comparable across datasets or modalities and do not establish
multimodal understanding. Exact class-wise metrics, confusion matrices,
misclassified sample IDs, curves, hardware metadata, and best checkpoint
paths are retained in each local `experiments/phase10-smoke/<run>/` directory.
Full partitions were parsed and validated, but the final test metrics above
use only the explicit small profile subsets.
