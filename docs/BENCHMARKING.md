# Real Dataset Training and Benchmarking (Phases 09–10)

Phase 09 adds a local-only experiment runner for four separate classification
tasks. CIFAR-10 trains an image classifier, AG News trains a text classifier,
Speech Commands trains a word classifier, and UCF101 trains an action
classifier. Each task has its own model head and label mapping. These four
datasets are not paired examples and provide no evidence of cross-modal
semantic alignment or multimodal understanding.

The benchmark runner requires local datasets; acquisition is a separate step.
Use `scripts/acquire_datasets.py` for the four supported Phase 10 sources, or
place another compatible export locally and configure its path in
`configs/data.yaml`. Select a profile from `configs/benchmarking.yaml`.
Experiments validate selected records before training and fail on invalid
labels, duplicate IDs, split/group overlap, missing paths, or corrupt selected
media unless a run explicitly sets a documented decode-failure policy.
Acquisition, storage, and the actual Phase 10 smoke results are documented in
[REAL_DATA_EXPERIMENTS.md](REAL_DATA_EXPERIMENTS.md).

## Dataset acquisition, formats, and license status

| Dataset/task | Acquisition and required local layout | Labels and split policy | License/usage status |
|---|---|---|---|
| CIFAR-10 image classification | Get the Python archive from the [creator page](https://www.cs.toronto.edu/~kriz/cifar.html), extract data_batch_1 … data_batch_5 and test_batch, and place them under data/raw/images/cifar10/. This is the official 32×32 Python-pickle format. | Ten numeric classes. Official training batches are split into train/validation; the complete test_batch stays held out by default in benchmark profiles. | The creator page describes the data and asks users to cite it but does not state a license. Treat reuse and redistribution terms as unverified. |
| AG News text classification | Obtain the train/test Parquet export from the [dataset repository](https://huggingface.co/datasets/fancyzhx/ag_news). The adapter accepts split-prefixed Parquet files or train/ and test/ directories under data/raw/text/ag_news/. Install the optional ag_news extra for PyArrow. | Four topic IDs: World, Sports, Business, Sci/Tech. Official train remains separate from official test; validation is carved from official train. | The current dataset card marks the license unknown; it does not establish redistribution rights for article text. Review source terms before use, publication, or redistribution. |
| Speech Commands v0.02 audio classification | Download and extract the [official v0.02 archive](https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz) into data/raw/audio/speech_commands/. The root must contain validation_list.txt, testing_list.txt, and word folders of speaker-named WAV files. | The adapter uses the supplied train/validation/test assignments, speaker grouping, and one class per word folder. It excludes _background_noise_; it does not synthesize silence or collapse auxiliary words into unknown. | The [Google dataset card](https://huggingface.co/datasets/google/speech_commands) declares CC BY 4.0. Retain attribution and review the card's considerations for use. |
| UCF101 video classification | Follow the [official UCF101 page](https://www.crcv.ucf.edu/research/data-sets/ucf101/) to obtain videos and split lists. Put trainlist01.txt/testlist01.txt and class directories containing .avi files under data/raw/videos/ucf101/. Install the optional video extra to decode clips. | 101 action classes, official split protocol 1 by default. Validation is carved from official training with source-group separation. The official page asks researchers to use the three published splits and keep same-source groups on one side of a split. | The official page does not state dataset license or redistribution terms. Do not infer permission from academic use or another UCF dataset. |

configs/data.yaml records source URLs, revisions, roots, split settings, and
license status. Local archives without a verifiable version are recorded as
unversioned; the runner does not invent release identifiers. Confirm that
locally acquired files match the selected source and review current terms
before publishing or redistributing data or checkpoints.

## Small, medium, and full profiles

configs/benchmarking.yaml defines concrete profiles for every dataset:

- **Small:** 1,000 per development partition for CIFAR-10/AG News, 1,000 per
  Speech Commands development partition, or up to 1,010 UCF101 training
  examples; fewer epochs and smaller inputs.
- **Medium:** larger deterministic class-balanced training subsets and model
  inputs.
- **Full:** all available official training examples and configured epochs.

The exact batch size, epochs, model widths, image/video resolution, text token
length, audio sampling rate/duration, and worker settings live in the profile
YAML and are copied to each experiment record. The defaults use a separate
test_subset_limit: null, so all three scales evaluate on the same complete
official test partition. For a constrained run, change the test limit
explicitly and keep it identical across runs you plan to compare.
The Phase 10 smoke plan explicitly caps the official test partitions to keep
CPU runs bounded; its metrics are not full-test results.

Subset selection is deterministic, seed-controlled, and class-balanced by the
existing adapter. Limits apply per official partition. A subset smaller than
the number of classes may omit training examples for some classes; the runner
records a warning instead of concealing the omission. Validation is generated
only from training data where the dataset has no official validation split.
Speech Commands keeps the provided validation list. UCF101 validation is
group-aware. Test labels do not define the classifier vocabulary: CIFAR-10 and
AG News use configured class taxonomies, Speech Commands uses local word
folders, and UCF101 uses class index/directory metadata.

## Install and run

Use the existing PyTorch environment. Project requirements do not install or
select a CPU/CUDA PyTorch wheel:

~~~bash
pip install -r requirements-gpu.txt
pip install -e . --no-deps
~~~

Install optional readers only for datasets you intend to use:

~~~bash
pip install -e ".[ag_news]"  # Parquet/PyArrow
pip install -e ".[video]"    # OpenCV
~~~

Run a selected profile:

~~~bash
python scripts/run_benchmark.py run --dataset cifar10 --scale small --device auto
python scripts/run_benchmark.py run --dataset ag_news --scale small --device auto
python scripts/run_benchmark.py run --dataset speech_commands --scale small --device auto
python scripts/run_benchmark.py run --dataset ucf101 --scale small --device auto
~~~

Point at a different local dataset directory or select a reproducible seed:

~~~bash
python scripts/run_benchmark.py run --dataset cifar10 --scale small \
  --root-dir /path/to/cifar-10-batches-py --seed 123 --device cpu
~~~

Use a CUDA-capable existing PyTorch runtime with --device auto or --device
cuda. Mixed precision is enabled by the profiles and falls back to full
precision on CPU. The video full profile is compute- and storage-intensive;
start with small, especially on free notebook GPUs.

## Reports and error analysis

Each run creates an ignored output directory under experiments/benchmarks/:

- experiment.json: experiment ID/status, timestamps, dataset source and
  revision, license status, exact effective training/preprocessing settings,
  seed, subset policy, sample counts and stable hashes of each split, class
  mapping, hardware, history, evaluations, timings, parameter count, and
  checkpoint paths/sizes.
- dataset_manifest.json: the exact selected sample references, labels, split
  and group metadata, without media contents or expensive source-file checksums.
- checkpoints/: immutable epoch files and latest/best pointers from Phase 08.
- error_report.json: accuracy, precision, recall, F1, loss, fixed-order
  confusion matrix, per-class scores/support, class imbalance, and
  misclassified sample IDs with true/predicted labels.
- training_curves.json: train/validation loss, accuracy, F1, final loss gap,
  and a validation-loss-overfit indicator.

Reports store sample identifiers and class labels for error analysis; they do
not copy article text, audio, image pixels, or video frames. Training duration
includes fit work; inference duration includes DataLoader and preprocessing
time and is reported separately for validation and test. Exact bitwise
repeatability across different hardware/software stacks is not claimed.

## Resume and compare

To run a resumable segment, use --max-epochs-this-call. A partial segment
records validation only and does not compute test metrics. Resume from its
immutable checkpoint:

~~~bash
python scripts/run_benchmark.py run --dataset cifar10 --scale medium \
  --max-epochs-this-call 2 --device auto
python scripts/run_benchmark.py run --dataset cifar10 --scale medium \
  --resume-checkpoint experiments/benchmarks/<run>/checkpoints/epoch_000002.pt \
  --device auto
~~~

The runner requires the source experiment.json beside the checkpoint
directory and verifies the effective model/training and preprocessing
configuration, dataset revision, label mapping, split protocol, and hashes of
train, validation, and test sample IDs before resuming. It refuses to continue
if any of these changed. A completed run evaluates the held-out test set; do
not use partial test metrics for model selection.

Compare completed records only when their dataset, task, class mapping, and
exact test sample IDs match:

~~~bash
python scripts/run_benchmark.py compare \
  experiments/benchmarks/<run-a>/experiment.json \
  experiments/benchmarks/<run-b>/experiment.json
~~~

Small, medium, and full profiles are comparable by default because they share
the complete official test split. The comparison command refuses records with
different test hashes or label maps.

## Scope and known limits

This phase provides real-data preparation, task-specific training, and
evaluation workflows; a configured profile is not evidence that a real
benchmark was executed. A local dataset and its optional decoder must be
available. AG News uses the deterministic Phase 06 hash tokenizer and randomly
initialized encoders, not a pretrained language model. Audio is one-second
word classification; background-noise and silence examples are excluded.
UCF101 uses a small frame-sampling classifier rather than a large action
recognition network. These are baseline engineering workflows, not
state-of-the-art results. No cross-modal paired training is supported by these
independent benchmarks.
