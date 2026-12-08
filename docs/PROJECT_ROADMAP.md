# EVOX-AI Master Roadmap

Updated for Phase 37 on 2026-12-08.

## Completed implementation phases

Phases 01–33 and Phases 35–37 are recorded in the master project report and
phase documents. Phase 25.1 adds the audited Streamlit application; Phase 26
adds trained CIFAR-10 image classification; Phase 27 introduced calibration
helpers, and Phase 37 validates temperature scaling and OOD behavior using the
trained Phase 26 checkpoint. Phases 28–33 cover audio, video, evaluation,
optimization, reasoning, and explainability. Phase 34 adds class-balanced
replay and Online EWC.

## Incomplete evidence

- **Phase 34 CIFAR-10 continual-learning benchmark: INCOMPLETE.** No results are
  verified. Do not cite benchmark metrics until the run is completed with a
  documented split and report. Phase 35 did not retry its dataset download.
- **Phase 35 deployment: configuration complete, remote deployment unverified.**
  Docker CLI was unavailable on the implementation host; no cloud credentials
  or deployed service were used.
- Optional text/audio/video checkpoints and decoders remain environment-owned
  artifacts; production responses must indicate when they are unavailable.
- **Phase 27's original calibration/OOD results remain invalid** because its
  experiment used a random model and synthetic noise. Phase 37 replaces them
  with a checkpoint-bound experiment: temperature `0.9053`; final-test ECE
  `0.02275 → 0.00968`, NLL `0.59386 → 0.59164`, Brier `0.29070 → 0.28977`;
  Fashion-MNIST OOD AUROC `0.68157 → 0.67883`. At the 95% ID-coverage target,
  OOD detection was only `12.26%`; treat OOD detection as weak and limited to
  this dataset. See the Phase 37 protocol for prior test-set reuse caveats.
- **Phase 33 explainability evidence: synthetic smoke test only.** It did not
  explain the trained modality checkpoints.
- The generic EVOX fusion checkpoint remains unset. Phase 36 UI now labels that
  generic output as untrained and does not show its class/confidence as a
  meaningful prediction.

## Next phases

1. **Phase 38 — Phase 34 benchmark:** run the configured continual-learning
   benchmark only with local data already present; do not retry downloads
   automatically. Record checksums/splits/seeds and measured replay/EWC results.
2. **Phase 39 — Deployment release verification:** build and scan the production
   images, validate model artifact provisioning, deploy to a billing-enabled
   Cloud Run project, verify health/inference from public endpoints, and record
   actual URLs and costs only after measurement.
3. **Phase 40 — Model quality and multimodal evaluation:** improve audio/video
   quality, train a real generic fusion head on paired data, and validate
   explainability methods against trained checkpoints.
4. **Phase 41 — Observability and load evaluation:** add request-level metrics,
   resource limits and rate controls, then report CPU latency and concurrency
   behavior using a reproducible workload.
