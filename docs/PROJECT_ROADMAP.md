# EVOX-AI Master Roadmap

Updated for Phase 39 verification on 2026-12-08.

## Completed implementation phases

Phases 01–33 and Phases 35–38 are recorded in the master project report and
phase documents. Phase 25.1 adds the audited Streamlit application; Phase 26
adds trained CIFAR-10 image classification; Phase 27 introduced calibration
helpers, and Phase 37 validates temperature scaling and OOD behavior using the
trained Phase 26 checkpoint. Phases 28–33 cover audio, video, evaluation,
optimization, reasoning, and explainability. Phase 34 adds class-balanced
replay and Online EWC.

## Incomplete evidence

- **Phase 34 CIFAR-10 continual-learning benchmark: INCOMPLETE.** No results are
  verified in the original phase. Phase 38 now supplies a separate, completed
  offline benchmark; see its report. The Phase 34 script history remains
  incomplete and no Phase 35 dataset retry was performed.
- **Phase 35 deployment: configuration complete, remote deployment unverified.**
  Docker CLI was unavailable on the implementation host; no cloud credentials
  or deployed service were used.
- **Phase 39 deployment verification:** local API readiness, auth, artifact,
  upload and image inference checks are documented in
  `PHASE39_DEPLOYMENT_VERIFICATION.md`. Docker verification remains blocked by
  the unavailable Docker executable. Cloud deployment was not attempted;
  Cloud Run artifact provisioning and project-specific values remain operator
  prerequisites.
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

1. **Phase 40 — Model quality and multimodal evaluation:** improve audio/video
   quality, train a real generic fusion head on paired data, and validate
   explainability methods against trained checkpoints.
2. **Phase 41 — Observability and load evaluation:** add request-level metrics,
   resource limits and rate controls, then report CPU latency and concurrency
   behavior using a reproducible workload.
