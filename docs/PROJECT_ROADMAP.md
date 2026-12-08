# EVOX-AI Master Roadmap

Updated for Phase 36 on 2026-12-08.

## Completed implementation phases

Phases 01–33, Phase 35, and Phase 36 QA work is recorded in the project report
and phase documents. Phase 25.1 adds the audited Streamlit application; Phase
26 adds trained CIFAR-10 image classification; Phase 27 adds calibration/OOD
support; Phases 28–33 cover audio, video, evaluation, optimization, reasoning,
and explainability. Phase 34 adds class-balanced replay and Online EWC.

## Incomplete evidence

- **Phase 34 CIFAR-10 continual-learning benchmark: INCOMPLETE.** No results are
  verified. Do not cite benchmark metrics until the run is completed with a
  documented split and report. Phase 35 did not retry its dataset download.
- **Phase 35 deployment: configuration complete, remote deployment unverified.**
  Docker CLI was unavailable on the implementation host; no cloud credentials
  or deployed service were used.
- Optional text/audio/video checkpoints and decoders remain environment-owned
  artifacts; production responses must indicate when they are unavailable.
- **Phase 27 calibration/OOD evidence: unverified for the trained Phase 26
  checkpoint.** The recorded experiment used a random model and synthetic OOD
  noise; no compatible calibration artifact is installed.
- **Phase 33 explainability evidence: synthetic smoke test only.** It did not
  explain the trained modality checkpoints.
- The generic EVOX fusion checkpoint remains unset. Phase 36 UI now labels that
  generic output as untrained and does not show its class/confidence as a
  meaningful prediction.

## Next phases

1. **Phase 37 — Valid Phase 27 calibration/OOD evaluation:** calibrate the
   trained Phase 26 checkpoint with disjoint calibration/final-test sets and a
   documented OOD dataset; persist a checkpoint-bound artifact only after
   verified evaluation.
2. **Phase 38 — Phase 34 benchmark:** run the configured continual-learning
   benchmark only with local data already present; do not retry downloads
   automatically. Record checksums/splits/seeds and measured replay/EWC results.
3. **Phase 39 — Deployment release verification:** build and scan the production
   images, validate model artifact provisioning, deploy to a billing-enabled
   Cloud Run project, verify health/inference from public endpoints, and record
   actual URLs and costs only after measurement.
4. **Phase 40 — Observability and load evaluation:** add request-level metrics,
   resource limits and rate controls, then report CPU latency and concurrency
   behavior using a reproducible workload.
