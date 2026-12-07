# EVOX-AI Master Roadmap

Updated for Phase 35 on 2026-12-07.

## Completed implementation phases

Phases 01–33 and Phase 35 implementation work is recorded in the project report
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

## Next phases

1. **Phase 36 — Reproducible Phase 34 benchmark:** obtain the required CIFAR-10
   archive, run the configured continual-learning benchmark, record
   checksums/splits/seeds and measured metrics, and compare replay/EWC baselines.
2. **Phase 37 — Deployment release verification:** build and scan the production
   images, validate model artifact provisioning, deploy to a billing-enabled
   Cloud Run project, verify health/inference from public endpoints, and record
   actual URLs and costs only after measurement.
3. **Phase 38 — Observability and load evaluation:** add request-level metrics,
   resource limits and rate controls, then report CPU latency and concurrency
   behavior using a reproducible workload.
