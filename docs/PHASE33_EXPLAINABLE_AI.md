# Phase 33: Explainable AI and Model Interpretability

## 1. Implemented Methods (`src/evox/evaluation/explainability.py`)
- **Image:** `grad_cam()`, `grad_cam_plus_plus()`, `integrated_gradients()`, `overlay_heatmap()`.
- **Text:** `token_leave_one_out_attribution()` (perturbation-based positive/negative token contributions).
- **Audio:** `audio_spectrogram_attribution()` (Integrated Gradients over log-Mel spectrograms + per-frame time importance).
- **Video:** `video_frame_attribution()` (gradient-based frame-level importance).
- **Multimodal (Phase 32):** `multimodal_modality_attribution()` (gradient * input sensitivity per available modality, supporting missing modalities and explicitly distinguishing sensitivity from causal proof).
- **Evaluation:** `deletion_insertion_auc()` and `explanation_stability()`.

## 2. Measured Evaluation (`experiments/phase33/explainability_metrics.json`)
- **Image (`ImageEncoder` + Linear, 32x32):** Grad-CAM `75.764 ms`, Grad-CAM++ `4.714 ms`, Integrated Gradients `16.624 ms`, stability cosine `0.9999`, deletion AUC `0.1054`, insertion AUC `0.1055`.
- **Text (leave-one-out):** `0.21 ms`
- **Audio (Integrated Gradients, 32 frames):** `6.061 ms`
- **Video (8-frame gradient importance):** `1.484 ms`
- **Multimodal (Phase 32 `MultimodalReasoningEngine`):** `812.735 ms` (image importance `0.1958`, text importance `0.8042`).

## 3. Limitations
- Gradient-based attributions measure local input sensitivity, not global causal proof.
- Untrained/randomly initialized heads (such as the demo image/audio/video heads in `run_phase33_explainability.py`) yield near-uniform class probabilities.
- **Phase 36 verification:** the saved Phase 33 metric artifact is a synthetic method smoke test. The script uses randomly initialized image/audio/video/multimodal models and a hand-written text scoring rule; its attribution scores/timings do not explain the deployed Phase 26–29 trained checkpoints.
