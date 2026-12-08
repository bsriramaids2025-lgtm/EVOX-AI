"""EVOX-AI Futuristic Multimodal AI Platform (Streamlit Application)."""

from __future__ import annotations

import os
import requests
from types import SimpleNamespace

import streamlit as st
import torch

from evox import EVOX, __version__
from evox.deployment.ui_helpers import (
    get_system_status,
    load_json_safe,
    predict_ag_news_text,
    predict_speech_commands_audio,
    predict_ucf101_video,
    preprocess_image_file,
    run_evox_inference,
)

FUTURISTIC_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at 15% 15%, #0d1630 0%, #060913 55%, #04060d 100%);
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090e1f 0%, #050811 100%);
    border-right: 1px solid rgba(0, 210, 255, 0.18);
}
.evox-card {
    background: rgba(15, 23, 42, 0.65);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(0, 210, 255, 0.22);
    border-radius: 14px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 24px rgba(0, 210, 255, 0.06);
}
.evox-title {
    background: linear-gradient(90deg, #00d2ff 0%, #7c3aed 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
    font-size: 2.0rem;
    letter-spacing: -0.02em;
}
.evox-badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(0, 210, 255, 0.12);
    border: 1px solid rgba(0, 210, 255, 0.35);
    color: #38bdf8;
}
</style>
"""

NAV_SECTIONS = [
    "Overview Dashboard",
    "Image Intelligence",
    "Audio Intelligence",
    "Text Intelligence",
    "Video Intelligence",
    "Multimodal Intelligence",
    "Cross-Modal Retrieval",
    "Continual Learning",
    "Model Laboratory",
    "Analytics",
    "Settings",
]


@st.cache_resource
def get_evox_model() -> EVOX:
    return EVOX.from_config("configs/evox.yaml")


def _predict_image(image_bytes: bytes):
    """Use the configured API in hosted deployments, with local inference fallback."""
    base_url = os.getenv("EVOX_API_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        from evox.deployment.production import load_image_model
        from evox.vision import preprocess_image

        image_model = load_image_model(
            os.getenv("EVOX_IMAGE_CHECKPOINT", "src/evox/assets/cifar10_classifier.pt"),
            os.getenv("EVOX_IMAGE_CALIBRATION", "src/evox/assets/cifar10_calibration_phase37.json"),
            os.getenv("EVOX_CONFIG_PATH", "configs/evox.yaml"),
        )
        return image_model.predict_image(preprocess_image(image_bytes))
    headers = {}
    token = os.getenv("EVOX_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = requests.post(
            f"{base_url}/predict/image", files={"file": ("upload.png", image_bytes, "image/png")},
            headers=headers, timeout=60,
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise RuntimeError("Image inference service is unavailable.") from exc
    return SimpleNamespace(
        predicted_class=data["predicted_class"], class_id=data["class_id"], confidence=data["confidence"],
        calibrated_confidence=data.get("calibrated_confidence"), is_ood=data.get("is_ood"),
        ood_threshold=data.get("ood_threshold"), temperature=data.get("temperature"),
        top5=data["top5"], latency_ms=data["latency_ms"],
    )


def _render_result(res) -> None:
    if not getattr(res, "checkpoint_loaded", False):
        st.warning(
            "This generic fusion head has no trained checkpoint. Its class and confidence outputs are not "
            "meaningful model predictions, and its OOD flag is not validated; use this panel only to inspect "
            "the untrained integration path."
        )
        st.caption(f"Inputs processed: {', '.join(res.used_modalities)} · {res.latency_ms:.2f} ms")
        return
    ood_flag = bool(getattr(res, "is_ood", [False])[0])
    ood_badge = '<span class="evox-badge" style="border-color:#f59e0b;color:#fbbf24;">OOD WARNING: Low Confidence</span>' if ood_flag else ""
    st.markdown(
        f"""
        <div class="evox-card">
            <span class="evox-badge">INFERENCE COMPLETE</span> {ood_badge}
            <p style="margin-top:0.6rem;">
                <b>Predicted Class:</b> {res.predictions[0]} &nbsp;|&nbsp;
                <b>Confidence:</b> {res.confidences[0]:.3f} &nbsp;|&nbsp;
                <b>Modalities:</b> {', '.join(res.used_modalities)} &nbsp;|&nbsp;
                <b>Latency:</b> {res.latency_ms:.2f} ms
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="EVOX-AI Platform", layout="wide")
    st.markdown(FUTURISTIC_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<div class="evox-title">EVOX-AI</div>', unsafe_allow_html=True)
        st.caption(f"Multimodal Intelligence Platform • v{__version__}")
        st.divider()
        section = st.radio("Navigation", NAV_SECTIONS, label_visibility="collapsed")
        st.divider()
        status = get_system_status()
        st.caption(f"Compute: `{status['device'].upper()}` | OpenCV: `{'Ready' if status['cv2_available'] else 'Missing'}`")

    hosted_api = os.getenv("EVOX_API_BASE_URL", "").strip().rstrip("/")
    if hosted_api:
        try:
            api_status = requests.get(f"{hosted_api}/health/ready", timeout=5).json()
            status["image_checkpoint_available"] = api_status.get("models", {}).get("image") == "available"
            status["image_calibration_available"] = api_status.get("models", {}).get("image_calibration") == "available"
        except (requests.RequestException, ValueError):
            status["image_checkpoint_available"] = False

    model = get_evox_model()

    if section == "Overview Dashboard":
        st.markdown('<div class="evox-title">EVOX-AI Command Center</div>', unsafe_allow_html=True)
        st.caption("Experience-Driven Self-Adaptive Multimodal Intelligence")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Active Device", status["device"].upper())
        c2.metric("Text Checkpoint", "Trained (AG News)" if status["text_checkpoint_available"] else "Untrained")
        c3.metric("Image Checkpoint", "Trained (CIFAR-10)" if status["image_checkpoint_available"] else "Untrained")
        c4.metric("Fusion Architecture", model.fusion_type)
        c5.metric("Video Backend (cv2)", "Ready" if status["cv2_available"] else "Not Installed")

        final_res = load_json_safe("experiments/final/final_results.json")
        if final_res:
            st.subheader("Measured Benchmark Accuracy")
            chart_data = {
                "CIFAR-10 (P11)": 0.380,
                "AG News (P25.1)": 0.682,
                "Speech Cmd (P11)": 0.1086,
                "Fashion 5k Fusion (P14)": 0.9853,
                "Transformer Fusion (P22)": 0.9536,
            }
            st.bar_chart(chart_data)
            with st.expander("Diagnostics (Raw Benchmark JSON)"):
                st.json(final_res)

    elif section == "Image Intelligence":
        st.header("Image Intelligence")
        st.caption("Trained CIFAR-10 classifier • RGB input resized to 32×32 and normalized with CIFAR-10 channel statistics.")
        if not status["image_checkpoint_available"]:
            st.warning("Trained CIFAR-10 checkpoint is missing. Run `python scripts/train_cifar10_vision.py`.")
        if not status["image_calibration_available"]:
            st.info("Temperature calibration and OOD warnings are unavailable until the checkpoint-matched Phase 37 artifact is installed.")
        up = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg", "webp", "bmp"], key="cifar10_image")
        if up is not None:
            image_bytes = up.getvalue()
            st.image(image_bytes, caption=up.name, width=300)
        if st.button("Run Image Inference", disabled=not status["image_checkpoint_available"]):
            if up is None:
                st.warning("Please upload an image file first.")
            else:
                try:
                    result = _predict_image(image_bytes)
                    if result.is_ood is True:
                        st.warning(
                            f"This image may be unfamiliar to the CIFAR-10 classifier "
                            f"(calibrated confidence {result.calibrated_confidence:.1%}, "
                            f"OOD threshold {result.ood_threshold:.1%}). Top class: **{result.predicted_class}**."
                        )
                    elif result.calibrated_confidence is not None:
                        st.success(
                            f"Predicted class: **{result.predicted_class}** · "
                            f"calibrated confidence **{result.calibrated_confidence:.1%}**"
                        )
                    else:
                        st.success(
                            f"Predicted class: **{result.predicted_class}** · "
                            f"original confidence **{result.confidence:.1%}**"
                        )
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Inference latency", f"{result.latency_ms:.2f} ms")
                    c2.metric("Original confidence", f"{result.confidence:.1%}")
                    c3.metric(
                        "Calibrated confidence",
                        f"{result.calibrated_confidence:.1%}"
                        if result.calibrated_confidence is not None
                        else "Unavailable",
                    )
                    if result.temperature is not None:
                        st.caption(
                            f"Temperature T = {result.temperature:.4f} · "
                            "OOD detection based on calibration-set ID coverage."
                        )
                    st.subheader("Top 5 predictions")
                    st.dataframe(
                        [{"Rank": rank, "Class": item["class_name"], "Confidence": item["confidence"]}
                         for rank, item in enumerate(result.top5, start=1)],
                        hide_index=True, width="stretch",
                    )
                    st.session_state.setdefault("image_prediction_history", []).insert(0, {
                        "image": image_bytes, "filename": up.name, "class": result.predicted_class,
                        "confidence": (
                            result.calibrated_confidence
                            if result.calibrated_confidence is not None
                            else result.confidence
                        ),
                        "is_ood": result.is_ood, "latency_ms": result.latency_ms,
                    })
                    st.session_state.image_prediction_history = st.session_state.image_prediction_history[:10]
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))
        history = st.session_state.get("image_prediction_history", [])
        if history:
            st.subheader("Recent prediction history")
            cols = st.columns(min(5, len(history)))
            for index, record in enumerate(history):
                with cols[index % len(cols)]:
                    ood_label = " · possible OOD" if record.get("is_ood") else ""
                    st.image(
                        record["image"],
                        caption=(
                            f"{record['filename']} · {record['class']} "
                            f"({record['confidence']:.0%}){ood_label}"
                        ),
                        width="stretch",
                    )

    elif section == "Audio Intelligence":
        st.header("Audio Intelligence (Speech Commands)")
        st.warning("The Phase 28 model scored 8.0% test accuracy on 35 classes (chance baseline: 2.9%); treat individual predictions as experimental.")
        up = st.file_uploader("Upload Audio (WAV)", type=["wav"])
        if up is not None:
            st.audio(up)
        if st.button("Run Audio Inference"):
            if up is None:
                st.warning("Please upload a WAV file first.")
            elif status["audio_checkpoint_available"]:
                import tempfile
                from pathlib import Path

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(up.getvalue())
                    tmp_path = Path(tmp.name)
                try:
                    out = predict_speech_commands_audio(
                        tmp_path,
                        ckpt_path=os.getenv("EVOX_AUDIO_CHECKPOINT", "experiments/phase28/speech_commands_audio.pt"),
                    )
                    st.success(
                        f"Predicted Command: **{out['label']}** | Confidence: **{out['confidence']:.3f}** | "
                        f"Latency: {out['latency_ms']:.2f} ms"
                    )
                    st.json(out["top_k"])
                finally:
                    tmp_path.unlink(missing_ok=True)
            else:
                st.warning("Trained Speech Commands checkpoint not found. Run `python scripts/train_speech_commands_audio.py`.")

    elif section == "Text Intelligence":
        st.header("Text Intelligence (AG News)")
        st.caption("Phase 25.1 reported 68.2% accuracy; evaluation details are limited in the saved metrics artifact.")
        txt = st.text_area("Enter Text", "Apple announces new silicon chip for laptops")
        if st.button("Run Text Inference"):
            if not txt.strip():
                st.warning("Please enter non-empty text.")
            elif status["text_checkpoint_available"]:
                out = predict_ag_news_text(
                    txt,
                    ckpt_path=os.getenv("EVOX_TEXT_CHECKPOINT", "experiments/phase25_1/ag_news_text.pt"),
                    vocab_path=os.getenv("EVOX_TEXT_VOCABULARY", "experiments/phase25_1/ag_news_vocab.json"),
                )
                st.success(
                    f"Category: **{out['label']}** | Confidence: **{out['confidence']:.3f}** | "
                    f"Latency: {out['latency_ms']:.2f} ms | Checkpoint: Trained"
                )
            else:
                st.warning("Trained AG News checkpoint not found. Run `python scripts/train_ag_news_text.py`.")

    elif section == "Video Intelligence":
        st.header("Video Intelligence")
        st.warning("The Phase 29 checkpoint was evaluated on only 7 clips from a 5-class subset (top-1 28.6%, macro F1 8.9%); predictions are exploratory.")
        up = st.file_uploader("Upload Video", type=["mp4", "avi"])
        if up is not None:
            st.video(up)
        if not status["cv2_available"]:
            st.warning("Real video frame decoding is unavailable because `opencv-python` (`cv2`) is not installed in `.venv`.")
        if st.button("Run Video Inference"):
            if up is None:
                st.warning("Please upload a video file first.")
            elif not status["video_checkpoint_available"] or not status["cv2_available"]:
                st.warning("A trained UCF101 checkpoint and OpenCV decoder are required.")
            else:
                import tempfile
                from pathlib import Path

                suffix = Path(up.name).suffix.lower() or ".mp4"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(up.getvalue())
                    tmp_path = Path(tmp.name)
                try:
                    out = predict_ucf101_video(
                        tmp_path,
                        ckpt_path=os.getenv("EVOX_VIDEO_CHECKPOINT", "experiments/phase29/ucf101_video.pt"),
                    )
                    st.write(f"Predicted action: **{out['label']}** · confidence {out['confidence']:.1%} · {out['latency_ms']:.1f} ms")
                    st.json(out["top_k"])
                except (ValueError, RuntimeError, FileNotFoundError) as exc:
                    st.error(f"Video could not be processed: {exc}")
                finally:
                    tmp_path.unlink(missing_ok=True)

    elif section == "Multimodal Intelligence":
        st.header("Multimodal Intelligence Workspace")
        col1, col2 = st.columns(2)
        with col1:
            up_img = st.file_uploader("Image Input (optional)", type=["png", "jpg", "jpeg"], key="mm_img")
        with col2:
            mm_txt = st.text_area("Text Input (optional)", "Classic leather wristwatch", key="mm_txt")
        if st.button("Run Multimodal Fusion"):
            img_t = preprocess_image_file(up_img) if up_img is not None else None
            if img_t is None and not mm_txt.strip():
                st.warning("Provide at least one modality (image or text).")
            else:
                _render_result(run_evox_inference(model, image=img_t, text_str=mm_txt))

    elif section == "Cross-Modal Retrieval":
        st.header("Cross-Modal Retrieval")
        p21 = load_json_safe("experiments/phase21/comparison.json")
        if p21:
            st.subheader("Phase 21 Measured Image-Text Retrieval")
            st.json(p21)
        p32 = load_json_safe("experiments/phase32/reasoning_metrics.json")
        if p32:
            st.subheader("Phase 32 Paired Product Image-Text Retrieval")
            st.caption(
                "Recall@10 was 12.0% image-to-text and 10.8% text-to-image on 250 held-out pairs. "
                "Text uses hashed bag-of-words and image features use a frozen random encoder; results are exploratory."
            )
            st.json({"retrieval_i2t": p32.get("retrieval_i2t"), "retrieval_t2i": p32.get("retrieval_t2i")})
        st.info("Audio-text and video-text retrieval are unavailable (no genuine paired datasets in repository).")

    elif section == "Continual Learning":
        st.header("Continual Learning & Forgetting Prevention")
        p15 = load_json_safe("experiments/phase15/comparison.json")
        if p15:
            st.json(p15)

    elif section == "Model Laboratory":
        st.header("Model Laboratory")
        st.write("**Configured Encoders:**", list(model.encoders.keys()))
        st.write("**Fusion Module:**", type(model.fusion).__name__)
        st.write("**Total Parameters:**", sum(p.numel() for p in model.parameters()))

    elif section == "Analytics":
        st.header("Experiment Analytics")
        p22 = load_json_safe("experiments/phase22/comparison.json")
        if p22:
            st.subheader("Phase 22 Fusion Comparison")
            st.json(p22)

    elif section == "Settings":
        st.header("System Settings")
        st.json(status)
        st.write("**EVOX Version:**", __version__)


if __name__ == "__main__":
    main()
