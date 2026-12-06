"""Lightweight Streamlit demonstration interface for EVOX-AI."""


def main() -> None:
    try:
        import streamlit as st
    except ImportError as exc:
        raise ImportError(
            "Streamlit is required for the demo UI. Install with `pip install streamlit`."
        ) from exc

    st.title("EVOX-AI Multimodal Inference Demo")
    st.selectbox("Select Modality", ["image", "audio", "text", "video", "multimodal"])
    st.text_area("Enter Text Input", "")
    st.file_uploader("Upload Image / Audio / Video", type=["png", "jpg", "wav", "avi", "mp4"])
    if st.button("Run Inference"):
        st.info("Load a trained checkpoint via InferenceEngine to run predictions.")


if __name__ == "__main__":
    main()
