"""Lightweight Streamlit demonstration interface for EVOX-AI."""


def main() -> None:
    try:
        import streamlit as st
    except ImportError as exc:
        raise ImportError(
            "Streamlit is required for the demo UI. Install with `pip install streamlit`."
        ) from exc

    import numpy as np
    import torch
    from PIL import Image

    from evox import EVOX

    st.title("EVOX-AI Multimodal Inference Demo")
    modality = st.selectbox("Select Modality", ["image", "text", "multimodal (image + text)"])
    text_input = st.text_area("Enter Text Input", "Blue cotton shirt")
    uploaded_img = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

    if st.button("Run Inference"):
        model = EVOX.from_config("configs/evox.yaml")
        img_tensor = None
        tok_tensor = None
        mask_tensor = None

        if modality in ("image", "multimodal (image + text)"):
            if uploaded_img is not None:
                pil_img = Image.open(uploaded_img).convert("RGB").resize((64, 64))
                arr = np.asarray(pil_img, dtype=np.float32) / 255.0
                img_tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            else:
                img_tensor = torch.rand(1, 3, 64, 64)

        if modality in ("text", "multimodal (image + text)") and text_input.strip():
            ids = [abs(hash(w)) % 4999 + 1 for w in text_input.lower().split()[:32]]
            pad_len = 32 - len(ids)
            tok_tensor = torch.tensor([ids + [0] * pad_len], dtype=torch.long)
            mask_tensor = torch.tensor([[True] * len(ids) + [False] * pad_len], dtype=torch.bool)

        result = model.predict(image=img_tensor, text=tok_tensor, text_mask=mask_tensor)
        st.success(
            f"Prediction: {result.predictions[0]} | Confidence: {result.confidences[0]:.3f} | "
            f"Modalities: {result.used_modalities} | Latency: {result.latency_ms:.2f} ms"
        )


if __name__ == "__main__":
    main()
