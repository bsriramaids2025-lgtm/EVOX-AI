"""Lightweight FastAPI REST API for EVOX-AI inference."""

from typing import Any


def create_app(engines: dict[str, Any] | None = None):
    """Create a FastAPI application for EVOX-AI model inference.

    Requires ``fastapi`` to be installed.
    """
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError as exc:
        raise ImportError(
            "FastAPI is required for the REST API. Install with `pip install fastapi uvicorn`."
        ) from exc

    app = FastAPI(title="EVOX-AI Inference API", version="0.1.0")
    registry = engines or {}

    class TextPredictRequest(BaseModel):
        texts: list[str]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/models")
    def list_models() -> dict[str, list[str]]:
        return {"models": sorted(registry.keys())}

    @app.post("/predict/text")
    def predict_text(req: TextPredictRequest) -> dict[str, Any]:
        if "text" not in registry:
            raise HTTPException(status_code=404, detail="Text model is not loaded.")
        if not req.texts:
            raise HTTPException(status_code=400, detail="texts must be non-empty.")
        return {"status": "ok", "num_inputs": len(req.texts)}

    @app.post("/predict/audio")
    async def predict_audio(file: Any = None) -> dict[str, Any]:
        from pathlib import Path
        import tempfile
        from fastapi import UploadFile
        from evox.deployment.ui_helpers import predict_speech_commands_audio

        if not isinstance(file, UploadFile):
            raise HTTPException(status_code=400, detail="Upload a WAV audio file.")
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            return predict_speech_commands_audio(tmp_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/predict/video")
    async def predict_video(file: Any = None) -> dict[str, Any]:
        from pathlib import Path
        import tempfile
        from fastapi import UploadFile
        from evox.deployment.ui_helpers import predict_ucf101_video

        if not isinstance(file, UploadFile):
            raise HTTPException(status_code=400, detail="Upload a video file.")
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            return predict_ucf101_video(tmp_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

    return app
