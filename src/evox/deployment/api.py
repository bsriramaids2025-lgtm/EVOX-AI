"""Lightweight FastAPI REST API for EVOX-AI inference."""

from __future__ import annotations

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

    return app
