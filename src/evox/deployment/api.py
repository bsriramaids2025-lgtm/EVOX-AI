"""Production-ready FastAPI interface for optional EVOX inference models."""

import hmac
import json
import logging
import time
import uuid
from typing import Any


def create_app(engines: dict[str, Any] | None = None, *, settings=None):
    """Create the API. Optional models are reported as unavailable until used."""
    try:
        from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse, Response
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ImportError("FastAPI and python-multipart are required for the REST API.") from exc

    from evox.deployment.production import ProductionSettings

    config = settings or ProductionSettings.from_env()
    class JsonLogFormatter(logging.Formatter):
        def format(self, record):
            entry = {"timestamp": self.formatTime(record), "level": record.levelname,
                     "logger": record.name, "message": record.getMessage()}
            return json.dumps(entry, ensure_ascii=True)

    log = logging.getLogger("evox.api")
    log.setLevel(config.log_level)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        log.addHandler(handler)
        log.propagate = False
    registry = engines if engines is not None else {}
    app = FastAPI(title="EVOX-AI Inference API", version="0.2.0")
    app.state.settings = config
    if config.cors_origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=list(config.cors_origins), allow_credentials=False,
            allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        )

    class TextPredictRequest(BaseModel):
        texts: list[str] = Field(min_length=1, max_length=32)

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))[:100]
        started = time.perf_counter()
        content_length = request.headers.get("content-length")
        if content_length and request.url.path.startswith("/predict/"):
            try:
                if int(content_length) > config.max_upload_bytes + 1024 * 1024:
                    return Response(status_code=413)
            except ValueError:
                return Response(status_code=400)
        try:
            response = await call_next(request)
        except Exception:
            log.exception("request_failed request_id=%s path=%s", request_id, request.url.path)
            raise
        response.headers["X-Request-ID"] = request_id
        log.info("request_complete request_id=%s method=%s path=%s status=%s latency_ms=%.2f",
                 request_id, request.method, request.url.path, response.status_code,
                 (time.perf_counter() - started) * 1000)
        return response

    def authorize(authorization: str | None) -> None:
        if config.api_token is None:
            return
        expected = f"Bearer {config.api_token}"
        if authorization is None or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="Valid bearer token required.", headers={"WWW-Authenticate": "Bearer"})

    async def read_upload(file: UploadFile, allowed: set[str]) -> bytes:
        if file.content_type not in allowed:
            raise HTTPException(status_code=415, detail="Unsupported upload content type.")
        data = await file.read(config.max_upload_bytes + 1)
        if len(data) > config.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds configured size limit.")
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        return data

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready() -> dict[str, Any]:
        from pathlib import Path
        from evox.deployment.production import image_calibration_status

        image_ready = Path(config.image_checkpoint).is_file()
        calibration = image_calibration_status(config.image_checkpoint, config.image_calibration)
        ready = image_ready and calibration != "incompatible"
        return JSONResponse(status_code=200 if ready else 503, content={
            "status": "ready" if ready else "not_ready",
            "models": {
                "image": "available" if image_ready else "unavailable",
                "image_calibration": calibration,
                "text": "available" if Path(config.text_checkpoint).is_file() and Path(config.text_vocabulary).is_file() else "unavailable",
                "audio": "available" if Path(config.audio_checkpoint).is_file() else "unavailable",
                "video": "available" if Path(config.video_checkpoint).is_file() else "unavailable",
            },
        })

    @app.get("/models")
    def list_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        authorize(authorization)
        from pathlib import Path

        paths = {
            "image": (config.image_checkpoint,),
            "text": (config.text_checkpoint, config.text_vocabulary),
            "audio": (config.audio_checkpoint,),
            "video": (config.video_checkpoint,),
        }
        models = {name: "available" if all(Path(path).is_file() for path in required) else "unavailable"
                  for name, required in paths.items()}
        from evox.deployment.production import image_calibration_status

        models["image_calibration"] = image_calibration_status(
            config.image_checkpoint, config.image_calibration
        )
        models.update({name: "available" for name in registry})
        return {"models": sorted(models), "status": models}

    @app.post("/predict/text")
    def predict_text(req: TextPredictRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        authorize(authorization)
        if any(not text.strip() or len(text) > 20_000 for text in req.texts):
            raise HTTPException(status_code=422, detail="texts must be non-empty and no longer than 20000 characters.")
        engine = registry.get("text")
        if engine is not None:
            if hasattr(engine, "predict"):
                return {"status": "ok", "predictions": [engine.predict(item) for item in req.texts]}
            return {"status": "ok", "num_inputs": len(req.texts)}
        from pathlib import Path

        if not Path(config.text_checkpoint).is_file() or not Path(config.text_vocabulary).is_file():
            raise HTTPException(status_code=404, detail="Text model is not loaded.")
        from evox.deployment.ui_helpers import predict_ag_news_text

        try:
            return {
                "status": "ok",
                "predictions": [
                    predict_ag_news_text(item, config.text_checkpoint, config.text_vocabulary)
                    for item in req.texts
                ],
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Text input could not be processed.") from exc

    @app.post("/predict/image")
    async def predict_image(file: UploadFile = File(...), authorization: str | None = Header(default=None)):
        authorize(authorization)
        data = await read_upload(file, {"image/jpeg", "image/png", "image/webp", "image/bmp"})
        try:
            from evox.deployment.production import load_image_model
            from evox.vision import preprocess_image

            model = load_image_model(config.image_checkpoint, config.image_calibration, config.config_path)
            result = model.predict_image(preprocess_image(data))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail="Image classifier checkpoint is unavailable.") from exc
        except ValueError as exc:
            from evox.vision import CalibrationArtifactError

            if isinstance(exc, CalibrationArtifactError):
                raise HTTPException(status_code=503, detail="Image calibration artifact is incompatible.") from exc
            raise HTTPException(status_code=422, detail="Image could not be decoded or is incompatible.") from exc
        except Exception as exc:
            log.exception("image_inference_failed")
            raise HTTPException(status_code=500, detail="Image inference failed.") from exc
        return {
            "status": "ok", "class_id": result.class_id, "predicted_class": result.predicted_class,
            "confidence": result.confidence,
            "calibrated_confidence": getattr(result, "calibrated_confidence", None),
            "temperature": getattr(result, "temperature", None),
            "ood_threshold": getattr(result, "ood_threshold", None),
            "is_ood": getattr(result, "is_ood", None), "top5": list(result.top5),
            "latency_ms": result.latency_ms,
        }

    @app.post("/predict/audio")
    async def predict_audio(file: UploadFile | None = File(default=None), authorization: str | None = Header(default=None)) -> dict[str, Any]:
        authorize(authorization)
        if file is None:
            raise HTTPException(status_code=400, detail="Upload a WAV audio file.")
        data = await read_upload(file, {"audio/wav", "audio/x-wav", "audio/vnd.wave"})
        return _optional_file_inference("audio", data, ".wav", config.audio_checkpoint)

    @app.post("/predict/video")
    async def predict_video(file: UploadFile | None = File(default=None), authorization: str | None = Header(default=None)) -> dict[str, Any]:
        authorize(authorization)
        if file is None:
            raise HTTPException(status_code=400, detail="Upload a video file.")
        data = await read_upload(file, {"video/mp4", "video/webm", "video/quicktime", "video/x-msvideo"})
        suffix = ".avi" if file.content_type == "video/x-msvideo" else ".mp4"
        return _optional_file_inference("video", data, suffix, config.video_checkpoint)

    return app


def _optional_file_inference(modality: str, data: bytes, suffix: str, checkpoint: str) -> dict[str, Any]:
    """Call existing optional modality helpers with private temporary files."""
    import tempfile
    from pathlib import Path
    from fastapi import HTTPException

    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(data)
            path = Path(handle.name)
        if modality == "audio":
            from evox.deployment.ui_helpers import predict_speech_commands_audio as predict

            return predict(path, ckpt_path=checkpoint)
        else:
            from evox.deployment.ui_helpers import predict_ucf101_video as predict

            return predict(path, ckpt_path=checkpoint)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Optional {modality} model is unavailable.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid {modality} input.") from exc
    except Exception as exc:
        logging.getLogger("evox.api").exception("optional_inference_failed modality=%s", modality)
        raise HTTPException(status_code=422, detail=f"Could not process {modality} input.") from exc
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
