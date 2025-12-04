# app/main.py
import logging
from typing import Any

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from .logging_config import configure_logging
from .config import settings
from .model import TableTypeModel
from .schemas import PredictionResponse

configure_logging()
logger = logging.getLogger("table-type-service")

app = FastAPI(
    title="Table Type Detection Service",
    version="1.0.0",
    description="Classifies financial report page images as 'balance' or 'activity'.",
)

# Global model instance (lazy-loaded at startup)
model: TableTypeModel | None = None


@app.on_event("startup")
async def startup_event() -> None:
    global model
    logger.info("Service startup: loading model")
    model = TableTypeModel(
        model_path=settings.MODEL_PATH,
        device=settings.DEVICE,
    )
    logger.info("Model loaded successfully")


@app.get("/health", summary="Health check")
async def health() -> dict[str, str]:
    """Simple liveness endpoint."""
    if model is None:
        return {"status": "initializing"}
    return {"status": "ok"}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict table type from image",
)
async def predict(
    file: UploadFile = File(..., description="Image of a financial report page"),
) -> Any:
    """Accept an uploaded image and return predicted table type."""
    if model is None:
        logger.error("Model not loaded yet")
        raise HTTPException(status_code=503, detail="Model not ready")

    if file.content_type not in (
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/bmp",
        "image/tiff",
    ):
        logger.warning("Unsupported content_type: %s", file.content_type)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        label, confidence = model.predict(image_bytes)
    except Exception as exc:  # broad but logged
        logger.exception("Inference error: %s", exc)
        raise HTTPException(status_code=500, detail="Inference error") from exc

    response = PredictionResponse(table_type=label, confidence=confidence)
    return JSONResponse(status_code=200, content=response.dict())
