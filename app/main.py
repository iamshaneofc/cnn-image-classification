"""FastAPI service for Intel Image Classification inference."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel

from src.inference.predictor import InvalidImageError, ScenePredictor

DEFAULT_CHECKPOINT = Path(os.getenv("MODEL_CHECKPOINT_PATH", "models/best_cnn_baseline.pth"))
ALLOWED_IMAGE_CONTENT_TYPES = {
    "",
    "application/octet-stream",
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}


class HealthResponse(BaseModel):
    """Response schema for /health."""

    status: str
    model_loaded: bool
    device: str
    checkpoint_path: str


class ClassesResponse(BaseModel):
    """Response schema for /classes."""

    classes: list[str]
    class_to_index: dict[str, int]


class PredictionResponse(BaseModel):
    """Response schema for /predict."""

    predicted_class: str
    predicted_class_index: int
    confidence: float
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load ScenePredictor once on application startup."""
    checkpoint = Path(os.getenv("MODEL_CHECKPOINT_PATH", str(DEFAULT_CHECKPOINT)))
    application.state.predictor = ScenePredictor(checkpoint_path=checkpoint)
    yield
    application.state.predictor = None


app = FastAPI(
    title="Intel Scene CNN Classification API",
    version="1.0.0",
    description="FastAPI inference service for 6-class natural scene classification.",
    lifespan=lifespan,
)


def _get_predictor(request: Request) -> ScenePredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return predictor


@app.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service health and loaded model device information."""
    predictor = _get_predictor(request)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        device=str(predictor.device),
        checkpoint_path=predictor.checkpoint_path.as_posix(),
    )


@app.get("/classes", response_model=ClassesResponse)
def list_classes(request: Request) -> ClassesResponse:
    """Return supported scene classes and their integer indices."""
    predictor = _get_predictor(request)
    return ClassesResponse(
        classes=predictor.class_names,
        class_to_index={name: idx for idx, name in enumerate(predictor.class_names)},
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_image(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
    """Classify an uploaded scene image and return probabilities and confidence."""
    predictor = _get_predictor(request)
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_IMAGE_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Upload a valid image file.",
        )

    payload = await file.read()
    try:
        result = predictor.predict(payload)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PredictionResponse(
        predicted_class=result.predicted_class,
        predicted_class_index=result.predicted_class_index,
        confidence=result.confidence,
        probabilities=result.probabilities,
    )
