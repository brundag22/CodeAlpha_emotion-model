"""VoiceSense AI FastAPI backend.

Loads the trained artifacts once at import time and exposes:

  GET  /api/health          service + model status
  POST /api/predict         single .wav -> emotion, probabilities, visuals
  GET  /api/metrics         training metrics (all 4 models + confusion matrices)
  POST /api/batch-predict   many .wav files -> per-file rows + summary
  GET  /api/samples         bundled demo clips
  GET  /api/samples/{name}  one demo clip as audio/wav (path traversal safe)

Run with:  py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Project root and ml/ must be importable before local imports (pathlib based).
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "ml")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from joblib import load as joblib_load
from pydantic import BaseModel, Field

from ml.audio_features import (extract_features, extract_visual_data,
                               load_wav_bytes)
from ml.data_loader import SAMPLES_DIR

ARTIFACTS_DIR = _ROOT / "ml" / "artifacts"
SAMPLE_RATE = 16_000
MAX_UPLOAD_BYTES = 15 * 1024 * 1024          # 15 MB
ACOUSTIC_METRICS = [
    "energy_rms",
    "pitch_brightness_hz",
    "speaking_activity_zcr",
    "spectral_flatness",
    "spectral_bandwidth_hz",
]

# Human-readable, z-score-driven insight templates per acoustic metric.
_INSIGHT_TEMPLATES: dict[str, dict[str, str]] = {
    "energy_rms": {
        "above": "Vocal energy is {z:.1f} sigma above the corpus mean - loud, "
                 "forceful delivery that often tracks with anger or excitement.",
        "below": "Vocal energy is {z:.1f} sigma below the corpus mean - quiet, "
                 "low-arousal delivery that often tracks with sadness or calm.",
    },
    "pitch_brightness_hz": {
        "above": "Spectral centroid is {z:.1f} sigma above the mean - a bright, "
                 "forward timbre typical of happy or surprised speech.",
        "below": "Spectral centroid is {z:.1f} sigma below the mean - a darker, "
                 "muted timbre more typical of sad or neutral speech.",
    },
    "speaking_activity_zcr": {
        "above": "Zero-crossing rate is {z:.1f} sigma above the mean - rapid, "
                 "sharp articulation often seen in excited or angry speech.",
        "below": "Zero-crossing rate is {z:.1f} sigma below the mean - smoother, "
                 "slower articulation typical of calm or sad speech.",
    },
    "spectral_flatness": {
        "above": "Spectral flatness is {z:.1f} sigma above the mean - a noisier, "
                 "breathier spectrum (fear or whispered qualities).",
        "below": "Spectral flatness is {z:.1f} sigma below the mean - a strongly "
                 "tonal, harmonic spectrum of clear voiced speech.",
    },
    "spectral_bandwidth_hz": {
        "above": "Spectral bandwidth is {z:.1f} sigma above the mean - wide "
                 "spectral spread suggesting intense, charged speech.",
        "below": "Spectral bandwidth is {z:.1f} sigma below the mean - narrow "
                 "spread typical of restrained, neutral delivery.",
    },
}


# ------------------------------------------------------------------ schemas
class HealthResponse(BaseModel):
    status: str = Field(description="'ok' or 'model_missing'")
    model_name: str | None
    dataset_mode: str | None
    classes: list[str]
    sample_rate: int
    detail: str | None = None


class AcousticProfile(BaseModel):
    energy_rms: float
    pitch_brightness_hz: float
    speaking_activity_zcr: float
    spectral_flatness: float
    spectral_bandwidth_hz: float


class ExplanationItem(BaseModel):
    metric: str
    z_score: float
    insight: str


class PredictResponse(BaseModel):
    filename: str
    predicted_emotion: str
    confidence: float = Field(description="Confidence in percent (0-100)")
    probabilities: dict[str, float]
    duration_sec: float
    waveform: list[list[float]]
    spectrogram: list[list[float]]
    acoustic_profile: AcousticProfile
    explanation: list[ExplanationItem]


class ModelsBlock(BaseModel):
    model_name: str
    cv_macro_f1_mean: float
    cv_macro_f1_std: float
    accuracy: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    per_class_f1: dict[str, float]
    confusion_matrix: list[list[int]]


class MetricsResponse(BaseModel):
    dataset_mode: str
    total_samples: int
    best_model: str
    classes: list[str]
    cv: dict[str, Any]
    split: dict[str, Any]
    models: dict[str, Any]
    training_seconds: float | None = None


class BatchRow(BaseModel):
    filename: str
    ok: bool
    predicted_emotion: str | None = None
    confidence: float | None = None
    duration_sec: float | None = None
    energy_rms: float | None = None
    error: str | None = None


class BatchSummary(BaseModel):
    total_clips: int
    successful: int
    failed: int
    dominant_emotion: str | None
    avg_confidence: float | None
    emotion_counts: dict[str, int]


class BatchResponse(BaseModel):
    summary: BatchSummary
    results: list[BatchRow]


class SampleItem(BaseModel):
    filename: str
    emotion: str
    url: str


class SampleListResponse(BaseModel):
    samples: list[SampleItem]


# --------------------------------------------------------------- model state
class ModelState:
    """Artifacts loaded once and shared by every request."""

    def __init__(self) -> None:
        self.model: Any | None = None
        self.label_encoder: Any | None = None
        self.metrics: dict[str, Any] = {}
        self.feature_stats: dict[str, Any] = {}
        self.error: str | None = None

    @property
    def ready(self) -> bool:
        return self.model is not None and self.label_encoder is not None

    @property
    def classes(self) -> list[str]:
        if self.label_encoder is None:
            return []
        return list(self.label_encoder.classes_)


_state = ModelState()


def load_artifacts() -> ModelState:
    """(Re)load ml/artifacts into the shared state."""
    _state.__init__()
    model_path = ARTIFACTS_DIR / "best_model.joblib"
    encoder_path = ARTIFACTS_DIR / "label_encoder.joblib"
    if not model_path.is_file() or not encoder_path.is_file():
        _state.error = ("Model artifacts not found - run `py ml/train.py` "
                        "to train and save them.")
        return _state
    try:
        _state.model = joblib_load(model_path)
        _state.label_encoder = joblib_load(encoder_path)
        metrics_path = ARTIFACTS_DIR / "metrics.json"
        stats_path = ARTIFACTS_DIR / "feature_stats.json"
        _state.metrics = (json.loads(metrics_path.read_text(encoding="utf-8"))
                          if metrics_path.is_file() else {})
        _state.feature_stats = (json.loads(stats_path.read_text(encoding="utf-8"))
                                if stats_path.is_file() else {})
    except Exception as exc:                     # pragma: no cover - corrupt files
        _state.__init__()
        _state.error = f"Failed to load artifacts: {exc}"
    return _state


load_artifacts()


# --------------------------------------------------------------------- app
app = FastAPI(title="VoiceSense AI API", version="1.0.0",
              description="Fully local speech emotion recognition service.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_model() -> ModelState:
    if not _state.ready:
        raise HTTPException(
            status_code=503,
            detail=_state.error or "Model is not loaded.")
    return _state


def _decode_wav(raw: bytes, filename: str) -> np.ndarray:
    """Validate + decode an upload, raising 400 with a clear message."""
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"'{filename}' exceeds the "
                   f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise HTTPException(
            status_code=400,
            detail=f"'{filename}' is not a RIFF/WAVE (.wav) file.")
    try:
        audio = load_wav_bytes(raw)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode '{filename}' as audio: {exc}") from exc
    if audio.size == 0:
        raise HTTPException(
            status_code=400,
            detail=f"'{filename}' contains no audio samples.")
    return audio


def _predict_audio(audio: np.ndarray) -> dict[str, Any]:
    """Run the full inference stack on a preprocessed waveform."""
    state = _require_model()
    try:
        vector, summary = extract_features(audio)
        visuals = extract_visual_data(audio)
    except Exception as exc:
        raise HTTPException(status_code=400,
                            detail=f"Feature extraction failed: {exc}") from exc

    probabilities = state.model.predict_proba(vector.reshape(1, -1))[0]
    classes = state.classes
    best_index = int(np.argmax(probabilities))
    probs = {name: round(float(value), 4)
             for name, value in zip(classes, probabilities)}

    profile = {metric: round(float(summary[metric]), 6)
               for metric in ACOUSTIC_METRICS}

    return {
        "predicted_emotion": classes[best_index],
        "confidence": round(float(probabilities[best_index]) * 100.0, 1),
        "probabilities": probs,
        "duration_sec": round(float(summary["duration_sec"]), 3),
        "waveform": visuals["waveform"],
        "spectrogram": visuals["spectrogram"],
        "acoustic_profile": profile,
        "explanation": _build_explanation(profile),
    }


def _build_explanation(profile: dict[str, float]) -> list[ExplanationItem]:
    """Top-3 z-score insights vs the corpus statistics in feature_stats.json."""
    overall = _state.feature_stats.get("overall", {})
    if not overall:
        return []
    scored: list[tuple[float, str, float]] = []
    for metric in ACOUSTIC_METRICS:
        agg = overall.get(metric)
        if not agg:
            continue
        std = float(agg.get("std") or 0.0)
        z_score = ((float(profile[metric]) - float(agg.get("mean", 0.0))) / std
                   if std > 1e-12 else 0.0)
        scored.append((abs(z_score), metric, z_score))
    scored.sort(key=lambda item: item[0], reverse=True)

    items: list[ExplanationItem] = []
    for _, metric, z_score in scored[:3]:
        direction = "above" if z_score >= 0 else "below"
        template = _INSIGHT_TEMPLATES[metric][direction]
        items.append(ExplanationItem(
            metric=metric,
            z_score=round(float(z_score), 2),
            insight=template.format(z=abs(z_score))))
    return items


# ----------------------------------------------------------------- routes
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    metrics = _state.metrics
    return HealthResponse(
        status="ok" if _state.ready else "model_missing",
        model_name=metrics.get("best_model"),
        dataset_mode=metrics.get("dataset_mode"),
        classes=_state.classes,
        sample_rate=SAMPLE_RATE,
        detail=None if _state.ready else _state.error,
    )


@app.post("/api/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    _require_model()
    filename = file.filename or "audio.wav"
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    audio = _decode_wav(raw, filename)
    result = _predict_audio(audio)
    return PredictResponse(filename=filename, **result)


@app.get("/api/metrics", response_model=MetricsResponse)
def metrics_endpoint() -> MetricsResponse:
    _require_model()
    payload = _state.metrics
    if not payload:
        raise HTTPException(status_code=503,
                            detail="metrics.json is missing - run `py ml/train.py`.")
    return MetricsResponse(
        dataset_mode=payload.get("dataset_mode", "unknown"),
        total_samples=int(payload.get("total_samples", 0)),
        best_model=payload.get("best_model", ""),
        classes=payload.get("classes", []),
        cv=payload.get("cv", {}),
        split=payload.get("split", {}),
        models=payload.get("models", {}),
        training_seconds=payload.get("training_seconds"),
    )


@app.post("/api/batch-predict", response_model=BatchResponse)
async def batch_predict(files: list[UploadFile] = File(...)) -> BatchResponse:
    _require_model()
    results: list[BatchRow] = []
    emotion_counts: dict[str, int] = {}
    confidences: list[float] = []

    for upload in files:
        filename = upload.filename or "audio.wav"
        try:
            raw = await upload.read(MAX_UPLOAD_BYTES + 1)
            audio = _decode_wav(raw, filename)
            result = _predict_audio(audio)
        except HTTPException as exc:
            results.append(BatchRow(filename=filename, ok=False,
                                    error=str(exc.detail)))
            continue
        except Exception as exc:                 # pragma: no cover - safety net
            results.append(BatchRow(filename=filename, ok=False,
                                    error=f"Unexpected error: {exc}"))
            continue

        emotion = result["predicted_emotion"]
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        confidences.append(result["confidence"])
        results.append(BatchRow(
            filename=filename,
            ok=True,
            predicted_emotion=emotion,
            confidence=result["confidence"],
            duration_sec=result["duration_sec"],
            energy_rms=result["acoustic_profile"]["energy_rms"],
        ))

    successful = sum(1 for row in results if row.ok)
    dominant = (max(emotion_counts, key=emotion_counts.get)
                if emotion_counts else None)
    summary = BatchSummary(
        total_clips=len(results),
        successful=successful,
        failed=len(results) - successful,
        dominant_emotion=dominant,
        avg_confidence=(round(float(np.mean(confidences)), 1)
                        if confidences else None),
        emotion_counts=dict(sorted(emotion_counts.items())),
    )
    return BatchResponse(summary=summary, results=results)


@app.get("/api/samples", response_model=SampleListResponse)
def list_samples() -> SampleListResponse:
    if not SAMPLES_DIR.is_dir():
        return SampleListResponse(samples=[])
    items = [
        SampleItem(filename=path.name,
                   emotion=path.stem.removeprefix("sample_"),
                   url=f"/api/samples/{path.name}")
        for path in sorted(SAMPLES_DIR.glob("sample_*.wav"))
        if path.is_file()
    ]
    return SampleListResponse(samples=items)


@app.get("/api/samples/{filename}")
def get_sample(filename: str) -> FileResponse:
    """Serve one bundled clip; refuses anything outside data/samples/."""
    samples_root = SAMPLES_DIR.resolve()
    target = (samples_root / filename).resolve()
    if (target.parent != samples_root
            or target.suffix.lower() != ".wav"
            or not target.is_file()):
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(target, media_type="audio/wav",
                        filename=target.name)


# -------------------------------------------------------- optional web serving
# In development Vite serves the React app. In a single-container deployment,
# the root Dockerfile copies the production build to frontend/dist and this
# fallback serves it from the same origin as the API. API routes above remain
# unchanged and take precedence over this catch-all route.
FRONTEND_DIST = _ROOT / "frontend" / "dist"


@app.get("/{path:path}", include_in_schema=False)
def serve_frontend(path: str) -> FileResponse:
    """Serve the built SPA, or its index for client-side routes."""
    if path == "api" or path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
    index = FRONTEND_DIST / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="Frontend build not found")

    requested = (FRONTEND_DIST / path).resolve()
    root = FRONTEND_DIST.resolve()
    if requested != root and root not in requested.parents:
        raise HTTPException(status_code=404, detail="Frontend asset not found")
    if requested.is_file():
        return FileResponse(requested)
    return FileResponse(index)
