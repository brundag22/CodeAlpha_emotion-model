"""API tests for backend/main.py (run: py -m pytest tests -q).

Requires the trained artifacts from `py ml/train.py` for the happy paths;
tests that need them skip cleanly if artifacts are absent.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import main as api
from ml.audio_features import encode_wav

ARTIFACTS = ROOT / "ml" / "artifacts"
SAMPLE_HAPPY = ROOT / "data" / "samples" / "sample_happy.wav"
HAS_MODEL = (ARTIFACTS / "best_model.joblib").is_file() and SAMPLE_HAPPY.is_file()

requires_model = pytest.mark.skipif(
    not HAS_MODEL, reason="run `py ml/train.py` first")


@pytest.fixture()
def client():
    api.load_artifacts()
    with TestClient(api.app) as test_client:
        yield test_client
    api.load_artifacts()          # restore state for other tests


def _wav_upload(path: Path, name: str | None = None):
    return {"file": (name or path.name, path.read_bytes(), "audio/wav")}


def _batch_upload(path: Path, name: str | None = None):
    return ("files", (name or path.name, path.read_bytes(), "audio/wav"))


# ------------------------------------------------------------------ health
def test_health_reports_service_and_model(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["sample_rate"] == 16000
    assert payload["status"] in {"ok", "model_missing"}
    assert isinstance(payload["classes"], list)
    assert isinstance(payload["model_name"], (str, type(None)))
    assert isinstance(payload["dataset_mode"], (str, type(None)))
    if payload["status"] == "model_missing":
        assert "train.py" in (payload["detail"] or "")


# ----------------------------------------------------------------- predict
@requires_model
def test_predict_returns_full_payload(client):
    response = client.post("/api/predict", files=_wav_upload(SAMPLE_HAPPY))
    assert response.status_code == 200, response.text
    payload = response.json()

    assert payload["filename"] == "sample_happy.wav"
    assert payload["predicted_emotion"] in payload["probabilities"]
    assert 0.0 <= payload["confidence"] <= 100.0
    assert payload["duration_sec"] > 0

    # probabilities are normalised 0-1 values covering every class
    probs = payload["probabilities"]
    assert len(probs) == 6
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert max(probs, key=probs.get) == payload["predicted_emotion"]

    # visuals
    waveform = np.array(payload["waveform"])
    assert waveform.shape == (120, 2)
    spectrogram = np.array(payload["spectrogram"])
    assert spectrogram.shape == (32, 40)
    assert float(spectrogram.min()) >= 0.0
    assert float(spectrogram.max()) <= 1.0

    # acoustic profile: exactly the 5 metrics
    profile = payload["acoustic_profile"]
    assert set(profile) == set(api.ACOUSTIC_METRICS)
    assert all(isinstance(v, float) for v in profile.values())

    # 3 dynamic z-score explanations
    explanation = payload["explanation"]
    assert len(explanation) == 3
    for item in explanation:
        assert item["metric"] in api.ACOUSTIC_METRICS
        assert isinstance(item["z_score"], float)
        assert "sigma" in item["insight"]


def test_predict_rejects_non_wav_bytes(client):
    response = client.post(
        "/api/predict",
        files={"file": ("notes.txt", b"definitely not audio", "audio/wav")})
    assert response.status_code == 400
    assert "RIFF" in response.json()["detail"]


def test_predict_rejects_corrupt_riff(client):
    response = client.post(
        "/api/predict",
        files={"file": ("broken.wav", b"RIFF\x10\x00\x00\x00WAVEjunk!",
                        "audio/wav")})
    assert response.status_code == 400
    assert "decode" in response.json()["detail"].lower()


def test_predict_rejects_wav_with_no_samples(client):
    empty = encode_wav(np.zeros(0, dtype=np.float32))
    response = client.post("/api/predict",
                           files={"file": ("empty.wav", empty, "audio/wav")})
    assert response.status_code == 400


def test_decode_wav_enforces_size_limit():
    with pytest.raises(HTTPException) as excinfo:
        api._decode_wav(b"RIFF" + b"\x00" * api.MAX_UPLOAD_BYTES, "huge.wav")
    assert excinfo.value.status_code == 413


def test_predict_requires_model(monkeypatch, client):
    monkeypatch.setattr(api._state, "model", None)
    monkeypatch.setattr(api._state, "error",
                        "Model artifacts not found - run `py ml/train.py`.")
    response = client.post("/api/predict", files=_wav_upload(SAMPLE_HAPPY)) \
        if SAMPLE_HAPPY.is_file() else client.post(
            "/api/predict", files={"file": ("x.wav", b"RIFF\x00\x00\x00\x00WAVE",
                                            "audio/wav")})
    assert response.status_code == 503
    assert "train.py" in response.json()["detail"]


# ---------------------------------------------------------------- metrics
@requires_model
def test_metrics_lists_all_four_models(client):
    response = client.get("/api/metrics")
    assert response.status_code == 200, response.text
    payload = response.json()
    for key in ("dataset_mode", "total_samples", "best_model", "classes",
                "cv", "split", "models"):
        assert key in payload
    assert set(payload["models"]) == {"mlp", "svm", "random_forest", "xgboost"}
    assert payload["best_model"] in payload["models"]
    assert len(payload["classes"]) == 6

    for name, block in payload["models"].items():
        assert "cv_macro_f1_mean" in block, name
        assert "cv_macro_f1_std" in block, name
        assert "test_accuracy" in block, name
        assert "test_macro_f1" in block, name
        assert "test_macro_precision" in block, name
        assert "test_macro_recall" in block, name
        assert set(block["test_per_class_f1"]) == set(payload["classes"])
        matrix = np.array(block["test_confusion_matrix"])
        assert matrix.shape == (len(payload["classes"]), len(payload["classes"]))
        assert int(matrix.sum()) == payload["split"]["test_clips"]


# ------------------------------------------------------------------ batch
@requires_model
def test_batch_predict_mixed_files(client):
    good = _batch_upload(SAMPLE_HAPPY)
    bad = ("files", ("broken.txt", b"not a wav", "audio/wav"))
    response = client.post("/api/batch-predict", files=[good, bad])
    assert response.status_code == 200, response.text
    payload = response.json()

    summary = payload["summary"]
    assert summary["total_clips"] == 2
    assert summary["successful"] == 1
    assert summary["failed"] == 1
    assert summary["dominant_emotion"] is not None
    assert summary["dominant_emotion"] in summary["emotion_counts"]
    assert summary["avg_confidence"] is not None
    assert sum(summary["emotion_counts"].values()) == 1

    ok_row = next(row for row in payload["results"] if row["ok"])
    bad_row = next(row for row in payload["results"] if not row["ok"])
    assert ok_row["predicted_emotion"]
    assert ok_row["energy_rms"] is not None
    assert ok_row["error"] is None
    assert bad_row["filename"] == "broken.txt"
    assert "RIFF" in bad_row["error"]


# ---------------------------------------------------------------- samples
def test_samples_list(client):
    response = client.get("/api/samples")
    assert response.status_code == 200
    samples = response.json()["samples"]
    names = [s["filename"] for s in samples]
    assert names == ["sample_angry.wav", "sample_happy.wav",
                     "sample_neutral.wav", "sample_sad.wav"]
    for item in samples:
        assert item["emotion"] in {"happy", "angry", "sad", "neutral"}
        assert item["url"].startswith("/api/samples/")


@requires_model
def test_sample_download_and_instant_scoring(client):
    response = client.get("/api/samples/sample_happy.wav")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")
    assert response.content[:4] == b"RIFF"

    # a bundled sample must score instantly through the API
    scored = client.post("/api/predict",
                         files=_wav_upload(SAMPLE_HAPPY))
    assert scored.status_code == 200


@pytest.mark.parametrize("traversal", [
    "..%2F..%2Fml%2Ftrain.py",
    "..%5C..%5Cml%5Ctrain.py",
    "%2e%2e%2f%2e%2e%2fREADME.md",
])
def test_sample_path_traversal_is_blocked(client, traversal):
    response = client.get(f"/api/samples/{traversal}")
    assert response.status_code in (400, 404)
    assert b"def " not in response.content and b"# " not in response.content


def test_sample_missing_file_is_404(client):
    assert client.get("/api/samples/nope.wav").status_code == 404
    assert client.get("/api/samples/train.py").status_code == 404
