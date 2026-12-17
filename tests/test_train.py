"""Tests for ml/train.py helpers (run: py -m pytest tests -q)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml import train as tr


# ------------------------------------------------------------ augmentation
def test_augment_clip_applies_gain_noise_and_shift():
    audio = np.sin(2 * np.pi * 220 * np.arange(16000) / 16000).astype(np.float32)
    rng = np.random.default_rng(0)
    for _ in range(12):
        out = tr.augment_clip(audio, rng)
        assert out.dtype == np.float32
        assert out.shape == audio.shape
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) <= 1.0        # clipped to WAV range


def test_augment_clip_changes_the_signal():
    audio = np.sin(2 * np.pi * 220 * np.arange(16000) / 16000).astype(np.float32)
    out = tr.augment_clip(audio, np.random.default_rng(1))
    assert not np.array_equal(out, audio)


def test_augment_clip_is_deterministic_per_seed():
    audio = np.sin(2 * np.pi * 180 * np.arange(8000) / 16000).astype(np.float32)
    a = tr.augment_clip(audio, np.random.default_rng(7))
    b = tr.augment_clip(audio, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_augment_clip_matches_gain_snr_shift_contract():
    """Replay augment_clip's RNG draws to verify each parameter's range."""
    audio = np.sin(2 * np.pi * 300 * np.arange(32000) / 16000).astype(np.float32)
    rng_live = np.random.default_rng(3)
    rng_replay = np.random.default_rng(3)

    out = tr.augment_clip(audio, rng_live)

    # replay the exact draw order used by augment_clip
    gain = float(rng_replay.uniform(0.8, 1.2))
    snr_db = float(rng_replay.uniform(20.0, 25.0))
    signal = audio.astype(np.float64) * gain
    signal_power = float(np.mean(signal ** 2)) + 1e-12
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng_replay.standard_normal(audio.size) * np.sqrt(noise_power)
    shift = int(round(float(rng_replay.uniform(-0.10, 0.10)) * audio.size))
    expected = np.clip(np.roll(signal + noise, shift), -1.0, 1.0).astype(np.float32)

    assert np.allclose(out, expected, atol=1e-6)
    # contract: gain 0.8-1.2x, SNR 20-25 dB, shift within +/-10%
    assert 0.8 <= gain <= 1.2
    measured_snr = 10 * np.log10(signal_power / noise_power)
    assert 20.0 <= measured_snr <= 25.0
    assert abs(shift) <= 0.10 * audio.size


# --------------------------------------------------------------------- CV
def _labels_groups(n_per_class=30, n_classes=6, n_groups=6):
    y = np.repeat(np.arange(n_classes), n_per_class)
    groups = np.repeat(np.arange(n_groups), n_per_class * n_classes // n_groups)
    return y, groups


def test_select_cv_uses_five_fold_grouped_when_possible():
    y, groups = _labels_groups()
    cv, note = tr.select_cv(y, groups)
    assert isinstance(cv, StratifiedGroupKFold)
    assert cv.get_n_splits() == 5
    assert "5-fold" in note
    # speaker-disjoint folds
    for _, va in cv.split(y, y, groups=groups):
        holdout = np.zeros(len(groups), dtype=bool)
        holdout[va] = True
        assert not set(groups[holdout]) & set(groups[~holdout])


def test_select_cv_falls_back_for_two_speakers():
    y, groups = _labels_groups(n_groups=2)
    cv, note = tr.select_cv(y, groups)
    assert isinstance(cv, StratifiedGroupKFold)
    assert cv.get_n_splits() == 2
    assert "fallback" in note


def test_select_cv_falls_back_to_stratified_for_one_speaker():
    y, _ = _labels_groups(n_groups=6)
    groups = np.zeros_like(y)                     # single training speaker
    cv, note = tr.select_cv(y, groups)
    assert isinstance(cv, StratifiedKFold)
    assert "LIMITATION" in note and "TESS" in note


def test_select_cv_rejects_tiny_classes():
    with pytest.raises(RuntimeError):
        tr.select_cv(np.array([0, 1]), np.array([0, 1]))


# ----------------------------------------------------------------- models
def test_build_models_has_four_pipelines_with_required_steps():
    models = tr.build_models()
    assert set(models) == {"mlp", "svm", "random_forest", "xgboost"}
    for name, pipeline in models.items():
        steps = [s[0] for s in pipeline.steps]
        assert steps == ["imputer", "scaler", "clf"], name
        assert pipeline.named_steps["imputer"].strategy == "median"
        assert pipeline.named_steps["scaler"].__class__.__name__ == "StandardScaler"


def test_model_specs_match_the_assignment():
    models = tr.build_models()
    mlp = models["mlp"].named_steps["clf"]
    assert mlp.hidden_layer_sizes == (256, 128)
    assert mlp.activation == "relu"
    assert mlp.alpha == pytest.approx(1e-3)
    assert mlp.max_iter == 400
    assert mlp.early_stopping is False
    assert mlp.random_state == 42

    svm = models["svm"].named_steps["clf"]
    from sklearn.calibration import CalibratedClassifierCV
    assert isinstance(svm, CalibratedClassifierCV)   # SVC(probability=True) deprecated
    base = svm.estimator
    assert base.C == pytest.approx(5)
    assert base.kernel == "rbf"
    assert base.class_weight == "balanced"

    rf = models["random_forest"].named_steps["clf"]
    assert rf.n_estimators == 300
    assert rf.class_weight == "balanced"
    assert rf.random_state == 42

    xgb = models["xgboost"].named_steps["clf"]
    assert xgb.n_estimators == 250
    assert xgb.max_depth == 6
    assert xgb.learning_rate == pytest.approx(0.08)
    assert xgb.subsample == pytest.approx(0.85)
    assert xgb.colsample_bytree == pytest.approx(0.85)
    assert xgb.eval_metric == "mlogloss"


def test_pipelines_fit_predict_on_tiny_data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((60, len(tr.ACOUSTIC_METRICS) + 10))
    y = np.repeat([0, 1, 2], 20)
    models = tr.build_models()
    # keep the mechanics test fast; exact hyperparameters are asserted above
    models["mlp"].named_steps["clf"].set_params(max_iter=30)
    models["xgboost"].named_steps["clf"].set_params(n_estimators=8)
    models["random_forest"].named_steps["clf"].set_params(n_estimators=20)
    for name, model in models.items():
        pred = tr._fit_predict(model, x, y, x)
        assert pred.shape == (60,)
        assert set(pred) <= {0, 1, 2}


# ---------------------------------------------------------------- metrics
def test_score_predictions_structure():
    y_true = np.array([0, 1, 1, 2, 0, 2])
    y_pred = np.array([0, 1, 0, 2, 0, 1])
    result = tr.score_predictions(y_true, y_pred, ["a", "b", "c"])
    assert set(result) == {"accuracy", "macro_f1", "macro_precision",
                           "macro_recall", "per_class_f1", "confusion_matrix"}
    assert set(result["per_class_f1"]) == {"a", "b", "c"}
    assert np.array(result["confusion_matrix"]).shape == (3, 3)
    assert 0.0 <= result["accuracy"] <= 1.0


def test_feature_stats_structure():
    rng = np.random.default_rng(0)
    summaries = []
    emotions = []
    for emotion in ["happy", "sad", "happy"]:
        for _ in range(5):
            summaries.append({
                metric: float(rng.uniform(0.1, 1.0))
                for metric in tr.ACOUSTIC_METRICS
            })
            emotions.append(emotion)
    stats = tr.build_feature_stats(summaries, emotions)
    assert stats["metrics"] == tr.ACOUSTIC_METRICS
    assert set(stats["overall"]) == set(tr.ACOUSTIC_METRICS)
    assert set(stats["per_emotion"]) == {"happy", "sad"}
    assert "mean" in stats["overall"]["energy_rms"]
    assert "std" in stats["per_emotion"]["sad"]["energy_rms"]


# ----------------------------------------------------- artifacts from a run
@pytest.mark.skipif(not (ROOT / "ml" / "artifacts" / "metrics.json").exists(),
                    reason="training has not run yet")
def test_training_artifacts_exist_and_are_consistent():
    from joblib import load
    from ml.audio_features import extract_features

    artifacts = ROOT / "ml" / "artifacts"
    metrics = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    for key in ("dataset_mode", "total_samples", "best_model", "classes", "models"):
        assert key in metrics
    assert metrics["best_model"] in metrics["models"]
    assert set(metrics["classes"]) == {"neutral", "happy", "sad", "angry",
                                       "fearful", "surprised"}

    label_encoder = load(artifacts / "label_encoder.joblib")
    model = load(artifacts / "best_model.joblib")
    assert list(label_encoder.classes_) == metrics["classes"]

    # a real prediction through the persisted pipeline
    from ml.data_loader import synthesize_clip, SYNTH_VOICES
    audio = synthesize_clip("angry", SYNTH_VOICES[4], np.random.default_rng(99))
    vector, _ = extract_features(audio)
    proba = model.predict_proba(vector.reshape(1, -1))[0]
    assert proba.shape == (len(metrics["classes"]),)
    assert pytest.approx(proba.sum(), abs=1e-6) == 1.0

    stats = json.loads((artifacts / "feature_stats.json").read_text(encoding="utf-8"))
    assert set(stats["per_emotion"]) == set(metrics["classes"])
