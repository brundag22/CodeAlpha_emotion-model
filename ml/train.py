"""VoiceSense AI model training.

Pipeline:
  1. build the dataset (real RAVDESS/TESS clips, or a synthetic demo corpus)
  2. split ~80/20 by speaker BEFORE any augmentation (no speaker leakage)
  3. extract the 198-dim acoustic feature vector for every clip
  4. augment training clips only (2 variants: SNR noise, gain, circular shift)
  5. cross-validate 4 classifiers (StratifiedGroupKFold when speakers allow)
  6. pick the winner by CV macro-F1, refit all models, score the held-out set
  7. persist artifacts: best_model.joblib, label_encoder.joblib, metrics.json,
     feature_stats.json

The 5 folds x 4 models cross-validation fits and the 4 final refits are
independent, so they run in a loky process pool (coarse tasks, shared worker
pool) to keep wall-clock time low on small CPUs.

Run with:  py ml/train.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

# Project root + ml/ on sys.path (pathlib based, works from any cwd).
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "ml")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from joblib import Parallel, delayed, dump, parallel_backend
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ml.audio_features import extract_features
from ml.data_loader import (SAMPLES_DIR, build_dataset, describe,
                            save_samples, split_by_speaker)

ARTIFACTS_DIR = _ROOT / "ml" / "artifacts"
RANDOM_STATE = 42
MAX_CV_SPLITS = 5
VARIANTS_PER_CLIP = 2
N_JOBS = max(1, min(4, os.cpu_count() or 1))
ACOUSTIC_METRICS = [
    "energy_rms",
    "pitch_brightness_hz",
    "speaking_activity_zcr",
    "spectral_flatness",
    "spectral_bandwidth_hz",
]


# ------------------------------------------------------------------- models
def build_models() -> dict[str, Pipeline]:
    """The four candidate pipelines: SimpleImputer -> StandardScaler -> clf."""
    def pipeline(clf) -> Pipeline:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])

    # sklearn deprecated SVC(probability=True) in 1.9 (removal in 1.11), so the
    # SVM uses the recommended CalibratedClassifierCV wrapper instead.
    calibrated_svm = CalibratedClassifierCV(
        SVC(C=5, kernel="rbf", class_weight="balanced",
            random_state=RANDOM_STATE),
        ensemble=False, cv=3)

    return {
        "mlp": pipeline(MLPClassifier(
            hidden_layer_sizes=(256, 128), activation="relu", alpha=1e-3,
            max_iter=400, early_stopping=False, random_state=RANDOM_STATE)),
        "svm": pipeline(calibrated_svm),
        "random_forest": pipeline(RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1,
            random_state=RANDOM_STATE)),
        "xgboost": pipeline(XGBClassifier(
            n_estimators=250, max_depth=6, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, eval_metric="mlogloss",
            n_jobs=-1, random_state=RANDOM_STATE, verbosity=0)),
    }


# --------------------------------------------------------------- augmentation
def augment_clip(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One training variant: gain 0.8-1.2x + 20-25 dB SNR noise + +/-10% shift."""
    out = np.asarray(audio, dtype=np.float64) * float(rng.uniform(0.8, 1.2))
    signal_power = float(np.mean(out ** 2)) + 1e-12
    snr_db = float(rng.uniform(20.0, 25.0))
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.standard_normal(out.size) * np.sqrt(noise_power)
    out = out + noise
    shift = int(round(float(rng.uniform(-0.10, 0.10)) * out.size))
    out = np.roll(out, shift)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------- CV
def select_cv(y: np.ndarray, groups: np.ndarray):
    """5-fold StratifiedGroupKFold, with honest fallbacks for few speakers."""
    n_groups = int(np.unique(groups).size)
    min_class = int(np.bincount(y).min())
    if min_class < 2:
        raise RuntimeError("Each class needs at least 2 clips for cross-validation")

    if n_groups >= 2:
        n_splits = int(min(MAX_CV_SPLITS, n_groups, min_class))
        if n_groups < MAX_CV_SPLITS:
            note = (f"fallback: only {n_groups} training speakers -> "
                    f"{n_splits}-fold StratifiedGroupKFold instead of 5-fold; "
                    "speaker-disjoint, but the estimate is noisier")
        else:
            note = "5-fold StratifiedGroupKFold (speaker-disjoint)"
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                   random_state=RANDOM_STATE), note

    n_splits = int(min(MAX_CV_SPLITS, min_class))
    note = (f"fallback: only {n_groups} training speaker -> speaker-disjoint CV "
            f"is impossible; using {n_splits}-fold stratified CV on clips. "
            "LIMITATION: validation clips may share a speaker with training "
            "clips, so scores are optimistic (this happens with TESS, which "
            "has only 2 speakers).")
    return StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=RANDOM_STATE), note


def _fit_predict(model: Pipeline, x_train, y_train, x_eval):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x_train, y_train)
    return model.predict(x_eval)


# ------------------------------------------- parallel worker task functions
def _cap_nested_jobs(model: Pipeline, n_jobs: int) -> Pipeline:
    """Stop inner classifiers from oversubscribing the loky pool.

    RandomForest/XGBoost default to n_jobs=-1 (use every CPU); inside 4
    worker processes that is 16 threads fighting over 4 logical cores.
    The pool already provides the parallelism, so each worker gets an
    explicit thread budget instead.
    """
    if "clf__n_jobs" in model.get_params():
        model.set_params(clf__n_jobs=n_jobs)
    return model


def _cv_fit_task(model_name: str, fold_no: int, tr_pos: np.ndarray,
                 va_pos: np.ndarray, x_base, y_base, x_variants, y_variants,
                 variant_source: np.ndarray, train_idx: np.ndarray) -> tuple:
    """Fit one model on one CV fold (runs inside a worker process)."""
    fold_train_idx = train_idx[tr_pos]
    variant_mask = np.isin(variant_source, fold_train_idx)
    x_tr = np.vstack([x_base[tr_pos], x_variants[variant_mask]])
    y_tr = np.concatenate([y_base[tr_pos], y_variants[variant_mask]])
    x_va, y_va = x_base[va_pos], y_base[va_pos]

    model = _cap_nested_jobs(build_models()[model_name], 1)
    started = time.perf_counter()
    pred = _fit_predict(model, x_tr, y_tr, x_va)
    elapsed = time.perf_counter() - started
    score = float(f1_score(y_va, pred, average="macro", zero_division=0))
    return model_name, fold_no, score, elapsed, int(variant_mask.sum()), len(y_tr)


def _final_fit_task(model_name: str, x_train, y_train, x_test, y_test,
                    classes: list[str]) -> tuple:
    """Refit one model on the full training set and score the test set."""
    model = _cap_nested_jobs(build_models()[model_name], 2)
    started = time.perf_counter()
    pred = _fit_predict(model, x_train, y_train, x_test)
    elapsed = time.perf_counter() - started
    return model_name, model, score_predictions(y_test, pred, classes), elapsed


# ------------------------------------------------------------------ metrics
def score_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                      classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro",
                                         zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred,
                                                        average="macro",
                                                        zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro",
                                                 zero_division=0)), 4),
        "per_class_f1": {
            name: round(float(value), 4)
            for name, value in zip(
                classes,
                f1_score(y_true, y_pred, average=None, labels=labels,
                         zero_division=0))
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred,
                                             labels=labels).tolist(),
    }


def build_feature_stats(summaries: list[dict],
                        emotions_per_clip: list[str]) -> dict:
    """Mean/std of the 5 acoustic metrics, overall and per emotion."""
    overall: dict[str, dict] = {}
    for metric in ACOUSTIC_METRICS:
        values = np.array([s[metric] for s in summaries], dtype=np.float64)
        overall[metric] = {"mean": round(float(values.mean()), 6),
                           "std": round(float(values.std()), 6)}

    per_emotion: dict[str, dict] = {}
    for emotion in sorted(set(emotions_per_clip)):
        values = [s for s, label in zip(summaries, emotions_per_clip)
                  if label == emotion]
        per_emotion[emotion] = {}
        for metric in ACOUSTIC_METRICS:
            arr = np.array([v[metric] for v in values], dtype=np.float64)
            per_emotion[emotion][metric] = {
                "mean": round(float(arr.mean()), 6),
                "std": round(float(arr.std()), 6),
            }

    return {
        "metrics": ACOUSTIC_METRICS,
        "overall": overall,
        "per_emotion": per_emotion,
    }


def extract_all(clips) -> tuple[np.ndarray, list[dict]]:
    """Feature matrix + per-clip acoustic summaries for a clip list."""
    vectors: list[np.ndarray] = []
    summaries: list[dict] = []
    for clip in clips:
        vector, summary = extract_features(clip.get_audio())
        vectors.append(vector)
        summaries.append(summary)
    return np.vstack(vectors), summaries


# --------------------------------------------------------------------- main
def main() -> int:
    started = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. dataset ----------------------------------------------------------
    t0 = time.perf_counter()
    dataset = build_dataset()
    print(f"\n[1/6] dataset ready in {time.perf_counter() - t0:.1f}s")
    print(describe(dataset))

    # 2. speaker-disjoint 80/20 split (before augmentation) ---------------
    train_clips, test_clips = split_by_speaker(dataset.clips)
    if not test_clips:
        print("[warn] single speaker: no held-out test split possible; "
              "reporting CV scores only")
    train_speakers = sorted({c.speaker for c in train_clips})
    test_speakers = sorted({c.speaker for c in test_clips})
    print(f"\n[2/6] split by speaker: train {len(train_clips)} clips "
          f"({len(train_speakers)} speakers), test {len(test_clips)} clips "
          f"({len(test_speakers)} speakers)")

    label_encoder = LabelEncoder()
    all_labels = label_encoder.fit_transform([c.emotion for c in dataset.clips])
    classes = list(label_encoder.classes_)

    # 3. features ----------------------------------------------------------
    t0 = time.perf_counter()
    x_all, summaries = extract_all(dataset.clips)
    y_all = all_labels
    print(f"[3/6] extracted {x_all.shape[1]} features x {x_all.shape[0]} clips "
          f"in {time.perf_counter() - t0:.1f}s "
          f"({1000 * (time.perf_counter() - t0) / x_all.shape[0]:.1f} ms/clip)")

    index_of = {id(clip): i for i, clip in enumerate(dataset.clips)}
    train_idx = np.array([index_of[id(c)] for c in train_clips], dtype=int)
    test_idx = np.array([index_of[id(c)] for c in test_clips], dtype=int)
    emotions_per_clip = [c.emotion for c in dataset.clips]

    # 4. augmentation (training clips only, 2 variants each) ---------------
    t0 = time.perf_counter()
    variant_rows: list[np.ndarray] = []
    variant_labels: list[int] = []
    for i in train_idx:
        for variant in range(VARIANTS_PER_CLIP):
            rng = np.random.default_rng(RANDOM_STATE + int(i) * 10 + variant)
            augmented = augment_clip(dataset.clips[i].get_audio(), rng)
            vector, _ = extract_features(augmented)
            variant_rows.append(vector)
            variant_labels.append(int(y_all[i]))
    x_variants = (np.vstack(variant_rows) if variant_rows
                  else np.zeros((0, x_all.shape[1])))
    y_variants = np.array(variant_labels, dtype=int)
    variant_source = np.repeat(train_idx, VARIANTS_PER_CLIP)
    print(f"[4/6] augmented training set: +{x_variants.shape[0]} variants "
          f"from {len(train_idx)} clips in {time.perf_counter() - t0:.1f}s")

    x_train_base = x_all[train_idx]
    y_train_base = y_all[train_idx]
    x_test = x_all[test_idx]
    y_test = y_all[test_idx]

    # 5. cross-validation: all (fold, model) fits in one worker pool --------
    t0 = time.perf_counter()
    groups = np.array([c.speaker for c in train_clips])
    cv, cv_note = select_cv(y_train_base, groups)
    n_splits = cv.get_n_splits()
    print(f"\n[5/6] CV: {cv.__class__.__name__} ({n_splits} folds) - {cv_note}")

    splits = list(cv.split(x_train_base, y_train_base,
                           groups=groups if isinstance(cv, StratifiedGroupKFold)
                           else None))
    model_names = list(build_models())
    tasks = [(fold_no, model_name, tr_pos, va_pos)
             for fold_no, (tr_pos, va_pos) in enumerate(splits, start=1)
             for model_name in model_names]

    with parallel_backend("loky", n_jobs=N_JOBS):
        cv_results = Parallel()(
            delayed(_cv_fit_task)(model_name, fold_no, tr_pos, va_pos,
                                  x_train_base, y_train_base, x_variants,
                                  y_variants, variant_source, train_idx)
            for fold_no, model_name, tr_pos, va_pos in tasks)

    cv_scores: dict[str, list[float]] = {name: [] for name in model_names}
    cv_times: dict[str, float] = {name: 0.0 for name in model_names}
    fold_lines: dict[int, list[str]] = {}
    fold_sizes: dict[int, tuple[int, int]] = {}
    for model_name, fold_no, score, elapsed, n_variants, train_size in cv_results:
        cv_scores[model_name].append(score)
        cv_times[model_name] += elapsed
        fold_lines.setdefault(fold_no, []).append(f"{model_name}={score:.3f}")
        fold_sizes[fold_no] = (train_size, n_variants)

    for fold_no in sorted(fold_lines):
        train_size, n_variants = fold_sizes[fold_no]
        print(f"  fold {fold_no}/{n_splits}: train={train_size} "
              f"(+{n_variants} variants) val="
              f"{sum(1 for _ in splits[fold_no - 1][1])} "
              + " ".join(fold_lines[fold_no]))

    cv_summary = {
        name: {"cv_macro_f1_mean": round(float(np.mean(scores)), 4),
               "cv_macro_f1_std": round(float(np.std(scores)), 4),
               "cv_folds": [round(s, 4) for s in scores],
               "fit_seconds": round(cv_times[name], 1)}
        for name, scores in cv_scores.items()
    }
    winner = max(cv_scores, key=lambda n: np.mean(cv_scores[n]))
    print(f"  CV winner: {winner} "
          f"(macro-F1 {np.mean(cv_scores[winner]):.4f} "
          f"+/- {np.std(cv_scores[winner]):.4f})")
    print(f"  CV took {time.perf_counter() - t0:.1f}s "
          f"({N_JOBS} workers, fit time per model: "
          + ", ".join(f"{k}={v:.0f}s" for k, v in cv_times.items()) + ")")

    # 6. refit on the full training set, score the held-out test set --------
    t0 = time.perf_counter()
    x_train_full = np.vstack([x_train_base, x_variants])
    y_train_full = np.concatenate([y_train_base, y_variants])

    per_model: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    refit_times: dict[str, float] = {}
    if test_idx.size:
        with parallel_backend("loky", n_jobs=N_JOBS):
            final_results = Parallel()(
                delayed(_final_fit_task)(name, x_train_full, y_train_full,
                                         x_test, y_test, classes)
                for name in model_names)
        for name, model, metrics, elapsed in final_results:
            fitted[name] = model
            refit_times[name] = elapsed
            per_model[name] = {**cv_summary[name], **{
                f"test_{k}": v for k, v in metrics.items()}}
            print(f"  {name:14s} test acc={metrics['accuracy']:.4f} "
                  f"macro-F1={metrics['macro_f1']:.4f} "
                  f"(fit {elapsed:.1f}s)")
    print(f"[6/6] refit + test scoring in {time.perf_counter() - t0:.1f}s")

    # artifacts --------------------------------------------------------------
    dump_target = fitted.get(winner) or next(iter(fitted.values()))
    if dump_target is None:                      # no test split: refit winner
        dump_target = build_models()[winner]
        dump_target.fit(x_train_full, y_train_full)
    dump(dump_target, ARTIFACTS_DIR / "best_model.joblib")
    dump(label_encoder, ARTIFACTS_DIR / "label_encoder.joblib")

    metrics_payload = {
        "dataset_mode": dataset.mode,
        "total_samples": len(dataset.clips),
        "best_model": winner,
        "classes": classes,
        "cv": {"n_splits": n_splits,
               "strategy": cv.__class__.__name__,
               "note": cv_note,
               "selection_metric": "macro_f1"},
        "split": {
            "train_clips": int(train_idx.size),
            "test_clips": int(test_idx.size),
            "train_speakers": train_speakers,
            "test_speakers": test_speakers,
        },
        "models": per_model,
        "training_seconds": round(time.perf_counter() - started, 1),
        "hardware": {"cpu_count": os.cpu_count(), "workers": N_JOBS},
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8")

    feature_stats = build_feature_stats(summaries, emotions_per_clip)
    (ARTIFACTS_DIR / "feature_stats.json").write_text(
        json.dumps(feature_stats, indent=2), encoding="utf-8")

    # UI sample clips come from held-out test speakers when available --------
    saved = save_samples(test_clips if test_clips else dataset.clips,
                         SAMPLES_DIR)

    # summary table -----------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"{'model':14s} {'CV macro-F1':>18s} {'test acc':>10s} "
          f"{'test F1':>9s} {'fit s':>7s}")
    print("-" * 78)
    for name, payload in per_model.items():
        marker = "  <= BEST" if name == winner else ""
        print(f"{name:14s} "
              f"{payload['cv_macro_f1_mean']:.4f} +/- "
              f"{payload['cv_macro_f1_std']:.4f}     "
              f"{payload.get('test_accuracy', float('nan')):>8.4f}  "
              f"{payload.get('test_macro_f1', float('nan')):>8.4f} "
              f"{refit_times.get(name, float('nan')):>6.1f}{marker}")
    print("=" * 78)
    print(f"dataset      : {dataset.mode} ({len(dataset.clips)} clips, "
          f"{len(classes)} classes: {', '.join(classes)})")
    print(f"CV strategy  : {cv.__class__.__name__} x{n_splits} - {cv_note}")
    print(f"winner       : {winner}")
    print(f"artifacts    : {ARTIFACTS_DIR}")
    print(f"samples      : {', '.join(p.name for p in saved)}")
    print(f"total time   : {time.perf_counter() - started:.1f}s "
          f"(cpu_count={os.cpu_count()}, workers={N_JOBS})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
