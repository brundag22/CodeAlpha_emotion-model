"""Dataset discovery, RAVDESS/TESS labelling and synthetic corpus generation.

Scans ``data/raw/`` recursively for real corpora (RAVDESS filename codes and
TESS emotion keywords).  When fewer than 20 real files are present it prints
download instructions and synthesises a deterministic 6-emotion demo corpus
so the whole pipeline stays runnable offline.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.signal import lfilter

# Make the repository root importable whether this module is imported as
# ``ml.data_loader`` or executed via ``py ml/train.py``.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ml.audio_features import TARGET_SR, encode_wav, load_wav_file, preprocess_audio

# --------------------------------------------------------------- constants
RAW_DIR = _ROOT / "data" / "raw"
SAMPLES_DIR = _ROOT / "data" / "samples"

MIN_REAL_FILES = 20
SYNTH_CLIPS_PER_EMOTION = 80
SYNTH_SECONDS = 2.0
SYNTH_SEED = 42

CORE_EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "surprised"]
SAMPLE_EMOTIONS = ["happy", "angry", "sad", "neutral"]

# RAVDESS: <modality>-<channel>-<emotion>-<intensity>-<statement>-<repetition>-<actor>.wav
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
RAVDESS_RE = re.compile(r"^03-01-(\d{2})-\d{2}-\d{2}-\d{2}-(\d{2})\.wav$", re.IGNORECASE)

# TESS keyword table.  Order matters: "ps" (pleasant surprise) and any
# "surprise" spelling must be recognised before the other keywords.
_KEYWORD_RULES: list[tuple[set[str], str]] = [
    ({"ps", "surprise", "surprised", "surprising"}, "surprised"),
    ({"fear", "fearful", "fearfully", "afraid"}, "fearful"),
    ({"angry", "anger", "furious"}, "angry"),
    ({"disgust", "disgusted"}, "disgust"),
    ({"happy", "happiness", "joy", "joyful"}, "happy"),
    ({"sad", "sadness", "sorrow"}, "sad"),
    ({"neutral", "neutral2"}, "neutral"),
    ({"calm", "calmness"}, "calm"),
]

DOWNLOAD_INSTRUCTIONS = """
------------------------------------------------------------------
 No real corpus found (need >= {min_files} .wav files under data/raw/).

  Option A - RAVDESS (1440 clips, 24 actors, CC BY-NC-SA 4.0)
    https://zenodo.org/record/1188976
    Download "Audio_Speech_Actors_01-24.tar.gz" (~1.1 GB) and extract it so
    the files land as:   data/raw/actor01/03-01-03-01-02-01-03.wav

  Option B - TESS (2800 clips, 2 speakers, open dataset)
    https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess
    Extract so the files land as:
        data/raw/TESS Toronto emotional speech set/OAF_angry/OAF_back_angry.wav

  Then re-run:  py ml/train.py   (data/raw/ stays git-ignored; data/samples/
  and ml/artifacts/ are committed).  Until then a synthetic demo corpus
  ({clips_per_emotion} clips x {n_emotions} emotions x {seconds}s) is generated.
------------------------------------------------------------------
""".format(
    min_files=MIN_REAL_FILES,
    clips_per_emotion=SYNTH_CLIPS_PER_EMOTION,
    n_emotions=len(CORE_EMOTIONS),
    seconds=int(SYNTH_SECONDS),
)


# ------------------------------------------------------------------ dataset
@dataclass
class Clip:
    """One labelled utterance (file-backed or in-memory synthetic)."""

    emotion: str
    speaker: str
    source: str                      # "ravdess" | "tess" | "custom" | "synthetic_demo"
    path: Path | None = None
    audio: np.ndarray | None = field(default=None, repr=False)

    def get_audio(self) -> np.ndarray:
        """Return the mono 16 kHz float32 waveform for this clip."""
        if self.audio is not None:
            return self.audio
        if self.path is None:
            raise ValueError(f"Clip {self.emotion}/{self.speaker} has no audio source")
        return load_wav_file(self.path)


@dataclass
class Dataset:
    clips: list[Clip]
    mode: str                         # "real" | "synthetic_demo"
    n_real_files: int
    skipped: int = 0

    @property
    def emotions(self) -> list[str]:
        return sorted({c.emotion for c in self.clips})

    @property
    def speakers(self) -> list[str]:
        return sorted({c.speaker for c in self.clips})

    def counts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for clip in self.clips:
            result[clip.emotion] = result.get(clip.emotion, 0) + 1
        return dict(sorted(result.items()))


def _emotion_from_text(text: str) -> str | None:
    """Match TESS-style emotion keywords in a folder or file name."""
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    for keywords, emotion in _KEYWORD_RULES:
        if tokens & keywords:
            return emotion
    return None


def _speaker_for(rel: Path, emotion: str) -> str:
    """Derive a stable speaker id that keeps RAVDESS/TESS speakers apart."""
    # TESS: files look like OAF_back_angry.wav / YAF_fear.wav
    for part in rel.parts:
        match = re.match(r"^(OAF|YAF)", part, re.IGNORECASE)
        if match:
            return match.group(1).lower()
    parent = rel.parts[-2].lower() if len(rel.parts) >= 2 else ""
    if parent and _emotion_from_text(parent) is None:
        return parent            # e.g. data/raw/custom_set/clip.wav -> "custom_set"
    stem_prefix = rel.stem.split("_")[0].lower()
    if stem_prefix and stem_prefix != emotion:
        return stem_prefix
    return parent or "unknown"


def scan_raw_dataset(raw_dir: Path | None = None) -> tuple[list[Clip], int, int]:
    """Recursively scan ``data/raw/`` -> (clips, n_real_wav_files, n_skipped)."""
    root = Path(raw_dir) if raw_dir else RAW_DIR
    clips: list[Clip] = []
    n_wav = 0
    skipped = 0

    if not root.exists():
        return clips, n_wav, skipped

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".wav":
            continue
        n_wav += 1
        rel = path.relative_to(root)

        ravdess = RAVDESS_RE.match(path.name)
        if ravdess:
            code, actor = ravdess.group(1), ravdess.group(2)
            emotion = RAVDESS_EMOTIONS.get(code)
            if emotion is None:
                skipped += 1
                continue
            clips.append(Clip(emotion=emotion, speaker=f"actor_{actor}",
                              source="ravdess", path=path))
            continue

        rel_text = str(rel)
        emotion = _emotion_from_text(rel_text)
        if emotion is None:
            skipped += 1
            continue
        source = "tess" if "tess" in rel_text.lower() else "custom"
        clips.append(Clip(emotion=emotion, speaker=_speaker_for(rel, emotion),
                          source=source, path=path))

    return clips, n_wav, skipped


# ------------------------------------------------------- synthetic corpus
SYNTH_VOICES: list[dict] = [
    {"name": "voice_1", "f0": 96.0, "formant_scale": 0.86, "gain": 0.92},
    {"name": "voice_2", "f0": 108.0, "formant_scale": 0.91, "gain": 0.88},
    {"name": "voice_3", "f0": 122.0, "formant_scale": 0.96, "gain": 0.95},
    {"name": "voice_4", "f0": 134.0, "formant_scale": 1.02, "gain": 0.90},
    {"name": "voice_5", "f0": 168.0, "formant_scale": 1.04, "gain": 0.93},
    {"name": "voice_6", "f0": 186.0, "formant_scale": 1.09, "gain": 0.87},
    {"name": "voice_7", "f0": 208.0, "formant_scale": 1.13, "gain": 0.94},
    {"name": "voice_8", "f0": 232.0, "formant_scale": 1.18, "gain": 0.89},
]

# Per-emotion prosody: F0 scaling/range, contour shape, loudness, breathiness,
# syllable rate, spectral tilt (formant excitation) and vibrato.
EMOTION_PROSODY: dict[str, dict] = {
    "neutral":   dict(f0_scale=1.00, f0_range=0.05, contour="flat",   amp=0.55,
                      breath=0.04, rate=3.4, tilt=1.15, vib_depth=0.004, vib_rate=4.5,
                      formant_scale=1.00),
    "happy":     dict(f0_scale=1.13, f0_range=0.16, contour="rise",   amp=0.72,
                      breath=0.05, rate=4.6, tilt=1.35, vib_depth=0.020, vib_rate=5.5,
                      formant_scale=1.03),
    "sad":       dict(f0_scale=0.87, f0_range=0.05, contour="fall",   amp=0.40,
                      breath=0.09, rate=2.5, tilt=0.95, vib_depth=0.008, vib_rate=3.4,
                      formant_scale=0.97),
    "angry":     dict(f0_scale=1.22, f0_range=0.26, contour="tense",  amp=0.90,
                      breath=0.03, rate=5.3, tilt=1.70, vib_depth=0.012, vib_rate=6.5,
                      formant_scale=1.06),
    "fearful":   dict(f0_scale=1.10, f0_range=0.24, contour="waver",  amp=0.52,
                      breath=0.17, rate=4.1, tilt=1.00, vib_depth=0.035, vib_rate=7.6,
                      formant_scale=1.01),
    "surprised": dict(f0_scale=1.18, f0_range=0.30, contour="jump",   amp=0.78,
                      breath=0.07, rate=4.2, tilt=1.45, vib_depth=0.015, vib_rate=5.0,
                      formant_scale=1.05),
}

# Candidate vowel formant targets (F1, F2, F3) in Hz.
VOWEL_FORMANTS = [
    (700.0, 1220.0, 2600.0),
    (500.0, 1900.0, 2500.0),
    (350.0, 900.0, 2400.0),
    (600.0, 1050.0, 2250.0),
    (450.0, 1600.0, 2700.0),
]

WAVETABLE_LEN = 4096


def _smooth_noise(n: int, cutoff_hz: float, rng: np.random.Generator,
                  sr: int = TARGET_SR) -> np.ndarray:
    """Peak-normalised band-limited noise.

    Wideband requests (>= sr/4) return plain white noise; slow modulations
    are built by linearly interpolating low-rate noise, which is far cheaper
    than an FFT low-pass and just as smooth for jitter/contour use.
    """
    if cutoff_hz >= sr * 0.125:      # >= 2 kHz: white noise is close enough
        out = rng.standard_normal(n)
    else:
        rate = float(min(sr, max(8.0, 4.0 * cutoff_hz)))
        n_low = int(max(8, round(n * rate / sr)))
        low = rng.standard_normal(n_low)
        time = np.arange(n) / sr
        time_low = np.arange(n_low) / rate
        out = np.interp(time, time_low, low)
    peak = float(np.max(np.abs(out)))
    return out / peak if peak > 1e-12 else out


def _contour(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Slow F0 contour multiplier (~1.0) shaped by emotion."""
    x = np.linspace(0.0, 1.0, n)
    wobble = _smooth_noise(n, 4.0, rng)
    if kind == "flat":
        return 1.0 + 0.02 * wobble
    if kind == "rise":
        return 0.90 + 0.20 * x + 0.02 * wobble
    if kind == "fall":
        return 1.10 - 0.18 * x + 0.02 * wobble
    if kind == "tense":
        return 1.04 + 0.07 * _smooth_noise(n, 9.0, rng) + 0.05 * wobble
    if kind == "waver":
        t = np.arange(n) / TARGET_SR
        return 1.0 + 0.10 * np.sin(2 * np.pi * 3.1 * t) + 0.05 * wobble
    if kind == "jump":  # surprise: low onset, quick step up
        step = 1.0 / (1.0 + np.exp(-(x - 0.35) * 14.0))
        return 0.88 + 0.24 * step + 0.02 * wobble
    raise ValueError(f"Unknown contour: {kind}")


def _resonate(x: np.ndarray, freq: float, bw: float, sr: int = TARGET_SR) -> np.ndarray:
    """Apply a two-pole formant resonator."""
    r = float(np.exp(-np.pi * bw / sr))
    a = np.array([1.0, -2.0 * r * np.cos(2.0 * np.pi * freq / sr), r * r])
    b = np.array([1.0 - r])
    return lfilter(b, a, x)


def synthesize_clip(emotion: str, voice: dict, rng: np.random.Generator,
                    seconds: float = SYNTH_SECONDS) -> np.ndarray:
    """Render one 2 s synthetic utterance for an emotion/voice pair."""
    if emotion not in EMOTION_PROSODY:
        raise ValueError(f"Unknown emotion for synthesis: {emotion}")
    prosody = EMOTION_PROSODY[emotion]
    n = int(round(seconds * TARGET_SR))
    t = np.arange(n) / TARGET_SR

    # --- F0: voice base x emotion scale x contour x vibrato x jitter -----
    contour = _contour(prosody["contour"], n, rng)
    vibrato = 1.0 + prosody["vib_depth"] * np.sin(
        2 * np.pi * prosody["vib_rate"] * t + rng.uniform(0, 2 * np.pi))
    jitter = 1.0 + 0.015 * _smooth_noise(n, 12.0, rng)
    f0 = voice["f0"] * prosody["f0_scale"] * contour * vibrato * jitter
    f0 = np.clip(f0, 60.0, 400.0)
    phase = 2.0 * np.pi * np.cumsum(f0) / TARGET_SR

    # --- harmonic glottal source with emotion-dependent spectral tilt ----
    # Rendered once into a band-limited wavetable (via one small irfft), then
    # read back through the instantaneous phase: O(N) per clip instead of
    # O(harmonics * N) sine evaluations.
    max_harmonics = int(min(64, (0.45 * TARGET_SR) / float(np.max(f0))))
    max_harmonics = max(max_harmonics, 4)
    harmonic_phase = rng.uniform(0.0, 2.0 * np.pi, max_harmonics)
    spectrum = np.zeros(WAVETABLE_LEN // 2 + 1, dtype=np.complex128)
    harmonics = np.arange(1, max_harmonics + 1)
    spectrum[1:max_harmonics + 1] = (
        np.exp(1j * harmonic_phase) / (harmonics ** prosody["tilt"]))
    table = np.fft.irfft(spectrum, n=WAVETABLE_LEN)
    table /= float(np.max(np.abs(table))) + 1e-12

    position = (phase / (2.0 * np.pi)) % 1.0 * WAVETABLE_LEN
    i0 = position.astype(np.intp)
    frac = position - i0
    i1 = (i0 + 1) % WAVETABLE_LEN
    source = table[i0] * (1.0 - frac) + table[i1] * frac

    # --- formants: per-clip vowel x vocal-tract scale x emotion ----------
    vowel = VOWEL_FORMANTS[int(rng.integers(0, len(VOWEL_FORMANTS)))]
    tract = voice["formant_scale"] * prosody["formant_scale"] * rng.uniform(0.94, 1.06)
    voiced = source
    for freq, bw in zip(vowel, (80.0, 110.0, 170.0)):
        voiced = _resonate(voiced, freq * tract, bw)
    voiced /= float(np.max(np.abs(voiced))) + 1e-12

    # --- syllable envelope + per-clip loudness ---------------------------
    syll_rate = prosody["rate"] * rng.uniform(0.9, 1.1)
    envelope = 0.55 + 0.45 * np.abs(
        np.sin(2 * np.pi * syll_rate * t + rng.uniform(0, 2 * np.pi))) ** 0.8
    drift = np.clip(1.0 + 0.18 * _smooth_noise(n, 2.0, rng), 0.6, 1.4)
    envelope *= drift

    # --- breathiness: low-passed noise scaled by the emotion -------------
    breath_noise = _smooth_noise(n, 3800.0, rng)
    breath_noise /= float(np.max(np.abs(breath_noise))) + 1e-12

    audio = (voiced * envelope
             + prosody["breath"] * breath_noise * envelope
             ) * prosody["amp"] * voice["gain"]
    audio = np.tanh(1.15 * audio)          # soft clip, keeps loudness differences
    return audio.astype(np.float32)


def synthesize_dataset(per_emotion: int = SYNTH_CLIPS_PER_EMOTION,
                       seed: int = SYNTH_SEED) -> list[Clip]:
    """Deterministic 6-emotion synthetic corpus across several voices."""
    clips: list[Clip] = []
    for e_idx, emotion in enumerate(CORE_EMOTIONS):
        for idx in range(per_emotion):
            voice = SYNTH_VOICES[idx % len(SYNTH_VOICES)]
            rng = np.random.default_rng(seed + e_idx * 10_000 + idx)
            audio = synthesize_clip(emotion, voice, rng)
            audio = preprocess_audio(audio, TARGET_SR)
            clips.append(Clip(emotion=emotion, speaker=voice["name"],
                              source="synthetic_demo", audio=audio))
    return clips


def build_dataset(raw_dir: Path | None = None,
                  per_emotion: int = SYNTH_CLIPS_PER_EMOTION) -> Dataset:
    """Load real clips when available, otherwise print help and synthesise."""
    root = Path(raw_dir) if raw_dir else RAW_DIR
    clips, n_wav, skipped = scan_raw_dataset(root)

    if n_wav >= MIN_REAL_FILES and clips:
        mode = "real"
    else:
        if skipped:
            print(f"[data] skipped {skipped} .wav file(s) with no known emotion label")
        print(DOWNLOAD_INSTRUCTIONS)
        clips = synthesize_dataset(per_emotion=per_emotion)
        mode = "synthetic_demo"
        n_wav = 0

    return Dataset(clips=clips, mode=mode, n_real_files=n_wav, skipped=skipped)


# ------------------------------------------------------- split & samples
def split_by_speaker(clips: Iterable[Clip], test_ratio: float = 0.2,
                     seed: int = 42) -> tuple[list[Clip], list[Clip]]:
    """Deterministic 80/20 speaker-disjoint split (no clip leakage)."""
    clips = list(clips)
    speakers = sorted({c.speaker for c in clips})
    if len(speakers) < 2:
        return list(clips), []          # single speaker: cannot hold out
    rng = np.random.default_rng(seed)
    order = [speakers[i] for i in rng.permutation(len(speakers))]
    n_test = max(1, int(round(len(order) * test_ratio)))
    test_speakers = set(order[:n_test])
    train = [c for c in clips if c.speaker not in test_speakers]
    test = [c for c in clips if c.speaker in test_speakers]
    return train, test


def save_samples(clips: Iterable[Clip], out_dir: Path | None = None) -> list[Path]:
    """Write sample_happy/angry/sad/neutral .wav files for the UI."""
    destination = Path(out_dir) if out_dir else SAMPLES_DIR
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for emotion in SAMPLE_EMOTIONS:
        match = next((c for c in clips if c.emotion == emotion), None)
        if match is None:
            continue
        target = destination / f"sample_{emotion}.wav"
        target.write_bytes(encode_wav(match.get_audio(), TARGET_SR))
        written.append(target)
    return written


def describe(dataset: Dataset) -> str:
    """Human-readable dataset summary (printed by the training script)."""
    lines = [
        f"mode        : {dataset.mode}",
        f"clips       : {len(dataset.clips)}",
        f"real files  : {dataset.n_real_files}",
        f"emotions    : {', '.join(dataset.emotions)}",
        f"speakers    : {len(dataset.speakers)} ({', '.join(dataset.speakers[:8])}"
        f"{' ...' if len(dataset.speakers) > 8 else ''})",
        "per emotion : " + ", ".join(f"{k}={v}" for k, v in dataset.counts().items()),
    ]
    return "\n".join(lines)
