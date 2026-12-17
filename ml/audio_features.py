"""Digital signal processing for VoiceSense AI.

Pure numpy + scipy audio pipeline (no librosa / soundfile / ffmpeg):

* WAV decoding (PCM 8/16/24/32-bit and IEEE float32/64) from raw RIFF bytes
* mono conversion, 16 kHz resampling, DC removal, silence trimming,
  peak normalisation and minimum-duration padding
* frame-level acoustic features (MFCC + deltas, chroma, ZCR, RMS and
  spectral statistics) aggregated into one fixed-length feature vector
* compact visual data (min/max waveform + Mel spectrogram) for the UI
"""

from __future__ import annotations

import struct
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly

# ---------------------------------------------------------------- constants
TARGET_SR = 16_000
FRAME_SEC = 0.025          # 25 ms frames
HOP_SEC = 0.010            # 10 ms hop
N_FFT = 512
N_MELS = 40
N_MFCC = 40
N_CHROMA = 12
N_MEL_MIN_HZ = 0.0
N_MEL_MAX_HZ = 8_000.0
PRE_EMPHASIS = 0.97
MIN_PAD_SEC = 0.5
TRIM_RATIO = 0.015         # silence threshold = 1.5 % of peak amplitude
ROLLOFF_PERCENT = 0.85
CHROMA_MIN_HZ = 60.0
_EPS = 1e-10

# Human readable names for every entry of the feature vector (198 values).
FEATURE_NAMES: list[str] = (
    [f"mfcc_mean_{i}" for i in range(N_MFCC)]
    + [f"mfcc_std_{i}" for i in range(N_MFCC)]
    + [f"delta_mean_{i}" for i in range(N_MFCC)]
    + [f"delta_std_{i}" for i in range(N_MFCC)]
    + [f"chroma_mean_{i}" for i in range(N_CHROMA)]
    + [f"chroma_std_{i}" for i in range(N_CHROMA)]
    + ["zcr_mean", "zcr_std", "zcr_max"]
    + ["rms_mean", "rms_std", "rms_max"]
    + ["centroid_mean", "centroid_std"]
    + ["bandwidth_mean", "bandwidth_std"]
    + ["rolloff_mean", "rolloff_std"]
    + ["flatness_mean", "flatness_std"]
)

FEATURE_VECTOR_LEN = len(FEATURE_NAMES)  # 198

SUMMARY_KEYS = [
    "energy_rms",
    "pitch_brightness_hz",
    "speaking_activity_zcr",
    "spectral_flatness",
    "spectral_bandwidth_hz",
    "duration_sec",
]


# --------------------------------------------------------------- wav decode
def _parse_riff(data: bytes) -> tuple[dict[str, Any], bytes]:
    """Split a RIFF/WAVE byte blob into a format dict and the raw data chunk."""
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE file (bad header magic)")

    fmt: dict[str, Any] | None = None
    payload: bytes | None = None
    pos = 12
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        start = pos + 8
        # Some encoders write bogus sizes; never read past the buffer.
        end = min(start + size, len(data))
        body = data[start:end]
        if chunk_id == b"fmt ":
            if len(body) < 16:
                raise ValueError("Malformed WAV: 'fmt ' chunk is too short")
            audio_format, channels, sample_rate, _, _, bits = struct.unpack(
                "<HHIIHH", body[:16]
            )
            if audio_format == 0xFFFE and len(body) >= 26:
                # WAVE_FORMAT_EXTENSIBLE: real tag lives in the SubFormat GUID.
                audio_format = struct.unpack("<H", body[24:26])[0]
            fmt = {
                "audio_format": audio_format,
                "channels": max(int(channels), 1),
                "sample_rate": int(sample_rate),
                "bits": int(bits),
            }
        elif chunk_id == b"data":
            payload = body
        pos = start + size + (size % 2)  # chunks are word aligned
        if size == 0:
            break

    if fmt is None:
        raise ValueError("Malformed WAV: missing 'fmt ' chunk")
    if payload is None:
        raise ValueError("Malformed WAV: missing 'data' chunk")
    return fmt, payload


def _decode_pcm(payload: bytes, bits: int, audio_format: int) -> np.ndarray:
    """Decode raw sample bytes to float32 in [-1, 1]."""
    if audio_format == 3:  # IEEE float
        if bits == 32:
            return np.frombuffer(payload, dtype="<f4").astype(np.float32)
        if bits == 64:
            return np.frombuffer(payload, dtype="<f8").astype(np.float32)
        raise ValueError(f"Unsupported float bit depth: {bits}")

    if audio_format != 1:
        raise ValueError(f"Unsupported WAV format tag: {audio_format}")

    if bits == 8:  # unsigned 8-bit
        return (np.frombuffer(payload, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if bits == 16:
        return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    if bits == 32:
        return np.frombuffer(payload, dtype="<i4").astype(np.float32) / 2147483648.0
    if bits == 24:  # packed little-endian signed 24-bit
        raw = np.frombuffer(payload, dtype=np.uint8)
        usable = (raw.size // 3) * 3
        if usable == 0:
            return np.zeros(0, dtype=np.float32)
        triples = raw[:usable].reshape(-1, 3).astype(np.int32)
        values = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        values = (values ^ 0x800000) - 0x800000  # sign extend
        return values.astype(np.float32) / 8388608.0
    raise ValueError(f"Unsupported PCM bit depth: {bits}")


# ------------------------------------------------------------ preprocessing
def _to_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples
    return samples.mean(axis=1)


def _resample_to_target(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR:
        return audio
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sr}")
    divisor = int(np.gcd(TARGET_SR, sr))
    up, down = TARGET_SR // divisor, sr // divisor
    return resample_poly(audio, up, down).astype(np.float32)


def _remove_dc(audio: np.ndarray) -> np.ndarray:
    return audio - float(np.mean(audio))


def _trim_silence(audio: np.ndarray) -> np.ndarray:
    """Drop leading/trailing samples below 1.5 % of the peak amplitude."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= _EPS:
        return audio  # all silence: nothing meaningful to trim
    threshold = TRIM_RATIO * peak
    above = np.flatnonzero(np.abs(audio) >= threshold)
    if above.size == 0:
        return audio  # safe fallback
    return audio[above[0]:above[-1] + 1]


def _peak_normalize(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= _EPS:
        return audio
    return (audio / peak).astype(np.float32)


def _pad_to_min(audio: np.ndarray) -> np.ndarray:
    min_len = int(TARGET_SR * MIN_PAD_SEC)
    if audio.size >= min_len:
        return audio
    return np.pad(audio, (0, min_len - audio.size))


def preprocess_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """Full canonical pipeline: mono -> 16 kHz -> DC -> trim -> peak -> pad."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("Audio contains no samples")
    if not np.all(np.isfinite(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    audio = _to_mono(audio) if audio.ndim > 1 else audio.reshape(-1)
    audio = _resample_to_target(audio, sr)
    audio = _remove_dc(audio)
    audio = _trim_silence(audio)
    audio = _peak_normalize(audio)
    return _pad_to_min(audio).astype(np.float32)


def load_wav_bytes(raw: bytes) -> np.ndarray:
    """Decode + preprocess a WAV byte blob -> mono float32 @ 16 kHz."""
    fmt, payload = _parse_riff(raw)
    samples = _decode_pcm(payload, fmt["bits"], fmt["audio_format"])
    if samples.size == 0:
        raise ValueError("WAV file contains no samples")
    channels = fmt["channels"]
    if channels > 1:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels)
    else:
        samples = samples.reshape(-1, 1)
    mono = _to_mono(samples)
    return preprocess_audio(mono, fmt["sample_rate"])


def load_wav_file(path: str | Path) -> np.ndarray:
    """Read a .wav file from disk and preprocess it."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {file_path}")
    return load_wav_bytes(file_path.read_bytes())


def encode_wav(audio: np.ndarray, sr: int = TARGET_SR) -> bytes:
    """Encode float audio as 16-bit PCM WAV bytes (used by tests/samples)."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    audio = np.clip(audio, -1.0, 1.0)
    ints = (audio * 32767.0).astype("<i2")
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + ints.size * 2, b"WAVE",
        b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16,
        b"data", ints.size * 2,
    )
    return header + ints.tobytes()


# ------------------------------------------------------------------ framing
def _frame_signal(audio: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    if audio.size < frame_len:
        audio = np.pad(audio, (0, frame_len - audio.size))
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_len)[::hop]
    return np.ascontiguousarray(frames)


@lru_cache(maxsize=8)
def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Triangular Mel filterbank matrix of shape (n_mels, n_fft//2 + 1).

    Cached because it depends only on (sr, n_fft, n_mels); callers must not
    mutate the returned array.
    """
    n_bins = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mel_lo = 2595.0 * np.log10(1.0 + N_MEL_MIN_HZ / 700.0)
    mel_hi = 2595.0 * np.log10(1.0 + N_MEL_MAX_HZ / 700.0)
    mel_pts = 700.0 * (10.0 ** (np.linspace(mel_lo, mel_hi, n_mels + 2) / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * mel_pts / sr).astype(int)
    bins = np.clip(bins, 0, n_bins - 1)

    bank = np.zeros((n_mels, n_bins), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        if center <= left:
            center = min(left + 1, n_bins - 1)
        if right <= center:
            right = min(center + 1, n_bins - 1)
        bank[i, left:center] = np.linspace(0.0, 1.0, center - left, endpoint=False)
        bank[i, center:right] = np.linspace(1.0, 0.0, right - center, endpoint=False)
    # Guarantee every filter has at least one active bin.
    for i in range(n_mels):
        if not bank[i].any():
            bank[i, bins[i + 1]] = 1.0
    return bank


def _delta(features: np.ndarray, width: int = 2) -> np.ndarray:
    """Standard regression-based temporal delta coefficients."""
    padded = np.pad(features, ((0, 0), (width, width)), mode="edge")
    denom = 2.0 * sum(k * k for k in range(1, width + 1))
    delta = np.zeros_like(features)
    for k in range(1, width + 1):
        delta += k * (padded[:, width + k:padded.shape[1] - width + k]
                      - padded[:, width - k:padded.shape[1] - width - k])
    return delta / denom


def _frame_stats(mag: np.ndarray, power: np.ndarray,
                 freqs: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame spectral statistics (centroid, bandwidth, rolloff, flatness)."""
    total = mag.sum(axis=1)
    safe_total = np.where(total > _EPS, total, 1.0)

    centroid = (mag * freqs).sum(axis=1) / safe_total
    centroid = np.where(total > _EPS, centroid, 0.0)

    variance = (mag * (freqs - centroid[:, None]) ** 2).sum(axis=1) / safe_total
    bandwidth = np.where(total > _EPS, np.sqrt(np.maximum(variance, 0.0)), 0.0)

    cumulative = np.cumsum(mag, axis=1)
    target = ROLLOFF_PERCENT * cumulative[:, -1]
    rolloff_idx = np.argmax(cumulative >= target[:, None], axis=1)
    rolloff = freqs[rolloff_idx]
    rolloff = np.where(cumulative[:, -1] > _EPS, rolloff, 0.0)

    geo_mean = np.exp(np.mean(np.log(power + _EPS), axis=1))
    arith_mean = np.mean(power, axis=1)
    flatness = geo_mean / (arith_mean + _EPS)
    flatness = np.where(arith_mean > _EPS, flatness, 0.0)

    return {
        "centroid": centroid.astype(np.float64),
        "bandwidth": bandwidth.astype(np.float64),
        "rolloff": rolloff.astype(np.float64),
        "flatness": flatness.astype(np.float64),
    }


@lru_cache(maxsize=4)
def _chroma_projection(sr: int, n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached (mask, one-hot projection) mapping FFT bins -> 12 pitch classes."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mask = freqs > CHROMA_MIN_HZ
    sel = freqs[mask]
    projection = np.zeros((sel.size, N_CHROMA), dtype=np.float64)
    if sel.size:
        pitch_classes = np.rint(12.0 * np.log2(sel / 440.0)).astype(int) % N_CHROMA
        projection[np.arange(sel.size), pitch_classes] = 1.0
    return mask, projection


def _chroma_frames(mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """12-bin chroma per frame, using only bins above 60 Hz."""
    mask, projection = _chroma_projection(TARGET_SR, N_FFT)
    selected = mag[:, mask]
    if selected.shape[1] == 0:
        return np.zeros((mag.shape[0], N_CHROMA), dtype=np.float64)
    return selected.astype(np.float64) @ projection


def _mel_spectrogram(mag: np.ndarray, sr: int) -> np.ndarray:
    """Log Mel energies of shape (N_MELS, n_frames)."""
    power = mag ** 2
    bank = _mel_filterbank(sr, N_FFT, N_MELS)
    mel = bank @ power.T
    return np.log(mel + _EPS)


# ----------------------------------------------------------------- features
def extract_features(audio: np.ndarray, sr: int = TARGET_SR) -> tuple[np.ndarray, dict[str, float]]:
    """Extract the 198-value feature vector plus an acoustic summary dict."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Cannot extract features from empty audio")
    if sr != TARGET_SR:
        audio = _resample_to_target(audio, sr)
    if not np.all(np.isfinite(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

    frame_len = int(round(TARGET_SR * FRAME_SEC))   # 400 samples @ 25 ms
    hop = int(round(TARGET_SR * HOP_SEC))           # 160 samples @ 10 ms
    n_bins = N_FFT // 2 + 1
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / TARGET_SR)

    # Pre-emphasis boosts high-frequency content before analysis.
    emphasized = np.empty_like(audio)
    emphasized[0] = audio[0]
    emphasized[1:] = audio[1:] - PRE_EMPHASIS * audio[:-1]

    raw_frames = _frame_signal(audio, frame_len, hop)
    emph_frames = _frame_signal(emphasized, frame_len, hop)

    window = np.hanning(frame_len).astype(np.float32)
    spectrum = np.fft.rfft(emph_frames * window, n=N_FFT, axis=1)
    mag = np.abs(spectrum)                              # (n_frames, 257)
    power = mag ** 2

    # --- MFCC (40) and deltas (40) ------------------------------------
    mel_log = _mel_spectrogram(mag, TARGET_SR)          # (40, n_frames)
    mfcc = dct(mel_log, type=2, axis=0, norm="ortho")[:N_MFCC]
    deltas = _delta(mfcc)

    # --- chroma (12) ---------------------------------------------------
    chroma = _chroma_frames(mag, freqs)

    # --- time-domain frame stats --------------------------------------
    signs = np.sign(raw_frames)
    zcr = np.abs(np.diff(signs, axis=1)).mean(axis=1) / 2.0
    rms = np.sqrt(np.mean(raw_frames.astype(np.float64) ** 2, axis=1))

    # --- spectral frame stats -----------------------------------------
    spectral = _frame_stats(mag, power, freqs)
    centroid = spectral["centroid"]
    bandwidth = spectral["bandwidth"]
    rolloff = spectral["rolloff"]
    flatness = spectral["flatness"]

    def _mean(x: np.ndarray) -> float:
        return float(np.mean(x))

    def _std(x: np.ndarray) -> float:
        return float(np.std(x))

    vector = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        deltas.mean(axis=1), deltas.std(axis=1),
        chroma.mean(axis=0), chroma.std(axis=0),
        np.array([_mean(zcr), _std(zcr), float(np.max(zcr))]),
        np.array([_mean(rms), _std(rms), float(np.max(rms))]),
        np.array([_mean(centroid), _std(centroid)]),
        np.array([_mean(bandwidth), _std(bandwidth)]),
        np.array([_mean(rolloff), _std(rolloff)]),
        np.array([_mean(flatness), _std(flatness)]),
    ]).astype(np.float64)

    vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
    if vector.size != FEATURE_VECTOR_LEN:  # pragma: no cover - defensive
        raise RuntimeError(
            f"Feature vector length {vector.size} != {FEATURE_VECTOR_LEN}"
        )

    summary = {
        "energy_rms": float(_mean(rms)),
        "pitch_brightness_hz": float(_mean(centroid)),
        "speaking_activity_zcr": float(_mean(zcr)),
        "spectral_flatness": float(_mean(flatness)),
        "spectral_bandwidth_hz": float(_mean(bandwidth)),
        "duration_sec": float(audio.size / TARGET_SR),
    }
    for key in SUMMARY_KEYS:
        summary[key] = float(np.nan_to_num(summary[key], nan=0.0, posinf=0.0, neginf=0.0))

    return vector, summary


# ------------------------------------------------------------------ visuals
def extract_visual_data(audio: np.ndarray, sr: int = TARGET_SR) -> dict[str, list]:
    """Compact UI data: 120-point min/max waveform + 32x40 log-Mel image."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Cannot build visuals from empty audio")
    if sr != TARGET_SR:
        audio = _resample_to_target(audio, sr)

    # --- waveform: 120 min/max buckets --------------------------------
    n_points = 120
    edges = np.linspace(0, audio.size, n_points + 1).astype(int)
    mins: list[float] = []
    maxs: list[float] = []
    for i in range(n_points):
        start, end = edges[i], max(edges[i + 1], edges[i] + 1)
        chunk = audio[start:min(end, audio.size)]
        if chunk.size == 0:
            mins.append(0.0)
            maxs.append(0.0)
        else:
            mins.append(float(chunk.min()))
            maxs.append(float(chunk.max()))

    # --- Mel spectrogram resized to 32 (time) x 40 (mel) --------------
    frame_len = int(round(TARGET_SR * FRAME_SEC))
    hop = int(round(TARGET_SR * HOP_SEC))
    frames = _frame_signal(audio, frame_len, hop)
    window = np.hanning(frame_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * window, n=N_FFT, axis=1))
    mel = _mel_spectrogram(mag, TARGET_SR)              # (40, n_frames)

    n_frames = mel.shape[1]
    if n_frames == 0:
        image = np.zeros((32, N_MELS), dtype=np.float64)
    elif n_frames >= 32:
        bounds = np.linspace(0, n_frames, 33).astype(int)
        rows = [
            mel[:, bounds[i]:max(bounds[i + 1], bounds[i] + 1)].mean(axis=1)
            for i in range(32)
        ]
        image = np.stack(rows, axis=1)                  # (40, 32)
    else:  # very short clip: nearest-neighbour upsample along time
        idx = np.linspace(0, n_frames - 1, 32).round().astype(int)
        image = mel[:, idx]                             # (40, 32)

    image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(image.min()), float(image.max())
    if hi - lo > _EPS:
        image = (image - lo) / (hi - lo)
    else:
        image = np.zeros_like(image)

    return {
        "waveform": [[round(a, 5), round(b, 5)] for a, b in zip(mins, maxs)],
        "spectrogram": [[round(float(v), 4) for v in col] for col in image.T],
        # ^ image.T is (32 rows x 40 cols) for direct canvas rendering
    }
