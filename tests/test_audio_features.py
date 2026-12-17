"""DSP unit tests for ml/audio_features.py (run: py -m pytest tests -q)."""

import struct

import numpy as np
import pytest

from ml import audio_features as af

SR = af.TARGET_SR


# ------------------------------------------------------------- test fixtures
def tone(freq: float = 220.0, seconds: float = 1.0, sr: int = SR,
         amplitude: float = 0.5, phase: float = 0.0) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


def silent(seconds: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(sr * seconds), dtype=np.float32)


# ------------------------------------------------------------ wav round trips
def test_load_wav_int16_roundtrip():
    original = tone(440.0, 1.0, amplitude=0.7)
    raw = af.encode_wav(original, SR)
    loaded = af.load_wav_bytes(raw)
    assert loaded.dtype == np.float32
    assert loaded.ndim == 1
    # silence trimming may drop a leading/trailing boundary zero sample
    assert abs(loaded.size - original.size) <= 2
    # the pipeline peak-normalises, so the shape is preserved but scaled
    assert float(np.max(np.abs(loaded))) == pytest.approx(1.0, abs=1e-3)
    reference = original / np.max(np.abs(original))
    # align on the peak, since trimming may have shifted the signal by a sample
    shift = int(np.argmax(np.abs(reference)) - np.argmax(np.abs(loaded)))
    assert abs(shift) <= 2
    aligned = np.roll(reference, -shift)[:loaded.size]
    assert float(np.corrcoef(loaded, aligned)[0, 1]) > 0.999
    # no DC offset after preprocessing
    assert abs(float(np.mean(loaded))) < 1e-3


def test_load_wav_uint8_and_float32_headers():
    audio = tone(300.0, 0.6, amplitude=0.4)

    # 8-bit unsigned PCM
    u8 = np.clip((audio * 127 + 128), 0, 255).astype(np.uint8)
    hdr8 = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + u8.size, b"WAVE",
                       b"fmt ", 16, 1, 1, SR, SR, 1, 8, b"data", u8.size)
    out8 = af.load_wav_bytes(hdr8 + u8.tobytes())
    assert out8.dtype == np.float32 and out8.size >= int(SR * 0.5)
    assert np.max(np.abs(out8)) == pytest.approx(1.0, abs=1e-3)

    # 32-bit float PCM
    f32 = audio.astype("<f4")
    hdrf = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 44 + f32.nbytes - 4, b"WAVE",
                       b"fmt ", 16, 3, 1, SR, SR * 4, 4, 32, b"data", f32.nbytes)
    out_f = af.load_wav_bytes(hdrf + f32.tobytes())
    assert out_f.dtype == np.float32
    assert np.max(np.abs(out_f)) == pytest.approx(1.0, abs=1e-3)


def test_stereo_downmixes_to_mono():
    left = tone(220.0, 0.6, amplitude=0.5)
    right = tone(220.0, 0.6, amplitude=0.5, phase=np.pi / 2)
    stereo = np.stack([left, right], axis=1).astype("<i2")
    raw = stereo.tobytes()
    hdr = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 44 + len(raw) - 4, b"WAVE",
                      b"fmt ", 16, 1, 2, SR, SR * 4, 4, 16, b"data", len(raw))
    out = af.load_wav_bytes(hdr + raw)
    assert out.ndim == 1
    assert out.size >= int(SR * 0.5)


def test_resample_44k_to_16k_preserves_duration():
    source = tone(300.0, 1.0, sr=44100, amplitude=0.6)
    raw = af.encode_wav(source, 44100)
    out = af.load_wav_bytes(raw)
    # 1 s of audio survives resampling and the 0.5 s padding floor
    assert out.size == pytest.approx(16000, rel=0.02)


def test_rejects_non_wav_bytes():
    with pytest.raises(ValueError):
        af.load_wav_bytes(b"this is definitely not a wav file at all")
    with pytest.raises(ValueError):
        af.load_wav_bytes(b"RIFF\x04\x00\x00\x00NOPE")


# ------------------------------------------------------------- preprocessing
def test_dc_removal_and_peak_normalisation():
    dc = 0.4 + 0.3 * np.sin(2 * np.pi * 200 * np.arange(SR) / SR)
    out = af.load_wav_bytes(af.encode_wav(dc.astype(np.float32), SR))
    assert abs(float(np.mean(out))) < 1e-3
    assert float(np.max(np.abs(out))) == pytest.approx(1.0, abs=1e-3)


def test_silence_trim_shortens_padded_audio():
    pad = silent(0.4)
    body = tone(240.0, 0.4, amplitude=0.5)
    noisy = np.concatenate([pad, body, pad]).astype(np.float32)
    out = af.preprocess_audio(noisy, SR)
    # trimmed to the speaking part, then padded back up to the 0.5 s floor
    assert out.size == int(SR * 0.5)
    assert float(np.max(np.abs(out))) == pytest.approx(1.0, abs=1e-3)


def test_all_silence_has_safe_fallback():
    out = af.preprocess_audio(silent(0.3), SR)
    assert out.size == int(SR * 0.5)
    assert np.all(np.isfinite(out))


def test_min_duration_padding():
    short = tone(200.0, 0.2, amplitude=0.5)
    out = af.preprocess_audio(short, SR)
    assert out.size == int(SR * af.MIN_PAD_SEC)


# ---------------------------------------------------------------- features
def test_feature_vector_length_and_finiteness():
    vector, summary = af.extract_features(tone(220.0, 1.5), SR)
    assert vector.shape == (af.FEATURE_VECTOR_LEN,)
    assert vector.size == 198
    assert np.all(np.isfinite(vector))


def test_summary_keys_and_values():
    _, summary = af.extract_features(tone(300.0, 1.0, amplitude=0.6), SR)
    assert set(summary) == set(af.SUMMARY_KEYS)
    assert summary["duration_sec"] == pytest.approx(1.0, abs=1e-6)
    assert summary["energy_rms"] > 0
    assert summary["pitch_brightness_hz"] > 0


def test_sine_tone_has_low_spectral_flatness():
    _, summary = af.extract_features(tone(500.0, 1.0), SR)
    assert summary["spectral_flatness"] < 0.2


def test_noise_is_brighter_than_low_tone():
    rng = np.random.default_rng(42)
    _, low = af.extract_features(tone(150.0, 1.0), SR)
    _, high = af.extract_features(tone(4000.0, 1.0), SR)
    assert high["pitch_brightness_hz"] > low["pitch_brightness_hz"]

    _, noisy = af.extract_features(rng.standard_normal(SR).astype(np.float32), SR)
    assert noisy["spectral_flatness"] > low["spectral_flatness"]


def test_features_are_deterministic():
    audio = tone(260.0, 1.2, amplitude=0.55)
    v1, s1 = af.extract_features(audio, SR)
    v2, s2 = af.extract_features(audio, SR)
    assert np.array_equal(v1, v2)
    assert s1 == s2


def test_extract_features_rejects_empty_audio():
    with pytest.raises(ValueError):
        af.extract_features(np.zeros(0, dtype=np.float32), SR)


# ---------------------------------------------------------------- visuals
def test_visual_data_shapes_and_range():
    visuals = af.extract_visual_data(tone(250.0, 1.0, amplitude=0.6), SR)
    assert set(visuals) == {"waveform", "spectrogram"}
    waveform = np.array(visuals["waveform"])
    assert waveform.shape == (120, 2)
    assert np.all(waveform[:, 0] <= waveform[:, 1])

    spectrogram = np.array(visuals["spectrogram"])
    assert spectrogram.shape == (32, 40)
    assert float(spectrogram.min()) >= 0.0
    assert float(spectrogram.max()) <= 1.0


def test_visual_data_handles_short_audio():
    visuals = af.extract_visual_data(tone(300.0, 0.05), SR)
    assert np.array(visuals["spectrogram"]).shape == (32, 40)
