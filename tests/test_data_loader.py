"""Tests for ml/data_loader.py (run: py -m pytest tests -q)."""

import numpy as np
import pytest

from ml import data_loader as dl
from ml.audio_features import encode_wav


# ------------------------------------------------------------ label mapping
def test_ravdess_filename_mapping(tmp_path):
    names = {
        "03-01-01-01-01-01-01.wav": "neutral",
        "03-01-02-01-01-01-02.wav": "calm",
        "03-01-03-01-02-01-03.wav": "happy",
        "03-01-04-01-02-01-04.wav": "sad",
        "03-01-05-01-01-01-05.wav": "angry",
        "03-01-06-01-02-01-06.wav": "fearful",
        "03-01-07-01-01-01-07.wav": "disgust",
        "03-01-08-01-02-01-08.wav": "surprised",
    }
    raw = tmp_path / "actor01"
    raw.mkdir()
    for name in names:
        (raw / name).write_bytes(encode_wav(np.zeros(8000, dtype=np.float32)))

    clips, n_wav, skipped = dl.scan_raw_dataset(tmp_path)
    assert n_wav == len(names)
    assert skipped == 0
    assert len(clips) == len(names)
    assert {c.emotion for c in clips} == set(names.values())
    expected_speakers = {f"actor_{name.split('-')[6][:2]}" for name in names}
    assert {c.speaker for c in clips} == expected_speakers
    assert all(c.speaker.startswith("actor_") for c in clips)
    assert all(c.source == "ravdess" for c in clips)


def test_tess_keyword_mapping(tmp_path):
    root = tmp_path / "TESS Toronto emotional speech set"
    files = {
        "OAF_angry/OAF_back_angry.wav": ("angry", "oaf"),
        "OAF_fear/OAF_base_fear.wav": ("fearful", "oaf"),
        "OAF_ps/OAF_bar_ps.wav": ("surprised", "oaf"),
        "YAF_pleasant_surprise/YAF_dip_pleasant_surprise.wav": ("surprised", "yaf"),
        "YAF_sad/YAF_dip_sad.wav": ("sad", "yaf"),
        "YAF_neutral/YAF_dip_neutral.wav": ("neutral", "yaf"),
        "YAF_happy/YAF_dip_happy.wav": ("happy", "yaf"),
        "YAF_disgust/YAF_dip_disgust.wav": ("disgust", "yaf"),
    }
    for rel in files:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(encode_wav(np.zeros(8000, dtype=np.float32)))

    clips, n_wav, skipped = dl.scan_raw_dataset(tmp_path)
    assert n_wav == len(files) and skipped == 0
    by_name = {c.path.relative_to(root).as_posix(): c for c in clips}
    for rel, (emotion, speaker) in files.items():
        assert by_name[rel].emotion == emotion, rel
        assert by_name[rel].speaker == speaker, rel
        assert by_name[rel].source == "tess"


def test_unknown_files_are_skipped(tmp_path):
    (tmp_path / "mystery").mkdir()
    (tmp_path / "mystery" / "whatever.wav").write_bytes(
        encode_wav(np.zeros(8000, dtype=np.float32)))
    clips, n_wav, skipped = dl.scan_raw_dataset(tmp_path)
    assert n_wav == 1 and skipped == 1 and clips == []


def test_scan_missing_dir_is_empty(tmp_path):
    clips, n_wav, skipped = dl.scan_raw_dataset(tmp_path / "nope")
    assert clips == [] and n_wav == 0 and skipped == 0


# --------------------------------------------------------------- synthetic
def test_synthetic_dataset_size_labels_and_audio():
    clips = dl.synthesize_dataset(per_emotion=len(dl.SYNTH_VOICES), seed=7)
    assert len(clips) == len(dl.SYNTH_VOICES) * len(dl.CORE_EMOTIONS)
    assert {c.emotion for c in clips} == set(dl.CORE_EMOTIONS)
    assert all(c.source == "synthetic_demo" for c in clips)
    assert len({c.speaker for c in clips}) == len(dl.SYNTH_VOICES)
    for clip in clips[:6]:
        audio = clip.get_audio()
        assert audio.dtype == np.float32
        # ~2 s, minus a few trimmed edge samples
        assert audio.size == pytest.approx(int(dl.TARGET_SR * dl.SYNTH_SECONDS), abs=64)
        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) == pytest.approx(1.0, abs=1e-3)


def test_synthetic_generation_is_deterministic():
    a = dl.synthesize_dataset(per_emotion=2, seed=3)
    b = dl.synthesize_dataset(per_emotion=2, seed=3)
    for clip_a, clip_b in zip(a, b):
        assert clip_a.emotion == clip_b.emotion
        assert np.array_equal(clip_a.get_audio(), clip_b.get_audio())
    c = dl.synthesize_dataset(per_emotion=2, seed=4)
    assert not np.array_equal(a[0].get_audio(), c[0].get_audio())


def test_synthetic_emotions_differ_acoustically():
    """Loudness/brightness must actually vary between emotions."""
    rng = np.random.default_rng(0)
    audio = {
        emotion: dl.synthesize_clip(emotion, dl.SYNTH_VOICES[0], rng)
        for emotion in ["neutral", "angry", "sad", "fearful"]
    }
    rms = {k: float(np.sqrt(np.mean(v ** 2))) for k, v in audio.items()}
    assert rms["angry"] > rms["sad"]          # angry is louder than sad
    assert rms["angry"] > rms["neutral"]
    # distinct waveforms per emotion
    assert not np.allclose(audio["neutral"], audio["sad"], atol=1e-3)


def test_build_dataset_uses_synthetic_when_raw_empty(tmp_path, capsys):
    dataset = dl.build_dataset(tmp_path / "empty_raw", per_emotion=5)
    assert dataset.mode == "synthetic_demo"
    assert len(dataset.clips) == len(dl.CORE_EMOTIONS) * 5
    captured = capsys.readouterr().out
    assert "zenodo.org" in captured and "kaggle.com" in captured


def test_build_dataset_uses_real_when_enough_files(tmp_path):
    raw_a, raw_b, raw_c = (tmp_path / "actor01", tmp_path / "actor02",
                           tmp_path / "actor03")
    for directory in (raw_a, raw_b, raw_c):
        directory.mkdir()
    for code in ["01", "03", "04", "05", "06"]:      # actor 02
        (raw_b / f"03-01-{code}-01-01-01-02.wav").write_bytes(
            encode_wav(np.zeros(8000, dtype=np.float32)))
    for code in ["07", "08"]:                        # actor 01
        (raw_a / f"03-01-{code}-01-01-01-01.wav").write_bytes(
            encode_wav(np.zeros(8000, dtype=np.float32)))
    # 7 real files is still < 20 -> synthetic fallback
    assert dl.build_dataset(tmp_path, per_emotion=3).mode == "synthetic_demo"

    for i in range(20):                              # now above the threshold
        stmt, rep, actor = i % 2 + 1, i // 2 % 2 + 1, i // 4 + 1
        (raw_c / f"03-01-02-01-0{stmt}-0{rep}-{actor:02d}.wav").write_bytes(
            encode_wav(np.zeros(8000, dtype=np.float32)))
    dataset = dl.build_dataset(tmp_path)
    assert dataset.mode == "real"
    assert dataset.n_real_files == 27
    assert len(dataset.clips) == 27
    assert dataset.emotions == sorted(dl.RAVDESS_EMOTIONS.values())


# ------------------------------------------------------------------- split
def test_split_by_speaker_is_disjoint_and_deterministic():
    clips = dl.synthesize_dataset(per_emotion=6, seed=1)
    train1, test1 = dl.split_by_speaker(clips)
    train2, test2 = dl.split_by_speaker(clips)
    assert [c.speaker for c in train1] == [c.speaker for c in train2]
    assert [c.speaker for c in test1] == [c.speaker for c in test2]

    train_speakers = {c.speaker for c in train1}
    test_speakers = {c.speaker for c in test1}
    assert train_speakers and test_speakers
    assert not train_speakers & test_speakers       # no speaker leakage
    assert len(train1) + len(test1) == len(clips)
    ratio = len(test1) / len(clips)
    assert 0.05 < ratio < 0.40                      # roughly 80/20


def test_split_by_speaker_single_speaker_fallback():
    clips = dl.synthesize_dataset(per_emotion=2, seed=2)[:6]
    for clip in clips:
        clip.speaker = "only_one"
    train, test = dl.split_by_speaker(clips)
    assert len(train) == 6 and test == []


# ---------------------------------------------------------------- samples
def test_save_samples_writes_four_wav_files(tmp_path):
    clips = dl.synthesize_dataset(per_emotion=3, seed=5)
    written = dl.save_samples(clips, tmp_path)
    names = sorted(p.name for p in written)
    assert names == ["sample_angry.wav", "sample_happy.wav",
                     "sample_neutral.wav", "sample_sad.wav"]
    for path in written:
        assert path.stat().st_size > 44
        assert path.read_bytes()[:4] == b"RIFF"


def test_describe_mentions_mode_and_counts():
    clips = dl.synthesize_dataset(per_emotion=2, seed=6)
    dataset = dl.Dataset(clips=clips, mode="synthetic_demo", n_real_files=0)
    text = dl.describe(dataset)
    assert "synthetic_demo" in text
    assert "neutral=2" in text
