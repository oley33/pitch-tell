"""Tests for pose_estimator. These don't actually run MediaPipe — they
exercise the cache, schema versioning, and low-confidence classification
with hand-built PoseFrame sequences. The real-MediaPipe integration is
validated separately against samples/pitcher.mp4.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from core.pose_estimator import (
    Landmark,
    PitchPoseSequence,
    PoseEstimator,
    PoseFrame,
    _classify_low_confidence,
)
from utils.config import CACHE_SCHEMA_VERSION, TRACKED_LANDMARKS


def _make_frame(idx: int, visibility: float) -> PoseFrame:
    landmarks = {
        name: Landmark(name=name, x=0.5, y=0.5, z=0.0, visibility=visibility)
        for name in TRACKED_LANDMARKS
    }
    return PoseFrame(frame_index=idx, landmarks=landmarks, overall_confidence=visibility)


def _make_seq(pitch_id: int, frames: list[PoseFrame], flag: bool = False) -> PitchPoseSequence:
    return PitchPoseSequence(
        pitch_id=pitch_id,
        pitch_type="FF",
        frames=frames,
        low_confidence_flag=flag,
        flag_reason="test" if flag else None,
    )


def test_low_confidence_flag_high_visibility_not_flagged():
    frames = [_make_frame(i, 0.95) for i in range(30)]
    flag, reason = _classify_low_confidence(frames)
    assert flag is False
    assert reason is None


def test_low_confidence_flag_short_dip_not_flagged():
    # 3 low-confidence frames in a row is allowed; >3 is not.
    frames = [_make_frame(i, 0.95) for i in range(30)]
    for i in range(10, 13):  # 3 frames
        frames[i] = _make_frame(i, 0.1)
    flag, _ = _classify_low_confidence(frames)
    assert flag is False


def test_low_confidence_flag_long_dip_flagged():
    frames = [_make_frame(i, 0.95) for i in range(30)]
    for i in range(10, 15):  # 5 frames — exceeds the 3-frame allowance
        frames[i] = _make_frame(i, 0.1)
    flag, reason = _classify_low_confidence(frames)
    assert flag is True
    assert "consecutive frames" in reason


def test_low_confidence_flag_empty_frames():
    flag, reason = _classify_low_confidence([])
    assert flag is True
    assert reason == "no frames"


def test_cache_save_load_roundtrip(tmp_path: Path):
    est = PoseEstimator(cache_dir=tmp_path)
    pitches = {1: _make_seq(1, [_make_frame(0, 0.9)])}
    cache_path = est._cache_path("deadbeef")
    est._save_cache(cache_path, pitches)
    loaded = est._load_cache(cache_path)
    assert loaded is not None
    assert loaded["schema"] == CACHE_SCHEMA_VERSION
    assert set(loaded["pitches"].keys()) == {1}
    assert loaded["pitches"][1].frames[0].overall_confidence == pytest.approx(0.9)


def test_cache_schema_mismatch_returns_none(tmp_path: Path):
    est = PoseEstimator(cache_dir=tmp_path)
    cache_path = est._cache_path("deadbeef")
    with cache_path.open("wb") as f:
        pickle.dump({"schema": 999, "model_complexity": 2, "pitches": {}}, f)
    assert est._load_cache(cache_path) is None


def test_cache_model_complexity_mismatch_returns_none(tmp_path: Path):
    est = PoseEstimator(cache_dir=tmp_path, model_complexity=2)
    cache_path = est._cache_path("deadbeef")
    with cache_path.open("wb") as f:
        pickle.dump(
            {
                "schema": CACHE_SCHEMA_VERSION,
                "model_complexity": 1,  # different
                "pitches": {},
            },
            f,
        )
    assert est._load_cache(cache_path) is None


def test_corrupt_cache_returns_none(tmp_path: Path):
    est = PoseEstimator(cache_dir=tmp_path)
    cache_path = est._cache_path("deadbeef")
    cache_path.write_bytes(b"not a pickle")
    assert est._load_cache(cache_path) is None


def test_save_is_atomic_no_temp_left_on_success(tmp_path: Path):
    est = PoseEstimator(cache_dir=tmp_path)
    cache_path = est._cache_path("deadbeef")
    est._save_cache(cache_path, {1: _make_seq(1, [_make_frame(0, 0.9)])})
    assert cache_path.exists()
    tmps = list(tmp_path.glob(".tmp_*.pkl"))
    assert tmps == []
