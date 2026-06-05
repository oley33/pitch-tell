"""Synthetic-sequence tests for handedness, keyframe detection, and feature
extraction. We build PoseFrames by hand so we can assert exact behavior
without depending on MediaPipe."""

from __future__ import annotations

import math

import pytest

from core.feature_extractor import _angle_at, _angle_to_horizontal, extract_features
from core.keyframe_detector import detect_keyframes
from core.normalizer import shoulder_width_at_set
from core.pose_estimator import Landmark, PitchPoseSequence, PoseFrame
from utils.config import TRACKED_LANDMARKS
from utils.handedness import detect_handedness


def _lm(name: str, x: float, y: float, vis: float = 1.0) -> Landmark:
    return Landmark(name=name, x=x, y=y, z=0.0, visibility=vis)


def _frame(idx: int, positions: dict[str, tuple[float, float]], default_y: float = 0.5) -> PoseFrame:
    """Build a PoseFrame; any landmark not in `positions` is placed at (0.5, default_y)."""
    landmarks = {}
    for name in TRACKED_LANDMARKS:
        if name in positions:
            x, y = positions[name]
            landmarks[name] = _lm(name, x, y)
        else:
            landmarks[name] = _lm(name, 0.5, default_y)
    return PoseFrame(frame_index=idx, landmarks=landmarks, overall_confidence=1.0)


def _make_pitch(frames: list[PoseFrame], pitch_id: int = 1, pitch_type: str = "FF") -> PitchPoseSequence:
    return PitchPoseSequence(
        pitch_id=pitch_id, pitch_type=pitch_type,
        frames=frames, low_confidence_flag=False, flag_reason=None,
    )


# ---------------------------------------------------------- handedness


def test_handedness_right_when_right_wrist_reaches_higher():
    # Left wrist stays at y=0.7 (low in image), right wrist drops to y=0.1 (high in image).
    frames = []
    for i in range(20):
        rw_y = 0.7 - (0.6 * i / 19)  # 0.7 -> 0.1
        frames.append(_frame(i, {"LEFT_WRIST": (0.3, 0.7), "RIGHT_WRIST": (0.7, rw_y)}))
    assert detect_handedness([_make_pitch(frames)]) == "R"


def test_handedness_left_when_left_wrist_reaches_higher():
    frames = []
    for i in range(20):
        lw_y = 0.7 - (0.6 * i / 19)
        frames.append(_frame(i, {"LEFT_WRIST": (0.3, lw_y), "RIGHT_WRIST": (0.7, 0.7)}))
    assert detect_handedness([_make_pitch(frames)]) == "L"


def test_handedness_ignores_low_visibility_frames():
    # Left wrist looks higher (lower y) but visibility is 0.1; right is visible at moderate height.
    frames = []
    for i in range(20):
        landmarks = {n: _lm(n, 0.5, 0.5) for n in TRACKED_LANDMARKS}
        landmarks["LEFT_WRIST"] = _lm("LEFT_WRIST", 0.3, 0.05, vis=0.1)
        landmarks["RIGHT_WRIST"] = _lm("RIGHT_WRIST", 0.7, 0.3, vis=0.9)
        frames.append(PoseFrame(frame_index=i, landmarks=landmarks, overall_confidence=0.5))
    assert detect_handedness([_make_pitch(frames)]) == "R"


# ---------------------------------------------------------- keyframes


def test_keyframes_monotonic_order():
    # Build a 40-frame sequence with deliberate keyframe positions.
    n = 40
    frames = []
    for i in range(n):
        # Lift peak at i=10 (left knee high), hand sep peak at i=18, foot plant ~i=25, release ~i=32
        ankle_y = 0.9 if (i < 5 or i > 25) else 0.5  # foot up during lift, planted otherwise
        knee_y = 0.5 if i != 10 else 0.2  # peak lift at frame 10
        # Right wrist: peaks at frame 30 (release)
        rw_y = 0.6 if i != 30 else 0.05
        # Right elbow peaks just before that at frame 28
        re_y = 0.5 if i != 28 else 0.1
        # Hands apart at frame 18 (peak separation)
        lw_x = 0.35 - (0.1 if i == 18 else 0)
        rw_x = 0.65 + (0.1 if i == 18 else 0)
        positions = {
            "LEFT_HIP": (0.5, 0.55),
            "LEFT_KNEE": (0.5, knee_y),
            "LEFT_ANKLE": (0.5, ankle_y),
            "RIGHT_HIP": (0.55, 0.55),
            "RIGHT_KNEE": (0.55, 0.7),
            "RIGHT_ANKLE": (0.55, 0.95),
            "LEFT_SHOULDER": (0.45, 0.3),
            "RIGHT_SHOULDER": (0.55, 0.3),
            "LEFT_WRIST": (lw_x, 0.55),
            "RIGHT_WRIST": (rw_x, rw_y),
            "LEFT_ELBOW": (0.4, 0.4),
            "RIGHT_ELBOW": (0.6, re_y),
        }
        frames.append(_frame(i, positions))
    seq = _make_pitch(frames)
    kfs = detect_keyframes(seq, handedness="R")
    # Monotonicity:
    assert kfs.KF_SET <= kfs.KF_PEAK_LIFT <= kfs.KF_HAND_SEP <= kfs.KF_FOOT_PLANT <= kfs.KF_RELEASE
    # Peak lift detected near i=10 (allow some slack)
    assert abs(kfs.KF_PEAK_LIFT - 10) <= 2
    # Hand separation near i=18
    assert kfs.KF_HAND_SEP >= 18


def test_keyframes_too_short_raises():
    frames = [_frame(i, {}) for i in range(3)]
    with pytest.raises(ValueError, match="not enough"):
        detect_keyframes(_make_pitch(frames), handedness="R")


# ---------------------------------------------------------- angles


def test_angle_at_right_angle():
    a = _lm("A", 0.0, 0.0)
    b = _lm("B", 1.0, 0.0)
    c = _lm("C", 1.0, 1.0)
    assert _angle_at(a, b, c) == pytest.approx(90.0, abs=0.01)


def test_angle_at_straight_line():
    a = _lm("A", 0.0, 0.0)
    b = _lm("B", 1.0, 0.0)
    c = _lm("C", 2.0, 0.0)
    assert _angle_at(a, b, c) == pytest.approx(180.0, abs=0.01)


def test_angle_to_horizontal_45_up():
    # Y down: vector (1, -1) means up-right in real world -> 45 degrees.
    a = _lm("A", 0.0, 1.0)
    b = _lm("B", 1.0, 0.0)
    assert _angle_to_horizontal(a, b) == pytest.approx(45.0, abs=0.01)


# ---------------------------------------------------------- normalizer


def test_shoulder_width_at_set():
    frames = [
        _frame(0, {"LEFT_SHOULDER": (0.4, 0.3), "RIGHT_SHOULDER": (0.6, 0.3)})
        for _ in range(10)
    ]
    seq = _make_pitch(frames)
    from core.keyframe_detector import Keyframes
    kfs = Keyframes(KF_SET=0, KF_PEAK_LIFT=2, KF_HAND_SEP=4, KF_FOOT_PLANT=6, KF_RELEASE=8)
    assert shoulder_width_at_set(seq, kfs) == pytest.approx(0.2, abs=1e-6)


# ---------------------------------------------------------- feature smoke


def test_extract_features_returns_all_expected_columns():
    # Build a minimal synthetic pitch with sensible landmark positions.
    frames = []
    for i in range(40):
        positions = {
            "LEFT_SHOULDER": (0.45, 0.30),
            "RIGHT_SHOULDER": (0.55, 0.30),
            "LEFT_ELBOW": (0.40, 0.45),
            "RIGHT_ELBOW": (0.60, 0.45),
            "LEFT_WRIST": (0.35, 0.55),
            "RIGHT_WRIST": (0.65, 0.55),
            "LEFT_HIP": (0.47, 0.55),
            "RIGHT_HIP": (0.53, 0.55),
            "LEFT_KNEE": (0.47, 0.75 if i != 10 else 0.40),  # lift at frame 10
            "RIGHT_KNEE": (0.53, 0.75),
            "LEFT_ANKLE": (0.47, 0.95),
            "RIGHT_ANKLE": (0.53, 0.95),
            "NOSE": (0.50, 0.20),
            "LEFT_INDEX": (0.34, 0.56),
            "RIGHT_INDEX": (0.66, 0.56),
        }
        frames.append(_frame(i, positions))
    seq = _make_pitch(frames)
    kfs = detect_keyframes(seq, handedness="R")
    feats = extract_features(seq, kfs, handedness="R")
    # spec §6.2 column count: glove(3+2+2+2) + throwing(5) + shoulder/trunk(5+2+1) + head(2+1) + stride(3) = 26 entries
    expected_keys = {
        "glove_height_KF_SET", "glove_height_KF_PEAK_LIFT", "glove_height_KF_HAND_SEP",
        "glove_elbow_angle_KF_SET", "glove_elbow_angle_KF_HAND_SEP",
        "glove_forearm_tilt_KF_SET", "glove_forearm_tilt_KF_HAND_SEP",
        "glove_position_x_KF_SET", "glove_position_x_KF_HAND_SEP",
        "arm_path_angle_KF_HAND_SEP", "wrist_height_at_sep_KF_HAND_SEP",
        "elbow_height_at_sep_KF_HAND_SEP",
        "forearm_pronation_proxy_KF_HAND_SEP", "forearm_pronation_proxy_KF_RELEASE",
        "shoulder_tilt_KF_SET", "shoulder_tilt_KF_PEAK_LIFT", "shoulder_tilt_KF_HAND_SEP",
        "shoulder_tilt_KF_FOOT_PLANT", "shoulder_tilt_KF_RELEASE",
        "trunk_lean_KF_PEAK_LIFT", "trunk_lean_KF_FOOT_PLANT",
        "hip_shoulder_separation_KF_FOOT_PLANT",
        "head_tilt_KF_SET", "head_tilt_KF_PEAK_LIFT", "head_drop",
        "stride_length_KF_FOOT_PLANT", "stride_direction", "leg_lift_height_KF_PEAK_LIFT",
    }
    assert expected_keys.issubset(feats.keys()), (
        f"Missing: {expected_keys - feats.keys()}"
    )
    # No NaN/inf values in the synthetic case
    for k, v in feats.items():
        assert math.isfinite(v), f"feature {k} is not finite: {v}"
