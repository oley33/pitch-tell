"""Biomechanical feature extraction (spec §6.2, Tier 2 overhaul).

Each feature is computed at the keyframe(s) where it applies. The output
column name format is `{feature}_{KEYFRAME}` (e.g. `glove_height_KF_HAND_SEP`).

All distances are normalized by shoulder-width-at-set (per pitch). Angles
are in degrees. "Glove" vs "throwing" arm labels are resolved via
handedness so a left-handed pitcher's features land in the same column as
a right-handed pitcher's.

Tier 2 changes vs spec §6.2:
  - Each keyframe is interpreted as the CENTER of a ±FEATURE_WINDOW_RADIUS
    window. Every feature is computed on a "median frame" — each landmark's
    position is the per-axis median over that window. This is robust to
    keyframe-localization error of ~5 frames in either direction.
  - Added glove TICK features: std of glove-wrist position and visibility
    during the KF_SET hold. Captures micro-motion that snapshot features
    miss (e.g. Helsley's "little tick when coming set").
  - Added glove ORIENTATION features: angle of the wrist→index-fingertip
    vector on the glove side. Captures glove rotation, the #1 documented
    real-world tipping mechanism.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from core.keyframe_detector import Keyframes
from core.normalizer import normalize_distance, shoulder_width_at_set
from core.pose_estimator import Landmark, PitchPoseSequence, PoseFrame
from utils.config import TRACKED_LANDMARKS
from utils.handedness import (
    glove_elbow_name,
    glove_shoulder_name,
    glove_wrist_name,
    stride_ankle_name,
    stride_hip_name,
    stride_knee_name,
    throwing_elbow_name,
    throwing_shoulder_name,
    throwing_wrist_name,
)


# Window radius for median-of-window feature smoothing. ±3 means a 7-frame
# window centered on the keyframe. Tuned to be wide enough to swallow ~5
# frames of keyframe localization noise while still being narrow enough
# that the pose really is in the "set"/"hand-sep"/etc. configuration.
FEATURE_WINDOW_RADIUS = 3


# ---------------------------------------------------------------- helpers


def _angle_at(p_a: Landmark, p_b: Landmark, p_c: Landmark) -> float:
    """Angle at vertex B in triangle ABC, in degrees (0..180)."""
    ba = np.array([p_a.x - p_b.x, p_a.y - p_b.y])
    bc = np.array([p_c.x - p_b.x, p_c.y - p_b.y])
    n_ba = float(np.linalg.norm(ba))
    n_bc = float(np.linalg.norm(bc))
    if n_ba < 1e-9 or n_bc < 1e-9:
        return float("nan")
    cos_t = float(np.dot(ba, bc) / (n_ba * n_bc))
    cos_t = max(-1.0, min(1.0, cos_t))
    return math.degrees(math.acos(cos_t))


def _angle_to_horizontal(p_a: Landmark, p_b: Landmark) -> float:
    """Angle of vector A→B relative to horizontal (positive x axis), in degrees.
    Image y points down, so we negate dy to get up-is-positive in the
    real-world sense.
    """
    dx = p_b.x - p_a.x
    dy = -(p_b.y - p_a.y)
    return math.degrees(math.atan2(dy, dx))


def _y_above(landmark_y: float, reference_y: float) -> float:
    """Convert MediaPipe Y (down-positive) into "above reference" (up-positive)."""
    return reference_y - landmark_y


def _window_indices(kf_idx: int, radius: int, n: int) -> list[int]:
    lo = max(0, kf_idx - radius)
    hi = min(n, kf_idx + radius + 1)
    return list(range(lo, hi))


def _median_frame(
    sequence: PitchPoseSequence, kf_idx: int, radius: int = FEATURE_WINDOW_RADIUS,
) -> PoseFrame:
    """Build a synthetic PoseFrame whose landmarks are the per-axis median
    position over a ±radius window. Frame_index reflects the center."""
    idxs = _window_indices(kf_idx, radius, len(sequence.frames))
    medians: dict[str, Landmark] = {}
    for name in TRACKED_LANDMARKS:
        xs = [sequence.frames[i].landmarks[name].x for i in idxs]
        ys = [sequence.frames[i].landmarks[name].y for i in idxs]
        zs = [sequence.frames[i].landmarks[name].z for i in idxs]
        vs = [sequence.frames[i].landmarks[name].visibility for i in idxs]
        medians[name] = Landmark(
            name=name,
            x=float(np.median(xs)),
            y=float(np.median(ys)),
            z=float(np.median(zs)),
            visibility=float(np.median(vs)),
        )
    return PoseFrame(
        frame_index=kf_idx, landmarks=medians, overall_confidence=0.0,
    )


def _landmark_position_std(
    sequence: PitchPoseSequence, name: str, kf_idx: int, radius: int = FEATURE_WINDOW_RADIUS,
) -> float:
    """Std of (x, y) position of a landmark over the window — L2 of per-axis stds.
    Larger = more motion during the supposed "still" phase.
    """
    idxs = _window_indices(kf_idx, radius, len(sequence.frames))
    xs = np.array([sequence.frames[i].landmarks[name].x for i in idxs])
    ys = np.array([sequence.frames[i].landmarks[name].y for i in idxs])
    return float(math.sqrt(np.std(xs) ** 2 + np.std(ys) ** 2))


# ------------------------------------------------------ extract_features


def extract_features(
    sequence: PitchPoseSequence,
    kfs: Keyframes,
    handedness: Literal["L", "R"],
) -> dict[str, float]:
    """Flat feature dict keyed `{feature}_{keyframe}` per spec §6.2 + Tier 2 additions."""
    sw = shoulder_width_at_set(sequence, kfs)

    # Tier 2: window-median frames instead of single-frame snapshots.
    f_set = _median_frame(sequence, kfs.KF_SET)
    f_lift = _median_frame(sequence, kfs.KF_PEAK_LIFT)
    f_sep = _median_frame(sequence, kfs.KF_HAND_SEP)
    f_plant = _median_frame(sequence, kfs.KF_FOOT_PLANT)
    f_release = _median_frame(sequence, kfs.KF_RELEASE)

    g_wrist = glove_wrist_name(handedness)
    g_elbow = glove_elbow_name(handedness)
    g_shoulder = glove_shoulder_name(handedness)
    g_index = "LEFT_INDEX" if g_wrist == "LEFT_WRIST" else "RIGHT_INDEX"
    t_wrist = throwing_wrist_name(handedness)
    t_elbow = throwing_elbow_name(handedness)
    t_shoulder = throwing_shoulder_name(handedness)
    s_knee = stride_knee_name(handedness)
    s_ankle = stride_ankle_name(handedness)
    s_hip = stride_hip_name(handedness)
    back_hip = "LEFT_HIP" if s_hip == "RIGHT_HIP" else "RIGHT_HIP"

    out: dict[str, float] = {}

    # ---- glove-side features (high tip-detection value)
    for kf_label, frame in (
        ("KF_SET", f_set), ("KF_PEAK_LIFT", f_lift), ("KF_HAND_SEP", f_sep)
    ):
        # glove_height: normalized vertical distance of glove wrist above
        # the shoulder midpoint (positive = wrist higher than shoulders).
        sm_y = (frame.landmarks["LEFT_SHOULDER"].y + frame.landmarks["RIGHT_SHOULDER"].y) / 2.0
        gw_y = frame.landmarks[g_wrist].y
        out[f"glove_height_{kf_label}"] = normalize_distance(_y_above(gw_y, sm_y), sw)

    for kf_label, frame in (("KF_SET", f_set), ("KF_HAND_SEP", f_sep)):
        out[f"glove_elbow_angle_{kf_label}"] = _angle_at(
            frame.landmarks[g_shoulder],
            frame.landmarks[g_elbow],
            frame.landmarks[g_wrist],
        )
        out[f"glove_forearm_tilt_{kf_label}"] = _angle_to_horizontal(
            frame.landmarks[g_elbow], frame.landmarks[g_wrist]
        )
        # glove_position_x: normalized horizontal offset of glove wrist
        # from the shoulder midpoint (positive = toward the throwing side).
        sm_x = (frame.landmarks["LEFT_SHOULDER"].x + frame.landmarks["RIGHT_SHOULDER"].x) / 2.0
        out[f"glove_position_x_{kf_label}"] = normalize_distance(
            frame.landmarks[g_wrist].x - sm_x, sw
        )

    # ---- Tier 2: glove "tick" features (motion variance during the set hold)
    # Std of glove-wrist position over the ±FEATURE_WINDOW_RADIUS window at KF_SET.
    # If the pitcher's glove moves more on one pitch type vs another while
    # "coming set", that motion variance is the tip.
    out["glove_position_std_KF_SET"] = normalize_distance(
        _landmark_position_std(sequence, g_wrist, kfs.KF_SET), sw,
    )
    out["glove_elbow_position_std_KF_SET"] = normalize_distance(
        _landmark_position_std(sequence, g_elbow, kfs.KF_SET), sw,
    )

    # ---- Tier 2: glove orientation (wrist → index fingertip vector angle)
    # The #1 most-documented real-world tipping mechanism in scouting reports.
    out["glove_orientation_KF_SET"] = _angle_to_horizontal(
        f_set.landmarks[g_wrist], f_set.landmarks[g_index],
    )
    out["glove_orientation_KF_PEAK_LIFT"] = _angle_to_horizontal(
        f_lift.landmarks[g_wrist], f_lift.landmarks[g_index],
    )
    out["glove_orientation_KF_HAND_SEP"] = _angle_to_horizontal(
        f_sep.landmarks[g_wrist], f_sep.landmarks[g_index],
    )

    # ---- throwing-arm features
    out["arm_path_angle_KF_HAND_SEP"] = _angle_at(
        f_sep.landmarks[t_shoulder],
        f_sep.landmarks[t_elbow],
        f_sep.landmarks[t_wrist],
    )
    sm_y_sep = (f_sep.landmarks["LEFT_SHOULDER"].y + f_sep.landmarks["RIGHT_SHOULDER"].y) / 2.0
    out["wrist_height_at_sep_KF_HAND_SEP"] = normalize_distance(
        _y_above(f_sep.landmarks[t_wrist].y, sm_y_sep), sw
    )
    out["elbow_height_at_sep_KF_HAND_SEP"] = normalize_distance(
        _y_above(f_sep.landmarks[t_elbow].y, sm_y_sep), sw
    )
    out["forearm_pronation_proxy_KF_HAND_SEP"] = _angle_to_horizontal(
        f_sep.landmarks[t_elbow], f_sep.landmarks[t_wrist]
    )
    out["forearm_pronation_proxy_KF_RELEASE"] = _angle_to_horizontal(
        f_release.landmarks[t_elbow], f_release.landmarks[t_wrist]
    )

    # ---- shoulder / trunk features
    for kf_label, frame in (
        ("KF_SET", f_set), ("KF_PEAK_LIFT", f_lift), ("KF_HAND_SEP", f_sep),
        ("KF_FOOT_PLANT", f_plant), ("KF_RELEASE", f_release),
    ):
        out[f"shoulder_tilt_{kf_label}"] = _angle_to_horizontal(
            frame.landmarks["LEFT_SHOULDER"], frame.landmarks["RIGHT_SHOULDER"]
        )

    for kf_label, frame in (("KF_PEAK_LIFT", f_lift), ("KF_FOOT_PLANT", f_plant)):
        hip_mid_x = (frame.landmarks["LEFT_HIP"].x + frame.landmarks["RIGHT_HIP"].x) / 2.0
        hip_mid_y = (frame.landmarks["LEFT_HIP"].y + frame.landmarks["RIGHT_HIP"].y) / 2.0
        sh_mid_x = (frame.landmarks["LEFT_SHOULDER"].x + frame.landmarks["RIGHT_SHOULDER"].x) / 2.0
        sh_mid_y = (frame.landmarks["LEFT_SHOULDER"].y + frame.landmarks["RIGHT_SHOULDER"].y) / 2.0
        dx = sh_mid_x - hip_mid_x
        dy = -(sh_mid_y - hip_mid_y)
        out[f"trunk_lean_{kf_label}"] = math.degrees(math.atan2(dy, dx))

    hip_angle = _angle_to_horizontal(
        f_plant.landmarks["LEFT_HIP"], f_plant.landmarks["RIGHT_HIP"]
    )
    sh_angle = _angle_to_horizontal(
        f_plant.landmarks["LEFT_SHOULDER"], f_plant.landmarks["RIGHT_SHOULDER"]
    )
    out["hip_shoulder_separation_KF_FOOT_PLANT"] = float(
        ((sh_angle - hip_angle) + 180.0) % 360.0 - 180.0
    )

    # ---- head / neck features
    for kf_label, frame in (("KF_SET", f_set), ("KF_PEAK_LIFT", f_lift)):
        sm_x = (frame.landmarks["LEFT_SHOULDER"].x + frame.landmarks["RIGHT_SHOULDER"].x) / 2.0
        out[f"head_tilt_{kf_label}"] = normalize_distance(
            frame.landmarks["NOSE"].x - sm_x, sw
        )
    out["head_drop"] = normalize_distance(
        f_sep.landmarks["NOSE"].y - f_set.landmarks["NOSE"].y, sw
    )

    # ---- stride features
    out["stride_length_KF_FOOT_PLANT"] = normalize_distance(
        abs(
            f_plant.landmarks[s_ankle].x - f_plant.landmarks[back_hip].x
        ),
        sw,
    )
    out["stride_direction"] = _angle_to_horizontal(
        f_set.landmarks[s_ankle], f_plant.landmarks[s_ankle]
    )
    knee_y = f_lift.landmarks[s_knee].y
    hip_y = f_lift.landmarks[s_hip].y
    out["leg_lift_height_KF_PEAK_LIFT"] = normalize_distance(_y_above(knee_y, hip_y), sw)

    return out


# --------------------------------------------------- build_feature_dataframe


def build_feature_dataframe(
    sequences: list[PitchPoseSequence],
    keyframes_by_pitch: dict[int, Keyframes],
    handedness: Literal["L", "R"],
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Row-per-pitch DataFrame keyed by pitch_id, with all features in spec §6.2.
    Writes to output_csv if provided (spec §6.3).
    """
    rows: list[dict] = []
    for seq in sequences:
        kfs = keyframes_by_pitch.get(seq.pitch_id)
        if kfs is None:
            continue
        feats = extract_features(seq, kfs, handedness)
        row: dict = {
            "pitch_id": seq.pitch_id,
            "pitch_type": seq.pitch_type,
            "low_confidence_flag": seq.low_confidence_flag,
        }
        row.update(feats)
        rows.append(row)
    df = pd.DataFrame(rows)
    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df
