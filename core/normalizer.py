"""Body-scale + camera-distance normalization (spec §6.1).

Every distance feature is divided by shoulder width measured at KF_SET, so
features are camera-distance-invariant within a session. We also report
the session-level shoulder-width variance so callers can flag clips that
contain a camera cut or distance change.
"""

from __future__ import annotations

import math

import numpy as np

from core.keyframe_detector import Keyframes
from core.pose_estimator import PitchPoseSequence


def shoulder_width_at_set(
    sequence: PitchPoseSequence, kfs: Keyframes
) -> float:
    """Euclidean distance between shoulders at KF_SET, in normalized image
    coords. Used as the per-pitch scale factor.
    """
    frame = sequence.frames[kfs.KF_SET]
    ls = frame.landmarks["LEFT_SHOULDER"]
    rs = frame.landmarks["RIGHT_SHOULDER"]
    width = math.hypot(ls.x - rs.x, ls.y - rs.y)
    # Guard against degenerate frames where the model collapsed both
    # shoulders to the same point.
    return width if width > 1e-6 else 1e-6


def normalize_distance(value: float, shoulder_width: float) -> float:
    return value / shoulder_width if shoulder_width > 0 else 0.0


def session_shoulder_width_variance(
    sequences: list[PitchPoseSequence],
    keyframes_by_pitch: dict[int, Keyframes],
) -> float:
    """Coefficient of variation of shoulder-width-at-set across pitches.

    Spec §6.1: flag the session if variance > SHOULDER_WIDTH_VARIANCE_FLAG
    (15%) — that's a sign of camera cuts or distance changes that would
    break the body-scale normalization assumption.
    """
    widths = []
    for seq in sequences:
        kfs = keyframes_by_pitch.get(seq.pitch_id)
        if kfs is None:
            continue
        widths.append(shoulder_width_at_set(seq, kfs))
    if not widths:
        return 0.0
    mean = float(np.mean(widths))
    if mean <= 0:
        return 0.0
    return float(np.std(widths) / mean)
