"""Delivery-phase keyframe detection (spec §5.4).

All frame indices returned are clip-relative (0 = first frame of the pitch
clip, NOT absolute video frame). Handedness-aware: "stride leg" and
"throwing wrist" use whichever side applies.

Image-coordinate reminder: MediaPipe Y increases downward. So "higher in
the image" means *lower* Y. Comments below say "Y" for the raw coord and
"height" only when reasoning in real-world up-is-up terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from core.pose_estimator import PitchPoseSequence, PoseFrame
from utils.handedness import (
    stride_ankle_name,
    stride_knee_name,
    throwing_elbow_name,
    throwing_wrist_name,
)


@dataclass(frozen=True)
class Keyframes:
    KF_SET: int
    KF_PEAK_LIFT: int
    KF_HAND_SEP: int
    KF_FOOT_PLANT: int
    KF_RELEASE: int

    def as_dict(self) -> dict[str, int]:
        return {
            "KF_SET": self.KF_SET,
            "KF_PEAK_LIFT": self.KF_PEAK_LIFT,
            "KF_HAND_SEP": self.KF_HAND_SEP,
            "KF_FOOT_PLANT": self.KF_FOOT_PLANT,
            "KF_RELEASE": self.KF_RELEASE,
        }


def detect_keyframes(
    sequence: PitchPoseSequence, handedness: Literal["L", "R"]
) -> Keyframes:
    n = len(sequence.frames)
    if n < 5:
        raise ValueError(
            f"Pitch {sequence.pitch_id}: only {n} frames — not enough to detect keyframes"
        )

    kf_set = _detect_kf_set(sequence.frames)
    kf_peak_lift = _detect_kf_peak_lift(sequence.frames, handedness)
    kf_hand_sep = _detect_kf_hand_sep(sequence.frames, after=kf_peak_lift)
    kf_foot_plant = _detect_kf_foot_plant(
        sequence.frames, handedness, after=kf_peak_lift
    )
    kf_release = _detect_kf_release(
        sequence.frames, handedness, after=max(kf_hand_sep, kf_foot_plant)
    )

    # Enforce monotonicity. Real deliveries always go SET → LIFT → SEP → PLANT → RELEASE.
    keyframes = [kf_set, kf_peak_lift, kf_hand_sep, kf_foot_plant, kf_release]
    keyframes = _enforce_monotonic(keyframes, n)
    return Keyframes(*keyframes)


# -------------------------------------------------------------- KF_SET


def _detect_kf_set(frames: list[PoseFrame]) -> int:
    """First stable WINDOW with the pitcher visible in the early part of the
    clip. Combines motion (rolling-mean L2 of all-landmark deltas) with
    pose visibility (rolling-mean NOSE visibility): we only consider
    windows where mean NOSE visibility is high enough that the chosen
    KF_SET actually shows the pitcher.

    Why visibility matters: many broadcast clips start with a scoreboard /
    promo / replay before the live action. Those frames are low-motion
    (static graphics) AND zero-pose (no person in frame). Without the
    visibility check we'd happily land KF_SET in the scoreboard.
    """
    motion = _motion_series(frames)
    n = len(motion)
    if n < 3:
        return 0
    window = max(9, n // 15)
    rolling = np.convolve(motion, np.ones(window) / window, mode="valid")

    # Rolling mean NOSE visibility per window.
    nose_vis = np.array(
        [f.landmarks["NOSE"].visibility if "NOSE" in f.landmarks else 0.0 for f in frames]
    )
    rolling_vis = np.convolve(nose_vis, np.ones(window) / window, mode="valid")
    VIS_MIN = 0.4

    def _search_in_range(end: int) -> int | None:
        """Find the first stable window in rolling[:end] that's also pose-visible.
        Returns the start index, or None if no qualifying window exists."""
        if end <= 0:
            return None
        valid_mask = rolling_vis[:end] >= VIS_MIN
        if not valid_mask.any():
            return None
        masked = np.where(valid_mask, rolling[:end], np.inf)
        valid_min = float(masked[np.isfinite(masked)].min())
        threshold = valid_min * 1.5 + 1e-9
        qualifying = np.where(masked <= threshold)[0]
        return int(qualifying[0]) if len(qualifying) > 0 else int(np.argmin(masked))

    # Try first 45% of clip; expand to 70% if no visible-pose window there.
    start_of_window = _search_in_range(max(window, int(n * 0.45)))
    if start_of_window is None:
        start_of_window = _search_in_range(max(window, int(n * 0.70)))
    if start_of_window is None:
        # Last-ditch: motion-only argmin on full clip. The pitch will likely
        # be flagged low-confidence downstream, but at least return a frame.
        start_of_window = int(np.argmin(rolling))
    return min(n - 1, start_of_window + window // 2)


def _motion_series(frames: list[PoseFrame]) -> np.ndarray:
    if len(frames) < 2:
        return np.zeros(len(frames))
    motion = np.zeros(len(frames))
    landmark_names = list(frames[0].landmarks.keys())
    prev_xy = np.array([
        (frames[0].landmarks[n].x, frames[0].landmarks[n].y) for n in landmark_names
    ])
    for i in range(1, len(frames)):
        cur_xy = np.array([
            (frames[i].landmarks[n].x, frames[i].landmarks[n].y) for n in landmark_names
        ])
        motion[i] = float(np.linalg.norm(cur_xy - prev_xy))
        prev_xy = cur_xy
    return motion


# ---------------------------------------------------------- KF_PEAK_LIFT


def _detect_kf_peak_lift(
    frames: list[PoseFrame], handedness: Literal["L", "R"]
) -> int:
    """Maximum knee height relative to hip on the stride leg.

    Stride leg is the front leg (glove-side). "Height above hip" in image
    coords is hip_y - knee_y (positive when the knee is above the hip).
    """
    knee_name = stride_knee_name(handedness)
    hip_name = "RIGHT_HIP" if handedness == "L" else "LEFT_HIP"
    lift = np.array(
        [
            f.landmarks[hip_name].y - f.landmarks[knee_name].y
            for f in frames
        ]
    )
    return int(np.argmax(lift))


# ----------------------------------------------------------- KF_HAND_SEP


def _detect_kf_hand_sep(frames: list[PoseFrame], after: int) -> int:
    """Peak wrist-to-wrist distance after the leg-lift peak.

    Hand separation in baseball mechanics happens after peak lift, as the
    pitcher breaks the glove from the throwing hand. Peak separation
    distance is a reliable proxy.
    """
    after = max(0, min(after, len(frames) - 1))
    dist = np.array(
        [
            np.hypot(
                f.landmarks["LEFT_WRIST"].x - f.landmarks["RIGHT_WRIST"].x,
                f.landmarks["LEFT_WRIST"].y - f.landmarks["RIGHT_WRIST"].y,
            )
            for f in frames
        ]
    )
    # Restrict to frames at or after `after`; argmax returns offset into slice.
    return int(np.argmax(dist[after:]) + after)


# --------------------------------------------------------- KF_FOOT_PLANT


def _detect_kf_foot_plant(
    frames: list[PoseFrame], handedness: Literal["L", "R"], after: int
) -> int:
    """First frame after KF_PEAK_LIFT where the stride ankle's vertical
    velocity drops to near zero. We approximate "near zero" as the local
    minimum |vy| in the search window. Numerical differentiation is
    smoothed with a 3-tap moving average to suppress per-frame jitter.
    """
    ankle_name = stride_ankle_name(handedness)
    ankle_y = np.array([f.landmarks[ankle_name].y for f in frames])
    if len(ankle_y) < 3:
        return after
    vy = np.gradient(ankle_y)
    # Smooth velocity to suppress jitter
    vy_smoothed = np.convolve(vy, np.ones(3) / 3, mode="same")
    after = max(0, min(after, len(frames) - 1))
    abs_vy = np.abs(vy_smoothed[after:])
    return int(np.argmin(abs_vy) + after)


# ----------------------------------------------------------- KF_RELEASE


def _detect_kf_release(
    frames: list[PoseFrame], handedness: Literal["L", "R"], after: int
) -> int:
    """Ball release: throwing wrist reaches its peak-elevation arc (minimum
    Y in image coords) AFTER the elbow has elevated. The throwing wrist
    briefly hits its highest image position just before release as the arm
    rotates over the top. This is a coarse proxy — without ball-tracking we
    cannot get exact release frame, but the local min of wrist_y after peak
    elbow elevation is within a few frames of true release.
    """
    elbow_name = throwing_elbow_name(handedness)
    wrist_name = throwing_wrist_name(handedness)
    elbow_y = np.array([f.landmarks[elbow_name].y for f in frames])
    wrist_y = np.array([f.landmarks[wrist_name].y for f in frames])

    # Find peak elbow elevation (min elbow_y), then look for min wrist_y after that.
    elbow_peak = int(np.argmin(elbow_y))
    start = max(elbow_peak, after)
    start = max(0, min(start, len(frames) - 1))
    return int(np.argmin(wrist_y[start:]) + start)


# --------------------------------------------------------- bookkeeping


def _enforce_monotonic(keyframes: list[int], n: int) -> list[int]:
    """Make sure keyframes don't go backwards. If a later phase was detected
    before an earlier one (can happen when a heuristic misfires near clip
    boundaries), nudge it forward to one frame after the prior keyframe.
    """
    fixed = [keyframes[0]]
    for k in keyframes[1:]:
        fixed.append(max(k, fixed[-1] + 1))
    # Clamp to clip range.
    return [max(0, min(k, n - 1)) for k in fixed]
