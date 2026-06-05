"""Quality filter: drop pitches whose clip is anomalously long or whose KF_SET
pose visibility is too low. Both correlate with broadcast clips that start
with a scoreboard/promo before the pitcher appears.
"""

from __future__ import annotations

import numpy as np

from core.keyframe_detector import Keyframes
from core.pose_estimator import PitchPoseSequence


LONG_CLIP_MULTIPLIER = 1.5    # drop clips > this * median frame count
KF_SET_VIS_MIN = 0.4          # window-median NOSE visibility threshold


def filter_quality(
    sequences: list[PitchPoseSequence],
    keyframes_by_pitch: dict[int, Keyframes],
    *,
    long_clip_multiplier: float = LONG_CLIP_MULTIPLIER,
    kf_set_vis_min: float = KF_SET_VIS_MIN,
) -> tuple[set[int], list[dict]]:
    """Returns (dropped_pitch_ids, reasons) where `reasons` is a list of
    {"pitch_id", "reason", "detail"} dicts suitable for inclusion in the
    quality report.
    """
    if not sequences:
        return set(), []

    clip_lengths = np.array([len(s.frames) for s in sequences])
    med = float(np.median(clip_lengths))
    long_threshold = med * long_clip_multiplier

    dropped: set[int] = set()
    reasons: list[dict] = []
    for seq in sequences:
        n = len(seq.frames)
        if n > long_threshold:
            dropped.add(seq.pitch_id)
            reasons.append({
                "pitch_id": seq.pitch_id,
                "reason": "clip_too_long",
                "detail": f"frames={n} > {long_threshold:.0f} (1.5x median {med:.0f})",
            })
            continue

        kfs = keyframes_by_pitch.get(seq.pitch_id)
        if kfs is None:
            dropped.add(seq.pitch_id)
            reasons.append({
                "pitch_id": seq.pitch_id, "reason": "no_keyframes",
                "detail": "keyframe detection failed",
            })
            continue

        # Window-median NOSE visibility at KF_SET
        kf_set = kfs.KF_SET
        lo, hi = max(0, kf_set - 3), min(n, kf_set + 4)
        if hi <= lo:
            dropped.add(seq.pitch_id)
            reasons.append({
                "pitch_id": seq.pitch_id, "reason": "kf_set_out_of_range",
                "detail": f"KF_SET={kf_set} outside clip [0, {n})",
            })
            continue
        nose_vis = np.median(
            [seq.frames[i].landmarks["NOSE"].visibility for i in range(lo, hi)]
        )
        if nose_vis < kf_set_vis_min:
            dropped.add(seq.pitch_id)
            reasons.append({
                "pitch_id": seq.pitch_id, "reason": "kf_set_no_pose",
                "detail": f"NOSE vis median={nose_vis:.2f} < {kf_set_vis_min} at KF_SET frame {kf_set}",
            })
    return dropped, reasons
