"""Auto-detect pitcher handedness (spec §14.3).

The throwing arm reaches the highest point in the image during the cocked
position — so the wrist with the lowest min-Y (= highest physical point)
across the delivery is the throwing wrist. We only count frames where the
wrist's visibility >= MIN_VIS to avoid being misled by occluded landmarks.

Output is the *handedness* of the pitcher: 'R' if right-handed (right wrist
is the throwing wrist), 'L' if left-handed.
"""

from __future__ import annotations

from typing import Literal

from core.pose_estimator import PitchPoseSequence

MIN_VIS = 0.5


def detect_handedness(sequences: list[PitchPoseSequence]) -> Literal["L", "R"]:
    if not sequences:
        # No evidence either way; default to right-handed (the more common case).
        return "R"

    left_votes = 0
    right_votes = 0
    for seq in sequences:
        left_min_y = float("inf")
        right_min_y = float("inf")
        for frame in seq.frames:
            lw = frame.landmarks.get("LEFT_WRIST")
            rw = frame.landmarks.get("RIGHT_WRIST")
            if lw is not None and lw.visibility >= MIN_VIS:
                left_min_y = min(left_min_y, lw.y)
            if rw is not None and rw.visibility >= MIN_VIS:
                right_min_y = min(right_min_y, rw.y)
        # If neither wrist was visible enough, skip this pitch.
        if left_min_y == float("inf") and right_min_y == float("inf"):
            continue
        # Whichever wrist reached the highest point (lowest y) is the throwing wrist.
        if right_min_y < left_min_y:
            right_votes += 1
        elif left_min_y < right_min_y:
            left_votes += 1

    if left_votes == 0 and right_votes == 0:
        return "R"
    return "L" if left_votes > right_votes else "R"


def glove_wrist_name(handedness: Literal["L", "R"]) -> str:
    return "RIGHT_WRIST" if handedness == "L" else "LEFT_WRIST"


def throwing_wrist_name(handedness: Literal["L", "R"]) -> str:
    return "LEFT_WRIST" if handedness == "L" else "RIGHT_WRIST"


def glove_elbow_name(handedness: Literal["L", "R"]) -> str:
    return "RIGHT_ELBOW" if handedness == "L" else "LEFT_ELBOW"


def throwing_elbow_name(handedness: Literal["L", "R"]) -> str:
    return "LEFT_ELBOW" if handedness == "L" else "RIGHT_ELBOW"


def glove_shoulder_name(handedness: Literal["L", "R"]) -> str:
    return "RIGHT_SHOULDER" if handedness == "L" else "LEFT_SHOULDER"


def throwing_shoulder_name(handedness: Literal["L", "R"]) -> str:
    return "LEFT_SHOULDER" if handedness == "L" else "RIGHT_SHOULDER"


def stride_knee_name(handedness: Literal["L", "R"]) -> str:
    # Stride leg is the glove-side leg (front leg).
    return "RIGHT_KNEE" if handedness == "L" else "LEFT_KNEE"


def stride_ankle_name(handedness: Literal["L", "R"]) -> str:
    return "RIGHT_ANKLE" if handedness == "L" else "LEFT_ANKLE"


def stride_hip_name(handedness: Literal["L", "R"]) -> str:
    return "RIGHT_HIP" if handedness == "L" else "LEFT_HIP"
