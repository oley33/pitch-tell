"""Side-by-side annotated MP4 export for the top finding(s) (spec §8.3).

Pairs a representative "flagged" pitch with a representative "clean" pitch,
overlays the MediaPipe pose skeleton on each, highlights the body part the
finding is about, and prints the feature value on each frame. The keyframe
moment gets a visible marker (border flash + text label).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import imageio.v2 as iio
import numpy as np
import pandas as pd

from core.keyframe_detector import Keyframes
from core.pose_estimator import PitchPoseSequence, PoseFrame
from core.tip_detector import Finding
from core.video_processor import VideoProcessor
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


# Connections (a, b) drawn as line segments between landmark a and b.
POSE_CONNECTIONS: tuple[tuple[str, str], ...] = (
    ("LEFT_SHOULDER", "RIGHT_SHOULDER"),
    ("LEFT_SHOULDER", "LEFT_ELBOW"), ("LEFT_ELBOW", "LEFT_WRIST"),
    ("LEFT_WRIST", "LEFT_INDEX"),
    ("RIGHT_SHOULDER", "RIGHT_ELBOW"), ("RIGHT_ELBOW", "RIGHT_WRIST"),
    ("RIGHT_WRIST", "RIGHT_INDEX"),
    ("LEFT_SHOULDER", "LEFT_HIP"), ("RIGHT_SHOULDER", "RIGHT_HIP"),
    ("LEFT_HIP", "RIGHT_HIP"),
    ("LEFT_HIP", "LEFT_KNEE"), ("LEFT_KNEE", "LEFT_ANKLE"),
    ("RIGHT_HIP", "RIGHT_KNEE"), ("RIGHT_KNEE", "RIGHT_ANKLE"),
)


def _highlighted_landmarks(feature: str, handedness: str) -> set[str]:
    """Return the set of landmark names to highlight for this feature."""
    f = feature.lower()
    out: set[str] = set()
    if "glove" in f:
        out |= {glove_wrist_name(handedness), glove_elbow_name(handedness),
                glove_shoulder_name(handedness)}
        if "orientation" in f:
            out.add("LEFT_INDEX" if handedness == "R" else "RIGHT_INDEX")
    if "throwing" in f or "arm_path" in f or "pronation" in f:
        out |= {throwing_wrist_name(handedness), throwing_elbow_name(handedness),
                throwing_shoulder_name(handedness)}
    if "wrist_height" in f:
        out.add(throwing_wrist_name(handedness))
    if "elbow_height" in f:
        out.add(throwing_elbow_name(handedness))
    if "shoulder_tilt" in f:
        out |= {"LEFT_SHOULDER", "RIGHT_SHOULDER"}
    if "trunk_lean" in f or "hip_shoulder" in f:
        out |= {"LEFT_HIP", "RIGHT_HIP", "LEFT_SHOULDER", "RIGHT_SHOULDER"}
    if "head" in f:
        out.add("NOSE")
    if "stride" in f:
        out |= {stride_ankle_name(handedness), stride_knee_name(handedness),
                stride_hip_name(handedness)}
    if "leg_lift" in f:
        out.add(stride_knee_name(handedness))
    return out


def _pick_representative(
    features_df: pd.DataFrame, feature_col: str, pitch_type: str,
) -> int:
    """pitch_id of the pitch in `pitch_type` whose feature value is closest
    to that group's median. Falls back to first available row on NaN."""
    grp = features_df[features_df["pitch_type"] == pitch_type]
    grp = grp.dropna(subset=[feature_col])
    if grp.empty:
        return int(features_df[features_df["pitch_type"] == pitch_type]["pitch_id"].iloc[0])
    med = float(grp[feature_col].median())
    idx = (grp[feature_col] - med).abs().idxmin()
    return int(grp.loc[idx, "pitch_id"])


def _draw_pose(
    frame: np.ndarray, pose_frame: PoseFrame, highlight: set[str],
) -> None:
    h, w = frame.shape[:2]
    pts: dict[str, tuple[int, int]] = {}
    for name, lm in pose_frame.landmarks.items():
        if lm.visibility < 0.4:
            continue
        pts[name] = (int(lm.x * w), int(lm.y * h))
    # Bones (drawn first, behind dots)
    for a, b in POSE_CONNECTIONS:
        if a in pts and b in pts:
            color = (0, 200, 255) if (a in highlight and b in highlight) else (200, 200, 200)
            thickness = 4 if (a in highlight and b in highlight) else 2
            cv2.line(frame, pts[a], pts[b], color, thickness)
    # Joints
    for name, p in pts.items():
        if name in highlight:
            cv2.circle(frame, p, 7, (0, 200, 255), -1)
            cv2.circle(frame, p, 9, (0, 0, 0), 2)
        else:
            cv2.circle(frame, p, 4, (255, 255, 255), -1)


def _put_text(frame: np.ndarray, lines: list[str], origin: tuple[int, int],
              color: tuple[int, int, int] = (255, 255, 255)) -> None:
    x, y = origin
    for i, line in enumerate(lines):
        # background rect for readability
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x - 4, y + i*22 - th - 4),
                      (x + tw + 4, y + i*22 + 4), (0, 0, 0), -1)
        cv2.putText(frame, line, (x, y + i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


def _resize_to_height(frame: np.ndarray, target_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if h == target_h:
        return frame
    scale = target_h / h
    return cv2.resize(frame, (int(round(w * scale)), target_h),
                      interpolation=cv2.INTER_AREA)


@dataclass
class _ClipPlayback:
    pitch_id: int
    label: str           # e.g. "SL (flagged)"
    feature_value: float
    keyframe: int        # clip-relative
    vp: VideoProcessor
    pose: PitchPoseSequence
    highlight: set[str]
    feature_name: str


def export_annotated_comparison(
    finding: Finding,
    features_df: pd.DataFrame,
    vps: dict[int, VideoProcessor],
    sequences_by_id: dict[int, PitchPoseSequence],
    keyframes_by_pitch: dict[int, Keyframes],
    handedness: str,
    out_path: Path,
) -> Path:
    """Write a side-by-side MP4 for `finding`. Returns out_path."""
    feature_col = (
        f"{finding.feature}_{finding.keyframe}"
        if finding.keyframe != "DERIVED"
        else finding.feature
    )
    # Pick one flagged + one clean pitch (representative = closest to group median).
    flagged_pid = _pick_representative(features_df, feature_col, finding.pitch_type_flagged)
    other_type = next(
        (pt for pt in finding.vs_pitch_types if pt != finding.pitch_type_flagged),
        finding.vs_pitch_types[0] if finding.vs_pitch_types else None,
    )
    if other_type is None:
        raise ValueError(f"finding has no comparison pitch type: {finding}")
    clean_pid = _pick_representative(features_df, feature_col, other_type)

    highlight = _highlighted_landmarks(finding.feature, handedness)

    flagged = _ClipPlayback(
        pitch_id=flagged_pid,
        label=f"{finding.pitch_type_flagged} (FLAGGED)",
        feature_value=float(features_df.loc[features_df["pitch_id"] == flagged_pid, feature_col].iloc[0]),
        keyframe=keyframes_by_pitch[flagged_pid].as_dict()[finding.keyframe] if finding.keyframe != "DERIVED" else 0,
        vp=vps[flagged_pid], pose=sequences_by_id[flagged_pid],
        highlight=highlight, feature_name=finding.feature,
    )
    clean = _ClipPlayback(
        pitch_id=clean_pid,
        label=f"{other_type} (clean)",
        feature_value=float(features_df.loc[features_df["pitch_id"] == clean_pid, feature_col].iloc[0]),
        keyframe=keyframes_by_pitch[clean_pid].as_dict()[finding.keyframe] if finding.keyframe != "DERIVED" else 0,
        vp=vps[clean_pid], pose=sequences_by_id[clean_pid],
        highlight=highlight, feature_name=finding.feature,
    )

    # Use the slower fps so we don't drop frames; pick a sensible output size.
    fps = min(flagged.vp.metadata().fps, clean.vp.metadata().fps)
    # Resize both to a common height (720) for clean side-by-side.
    target_h = 720
    frame_iters = [
        iter(_iter_annotated_frames(flagged, target_h, finding)),
        iter(_iter_annotated_frames(clean, target_h, finding)),
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use imageio + bundled ffmpeg to encode H.264 — OpenCV's mp4v output and
    # its bundled OpenH264 are unreliable on Windows and many browsers refuse
    # the resulting file. imageio-ffmpeg ships libx264 statically. yuv420p
    # is required for Safari and most embedded players.
    writer = iio.get_writer(
        str(out_path), fps=fps, codec="libx264",
        macro_block_size=1,
        pixelformat="yuv420p",
    )
    try:
        for f1, f2 in zip(*frame_iters):
            combined = cv2.hconcat([f1, f2])
            rgb = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
            writer.append_data(rgb)
    finally:
        writer.close()
    return out_path


def _iter_annotated_frames(
    clip: _ClipPlayback, target_h: int, finding: Finding,
) -> Iterable[np.ndarray]:
    """Yield annotated BGR frames for one clip, resized to target height."""
    # Index pose frames by their frame_index for fast lookup.
    pose_by_idx: dict[int, PoseFrame] = {pf.frame_index: pf for pf in clip.pose.frames}
    md = clip.vp.metadata()
    # Iterate the full clip (start=0, end=frame_count).
    for frame_idx, bgr in clip.vp.iter_frames(0, md.frame_count):
        pf = pose_by_idx.get(frame_idx)
        annotated = bgr.copy()
        if pf is not None:
            _draw_pose(annotated, pf, clip.highlight)
        annotated = _resize_to_height(annotated, target_h)

        # Header / value strip
        lines = [
            f"pitch_id={clip.pitch_id} | {clip.label}",
            f"{clip.feature_name} @ {finding.keyframe}: {clip.feature_value:+.3f}",
            f"finding #{finding.rank}: q={finding.q_value:.4f}, d={finding.effect_size:+.3f}",
        ]
        _put_text(annotated, lines, origin=(15, 30))

        # Mark the keyframe moment with a colored border + label
        if abs(frame_idx - clip.keyframe) <= 2:
            h, w = annotated.shape[:2]
            cv2.rectangle(annotated, (0, 0), (w - 1, h - 1), (0, 200, 255), 8)
            cv2.putText(
                annotated, finding.keyframe, (15, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2, cv2.LINE_AA,
            )

        yield annotated


def export_for_top_findings(
    findings: list[Finding],
    features_df: pd.DataFrame,
    vps: dict[int, VideoProcessor],
    sequences_by_id: dict[int, PitchPoseSequence],
    keyframes_by_pitch: dict[int, Keyframes],
    handedness: str,
    output_dir: Path,
    top_n: int = 3,
) -> list[Path]:
    """Export annotated MP4s for the top `top_n` findings. Returns the list
    of written paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for finding in findings[:top_n]:
        out = output_dir / (
            f"finding_{finding.rank}_{finding.feature}_{finding.keyframe}.mp4"
        )
        try:
            export_annotated_comparison(
                finding, features_df, vps, sequences_by_id,
                keyframes_by_pitch, handedness, out,
            )
            written.append(out)
        except Exception as exc:
            # Skip individual finding on failure; don't crash whole pipeline.
            print(f"  WARN: failed to annotate finding #{finding.rank}: {exc}")
    return written
