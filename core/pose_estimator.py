"""MediaPipe Pose wrapper with on-disk cache (spec §5).

Uses the MediaPipe Tasks API (PoseLandmarker), which replaced the
legacy mp.solutions.pose API in mediapipe 0.10.x.

Cache contract:
  - Pickle file at {cache_dir}/{video_sha1}_poses.pkl
  - Holds {schema, model_complexity, pitches: {pitch_id: PitchPoseSequence}}
  - On estimate_all: load cache, run MediaPipe only on missing pitch_ids,
    save after each pitch (atomic rename) so a crash doesn't waste work.
  - Cache mismatched on schema or model_complexity => regenerated.
"""

from __future__ import annotations

import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from tqdm import tqdm

import math

from core.video_processor import VideoProcessor
from utils.config import (
    CACHE_SCHEMA_VERSION,
    CRITICAL_LANDMARKS,
    EXPECTED_PITCHER_XY,
    KEYPOINT_CONFIDENCE_THRESHOLD,
    MEDIAPIPE_MODEL_COMPLEXITY,
    MEDIAPIPE_MODEL_DIR,
    MEDIAPIPE_MODEL_FILES,
    MEDIAPIPE_NUM_POSES,
    PITCHER_ROI,
    TRACKED_LANDMARKS,
)
from utils.label_loader import PitchLabel
from utils.logger import get_logger


@dataclass(frozen=True)
class Landmark:
    name: str
    x: float          # normalized [0, 1] horizontal image coord (MediaPipe native)
    y: float          # normalized [0, 1] vertical image coord; 0 = top
    z: float          # depth proxy (relative, not metric)
    visibility: float # MediaPipe-reported confidence in [0, 1]


@dataclass(frozen=True)
class PoseFrame:
    frame_index: int
    landmarks: dict[str, Landmark]
    overall_confidence: float

    @property
    def detected(self) -> bool:
        return self.overall_confidence > 0.0


@dataclass(frozen=True)
class PitchPoseSequence:
    pitch_id: int
    pitch_type: str
    frames: list[PoseFrame]
    low_confidence_flag: bool
    flag_reason: str | None = None


@dataclass
class QualityRow:
    pitch_id: int
    pitch_type: str
    frame_count: int
    detected_frames: int
    mean_visibility: float
    low_confidence_flag: bool
    flag_reason: str | None


# MediaPipe landmark indices for the 15 names we track. Hardcoded because
# we want to avoid importing mediapipe at module-import time (test isolation).
_MEDIAPIPE_LANDMARK_INDEX: dict[str, int] = {
    "NOSE": 0,
    "LEFT_SHOULDER": 11, "RIGHT_SHOULDER": 12,
    "LEFT_ELBOW": 13, "RIGHT_ELBOW": 14,
    "LEFT_WRIST": 15, "RIGHT_WRIST": 16,
    "LEFT_HIP": 23, "RIGHT_HIP": 24,
    "LEFT_KNEE": 25, "RIGHT_KNEE": 26,
    "LEFT_ANKLE": 27, "RIGHT_ANKLE": 28,
    "LEFT_INDEX": 19, "RIGHT_INDEX": 20,
}


class PoseEstimator:
    def __init__(
        self,
        cache_dir: Path,
        model_complexity: int = MEDIAPIPE_MODEL_COMPLEXITY,
        use_cache: bool = True,
        verbose: bool = False,
        model_dir: Path | None = None,
    ):
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._model_complexity = model_complexity
        self._use_cache = use_cache
        self._log = get_logger("pose_estimator", verbose=verbose)
        self._model_dir = Path(model_dir) if model_dir else Path(MEDIAPIPE_MODEL_DIR)
        # Lazy-init the MediaPipe detector so importing this module
        # doesn't require mediapipe to be installed at import time.
        self._detector = None
        # Global frame counter so detect_for_video sees strictly monotonic
        # timestamps even when we process many short clips sequentially
        # (MediaPipe enforces monotonicity across all calls on one detector).
        self._global_frame_counter = 0

    def estimate_pitch(
        self, vp: VideoProcessor, label: PitchLabel
    ) -> PitchPoseSequence:
        cache_path = self._cache_path(vp.metadata().sha1)
        cached = self._load_cache(cache_path) if self._use_cache else None
        if cached is not None and label.pitch_id in cached["pitches"]:
            self._log.debug("cache hit for pitch_id=%d", label.pitch_id)
            return cached["pitches"][label.pitch_id]

        seq = self._run_mediapipe(vp, label)
        if self._use_cache:
            self._write_cache_entry(cache_path, cached, seq)
        return seq

    def estimate_all(
        self,
        vp: VideoProcessor,
        labels: list[PitchLabel],
        progress: bool = True,
    ) -> list[PitchPoseSequence]:
        cache_path = self._cache_path(vp.metadata().sha1)
        cached = self._load_cache(cache_path) if self._use_cache else None
        cache_pitches: dict[int, PitchPoseSequence] = (
            cached["pitches"] if cached else {}
        )

        results: list[PitchPoseSequence] = []
        missing = [lab for lab in labels if lab.pitch_id not in cache_pitches]
        hit_count = len(labels) - len(missing)
        if hit_count:
            self._log.info("pose cache: %d/%d pitches hit", hit_count, len(labels))

        iterator: Iterator[PitchLabel] = (
            tqdm(missing, desc="pose", unit="pitch") if progress and missing else iter(missing)
        )
        for label in iterator:
            seq = self._run_mediapipe(vp, label)
            cache_pitches[label.pitch_id] = seq
            if self._use_cache:
                self._save_cache(cache_path, cache_pitches)

        # Preserve input order
        results = [cache_pitches[lab.pitch_id] for lab in labels]
        return results

    def quality_summary(
        self, sequences: list[PitchPoseSequence]
    ) -> list[QualityRow]:
        rows: list[QualityRow] = []
        for seq in sequences:
            detected = sum(1 for f in seq.frames if f.detected)
            if seq.frames:
                mean_vis = float(
                    np.mean([f.overall_confidence for f in seq.frames])
                )
            else:
                mean_vis = 0.0
            rows.append(
                QualityRow(
                    pitch_id=seq.pitch_id,
                    pitch_type=seq.pitch_type,
                    frame_count=len(seq.frames),
                    detected_frames=detected,
                    mean_visibility=mean_vis,
                    low_confidence_flag=seq.low_confidence_flag,
                    flag_reason=seq.flag_reason,
                )
            )
        return rows

    # ------------------------------------------------------------------ MP

    def _ensure_detector(self):
        if self._detector is not None:
            return self._detector
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_file = MEDIAPIPE_MODEL_FILES.get(self._model_complexity)
        if model_file is None:
            raise ValueError(
                f"model_complexity must be 0/1/2, got {self._model_complexity}"
            )
        model_path = self._model_dir / model_file
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found at {model_path}. "
                f"Download it from MEDIAPIPE_MODEL_URLS[{self._model_complexity}]."
            )

        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            # Detect multiple people; we select the pitcher in _select_pitcher.
            # Broadcast center-field camera typically shows pitcher + catcher
            # + batter + umpire, so we ask for >=4.
            num_poses=MEDIAPIPE_NUM_POSES,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._detector = mp_vision.PoseLandmarker.create_from_options(options)
        # Stash the Image / ImageFormat constructors for hot-loop reuse.
        self._mp_image = mp.Image
        self._mp_image_format = mp.ImageFormat
        return self._detector

    def _run_mediapipe(
        self, vp: VideoProcessor, label: PitchLabel
    ) -> PitchPoseSequence:
        detector = self._ensure_detector()
        md = vp.metadata()
        fps = md.fps
        ms_per_frame = max(1, int(round(1000.0 / fps)))
        # Pre-compute the PITCHER_ROI in pixel coords. We crop each frame to
        # this region BEFORE handing it to MediaPipe so the catcher (lower
        # foreground) and batter (off-center) are excluded from the input.
        # This is far more reliable than asking MediaPipe to detect everyone
        # and then picking the pitcher, especially with the lite model.
        x_min_f, x_max_f, y_min_f, y_max_f = PITCHER_ROI
        x0 = int(round(x_min_f * md.width))
        x1 = int(round(x_max_f * md.width))
        y0 = int(round(y_min_f * md.height))
        y1 = int(round(y_max_f * md.height))
        # Track multi-pose fallback (kept for clips where the crop logic is
        # disabled or NUM_POSES > 1). For NUM_POSES=1 this is a no-op pass-through.
        last_centroid: tuple[float, float] | None = None
        frames: list[PoseFrame] = []
        for frame_idx, bgr in vp.iter_clip(label):
            crop = bgr[y0:y1, x0:x1]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_image = self._mp_image(
                image_format=self._mp_image_format.SRGB, data=rgb
            )
            timestamp_ms = self._global_frame_counter * ms_per_frame
            self._global_frame_counter += 1
            result = detector.detect_for_video(mp_image, timestamp_ms)
            selected_landmarks, last_centroid = _select_pitcher(
                result, last_centroid,
            )
            frames.append(
                _to_pose_frame(
                    frame_idx, selected_landmarks,
                    crop_xy=(x_min_f, x_max_f, y_min_f, y_max_f),
                )
            )

        flag, reason = _classify_low_confidence(frames)
        return PitchPoseSequence(
            pitch_id=label.pitch_id,
            pitch_type=label.pitch_type,
            frames=frames,
            low_confidence_flag=flag,
            flag_reason=reason,
        )

    # --------------------------------------------------------------- cache

    def _cache_path(self, video_sha1: str) -> Path:
        return self._cache_dir / f"{video_sha1}_poses.pkl"

    def _load_cache(self, cache_path: Path) -> dict | None:
        if not cache_path.exists():
            return None
        try:
            with cache_path.open("rb") as f:
                payload = pickle.load(f)
        except Exception as exc:  # corrupted cache should not crash the pipeline
            self._log.warning("cache load failed (%s); ignoring", exc)
            return None
        if payload.get("schema") != CACHE_SCHEMA_VERSION:
            self._log.info(
                "cache schema mismatch (got %s, want %s); regenerating",
                payload.get("schema"), CACHE_SCHEMA_VERSION,
            )
            return None
        if payload.get("model_complexity") != self._model_complexity:
            self._log.info(
                "cache model_complexity mismatch; regenerating"
            )
            return None
        return payload

    def _save_cache(
        self, cache_path: Path, pitches: dict[int, PitchPoseSequence]
    ) -> None:
        payload = {
            "schema": CACHE_SCHEMA_VERSION,
            "model_complexity": self._model_complexity,
            "pitches": pitches,
        }
        # Atomic write so a crash mid-pickle doesn't corrupt the cache.
        fd, tmp_path = tempfile.mkstemp(
            prefix=".tmp_", suffix=".pkl", dir=str(cache_path.parent)
        )
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, cache_path)
        except Exception:
            Path(tmp_path).unlink(missing_ok=True)
            raise

    def _write_cache_entry(
        self,
        cache_path: Path,
        existing: dict | None,
        seq: PitchPoseSequence,
    ) -> None:
        pitches = dict(existing["pitches"]) if existing else {}
        pitches[seq.pitch_id] = seq
        self._save_cache(cache_path, pitches)


# ------------------------------------------------------------------ helpers


def _to_pose_frame(
    frame_idx: int, selected_landmarks,
    crop_xy: tuple[float, float, float, float] | None = None,
) -> PoseFrame:
    """Convert an already-selected pose (list of 33 NormalizedLandmark) into a
    PoseFrame. `selected_landmarks` is None when no pose was selected.

    crop_xy: if the MediaPipe input was a sub-rectangle of the original
    frame, pass (x_min, x_max, y_min, y_max) in normalized full-frame
    coords; this function maps the (crop-relative) landmarks back to
    full-frame coords so downstream features still see "x ≈ 0.5" for
    a pitcher dead-center in the original broadcast image.
    """
    if selected_landmarks is None:
        landmarks = {
            name: Landmark(name=name, x=0.0, y=0.0, z=0.0, visibility=0.0)
            for name in TRACKED_LANDMARKS
        }
        return PoseFrame(
            frame_index=frame_idx, landmarks=landmarks, overall_confidence=0.0
        )

    if crop_xy is not None:
        x_min, x_max, y_min, y_max = crop_xy
        x_scale = x_max - x_min
        y_scale = y_max - y_min
    else:
        x_min = y_min = 0.0
        x_scale = y_scale = 1.0

    landmarks: dict[str, Landmark] = {}
    for name in TRACKED_LANDMARKS:
        idx = _MEDIAPIPE_LANDMARK_INDEX[name]
        lm = selected_landmarks[idx]
        landmarks[name] = Landmark(
            name=name,
            x=float(lm.x) * x_scale + x_min,
            y=float(lm.y) * y_scale + y_min,
            z=float(lm.z),
            visibility=float(lm.visibility),
        )
    overall = float(np.mean([lm.visibility for lm in landmarks.values()]))
    return PoseFrame(
        frame_index=frame_idx, landmarks=landmarks, overall_confidence=overall
    )


def _pose_centroid(landmarks) -> tuple[float, float]:
    """Shoulder-midpoint of a single MediaPipe pose. Falls back to the
    centroid of all visible landmarks if shoulders are low-visibility."""
    ls = landmarks[_MEDIAPIPE_LANDMARK_INDEX["LEFT_SHOULDER"]]
    rs = landmarks[_MEDIAPIPE_LANDMARK_INDEX["RIGHT_SHOULDER"]]
    if ls.visibility >= 0.5 and rs.visibility >= 0.5:
        return ((ls.x + rs.x) / 2.0, (ls.y + rs.y) / 2.0)
    visible = [lm for lm in landmarks if lm.visibility >= 0.5]
    if not visible:
        return (0.5, 0.5)
    return (
        sum(lm.x for lm in visible) / len(visible),
        sum(lm.y for lm in visible) / len(visible),
    )


def _select_pitcher(
    mp_result, last_centroid: tuple[float, float] | None,
) -> tuple[object | None, tuple[float, float] | None]:
    """From the multi-pose detection result, pick the pose most likely to be
    the pitcher. Returns (selected_landmarks_or_None, updated_centroid).

    Strategy:
      - If no poses detected: return (None, last_centroid unchanged).
      - First frame with detections (last_centroid is None): pick the pose
        whose shoulder centroid is closest to EXPECTED_PITCHER_XY. On
        center-field broadcast cameras, the pitcher is dead-center
        horizontally and just above mid-frame.
      - Subsequent frames: pick the pose whose centroid is closest to
        last_centroid (identity continuity). Catcher/batter centroids
        rarely jump frame-to-frame either, but the pitcher tends to move
        most predictably along the centerline.
    """
    poses = getattr(mp_result, "pose_landmarks", None) if mp_result else None
    if not poses:
        return None, last_centroid

    if last_centroid is None:
        target = EXPECTED_PITCHER_XY
    else:
        target = last_centroid

    best_pose = None
    best_score = math.inf
    best_centroid = last_centroid
    for pose in poses:
        c = _pose_centroid(pose)
        score = math.hypot(c[0] - target[0], c[1] - target[1])
        if score < best_score:
            best_score = score
            best_pose = pose
            best_centroid = c
    return best_pose, best_centroid


def _classify_low_confidence(frames: list[PoseFrame]) -> tuple[bool, str | None]:
    """Spec §5.3: flag the pitch if any critical landmark is below
    KEYPOINT_CONFIDENCE_THRESHOLD for more than 3 consecutive frames.
    Module 3 will narrow the window to the keyframe neighborhood; for now
    we evaluate over the full clip, which is strictly more conservative.
    """
    if not frames:
        return True, "no frames"

    for name in CRITICAL_LANDMARKS:
        run = 0
        for f in frames:
            lm = f.landmarks.get(name)
            if lm is None or lm.visibility < KEYPOINT_CONFIDENCE_THRESHOLD:
                run += 1
                if run > 3:
                    return True, (
                        f"{name} visibility < {KEYPOINT_CONFIDENCE_THRESHOLD} "
                        f"for >3 consecutive frames"
                    )
            else:
                run = 0
    return False, None
