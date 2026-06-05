"""Pipeline-wide thresholds and constants (spec §11)."""

from __future__ import annotations

KEYPOINT_CONFIDENCE_THRESHOLD = 0.65
MIN_PITCHES_PER_TYPE = 12
WARN_PITCHES_PER_TYPE = 25
SIGNIFICANCE_LEVEL = 0.05
SHOULDER_WIDTH_VARIANCE_FLAG = 0.15
BATTER_DETECTABLE_LEAD_FRAMES = 10
LEAD_TIME_WEIGHT_SCALE = 30
MEDIAPIPE_MODEL_COMPLEXITY = 2

TRACKED_LANDMARKS: tuple[str, ...] = (
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE",
    "NOSE",
    "LEFT_INDEX", "RIGHT_INDEX",
)

CRITICAL_LANDMARKS: tuple[str, ...] = (
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
)

KEYFRAME_NAMES: tuple[str, ...] = (
    "KF_SET", "KF_PEAK_LIFT", "KF_HAND_SEP", "KF_FOOT_PLANT", "KF_RELEASE",
)

CACHE_DIR_NAME = "cache"
# Bump when the pose extraction logic changes in a way that invalidates
# previously-cached PitchPoseSequence objects.
# v3: ROI cropping before MediaPipe (excludes catcher/batter from input).
CACHE_SCHEMA_VERSION = 3

# num_poses=1 is enough because PITCHER_ROI already excludes catcher and
# batter from the cropped input image.
MEDIAPIPE_NUM_POSES = 1

# Region of interest for the pitcher, in normalized image coords
# (x_min, x_max, y_min, y_max). Tuned for the MLB Statcast / Baseball
# Savant per-pitch clip default camera (high behind-home-plate):
# pitcher stands on the mound which appears in the lower-left of the
# frame, with catcher/umpire/batter centered or to the right.
# Override via env var or per-run argument for different camera angles.
PITCHER_ROI = (0.05, 0.40, 0.45, 0.98)

# Fallback prior centroid for first-frame pitcher selection when multi-pose
# detection is active (kept for legacy / non-cropped paths).
EXPECTED_PITCHER_XY = (0.5, 0.42)

# MediaPipe Tasks model files (.task). Heavy = highest accuracy (model_complexity=2).
MEDIAPIPE_MODEL_DIR = "models"
MEDIAPIPE_MODEL_FILES = {
    0: "pose_landmarker_lite.task",
    1: "pose_landmarker_full.task",
    2: "pose_landmarker_heavy.task",
}
MEDIAPIPE_MODEL_URLS = {
    0: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    1: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    2: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

REQUIRED_LABEL_COLUMNS: tuple[str, ...] = (
    "pitch_id", "start_frame", "end_frame", "pitch_type",
)
OPTIONAL_LABEL_COLUMNS: tuple[str, ...] = (
    "pitch_result", "velocity", "inning", "batter_hand",
)
