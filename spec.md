# PitchTell — Pitcher Tip Detection System
## Project Specification for Claude Code

---

## 1. Project Overview

Build a computer vision pipeline that ingests baseball pitcher video footage, extracts biomechanical features via pose estimation, and statistically identifies whether a pitcher is tipping their pitches — and precisely how. The system prioritizes **explainability** over black-box accuracy: every finding must be traceable to a specific, human-readable physical behavior at a specific point in the delivery.

The output is not just "yes/no tipping detected." It is: *"On slider attempts, the pitcher's glove drops an average of 6.3cm lower at hand separation compared to fastballs, occurring in 84% of slider deliveries — detectable ~1.1 seconds before release."*

---

## 2. Goals

### Primary Goals
- Detect statistically significant differences in pitcher body mechanics across pitch types
- Identify **when** in the delivery the tell occurs (e.g., at set position, during leg lift, at hand separation)
- Identify **what** the tell is (e.g., glove height, elbow angle, shoulder tilt, head position)
- Quantify how **consistent** and how **early** the tell is visible
- Produce human-readable, coach/analyst-friendly reports

### Non-Goals (v1)
- Real-time video processing (batch processing only)
- Automatic video scraping or Statcast integration (pitch labels provided manually or via CSV)
- Multi-pitcher simultaneous analysis in a single run
- 3D pose reconstruction (2D keypoints are sufficient for v1)

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Input Layer                         │
│  Raw video file(s) + pitch label CSV                    │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                  Video Processing                        │
│  - Clip segmentation (per-pitch)                        │
│  - Camera angle normalization                           │
│  - Frame quality filtering                              │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│               Pose Estimation Engine                     │
│  - MediaPipe Pose (primary)                             │
│  - Per-frame keypoint extraction + confidence scores    │
│  - Keyframe detection (peak leg lift, hand sep, etc.)   │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│              Feature Extraction Layer                    │
│  - Biomechanical feature computation per keyframe       │
│  - Normalization (body-scale, camera distance)          │
│  - Feature time series construction                     │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│              Tip Detection & Analysis                    │
│  - Statistical comparison across pitch types            │
│  - Feature importance ranking                           │
│  - Consistency scoring                                  │
│  - Lead time calculation                                │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                  Report Generator                        │
│  - Markdown + HTML report with visualizations           │
│  - Annotated video clip export                          │
│  - JSON findings export (machine-readable)              │
└─────────────────────────────────────────────────────────┘
```

---

## 4. Input Specification

### 4.1 Video Input
- Format: MP4, MOV, AVI (H.264 preferred)
- Recommended angles: center field camera, first-base side camera
- Minimum resolution: 720p
- Frame rate: 30fps minimum (60fps preferred for precise keyframe detection)
- Footage can be a single long game video or pre-cut per-pitch clips

### 4.2 Pitch Label CSV
Required columns:
```
pitch_id, start_frame, end_frame, pitch_type
```
- `pitch_id`: unique integer
- `start_frame`: frame number where windup/stretch begins
- `end_frame`: frame number at pitch release or catcher catch
- `pitch_type`: string label (e.g., "FF", "SL", "CU", "CH", "SI") — use standard Statcast abbreviations

Optional columns (used if present):
```
pitch_result, velocity, inning, batter_hand
```

### 4.3 CLI Interface
```bash
# Basic usage
python pitchtell.py \
  --video game_footage.mp4 \
  --labels pitch_labels.csv \
  --pitcher "Gerrit Cole" \
  --output ./reports/

# With pre-cut clips directory
python pitchtell.py \
  --clips ./pitch_clips/ \
  --labels pitch_labels.csv \
  --pitcher "Gerrit Cole" \
  --output ./reports/
```

---

## 5. Pose Estimation Engine

### 5.1 Model
- Primary: **MediaPipe Pose** (Landmark model, full body, `model_complexity=2`)
- Fallback: **MMPose ViTPose** if MediaPipe confidence is consistently below threshold

### 5.2 Keypoints to Track
Extract and store these MediaPipe landmarks per frame:
```
LEFT_SHOULDER, RIGHT_SHOULDER
LEFT_ELBOW, RIGHT_ELBOW
LEFT_WRIST, RIGHT_WRIST
LEFT_HIP, RIGHT_HIP
LEFT_KNEE, RIGHT_KNEE
LEFT_ANKLE, RIGHT_ANKLE
NOSE
LEFT_INDEX, RIGHT_INDEX  # fingertip approximation
```

### 5.3 Confidence Filtering
- Per-keypoint visibility score threshold: **0.65**
- If a critical keypoint (wrists, elbows, shoulders) falls below threshold for more than 3 consecutive frames in a keyframe window, flag that pitch as **LOW_CONFIDENCE** and exclude from statistical analysis by default (configurable)
- Log all confidence failures to `quality_report.csv`

### 5.4 Keyframe Detection
Automatically detect and label these delivery phases for each pitch clip:

| Keyframe ID | Name | Detection Method |
|---|---|---|
| `KF_SET` | Set/Windup start | First stable frame (low body motion variance) |
| `KF_PEAK_LIFT` | Peak leg lift | Maximum knee height relative to hip |
| `KF_HAND_SEP` | Hand separation | Maximum wrist-to-wrist distance divergence |
| `KF_FOOT_PLANT` | Stride foot plant | Minimum stride foot vertical velocity |
| `KF_RELEASE` | Ball release | Minimum wrist height after peak arm elevation |

Store keyframe indices and their frame offsets for every pitch.

---

## 6. Feature Extraction

### 6.1 Normalization
Before computing any feature, normalize for:
- **Body scale**: divide all distances by shoulder width (LEFT_SHOULDER to RIGHT_SHOULDER distance) measured at `KF_SET`
- **Camera distance**: use shoulder width as a proxy scale factor per pitch — shoulder widths should be consistent within a video session; flag pitches where it deviates >15% as potential camera cut/distance change

### 6.2 Features to Compute

Compute each feature **at each keyframe** where relevant, producing a feature vector per pitch.

#### Glove-Side Features (high tip-detection value)
| Feature | Formula | Keyframes |
|---|---|---|
| `glove_height` | Glove wrist Y (normalized) | KF_SET, KF_PEAK_LIFT, KF_HAND_SEP |
| `glove_elbow_angle` | Angle at glove elbow joint | KF_SET, KF_HAND_SEP |
| `glove_forearm_tilt` | Angle of forearm relative to horizontal | KF_SET, KF_HAND_SEP |
| `glove_position_x` | Horizontal glove position (normalized) | KF_SET, KF_HAND_SEP |

#### Throwing Arm Features
| Feature | Formula | Keyframes |
|---|---|---|
| `arm_path_angle` | Elbow angle at hand separation | KF_HAND_SEP |
| `wrist_height_at_sep` | Throwing wrist Y at hand separation | KF_HAND_SEP |
| `elbow_height_at_sep` | Throwing elbow Y at hand separation | KF_HAND_SEP |
| `forearm_pronation_proxy` | Wrist-to-elbow vector angle | KF_HAND_SEP, KF_RELEASE |

#### Shoulder/Trunk Features
| Feature | Formula | Keyframes |
|---|---|---|
| `shoulder_tilt` | Angle of shoulder line relative to horizontal | All keyframes |
| `trunk_lean` | Hip-to-shoulder vector angle | KF_PEAK_LIFT, KF_FOOT_PLANT |
| `hip_shoulder_separation` | Angle between hip line and shoulder line | KF_FOOT_PLANT |

#### Head/Neck Features
| Feature | Formula | Keyframes |
|---|---|---|
| `head_tilt` | Nose offset from shoulder midpoint (normalized) | KF_SET, KF_PEAK_LIFT |
| `head_drop` | Nose Y change from KF_SET to KF_HAND_SEP | Derived |

#### Stride Features
| Feature | Formula | Keyframes |
|---|---|---|
| `stride_length` | KF_FOOT_PLANT ankle X distance (normalized) | KF_FOOT_PLANT |
| `stride_direction` | Horizontal angle of stride foot path | Derived |
| `leg_lift_height` | Peak knee Y relative to hip | KF_PEAK_LIFT |

### 6.3 Feature Storage
Store features in a flat Pandas DataFrame: one row per pitch, columns for `pitch_id`, `pitch_type`, and every `feature_keyframe` combination. Save to `features.csv` for auditability.

---

## 7. Tip Detection & Analysis

### 7.1 Core Statistical Method

For each feature × keyframe combination:

1. **Group by pitch type** — compare each pitch type against all others combined ("one vs. rest")
2. **Mann-Whitney U test** — non-parametric, robust to small samples and non-normal distributions. Report U-statistic and p-value.
3. **Effect size (Cohen's d)** — quantify the magnitude of the difference, not just significance
4. **Consistency score** — percentage of pitches where the feature value falls on the "expected" side of the median split (0–100%)
5. **Lead time** — how many frames before release the keyframe occurs (use median across pitches)

Significance threshold: **p < 0.05 after Bonferroni correction** for multiple comparisons.

### 7.2 Tip Score

For each (feature, keyframe, pitch_type_pair) combination that passes statistical significance, compute a **TipScore**:

```
TipScore = effect_size × consistency_score × lead_time_weight
```

Where:
- `effect_size` = Cohen's d (clamped to [0, 3])
- `consistency_score` = 0.0–1.0
- `lead_time_weight` = sigmoid(frames_before_release / 30) — higher weight for earlier tells

Rank all findings by TipScore descending.

### 7.3 Explainability Requirements

Every finding in the report must include, in plain English:

1. **What body part** is behaving differently
2. **When in the delivery** it happens (keyframe name, frames before release)
3. **What the difference looks like** (e.g., "glove sits 8.2cm lower on breaking balls")
4. **How consistent** it is (e.g., "present in 79% of curveballs")
5. **How detectable** it would be to a batter with normal reaction time (flag if >10 frames / ~330ms before release at 30fps)
6. **Confidence** in the finding (sample size, p-value, effect size)

### 7.4 Minimum Sample Threshold
- Require at least **12 pitches per pitch type** for analysis
- If fewer, include in report as "Insufficient Sample — Not Analyzed" with the actual count
- Warn if total sample for any pitch type is < 25 (reduced statistical power)

---

## 8. Output & Reporting

### 8.1 Report Structure (Markdown + HTML)

```
PitchTell Analysis Report
Pitcher: [Name]
Date: [Date]
Total Pitches Analyzed: [N]
Pitch Type Breakdown: [table]
Data Quality: [% high-confidence pitches]

EXECUTIVE SUMMARY
  [1-3 sentence plain-English summary of key findings]

FINDINGS (ranked by TipScore)
  Finding #1
    Tell: [Plain English description]
    Pitch Type: [vs. other types]
    Feature: [feature name] at [keyframe name]
    Effect Size: [Cohen's d] ([small/medium/large])
    Consistency: [X%] of [pitch_type] pitches
    Lead Time: [N frames] (~[ms] before release)
    Batter Detectability: [HIGH/MEDIUM/LOW]
    Statistical Significance: p=[value] (Bonferroni-corrected)
    Sample Size: [N pitches]
    [Box plot or violin plot image]

  Finding #2...

NON-SIGNIFICANT FEATURES
  [Table of all features tested, their p-values, effect sizes]
  (Transparency — show everything tested)

DATA QUALITY REPORT
  [Per-pitch confidence scores, excluded pitches, flagged clips]

METHODOLOGY
  [Brief description of pose model, features, and statistical approach]
```

### 8.2 Visualizations (generate as PNG, embed in HTML report)

For each significant finding:
- **Box/violin plot**: feature distribution by pitch type
- **Scatter plot**: individual pitch values colored by pitch type with median lines
- **Delivery timeline**: feature value over normalized delivery progression (0=windup, 1=release) for each pitch type

Global visualizations:
- **Feature correlation heatmap**: show which features are correlated (to explain redundancy)
- **TipScore ranking bar chart**: top 10 findings by TipScore

### 8.3 Annotated Video Export
For the top 3 findings:
- Export 2 side-by-side clips per finding: one representative "tipping" pitch vs one "clean" pitch of the other type
- Overlay pose skeleton, highlight the tipping body part (different color), display feature value as text
- Mark the keyframe moment with a visual cue
- Output as MP4

### 8.4 JSON Export (machine-readable)
```json
{
  "pitcher": "Gerrit Cole",
  "analysis_date": "2025-05-11",
  "total_pitches": 87,
  "quality_rate": 0.91,
  "findings": [
    {
      "rank": 1,
      "tip_score": 2.34,
      "feature": "glove_height",
      "keyframe": "KF_HAND_SEP",
      "pitch_type_flagged": "SL",
      "vs_pitch_types": ["FF", "SI"],
      "effect_size": 1.82,
      "consistency": 0.84,
      "lead_time_frames": 33,
      "lead_time_ms": 1100,
      "p_value": 0.0003,
      "batter_detectable": true,
      "plain_english": "On sliders, glove drops 6.3cm lower at hand separation vs fastballs. Present in 84% of slider attempts, ~1.1s before release."
    }
  ]
}
```

---

## 9. Project File Structure

```
pitchtell/
├── pitchtell.py              # Main CLI entrypoint
├── requirements.txt
├── README.md
│
├── core/
│   ├── video_processor.py    # Clip segmentation, frame extraction
│   ├── pose_estimator.py     # MediaPipe wrapper, confidence filtering
│   ├── keyframe_detector.py  # Automatic KF_SET, KF_PEAK_LIFT, etc. detection
│   ├── feature_extractor.py  # All biomechanical feature computations
│   ├── normalizer.py         # Body-scale and camera normalization
│   └── tip_detector.py       # Statistical analysis, TipScore computation
│
├── reporting/
│   ├── report_generator.py   # Markdown + HTML report assembly
│   ├── visualizer.py         # All plot generation (matplotlib/seaborn)
│   └── video_annotator.py    # Annotated clip export (OpenCV)
│
├── utils/
│   ├── label_loader.py       # CSV pitch label ingestion + validation
│   ├── config.py             # Thresholds, constants, model paths
│   └── logger.py             # Structured logging throughout pipeline
│
└── tests/
    ├── test_feature_extractor.py
    ├── test_keyframe_detector.py
    └── test_tip_detector.py
```

---

## 10. Tech Stack

| Component | Library | Version |
|---|---|---|
| Pose estimation | `mediapipe` | 0.10.x |
| Video processing | `opencv-python` | 4.9.x |
| Numerical / features | `numpy`, `pandas` | latest stable |
| Statistics | `scipy.stats` | latest stable |
| Visualization | `matplotlib`, `seaborn` | latest stable |
| Report rendering | `jinja2` (HTML template) | latest stable |
| CLI | `argparse` or `click` | stdlib / latest |
| Testing | `pytest` | latest stable |

Python version: **3.10+**

---

## 11. Configuration (config.py)

All thresholds should be configurable, not hardcoded. Key settings:

```python
KEYPOINT_CONFIDENCE_THRESHOLD = 0.65
MIN_PITCHES_PER_TYPE = 12
WARN_PITCHES_PER_TYPE = 25
SIGNIFICANCE_LEVEL = 0.05  # before Bonferroni correction
SHOULDER_WIDTH_VARIANCE_FLAG = 0.15  # flag camera cuts
BATTER_DETECTABLE_LEAD_FRAMES = 10  # ~333ms at 30fps
LEAD_TIME_WEIGHT_SCALE = 30  # sigmoid denominator
```

---

## 12. Error Handling & Robustness

- **Gracefully handle** clips where the pitcher is partially out of frame — log, skip, continue
- **Validate pitch label CSV** at startup: check for required columns, frame bounds within video length, no duplicate pitch_ids
- **Progress bars** (tqdm) for all long-running steps (pose estimation, feature extraction)
- **Checkpoint system**: save intermediate pose data to disk after extraction so re-runs don't redo expensive inference
  - Cache file: `{output_dir}/cache/{video_hash}_poses.pkl`
- **Verbose logging mode** (`--verbose` flag): log per-pitch keyframe detections, confidence scores, and feature values
- Raise meaningful errors if MediaPipe fails to initialize or video file is unreadable — don't silently produce empty reports

---

## 13. Testing Requirements

### Unit Tests
- `test_feature_extractor.py`: given synthetic keypoint coordinates, assert correct feature values (test each formula independently)
- `test_keyframe_detector.py`: given a synthetic pose sequence with known peak leg lift, assert correct KF detection
- `test_tip_detector.py`: given a synthetic feature DataFrame with a known planted difference between pitch types, assert TipScore > 0 and correct ranking

### Integration Test
- Include a `tests/fixtures/` directory with a short (20-pitch) synthetic video or pre-extracted feature CSV
- `test_integration.py`: full pipeline run on fixture data, assert report is generated and JSON findings are non-empty

---

## 14. Implementation Notes for Claude Code

1. **Build the pipeline incrementally** — get pose extraction + feature export working first before building the statistical layer. Validate the feature CSV looks reasonable before proceeding.

2. **Glove height at hand separation is the highest-yield feature to prioritize** — it's the most commonly documented tip in real scouting and the easiest to validate visually.

3. **Handedness detection**: auto-detect pitcher handedness from first few frames (which wrist is consistently higher during delivery). Store as metadata and ensure "glove hand" vs "throwing hand" features are labeled correctly regardless of handedness.

4. **Normalize delivery to percentage completion** for the timeline visualizations — don't use raw frame numbers, since pitch duration varies. Use KF_SET=0%, KF_RELEASE=100%.

5. **The quality report is not optional** — transparency about excluded pitches and low-confidence frames is what makes this trustworthy for real analysis. A finding built on 8 pitches with 60% keypoint confidence is worthless.

6. **Comment all statistical choices** — explain in code comments why Mann-Whitney over t-test, why Bonferroni over FDR, etc. This is a domain-expert tool and the methodology must be auditable.

7. **Do not use a neural network classifier as the tip detector.** The statistical comparison approach (Mann-Whitney + effect size) is intentional — it produces explainable findings and doesn't require a labeled training dataset beyond pitch types.