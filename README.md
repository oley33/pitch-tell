# PitchTell

An explainable computer-vision pipeline that detects whether an MLB pitcher is **tipping** their pitches — *where* in the delivery the tell occurs, *what* it is, and *how detectable* it is to the batter.

It is deliberately built without a neural-net classifier. Every finding traces back to a single biomechanical feature, at a single delivery phase, with a Mann-Whitney U statistic, a Cohen's d effect size, and a Benjamini-Hochberg-corrected q-value. A scout or pitching coach can audit any finding end-to-end.

## What it produces

For a given pitcher's outing (one MP4 per pitch + a Statcast-style labels CSV), the CLI emits:

- **`report.html` / `report.md`** — ranked findings with plain-English explanations, suggestive patterns, per-pitch data-quality table, and a methodology section.
- **`findings.json`** — machine-readable findings (feature, keyframe, p, q, d, lead time).
- **`features.csv`** — every biomechanical feature for every pitch (auditable).
- **`annotated/finding_*.mp4`** — side-by-side flagged-vs-clean comparison clips with skeleton overlay and the implicated body part highlighted at the relevant keyframe.

## Why this design

Tip detection on broadcast video has three properties that almost any "throw a CNN at it" approach gets wrong:

1. **Small N.** A starter throws 80–110 pitches a game; per pitch-type, you're working with 20–50 samples.
2. **High feature correlation.** Glove height, glove angle, and shoulder tilt all move together.
3. **You must convince a human.** A coach is not going to change their pitcher's mechanics because a model said so. They need to see *which* phase, *which* body part, *how* it differs.

So the pipeline uses non-parametric statistics throughout (Mann-Whitney U, robust to small N and non-normal feature distributions), reports both raw and corrected p-values (BH-FDR primary, Bonferroni secondary for transparency), and pairs every finding with a side-by-side video showing exactly what's different.

## Methodology highlights

- **Pose extraction:** MediaPipe `PoseLandmarker` (Tasks API, heavy model), wrapped with an on-disk SHA-1-keyed pickle cache so re-runs skip inference entirely. Schema-versioned cache invalidates cleanly on pipeline changes.
- **Multi-person disambiguation:** ROI cropping (tuned for the standard high-behind-home-plate Statcast camera) isolates the pitcher from catcher, batter, and umpire before pose inference — solving a class of false positives that a naive pose pipeline produces.
- **Keyframe detection:** five delivery phases per pitch (`KF_SET`, `KF_PEAK_LIFT`, `KF_HAND_SEP`, `KF_FOOT_PLANT`, `KF_RELEASE`) detected by hand-crafted heuristics on motion energy and joint trajectories. Visibility-aware `KF_SET` search rejects broadcast frames that show a scoreboard or replay instead of the pitcher.
- **Feature engineering:** ~28 biomechanical features per pitch (glove orientation via wrist→index vector, shoulder/hip/head tilt, stride direction, pre-pitch motion variance). Each is computed on the **median pose over a ±3-frame window** around the keyframe — robust to ~5 frames of keyframe-localization noise.
- **Normalization:** every distance is scaled by the per-pitch shoulder width at `KF_SET`, so camera-distance variation between pitches doesn't masquerade as a real difference.
- **Statistics:** Mann-Whitney U per (feature × keyframe × pitch_type), Cohen's d as the effect size, **Benjamini-Hochberg FDR** at q < 0.05 as the primary significance gate. BH-FDR was chosen over Bonferroni after empirical validation showed Bonferroni over-corrects on this feature set (features are heavily correlated, so the family-wise null is too conservative). Bonferroni p is still reported alongside for transparency.
- **Ranking — TipScore:** `|Cohen's d| × consistency × sigmoid(lead_frames / 30)`. Rewards strong, consistent, *and early* tells (a tip the batter can't see in time is uninteresting).
- **Quality filter:** drops pitches whose clip exceeds 1.5× the median frame count or whose `KF_SET` window has < 0.4 median NOSE visibility — eliminating broadcast cutaways that would otherwise inflate apparent effect sizes with all-zero landmarks. Dropped pitches and reasons are persisted to `dropped_pitches.csv`.

## Validation

The pipeline was tested against the **Ryan Helsley / NYM, August 2025** case — a documented real-world tipping incident with public scout reporting on the tell. On a 40-pitch balanced subset (20 FF, 20 SL), after the quality filter:

| Feature | Keyframe | Pitch type | Cohen's d | p_raw | **q (BH)** | Lead time |
|---|---|---|---|---|---|---|
| `head_tilt` | `KF_PEAK_LIFT` | FF vs others | +1.22 | 0.0014 | **0.047** | 3032 ms |

The pipeline identified a statistically significant head-tilt difference at peak leg lift — biomechanically plausible and within the same family of cues the scouts flagged. The 3-second lead time means it's actually detectable by a batter (well above the ~150 ms reaction floor).

This case was also used to validate the BH-FDR-over-Bonferroni decision: on the same data, Bonferroni rejected every finding, including the one a hitter could exploit in real time.

## Data sourcing

`scripts/fetch_savant_game.py` downloads any MLB starter's full outing as per-pitch MP4s with full Statcast labels (pitch type, velocity, batter handedness, result). It does so via public endpoints only — MLB Stats API for the game feed, Baseball Savant's `gf` endpoint for play IDs, and Savant's `sporty-videos` page for the CDN clip URLs (Referer header required). No auth, no scraping of paywalled data.

```bash
python scripts/fetch_savant_game.py \
  --pitcher-id 702056 --game-pk 822820 \
  --out samples/yesavage_2026_05_09
```

The scraper supports multi-game pulls (`--game-pk X --game-pk Y …`) for building per-pitcher datasets across an entire season.

## Architecture

```
pitchtell.py                  CLI entrypoint (Click) — wires modules 1-7
core/
  video_processor.py          Lazy cv2.VideoCapture, streaming SHA-1, clip iteration
  pose_estimator.py           MediaPipe Tasks API wrapper + on-disk schema-versioned cache
  keyframe_detector.py        Visibility-aware delivery-phase detection
  normalizer.py               Per-pitch shoulder-width normalization
  feature_extractor.py        28 biomechanical features, ±3-frame median windowing
  tip_detector.py             Mann-Whitney U + Cohen's d + BH-FDR + TipScore
reporting/
  visualizer.py               Box plots, scatter, correlation heatmap, TipScore bar
  report_generator.py         Jinja2 HTML + MD + JSON
  video_annotator.py          Side-by-side annotated H.264 MP4 export (imageio-ffmpeg)
utils/
  config.py                   Thresholds, landmark names, ROI, model URLs
  handedness.py               Auto-detect L/R; glove vs throwing helpers
  clip_filter.py              Length + visibility quality filter
  label_loader.py             CSV ingestion + validation
  logger.py                   Structured stderr logging
scripts/
  fetch_savant_game.py        Multi-game Statcast clip scraper
```

## Install

Python 3.10+.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the MediaPipe pose model(s) into `models/` (they're not committed):

```powershell
curl -L -o models/pose_landmarker_heavy.task `
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
# optional: faster lite model for development
curl -L -o models/pose_landmarker_lite.task `
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

## Usage

Two ingest modes — a single long video with a CSV that points at frame ranges, or pre-cut per-pitch clips.

```bash
# Per-pitch clips mode (what scripts/fetch_savant_game.py produces)
python pitchtell.py \
  --clips ./samples/helsley_mets_aug2025/ \
  --labels ./samples/helsley_mets_aug2025/labels.csv \
  --pitcher "Ryan Helsley" \
  --output ./reports/helsley_run/
```

```bash
# Single-video mode
python pitchtell.py \
  --video game_footage.mp4 \
  --labels pitch_labels.csv \
  --pitcher "Gerrit Cole" \
  --output ./reports/cole_run/
```

### Pitch label CSV format

Required columns: `pitch_id, start_frame, end_frame, pitch_type`. Optional: `pitch_result, velocity, inning, batter_hand`. For per-pitch clips, `start_frame=0` and `end_frame=<clip length>`.

### Useful flags

| Flag | Purpose |
|---|---|
| `--model-complexity 0/1/2` | MediaPipe model. 0=lite (fast), 2=heavy (accurate, default). |
| `--include-low-confidence` | Include pitches the §5.3 rule would otherwise flag. Recommended for broadcast footage. |
| `--min-pitches-per-type N` | Override the default 12-pitch minimum (useful for smaller test datasets). |
| `--no-cache` | Force pose re-extraction. |
| `--no-annotated-video` | Skip the side-by-side MP4 export (faster). |
| `--verbose` | DEBUG-level logging. |

## Tests

```bash
.venv/Scripts/python.exe -m pytest tests/ -v
```

44 unit tests cover label loading, video iteration, pose-cache invariants (schema versioning, byte-identical re-load), handedness detection, keyframe heuristics, feature formulas, BH-FDR correctness against a known-result fixture, and detector behavior on synthetic data with planted tells.

## Stack

Python 3.10+, MediaPipe Tasks API, OpenCV, NumPy, Pandas, SciPy.stats, Click, Jinja2, matplotlib + seaborn, imageio-ffmpeg (H.264 MP4 output), pytest.
