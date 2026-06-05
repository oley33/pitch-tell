"""End-to-end Modules 1-3: clips dir + labels CSV -> features.csv.

Re-runnable: pose extraction is cached per-clip by VideoProcessor SHA-1.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tqdm import tqdm

from core.feature_extractor import build_feature_dataframe
from core.keyframe_detector import detect_keyframes
from core.normalizer import session_shoulder_width_variance
from core.pose_estimator import PoseEstimator
from core.video_processor import from_clips_directory
from utils.handedness import detect_handedness
from utils.label_loader import load_labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, required=True, help="Per-pitch clips directory.")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="Output dir (features.csv lands here).")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--model-complexity", type=int, default=2,
                    help="0=lite (fast), 1=full, 2=heavy (spec default, accurate but slow).")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    labels = load_labels(args.labels)
    vps = from_clips_directory(args.clips, labels)
    print(f"loaded {len(labels)} labels across {len(vps)} clip files", flush=True)

    est = PoseEstimator(cache_dir=args.cache, model_complexity=args.model_complexity, verbose=False)

    sequences = []
    t_start = time.time()
    for label in tqdm(labels, desc="pose", unit="pitch"):
        vp = vps[label.pitch_id]
        seq = est.estimate_pitch(vp, label)
        sequences.append(seq)
    print(f"pose stage: {time.time()-t_start:.1f}s", flush=True)

    handedness = detect_handedness(sequences)
    print(f"detected handedness: {handedness}", flush=True)

    kfs_by_pitch = {}
    skipped = 0
    for seq in sequences:
        try:
            kfs_by_pitch[seq.pitch_id] = detect_keyframes(seq, handedness)
        except ValueError as exc:
            print(f"  keyframes failed for pitch {seq.pitch_id}: {exc}", flush=True)
            skipped += 1
    print(f"keyframes: {len(kfs_by_pitch)}/{len(sequences)} (skipped {skipped})", flush=True)

    cv = session_shoulder_width_variance(sequences, kfs_by_pitch)
    print(f"shoulder-width CV: {cv:.3f}", flush=True)

    # Quality report (spec §5.3): one row per pitch with flag + confidence.
    import pandas as pd
    q = est.quality_summary(sequences)
    q_df = pd.DataFrame([row.__dict__ for row in q])
    q_df.to_csv(args.output / "quality_report.csv", index=False)
    print(f"flagged low-confidence: {q_df['low_confidence_flag'].sum()}/{len(q_df)}", flush=True)

    df = build_feature_dataframe(
        sequences, kfs_by_pitch, handedness, output_csv=args.output / "features.csv"
    )
    print(f"features.csv: {df.shape[0]} rows x {df.shape[1]} cols", flush=True)
    print(f"NaN total: {df.isna().sum().sum()}", flush=True)


if __name__ == "__main__":
    main()
