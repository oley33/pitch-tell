"""Module 4 driver: load features.csv + recompute keyframes, run analyze(), print findings."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from core.keyframe_detector import detect_keyframes
from core.tip_detector import analyze
from core.video_processor import from_clips_directory
from utils.handedness import detect_handedness
from utils.label_loader import load_labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--include-low-confidence", action="store_true")
    ap.add_argument("--model-complexity", type=int, default=2,
                    help="Must match the value used when features.csv was built.")
    ap.add_argument("--min-pitches-per-type", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    print(f"loaded features.csv: {df.shape}")

    labels = load_labels(args.labels)
    vps = from_clips_directory(args.clips, labels)

    # Re-derive keyframes from cached pose data (cheap because pose is cached).
    from core.pose_estimator import PoseEstimator
    est = PoseEstimator(cache_dir=args.cache, model_complexity=args.model_complexity, verbose=False)
    seqs = [est.estimate_pitch(vps[lab.pitch_id], lab) for lab in labels]
    handedness = detect_handedness(seqs)
    fps = vps[labels[0].pitch_id].metadata().fps
    print(f"handedness={handedness} fps={fps:.1f}")
    kfs_by_pitch = {seq.pitch_id: detect_keyframes(seq, handedness) for seq in seqs}

    findings, non_sig, meta = analyze(
        df, kfs_by_pitch, fps=fps,
        include_low_confidence=args.include_low_confidence,
        min_pitches_per_type=args.min_pitches_per_type,
    )

    print(f"\npitch type counts: {meta['pitch_type_counts']}")
    print(f"eligible types: {meta['eligible_types']}")
    print(f"ineligible types: {meta['ineligible_types']}")
    print(f"tests run: {meta['n_tests']}")

    print(f"\n=== FINDINGS ({len(findings)}) ===")
    for f in findings[:15]:
        print(f"\n#{f.rank}  TipScore={f.tip_score:.3f}")
        print(f"  {f.plain_english}")
        print(f"  feature={f.feature} keyframe={f.keyframe} flagged={f.pitch_type_flagged} vs={list(f.vs_pitch_types)}")
        print(f"  effect_size={f.effect_size:+.3f} (|d|={f.effect_size_abs:.3f})")
        print(f"  consistency={f.consistency*100:.0f}% lead={f.lead_time_frames}f ({f.lead_time_ms:.0f}ms) detectable={f.batter_detectable}")
        print(f"  p_raw={f.p_value:.4f} p_bonf={f.p_value_bonferroni:.4f} n_flagged={f.sample_size}")

    print(f"\nnon-significant tested: {len(non_sig)}")
    print(f"\nfindings.json dump:")
    out_path = args.features.parent / "findings.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "meta": {k: (v if not isinstance(v, dict) else dict(v)) for k, v in meta.items()},
                "findings": [f.__dict__ for f in findings],
                "non_significant_count": len(non_sig),
            },
            fh, indent=2, default=str,
        )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
