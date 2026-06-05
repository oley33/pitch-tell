"""End-to-end report rendering: features.csv + cached poses -> HTML/MD/JSON report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from core.keyframe_detector import detect_keyframes
from core.normalizer import session_shoulder_width_variance
from core.pose_estimator import PoseEstimator
from core.tip_detector import analyze
from core.video_processor import from_clips_directory
from reporting.report_generator import generate_report
from utils.handedness import detect_handedness
from utils.label_loader import load_labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--pitcher", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--model-complexity", type=int, default=2)
    ap.add_argument("--include-low-confidence", action="store_true")
    ap.add_argument("--min-pitches-per-type", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    labels = load_labels(args.labels)
    vps = from_clips_directory(args.clips, labels)
    est = PoseEstimator(cache_dir=args.cache, model_complexity=args.model_complexity, verbose=False)
    seqs = [est.estimate_pitch(vps[lab.pitch_id], lab) for lab in labels]
    hand = detect_handedness(seqs)
    fps = vps[labels[0].pitch_id].metadata().fps
    kfs = {seq.pitch_id: detect_keyframes(seq, hand) for seq in seqs}
    cv = session_shoulder_width_variance(seqs, kfs)

    findings, non_sig, meta = analyze(
        df, kfs, fps=fps,
        include_low_confidence=args.include_low_confidence,
        min_pitches_per_type=args.min_pitches_per_type,
    )

    quality_csv = args.features.parent / "quality_report.csv"
    quality_df = pd.read_csv(quality_csv) if quality_csv.exists() else pd.DataFrame()

    html_path = generate_report(
        pitcher_name=args.pitcher,
        findings=findings,
        non_significant=non_sig,
        meta=meta,
        features_df=df,
        quality_df=quality_df,
        output_dir=args.output,
        handedness=hand,
        fps=fps,
        shoulder_width_cv=cv,
        model_complexity=args.model_complexity,
    )
    print(f"wrote {html_path}")
    print(f"      {html_path.with_suffix('.md')}")
    print(f"      {html_path.parent / 'findings.json'}")
    print(f"      {html_path.parent / 'plots'}/ ({len(list((html_path.parent / 'plots').glob('*.png')))} PNGs)")


if __name__ == "__main__":
    main()
