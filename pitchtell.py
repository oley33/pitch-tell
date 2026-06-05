"""PitchTell — CLI entrypoint (spec §4.3).

Wires Modules 1-6 into one command:
  python pitchtell.py --video game.mp4 --labels labels.csv --pitcher "Name" --output ./reports/
  python pitchtell.py --clips ./pitch_clips/ --labels labels.csv --pitcher "Name" --output ./reports/
"""

from __future__ import annotations

import sys
from pathlib import Path

import click
import pandas as pd
from tqdm import tqdm

from core.feature_extractor import build_feature_dataframe
from core.keyframe_detector import detect_keyframes
from core.normalizer import session_shoulder_width_variance
from core.pose_estimator import PoseEstimator
from core.tip_detector import analyze
from core.video_processor import VideoProcessor, from_clips_directory
from reporting.report_generator import generate_report
from reporting.video_annotator import export_for_top_findings
from utils.clip_filter import filter_quality
from utils.handedness import detect_handedness
from utils.label_loader import load_labels
from utils.logger import get_logger


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--video", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Single video containing multiple pitches (use with --labels).")
@click.option("--clips", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Directory of per-pitch MP4s named '{pitch_id}.mp4'.")
@click.option("--labels", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Pitch label CSV (spec §4.2).")
@click.option("--pitcher", required=True, help="Pitcher name for the report header.")
@click.option("--output", required=True, type=click.Path(path_type=Path),
              help="Output directory for reports + plots + annotated MP4s.")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=Path("cache"),
              show_default=True, help="Pose-cache directory (re-used across runs).")
@click.option("--model-complexity", type=click.IntRange(0, 2), default=2, show_default=True,
              help="MediaPipe model: 0=lite (fast), 1=full, 2=heavy (spec default).")
@click.option("--no-cache", is_flag=True, help="Force pose re-extraction; ignore cached poses.")
@click.option("--no-annotated-video", is_flag=True,
              help="Skip annotated MP4 export (faster).")
@click.option("--include-low-confidence", is_flag=True,
              help="Include pitches flagged low-confidence in the stats. Recommended for "
                   "broadcast footage where the current flag rule overfires.")
@click.option("--min-pitches-per-type", type=int, default=None,
              help="Override the minimum pitches per type required for stats (spec §7.4).")
@click.option("--verbose", "-v", is_flag=True, help="Enable DEBUG-level logging.")
def main(
    video: Path | None,
    clips: Path | None,
    labels: Path,
    pitcher: str,
    output: Path,
    cache_dir: Path,
    model_complexity: int,
    no_cache: bool,
    no_annotated_video: bool,
    include_low_confidence: bool,
    min_pitches_per_type: int | None,
    verbose: bool,
) -> None:
    if (video is None) == (clips is None):
        raise click.UsageError("Exactly one of --video or --clips must be provided.")

    log = get_logger("pitchtell", verbose=verbose)
    output.mkdir(parents=True, exist_ok=True)

    # 1. Labels
    labels_list = load_labels(labels)
    log.info("loaded %d pitch labels", len(labels_list))

    # 2. Video processors per pitch
    if clips is not None:
        vps = from_clips_directory(clips, labels_list)
        log.info("clips mode: %d per-pitch files", len(vps))
    else:
        single = VideoProcessor(video)
        # In single-video mode, every label points at the same VideoProcessor.
        # iter_clip(label) handles the start_frame/end_frame slicing.
        vps = {lab.pitch_id: single for lab in labels_list}
        log.info("single-video mode: %d pitches inside %s", len(labels_list), video)

    fps = vps[labels_list[0].pitch_id].metadata().fps
    log.info("source fps: %.2f", fps)

    # 3. Pose extraction (cached)
    estimator = PoseEstimator(
        cache_dir=cache_dir,
        model_complexity=model_complexity,
        use_cache=not no_cache,
        verbose=verbose,
    )
    sequences = []
    for lab in tqdm(labels_list, desc="pose", unit="pitch"):
        seq = estimator.estimate_pitch(vps[lab.pitch_id], lab)
        sequences.append(seq)
    sequences_by_id = {seq.pitch_id: seq for seq in sequences}

    # 4. Handedness + keyframes
    handedness = detect_handedness(sequences)
    log.info("detected handedness: %s", handedness)
    kfs_by_pitch: dict[int, "object"] = {}
    for seq in sequences:
        try:
            kfs_by_pitch[seq.pitch_id] = detect_keyframes(seq, handedness)
        except ValueError as exc:
            log.warning("keyframes failed for pitch %d: %s", seq.pitch_id, exc)

    shoulder_cv = session_shoulder_width_variance(sequences, kfs_by_pitch)
    log.info("shoulder-width CV: %.3f", shoulder_cv)

    # 4b. Quality filter: drop pitches with overlong clips or dead pose at KF_SET.
    # These are usually broadcast clips that start with a scoreboard/promo;
    # leaving them in would inflate apparent effect sizes with all-zero landmarks.
    dropped_ids, drop_reasons = filter_quality(sequences, kfs_by_pitch)
    if dropped_ids:
        log.info("quality filter: dropping %d/%d pitches (overlong clip or dead KF_SET pose)",
                 len(dropped_ids), len(sequences))
        for r in drop_reasons[:5]:
            log.debug("  pitch %d: %s — %s", r["pitch_id"], r["reason"], r["detail"])
    sequences = [s for s in sequences if s.pitch_id not in dropped_ids]
    sequences_by_id = {s.pitch_id: s for s in sequences}
    kfs_by_pitch = {pid: k for pid, k in kfs_by_pitch.items() if pid not in dropped_ids}
    # Persist drop reasons alongside the per-pitch quality report.
    if drop_reasons:
        pd.DataFrame(drop_reasons).to_csv(output / "dropped_pitches.csv", index=False)

    # 5. Features + quality report
    features_df = build_feature_dataframe(
        sequences, kfs_by_pitch, handedness,
        output_csv=output / "features.csv",
    )
    quality_rows = estimator.quality_summary(sequences)
    quality_df = pd.DataFrame([r.__dict__ for r in quality_rows])
    quality_df.to_csv(output / "quality_report.csv", index=False)
    log.info("features: %d rows x %d cols (NaN=%d) | low_conf=%d/%d",
             features_df.shape[0], features_df.shape[1],
             int(features_df.isna().sum().sum()),
             int(quality_df["low_confidence_flag"].sum()), len(quality_df))

    # 6. Stats
    findings, non_sig, meta = analyze(
        features_df, kfs_by_pitch, fps=fps,
        include_low_confidence=include_low_confidence,
        min_pitches_per_type=min_pitches_per_type,
    )
    log.info("findings (q<0.05): %d  |  non-significant: %d", len(findings), len(non_sig))

    # 7. Report
    html = generate_report(
        pitcher_name=pitcher,
        findings=findings, non_significant=non_sig, meta=meta,
        features_df=features_df, quality_df=quality_df,
        output_dir=output, handedness=handedness, fps=fps,
        shoulder_width_cv=shoulder_cv, model_complexity=model_complexity,
    )
    log.info("wrote %s", html)

    # 8. Annotated comparison videos (top 3 findings)
    if not no_annotated_video and findings:
        ann_dir = output / "annotated"
        written = export_for_top_findings(
            findings, features_df, vps, sequences_by_id, kfs_by_pitch,
            handedness, ann_dir, top_n=3,
        )
        log.info("wrote %d annotated comparison MP4(s) to %s", len(written), ann_dir)
    elif not no_annotated_video:
        log.info("no significant findings — skipping annotated video export")

    click.echo("")
    click.echo(f"Report : {html}")
    click.echo(f"        {html.with_suffix('.md')}")
    click.echo(f"        {html.parent / 'findings.json'}")


if __name__ == "__main__":
    main()
