"""Assemble HTML + MD + JSON report from pipeline outputs (spec §8)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from core.tip_detector import Finding, NonSignificantRow
from reporting.visualizer import (
    box_plot_by_pitch_type,
    correlation_heatmap,
    near_miss_bar_chart,
    scatter_plot,
    tipscore_bar_chart,
)
from utils.config import (
    MIN_PITCHES_PER_TYPE,
    SHOULDER_WIDTH_VARIANCE_FLAG,
    SIGNIFICANCE_LEVEL,
)


TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _effect_size_label(d: float) -> str:
    a = abs(d)
    if a < 0.2:
        return "negligible"
    if a < 0.5:
        return "small"
    if a < 0.8:
        return "medium"
    return "large"


def _executive_summary(
    findings: list[Finding],
    suggestive: list[NonSignificantRow],
    total_pitches: int,
    eligible_types: list[str],
) -> str:
    if findings:
        top = findings[0]
        n = len(findings)
        s = (
            f"Found {n} statistically significant tell{'s' if n != 1 else ''} "
            f"across {total_pitches} pitches in eligible types ({', '.join(eligible_types)}). "
            f"Top finding: {top.plain_english}"
        )
        if top.batter_detectable:
            s += " This tell occurs early enough in the delivery to potentially be exploitable by a batter."
        return s
    if suggestive:
        top = suggestive[0]
        return (
            f"No tells cleared the q<{SIGNIFICANCE_LEVEL} significance threshold across "
            f"{total_pitches} pitches. The closest pattern was "
            f"{top.feature.replace('_', ' ')} at {top.keyframe} for {top.pitch_type_flagged} "
            f"(d={top.effect_size:+.2f}, q={top.q_value:.3f}). "
            f"This is suggestive but unconfirmed — see the suggestive-patterns table for details."
        )
    return (
        f"No statistical comparisons cleared significance, and no suggestive patterns "
        f"emerged from {total_pitches} pitches. Either the pitcher is mechanically "
        f"consistent across pitch types, or the dataset is too small / too noisy to "
        f"surface tells."
    )


def generate_report(
    pitcher_name: str,
    findings: list[Finding],
    non_significant: list[NonSignificantRow],
    meta: dict[str, Any],
    features_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    output_dir: Path,
    handedness: str = "?",
    fps: float = 30.0,
    shoulder_width_cv: float = 0.0,
    model_complexity: int = 2,
) -> Path:
    """Write report.html, report.md, findings.json + plot PNGs into output_dir.
    Returns the path to the HTML report.
    """
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Per-finding plots (box + scatter).
    findings_with_plots: list[dict] = []
    for f in findings:
        col = f"{f.feature}_{f.keyframe}" if f.keyframe != "DERIVED" else f.feature
        box_p = plots_dir / f"finding_{f.rank}_{f.feature}_{f.keyframe}_box.png"
        sc_p = plots_dir / f"finding_{f.rank}_{f.feature}_{f.keyframe}_scatter.png"
        box_plot_by_pitch_type(features_df, col, box_p, title=f"#{f.rank}: {f.feature} @ {f.keyframe}")
        scatter_plot(features_df, col, sc_p)
        fdict = asdict(f)
        fdict["plots"] = [
            f"plots/{box_p.name}",
            f"plots/{sc_p.name}",
        ]
        findings_with_plots.append(fdict)

    # Suggestive (q in [SIGNIFICANCE_LEVEL, 0.20)) — borderline patterns.
    suggestive = sorted(
        [r for r in non_significant if SIGNIFICANCE_LEVEL <= r.q_value < 0.20],
        key=lambda r: r.q_value,
    )

    correlation_path = plots_dir / "correlation_heatmap.png"
    correlation_heatmap(features_df, correlation_path)

    near_miss_path = plots_dir / "near_misses.png"
    if not findings:
        near_miss_bar_chart(non_significant, near_miss_path)

    tipscore_path = plots_dir / "tipscore_bar.png"
    if findings:
        tipscore_bar_chart(findings, tipscore_path)

    pitch_type_counts = meta.get("pitch_type_counts", {})
    eligible_types = meta.get("eligible_types", [])

    if quality_df is not None and len(quality_df) > 0:
        mean_visibility = float(quality_df["mean_visibility"].mean())
        low_confidence_count = int(quality_df["low_confidence_flag"].sum())
        flag_reasons = quality_df["flag_reason"].dropna().value_counts()
        most_common_flag_reason = (
            flag_reasons.index[0] if len(flag_reasons) > 0 else None
        )
    else:
        mean_visibility = 0.0
        low_confidence_count = 0
        most_common_flag_reason = None

    high_confidence_pct = 100.0 * (
        (len(features_df) - low_confidence_count) / max(1, len(features_df))
    )

    context = {
        "pitcher": pitcher_name,
        "analysis_date": date.today().isoformat(),
        "total_pitches": int(len(features_df)),
        "pitch_type_counts": pitch_type_counts,
        "eligible_types": eligible_types,
        "min_pitches_per_type": MIN_PITCHES_PER_TYPE,
        "handedness": handedness,
        "fps": fps,
        "high_confidence_pct": high_confidence_pct,
        "mean_visibility": mean_visibility,
        "low_confidence_count": low_confidence_count,
        "shoulder_width_cv": shoulder_width_cv,
        "shoulder_width_threshold": SHOULDER_WIDTH_VARIANCE_FLAG,
        "camera_zoom_warning": shoulder_width_cv > SHOULDER_WIDTH_VARIANCE_FLAG,
        "most_common_flag_reason": most_common_flag_reason,
        "significance_level": SIGNIFICANCE_LEVEL,
        "executive_summary": _executive_summary(
            findings, suggestive, len(features_df), eligible_types,
        ),
        "findings": findings_with_plots,
        "non_significant": [asdict(r) for r in non_significant],
        "suggestive": [asdict(r) for r in suggestive],
        "correlation_plot": f"plots/{correlation_path.name}",
        "near_miss_plot": f"plots/{near_miss_path.name}" if not findings else None,
        "tipscore_plot": f"plots/{tipscore_path.name}" if findings else None,
        "model_complexity": model_complexity,
        "effect_size_label": _effect_size_label,
    }

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html"]),
    )

    html = env.get_template("report.html.j2").render(**context)
    md = env.get_template("report.md.j2").render(**context)

    html_path = output_dir / "report.html"
    md_path = output_dir / "report.md"
    html_path.write_text(html, encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")

    # findings.json: drop the `plots` key (it's an HTML-specific addition).
    json_findings = [
        {k: v for k, v in fd.items() if k != "plots"}
        for fd in findings_with_plots
    ]
    (output_dir / "findings.json").write_text(
        json.dumps(
            {
                "pitcher": pitcher_name,
                "analysis_date": context["analysis_date"],
                "total_pitches": context["total_pitches"],
                "pitch_type_counts": pitch_type_counts,
                "eligible_types": eligible_types,
                "model_complexity": model_complexity,
                "shoulder_width_cv": shoulder_width_cv,
                "findings": json_findings,
                "suggestive": [asdict(r) for r in suggestive],
                "non_significant_count": len(non_significant),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return html_path
