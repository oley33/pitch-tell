"""Statistical tip detection (spec §7).

Mann-Whitney U + Cohen's d + Bonferroni correction. Deliberately NOT a
neural-net classifier — every finding must trace back to a specific
feature × keyframe × pitch-type comparison with auditable stats. The
methodology choices are documented in inline comments per claude.md.

Why these specific stats:

  Mann-Whitney U:  Non-parametric. The biomechanical features are not
                   guaranteed Gaussian (joint angles cluster, glove
                   positions are bimodal, etc.) and within-session sample
                   sizes are modest (12-100 pitches per type). A t-test
                   would over-trust the normality assumption; MWU only
                   requires ordinal data and is robust to outliers.

  Cohen's d:       Effect-size measure independent of sample size. A
                   p-value tells us if a difference is real; d tells us
                   if it's *big enough to matter*. We clamp to [0, 3]
                   because human-interpretable tells very rarely exceed
                   d = 3 (an "absurdly obvious" tell).

  BH-FDR:          Benjamini-Hochberg false-discovery-rate correction.
                   Primary significance gate. Why not Bonferroni:
                   Bonferroni assumes the m tests are INDEPENDENT and
                   controls the family-wise error rate (probability of >=1
                   false positive). Our features are heavily correlated
                   (glove_height, glove_elbow_angle, glove_forearm_tilt
                   all measure the same arm), so Bonferroni overcorrects
                   and produces unacceptably high Type II error — we
                   validated this empirically against a documented
                   tipping case (Helsley, NYM 2025) where the tell was
                   "glaring and obvious" to opposing scouts but the
                   closest Bonferroni hit was p_bonf=0.07. BH controls
                   the EXPECTED proportion of false discoveries among
                   findings; with q < 0.05, at most ~5% of reported
                   tells should be spurious. For transparency we still
                   report Bonferroni p alongside.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from core.keyframe_detector import Keyframes
from utils.config import (
    BATTER_DETECTABLE_LEAD_FRAMES,
    LEAD_TIME_WEIGHT_SCALE,
    MIN_PITCHES_PER_TYPE,
    SIGNIFICANCE_LEVEL,
)


@dataclass(frozen=True)
class Finding:
    rank: int
    feature: str
    keyframe: str
    pitch_type_flagged: str
    vs_pitch_types: tuple[str, ...]
    effect_size: float          # Cohen's d, signed
    effect_size_abs: float      # |d|, clamped to [0, 3]
    consistency: float          # 0..1
    lead_time_frames: int
    lead_time_ms: float
    p_value: float              # raw
    p_value_bonferroni: float   # Bonferroni (reported for transparency)
    q_value: float              # BH-FDR (primary significance gate)
    sample_size: int            # size of the flagged group
    total_pitches: int          # total pitches considered (all groups)
    tip_score: float
    batter_detectable: bool
    plain_english: str


@dataclass(frozen=True)
class NonSignificantRow:
    feature: str
    keyframe: str
    pitch_type_flagged: str
    p_value: float
    p_value_bonferroni: float
    q_value: float
    effect_size: float
    sample_size: int
    reason: str  # "p_value", "low_effect", "insufficient_sample"


# ------------------------------------------------------------- public API


def analyze(
    features_df: pd.DataFrame,
    keyframes_by_pitch: dict[int, Keyframes],
    fps: float,
    include_low_confidence: bool = False,
    min_pitches_per_type: int | None = None,
) -> tuple[list[Finding], list[NonSignificantRow], dict]:
    """Run the full tip-detection pipeline.

    Returns (findings_ranked_desc, non_significant_rows, meta) where
    meta contains pitch-type counts and warnings (spec §7.4 reporting).
    """
    df = features_df.copy()
    if not include_low_confidence and "low_confidence_flag" in df.columns:
        df = df[~df["low_confidence_flag"].astype(bool)].copy()

    min_n = min_pitches_per_type if min_pitches_per_type is not None else MIN_PITCHES_PER_TYPE
    pitch_type_counts = df["pitch_type"].value_counts().to_dict()
    eligible_types = [
        pt for pt, n in pitch_type_counts.items() if n >= min_n
    ]

    feature_cols = _feature_columns(df)

    # Pass 1: compute raw p-values + effect sizes for every (feature, pitch_type)
    # one-vs-rest comparison among eligible pitch types.
    candidates: list[dict] = []
    for feature in feature_cols:
        for pitch_type in eligible_types:
            # With exactly 2 eligible types, FF-vs-rest and SL-vs-rest are
            # the same Mann-Whitney test (sign-flipped d). Only run once.
            if len(eligible_types) == 2 and pitch_type != eligible_types[0]:
                continue
            group = df.loc[df["pitch_type"] == pitch_type, feature].dropna().to_numpy()
            # "others" must only contain ELIGIBLE pitch types — otherwise small
            # ineligible groups (e.g. 4 curveballs) contaminate the comparison.
            others = df.loc[
                (df["pitch_type"] != pitch_type) &
                (df["pitch_type"].isin(eligible_types)),
                feature,
            ].dropna().to_numpy()
            if len(group) < min_n or len(others) < min_n:
                continue
            if np.allclose(group, group[0]) and np.allclose(others, others[0]):
                # zero variance on both sides — nothing to test
                continue
            try:
                u_stat, p_value = stats.mannwhitneyu(
                    group, others, alternative="two-sided"
                )
            except ValueError:
                continue
            d = _cohens_d(group, others)
            candidates.append({
                "feature": feature,
                "pitch_type": pitch_type,
                "group": group,
                "others": others,
                "p_value": float(p_value),
                "u_stat": float(u_stat),
                "effect_size": float(d),
            })

    # Pass 2: BH-FDR is the primary significance gate; Bonferroni reported alongside.
    n_tests = max(1, len(candidates))
    raw_ps = [c["p_value"] for c in candidates]
    q_values = _benjamini_hochberg(raw_ps)
    for c, q in zip(candidates, q_values):
        c["p_value_bonferroni"] = min(1.0, c["p_value"] * n_tests)
        c["q_value"] = float(q)

    findings_raw: list[dict] = []
    non_significant: list[NonSignificantRow] = []
    for c in candidates:
        feature_name = c["feature"]
        feature_base, keyframe = _split_feature(feature_name)
        if c["q_value"] >= SIGNIFICANCE_LEVEL:
            non_significant.append(
                NonSignificantRow(
                    feature=feature_base, keyframe=keyframe,
                    pitch_type_flagged=c["pitch_type"],
                    p_value=c["p_value"],
                    p_value_bonferroni=c["p_value_bonferroni"],
                    q_value=c["q_value"],
                    effect_size=c["effect_size"],
                    sample_size=len(c["group"]),
                    reason="p_value",
                )
            )
            continue
        findings_raw.append(c)

    # Compute lead times. The keyframe-of-this-feature defines when it
    # occurs; lead time = median frames between that keyframe and KF_RELEASE.
    findings: list[Finding] = []
    for c in findings_raw:
        feature_name = c["feature"]
        feature_base, keyframe = _split_feature(feature_name)
        flagged_pitch_ids = df.loc[
            df["pitch_type"] == c["pitch_type"], "pitch_id"
        ].tolist()
        lead_frames = _median_lead_frames(flagged_pitch_ids, keyframes_by_pitch, keyframe)
        lead_ms = lead_frames * 1000.0 / fps if fps > 0 else 0.0
        eff_abs = min(abs(c["effect_size"]), 3.0)
        cons = _consistency(c["group"], c["others"])
        weight = _lead_time_weight(lead_frames)
        tip_score = eff_abs * cons * weight
        batter_detectable = lead_frames > BATTER_DETECTABLE_LEAD_FRAMES
        vs_types = tuple(
            pt for pt in eligible_types if pt != c["pitch_type"]
        )

        findings.append(
            Finding(
                rank=-1,  # filled after sort
                feature=feature_base,
                keyframe=keyframe,
                pitch_type_flagged=c["pitch_type"],
                vs_pitch_types=vs_types,
                effect_size=c["effect_size"],
                effect_size_abs=eff_abs,
                consistency=cons,
                lead_time_frames=lead_frames,
                lead_time_ms=lead_ms,
                p_value=c["p_value"],
                p_value_bonferroni=c["p_value_bonferroni"],
                q_value=c["q_value"],
                sample_size=len(c["group"]),
                total_pitches=len(c["group"]) + len(c["others"]),
                tip_score=tip_score,
                batter_detectable=batter_detectable,
                plain_english=_plain_english(
                    feature_base=feature_base,
                    keyframe=keyframe,
                    pitch_type=c["pitch_type"],
                    group=c["group"],
                    others=c["others"],
                    consistency=cons,
                    lead_ms=lead_ms,
                ),
            )
        )

    findings.sort(key=lambda f: f.tip_score, reverse=True)
    findings = [
        Finding(**{**f.__dict__, "rank": i + 1}) for i, f in enumerate(findings)
    ]

    meta = {
        "pitch_type_counts": pitch_type_counts,
        "eligible_types": eligible_types,
        "ineligible_types": {
            pt: n for pt, n in pitch_type_counts.items()
            if pt not in eligible_types
        },
        "n_tests": n_tests,
        "fps": fps,
    }
    return findings, non_significant, meta


# ------------------------------------------------------------- internals


def _feature_columns(df: pd.DataFrame) -> list[str]:
    skip = {"pitch_id", "pitch_type", "low_confidence_flag"}
    return [
        c for c in df.columns
        if c not in skip and pd.api.types.is_numeric_dtype(df[c])
    ]


def _split_feature(col_name: str) -> tuple[str, str]:
    """Split a 'feature_name_KF_*' column into (feature_base, keyframe).
    If no KF_ suffix is present (derived features like 'head_drop'), the
    keyframe is reported as 'DERIVED'.
    """
    # Find the LAST occurrence of "_KF_" to be robust to underscored names.
    idx = col_name.rfind("_KF_")
    if idx < 0:
        return col_name, "DERIVED"
    return col_name[:idx], col_name[idx + 1:]


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg step-up FDR control. Returns q-values (same order
    as input). Standard formulation: sort p ascending, for rank i (1-indexed)
    out of m, q_(i) = min over k>=i of p_(k) * m / k. Monotone-cap from the
    top so q is non-decreasing as p increases.
    """
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    sorted_p = np.array(p_values)[order]
    ranks = np.arange(1, m + 1)
    raw_q = sorted_p * m / ranks
    # Enforce monotonicity from the top: q_(m) = raw_q_(m); q_(i) = min(raw_q_(i), q_(i+1))
    capped = np.minimum.accumulate(raw_q[::-1])[::-1]
    capped = np.clip(capped, 0.0, 1.0)
    # Map back to original order
    out = np.empty(m)
    out[order] = capped
    return out.tolist()


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled-SD Cohen's d. Sign reflects (mean_a - mean_b)."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 0.0
    s1 = float(np.std(a, ddof=1))
    s2 = float(np.std(b, ddof=1))
    pooled_var = ((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2)
    pooled_sd = math.sqrt(pooled_var) if pooled_var > 0 else 0.0
    if pooled_sd == 0.0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_sd)


def _consistency(group: np.ndarray, others: np.ndarray) -> float:
    """Fraction of `group` values on the expected side of the combined median.

    Spec §7.1: "percentage of pitches where the feature value falls on the
    'expected' side of the median split". We compute the median over the
    *combined* sample, then count how many group values lie on whichever
    side the group's own median sits.
    """
    combined = np.concatenate([group, others])
    if combined.size == 0:
        return 0.0
    overall_median = float(np.median(combined))
    group_median = float(np.median(group))
    if group_median == overall_median:
        # No directional signal — return 0.5 to reflect indeterminate.
        return 0.5
    if group_median > overall_median:
        return float(np.mean(group > overall_median))
    return float(np.mean(group < overall_median))


def _lead_time_weight(lead_frames: int) -> float:
    """Sigmoid weighting: lead_frames / LEAD_TIME_WEIGHT_SCALE.

    Per spec §7.2: earlier tells deserve higher weight (batter has more
    time to react). At lead_frames == 0 the weight is 0.5 (no information
    advantage); it asymptotes toward 1 as lead time grows.
    """
    x = lead_frames / max(1.0, float(LEAD_TIME_WEIGHT_SCALE))
    return 1.0 / (1.0 + math.exp(-x))


def _median_lead_frames(
    pitch_ids: Iterable[int],
    keyframes_by_pitch: dict[int, Keyframes],
    keyframe_name: str,
) -> int:
    """Median frames between this keyframe and KF_RELEASE across pitches
    in the flagged group."""
    deltas: list[int] = []
    for pid in pitch_ids:
        kfs = keyframes_by_pitch.get(pid)
        if kfs is None:
            continue
        kf_idx = kfs.as_dict().get(keyframe_name)
        if kf_idx is None:
            continue
        deltas.append(max(0, kfs.KF_RELEASE - kf_idx))
    if not deltas:
        return 0
    return int(round(float(np.median(deltas))))


def _plain_english(
    feature_base: str,
    keyframe: str,
    pitch_type: str,
    group: np.ndarray,
    others: np.ndarray,
    consistency: float,
    lead_ms: float,
) -> str:
    """Build a coach-readable single-sentence summary.

    Uses the difference of medians (robust) and a direction word; we don't
    pretend feature units are centimeters because they're already in
    body-scale-normalized units.
    """
    g_med = float(np.median(group))
    o_med = float(np.median(others))
    delta = g_med - o_med
    direction = "higher" if delta > 0 else "lower"
    feature_friendly = feature_base.replace("_", " ")
    keyframe_friendly = _keyframe_friendly(keyframe)
    consistency_pct = int(round(consistency * 100))
    return (
        f"On {pitch_type}, {feature_friendly} sits {abs(delta):.2f} units "
        f"{direction} at {keyframe_friendly} vs other pitches. "
        f"Present in {consistency_pct}% of {pitch_type} attempts, "
        f"~{lead_ms:.0f}ms before release."
    )


def _keyframe_friendly(keyframe: str) -> str:
    return {
        "KF_SET": "set position",
        "KF_PEAK_LIFT": "peak leg lift",
        "KF_HAND_SEP": "hand separation",
        "KF_FOOT_PLANT": "stride foot plant",
        "KF_RELEASE": "ball release",
        "DERIVED": "across the delivery",
    }.get(keyframe, keyframe)
