"""Tests for tip_detector. Build a synthetic features DataFrame with a
known planted difference, then assert the detector ranks it #1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.keyframe_detector import Keyframes
from core.tip_detector import (
    Finding,
    _cohens_d,
    _consistency,
    _lead_time_weight,
    _split_feature,
    analyze,
)


def _make_features_df(seed: int = 0) -> tuple[pd.DataFrame, dict[int, Keyframes]]:
    """Build a synthetic 45-pitch features DataFrame with a planted tell:
    on SL, glove_height_KF_HAND_SEP is reliably ~1.5 SDs lower than on FF/CH.
    Other features are pure noise.
    """
    rng = np.random.default_rng(seed)
    n_per_type = 15
    pitch_types = ["FF"] * n_per_type + ["SL"] * n_per_type + ["CH"] * n_per_type
    pitch_ids = list(range(1, len(pitch_types) + 1))

    # Three irrelevant noise features:
    noise_a = rng.normal(0, 1, size=len(pitch_types))
    noise_b = rng.normal(5, 2, size=len(pitch_types))
    noise_c = rng.normal(-3, 0.5, size=len(pitch_types))

    # The planted tell:
    base_glove = rng.normal(0.3, 0.10, size=len(pitch_types))
    is_sl = np.array([pt == "SL" for pt in pitch_types])
    glove_height_sep = base_glove.copy()
    # SL glove sits 0.15 lower (= ~1.5 SDs given sd=0.10)
    glove_height_sep[is_sl] -= 0.15

    df = pd.DataFrame({
        "pitch_id": pitch_ids,
        "pitch_type": pitch_types,
        "low_confidence_flag": False,
        "glove_height_KF_HAND_SEP": glove_height_sep,
        "noise_feature_a_KF_SET": noise_a,
        "noise_feature_b_KF_PEAK_LIFT": noise_b,
        "noise_feature_c_KF_RELEASE": noise_c,
    })

    # Keyframes: pretend the delivery is 60 frames; KF_HAND_SEP at 30, KF_RELEASE at 50.
    kfs_by_pitch = {
        pid: Keyframes(KF_SET=5, KF_PEAK_LIFT=15, KF_HAND_SEP=30, KF_FOOT_PLANT=40, KF_RELEASE=50)
        for pid in pitch_ids
    }
    return df, kfs_by_pitch


def test_split_feature_basic():
    assert _split_feature("glove_height_KF_HAND_SEP") == ("glove_height", "KF_HAND_SEP")
    assert _split_feature("head_drop") == ("head_drop", "DERIVED")
    # Last occurrence of _KF_ wins even with KF in feature name (defensive):
    assert _split_feature("foo_KF_bar_KF_SET") == ("foo_KF_bar", "KF_SET")


def test_cohens_d_known_values():
    a = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])  # mean 0.5, var ~0.3
    b = np.array([2.0, 2.0, 2.0, 3.0, 3.0, 3.0])  # mean 2.5, var ~0.3
    d = _cohens_d(a, b)
    assert d < 0  # group A is lower
    assert -5.0 < d < -2.0  # large effect


def test_cohens_d_zero_variance():
    a = np.array([1.0, 1.0, 1.0])
    b = np.array([1.0, 1.0, 1.0])
    assert _cohens_d(a, b) == 0.0


def test_consistency_high_when_groups_diverge():
    group = np.array([0.0, 0.0, 0.1, 0.1, 0.2])
    others = np.array([1.0, 1.0, 1.1, 1.1, 1.2])
    c = _consistency(group, others)
    assert c == pytest.approx(1.0, abs=0.001)  # every group value below combined median


def test_consistency_around_50_when_groups_overlap():
    group = np.array([0.0, 1.0, 0.5, 0.5, 0.5])
    others = np.array([0.0, 1.0, 0.5, 0.5, 0.5])
    c = _consistency(group, others)
    assert 0.4 <= c <= 0.6


def test_lead_time_weight_monotonic():
    w0 = _lead_time_weight(0)
    w30 = _lead_time_weight(30)
    w60 = _lead_time_weight(60)
    assert w0 == pytest.approx(0.5)
    assert w0 < w30 < w60 < 1.0


def test_analyze_finds_planted_tell_first():
    df, kfs = _make_features_df(seed=42)
    findings, non_sig, meta = analyze(df, kfs, fps=30.0)
    assert meta["eligible_types"] == ["FF", "SL", "CH"]
    assert len(findings) > 0, "Should have found at least one tell"
    top = findings[0]
    assert top.feature == "glove_height"
    assert top.keyframe == "KF_HAND_SEP"
    assert top.pitch_type_flagged == "SL"
    assert top.rank == 1
    assert top.effect_size < 0  # SL is lower
    assert top.effect_size_abs > 1.0  # planted size was ~1.5
    assert top.p_value_bonferroni < 0.05
    assert top.sample_size == 15
    assert top.lead_time_frames == 20  # KF_RELEASE 50 - KF_HAND_SEP 30
    assert top.batter_detectable is True  # 20 > BATTER_DETECTABLE_LEAD_FRAMES (10)
    assert "SL" in top.plain_english
    assert "hand separation" in top.plain_english


def test_analyze_skips_pitch_types_below_min_threshold():
    df, kfs = _make_features_df(seed=42)
    # Drop SL down to 8 pitches (below MIN_PITCHES_PER_TYPE=12)
    sl_rows = df[df["pitch_type"] == "SL"].index
    df = df.drop(index=sl_rows[:7])  # leave 8 SL rows
    findings, non_sig, meta = analyze(df, kfs, fps=30.0)
    assert "SL" not in meta["eligible_types"]
    assert "SL" in meta["ineligible_types"]
    # No finding should flag SL since it's ineligible
    assert all(f.pitch_type_flagged != "SL" for f in findings)


def test_analyze_no_findings_when_all_noise():
    """With purely random features and no planted difference, almost
    nothing should clear Bonferroni-corrected p < 0.05."""
    rng = np.random.default_rng(123)
    n_per_type = 15
    df = pd.DataFrame({
        "pitch_id": list(range(1, 3 * n_per_type + 1)),
        "pitch_type": ["FF"] * n_per_type + ["SL"] * n_per_type + ["CH"] * n_per_type,
        "low_confidence_flag": False,
        "feature_a_KF_SET": rng.normal(0, 1, 3 * n_per_type),
        "feature_b_KF_HAND_SEP": rng.normal(0, 1, 3 * n_per_type),
        "feature_c_KF_RELEASE": rng.normal(0, 1, 3 * n_per_type),
    })
    kfs = {
        pid: Keyframes(KF_SET=5, KF_PEAK_LIFT=15, KF_HAND_SEP=30, KF_FOOT_PLANT=40, KF_RELEASE=50)
        for pid in df["pitch_id"]
    }
    findings, non_sig, _meta = analyze(df, kfs, fps=30.0)
    # With strict Bonferroni and 3 features * 3 pitch types = 9 tests, we expect 0 or
    # maybe 1 false positive in noisy data — but never more than a couple.
    assert len(findings) <= 1
    # And there should be plenty of non-significant rows logged for transparency.
    assert len(non_sig) >= 5


def test_analyze_excludes_low_confidence_by_default():
    df, kfs = _make_features_df(seed=42)
    # Flag all SL pitches as low confidence
    df.loc[df["pitch_type"] == "SL", "low_confidence_flag"] = True
    findings, _non_sig, meta = analyze(df, kfs, fps=30.0)
    # SL should now be ineligible (only ~0 pitches survive the filter)
    assert "SL" not in meta["eligible_types"]
    assert all(f.pitch_type_flagged != "SL" for f in findings)


def test_analyze_includes_low_confidence_when_asked():
    df, kfs = _make_features_df(seed=42)
    df.loc[df["pitch_type"] == "SL", "low_confidence_flag"] = True
    findings, _non_sig, meta = analyze(df, kfs, fps=30.0, include_low_confidence=True)
    assert "SL" in meta["eligible_types"]
