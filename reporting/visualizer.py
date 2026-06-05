"""Plot generators for the PitchTell report (spec §8.2).

Each function takes a DataFrame (or related artifact) and an output path,
writes a PNG, and returns the path. Plots use matplotlib + seaborn defaults
with a fixed style for consistency across runs.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display required

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from core.tip_detector import Finding

sns.set_theme(style="whitegrid", context="talk")


def _safe_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def box_plot_by_pitch_type(
    features_df: pd.DataFrame, feature_col: str, out_path: Path, title: str | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    if feature_col not in features_df.columns:
        ax.set_title(f"(feature {feature_col!r} not in features.csv)")
    else:
        sns.boxplot(
            data=features_df, x="pitch_type", y=feature_col, ax=ax,
            order=sorted(features_df["pitch_type"].unique()),
        )
        sns.stripplot(
            data=features_df, x="pitch_type", y=feature_col, ax=ax,
            order=sorted(features_df["pitch_type"].unique()),
            color="black", alpha=0.4, size=3,
        )
        ax.set_title(title or feature_col.replace("_", " "))
        ax.set_xlabel("pitch type")
        ax.set_ylabel(feature_col.replace("_", " "))
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def scatter_plot(
    features_df: pd.DataFrame, feature_col: str, out_path: Path, title: str | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    if feature_col not in features_df.columns:
        ax.set_title(f"(feature {feature_col!r} not in features.csv)")
    else:
        for pt, grp in features_df.groupby("pitch_type"):
            ax.scatter(grp["pitch_id"], grp[feature_col], label=pt, alpha=0.7)
            med = grp[feature_col].median()
            ax.axhline(med, linestyle="--", alpha=0.3)
        ax.set_xlabel("pitch_id (chronological)")
        ax.set_ylabel(feature_col.replace("_", " "))
        ax.set_title(title or f"per-pitch {feature_col}")
        ax.legend(title="pitch type")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def correlation_heatmap(features_df: pd.DataFrame, out_path: Path) -> Path:
    """Show pairwise correlations of numeric features. Helps the reader
    understand which findings are redundant (highly correlated features
    measure the same physical attribute)."""
    numeric_cols = [
        c for c in features_df.columns
        if pd.api.types.is_numeric_dtype(features_df[c]) and c not in {"pitch_id"}
    ]
    if not numeric_cols:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "no numeric features", ha="center", va="center")
        fig.savefig(out_path, dpi=110); plt.close(fig)
        return out_path
    corr = features_df[numeric_cols].corr().fillna(0.0)
    fig, ax = plt.subplots(figsize=(max(8, 0.4 * len(numeric_cols)),
                                    max(8, 0.4 * len(numeric_cols))))
    sns.heatmap(corr, vmin=-1, vmax=1, cmap="RdBu_r", center=0,
                cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title("Feature correlation matrix")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def tipscore_bar_chart(findings: list[Finding], out_path: Path, top_n: int = 10) -> Path:
    fig, ax = plt.subplots(figsize=(10, max(4, 0.5 * top_n)))
    if not findings:
        ax.text(0.5, 0.5, "no significant findings", ha="center", va="center",
                transform=ax.transAxes)
        ax.axis("off")
    else:
        top = findings[:top_n]
        labels = [
            f"#{f.rank} {f.feature}@{f.keyframe} ({f.pitch_type_flagged})"
            for f in top
        ]
        scores = [f.tip_score for f in top]
        ax.barh(range(len(top)), scores, color="steelblue")
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("TipScore")
        ax.set_title(f"Top {len(top)} findings by TipScore")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def near_miss_bar_chart(
    non_sig_rows: list, out_path: Path, top_n: int = 10,
) -> Path:
    """For reports with no significant findings, surface the closest misses
    (sorted by q-value ascending). Helps coaches see suggestive patterns."""
    fig, ax = plt.subplots(figsize=(10, max(4, 0.5 * top_n)))
    rows = sorted(non_sig_rows, key=lambda r: r.q_value)[:top_n]
    if not rows:
        ax.text(0.5, 0.5, "no tests run", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
    else:
        labels = [
            f"{r.feature}@{r.keyframe} ({r.pitch_type_flagged})"
            for r in rows
        ]
        qs = [r.q_value for r in rows]
        colors = ["tomato" if q < 0.10 else "lightgrey" for q in qs]
        ax.barh(range(len(rows)), qs, color=colors)
        ax.axvline(0.05, color="black", linestyle="--", alpha=0.6, label="q=0.05 (significant)")
        ax.axvline(0.10, color="grey", linestyle=":", alpha=0.6, label="q=0.10 (suggestive)")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("BH-FDR q-value (lower = stronger evidence)")
        ax.set_title("Top non-significant findings (suggestive but unconfirmed)")
        ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
