"""Pitch label CSV ingestion + validation (spec §4.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from utils.config import OPTIONAL_LABEL_COLUMNS, REQUIRED_LABEL_COLUMNS


@dataclass(frozen=True)
class PitchLabel:
    pitch_id: int
    start_frame: int
    end_frame: int
    pitch_type: str
    pitch_result: str | None = None
    velocity: float | None = None
    inning: int | None = None
    batter_hand: str | None = None


def load_labels(csv_path: Path, total_video_frames: int | None = None) -> list[PitchLabel]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise ValueError(f"Pitch label CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_LABEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Pitch label CSV {csv_path} missing required columns: {missing}"
        )

    if df["pitch_id"].duplicated().any():
        dupes = df.loc[df["pitch_id"].duplicated(), "pitch_id"].tolist()
        raise ValueError(f"Duplicate pitch_id values in {csv_path}: {dupes}")

    if (df["end_frame"] <= df["start_frame"]).any():
        bad = df.loc[df["end_frame"] <= df["start_frame"], "pitch_id"].tolist()
        raise ValueError(
            f"end_frame must be > start_frame; offending pitch_ids: {bad}"
        )

    if total_video_frames is not None:
        out_of_range = df.loc[
            (df["start_frame"] < 0) | (df["end_frame"] > total_video_frames),
            "pitch_id",
        ].tolist()
        if out_of_range:
            raise ValueError(
                f"Frame bounds exceed video length ({total_video_frames}); "
                f"offending pitch_ids: {out_of_range}"
            )

    labels: list[PitchLabel] = []
    for row in df.itertuples(index=False):
        row_dict = row._asdict()
        labels.append(
            PitchLabel(
                pitch_id=int(row_dict["pitch_id"]),
                start_frame=int(row_dict["start_frame"]),
                end_frame=int(row_dict["end_frame"]),
                pitch_type=str(row_dict["pitch_type"]),
                pitch_result=_opt_str(row_dict.get("pitch_result")),
                velocity=_opt_float(row_dict.get("velocity")),
                inning=_opt_int(row_dict.get("inning")),
                batter_hand=_opt_str(row_dict.get("batter_hand")),
            )
        )
    return labels


def _opt_str(v) -> str | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return str(v)


def _opt_float(v) -> float | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return float(v)


def _opt_int(v) -> int | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return int(v)
