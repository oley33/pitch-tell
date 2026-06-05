from __future__ import annotations

from pathlib import Path

import pytest

from utils.label_loader import load_labels


def _write_csv(path: Path, header: str, rows: list[str]) -> Path:
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_load_minimal_valid_csv(tmp_path: Path):
    csv = _write_csv(
        tmp_path / "labels.csv",
        "pitch_id,start_frame,end_frame,pitch_type",
        ["1,0,30,FF", "2,40,70,SL"],
    )
    labels = load_labels(csv)
    assert len(labels) == 2
    assert labels[0].pitch_id == 1
    assert labels[0].pitch_type == "FF"
    assert labels[1].start_frame == 40


def test_optional_columns_round_trip(tmp_path: Path):
    csv = _write_csv(
        tmp_path / "labels.csv",
        "pitch_id,start_frame,end_frame,pitch_type,velocity,batter_hand",
        ["1,0,30,FF,95.2,R"],
    )
    labels = load_labels(csv)
    assert labels[0].velocity == pytest.approx(95.2)
    assert labels[0].batter_hand == "R"
    assert labels[0].inning is None


def test_missing_required_column_raises(tmp_path: Path):
    csv = _write_csv(
        tmp_path / "labels.csv",
        "pitch_id,start_frame,end_frame",
        ["1,0,30"],
    )
    with pytest.raises(ValueError, match="pitch_type"):
        load_labels(csv)


def test_duplicate_pitch_id_raises(tmp_path: Path):
    csv = _write_csv(
        tmp_path / "labels.csv",
        "pitch_id,start_frame,end_frame,pitch_type",
        ["1,0,30,FF", "1,40,70,SL"],
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_labels(csv)


def test_end_before_start_raises(tmp_path: Path):
    csv = _write_csv(
        tmp_path / "labels.csv",
        "pitch_id,start_frame,end_frame,pitch_type",
        ["1,50,30,FF"],
    )
    with pytest.raises(ValueError, match="end_frame"):
        load_labels(csv)


def test_frame_bounds_exceed_total_raises(tmp_path: Path):
    csv = _write_csv(
        tmp_path / "labels.csv",
        "pitch_id,start_frame,end_frame,pitch_type",
        ["1,0,500,FF"],
    )
    with pytest.raises(ValueError, match="exceed video length"):
        load_labels(csv, total_video_frames=100)


def test_missing_csv_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="not found"):
        load_labels(tmp_path / "nope.csv")
