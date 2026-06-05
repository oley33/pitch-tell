from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.video_processor import VideoProcessor, from_clips_directory
from utils.label_loader import PitchLabel


def test_metadata_reports_expected_shape(synthetic_video: Path):
    vp = VideoProcessor(synthetic_video)
    md = vp.metadata()
    assert md.width == 320
    assert md.height == 240
    assert md.fps == pytest.approx(30.0, rel=1e-3)
    assert md.frame_count == 60
    assert len(md.sha1) == 40


def test_sha1_is_stable(synthetic_video: Path):
    a = VideoProcessor(synthetic_video).metadata().sha1
    b = VideoProcessor(synthetic_video).metadata().sha1
    assert a == b


def test_iter_frames_yields_requested_range(synthetic_video: Path):
    vp = VideoProcessor(synthetic_video)
    frames = list(vp.iter_frames(0, 30))
    assert len(frames) == 30
    indices = [i for i, _ in frames]
    assert indices == list(range(30))
    for _, frame in frames:
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (240, 320, 3)


def test_iter_clip_uses_label_bounds(synthetic_video: Path):
    vp = VideoProcessor(synthetic_video)
    label = PitchLabel(pitch_id=1, start_frame=10, end_frame=20, pitch_type="FF")
    frames = list(vp.iter_clip(label))
    assert len(frames) == 10
    assert frames[0][0] == 10
    assert frames[-1][0] == 19


def test_missing_video_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        VideoProcessor(tmp_path / "nope.mp4")


def test_from_clips_directory_maps_pitch_ids(tmp_path: Path, synthetic_video: Path):
    clip = tmp_path / "1.mp4"
    clip.write_bytes(synthetic_video.read_bytes())
    labels = [PitchLabel(pitch_id=1, start_frame=0, end_frame=10, pitch_type="FF")]
    mapping = from_clips_directory(tmp_path, labels)
    assert set(mapping.keys()) == {1}
    assert mapping[1].path == clip


def test_from_clips_directory_missing_clip_raises(tmp_path: Path):
    labels = [PitchLabel(pitch_id=99, start_frame=0, end_frame=10, pitch_type="FF")]
    with pytest.raises(FileNotFoundError):
        from_clips_directory(tmp_path, labels)
