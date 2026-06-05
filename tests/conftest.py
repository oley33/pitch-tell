"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    """Write a 60-frame 320x240 MP4 with a moving rectangle so it's not blank."""
    out = tmp_path / "synthetic.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, 30.0, (320, 240))
    if not writer.isOpened():
        pytest.skip("cv2.VideoWriter unavailable for mp4v in this environment")
    for i in range(60):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (i * 4, 50), (i * 4 + 40, 150), (0, 255, 0), -1)
        writer.write(frame)
    writer.release()
    assert out.exists() and out.stat().st_size > 0
    return out
