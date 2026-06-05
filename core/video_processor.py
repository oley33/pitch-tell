"""Video I/O: metadata probe, frame iteration, per-pitch clip iteration.

Wraps cv2.VideoCapture; no MediaPipe / no pose logic here.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from utils.label_loader import PitchLabel


@dataclass(frozen=True)
class VideoMetadata:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    sha1: str


class VideoProcessor:
    def __init__(self, video_path: Path):
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        self._path = video_path
        self._metadata: VideoMetadata | None = None

    @property
    def path(self) -> Path:
        return self._path

    def metadata(self) -> VideoMetadata:
        if self._metadata is not None:
            return self._metadata
        with self._open() as cap:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
            raise RuntimeError(
                f"Could not read valid metadata from {self._path}: "
                f"width={width} height={height} fps={fps} frames={frame_count}"
            )
        self._metadata = VideoMetadata(
            path=self._path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            sha1=self._sha1(),
        )
        return self._metadata

    def iter_frames(self, start: int, end: int) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (frame_index, BGR ndarray) for frames in [start, end)."""
        if end <= start:
            return
        with self._open() as cap:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for idx in range(start, end):
                ok, frame = cap.read()
                if not ok or frame is None:
                    return
                yield idx, frame

    def iter_clip(self, label: PitchLabel) -> Iterator[tuple[int, np.ndarray]]:
        yield from self.iter_frames(label.start_frame, label.end_frame)

    @contextmanager
    def _open(self):
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            raise RuntimeError(f"cv2.VideoCapture failed to open {self._path}")
        try:
            yield cap
        finally:
            cap.release()

    def _sha1(self) -> str:
        # Stream-hash so we don't load multi-GB videos into memory.
        h = hashlib.sha1()
        with self._path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()


def from_clips_directory(
    clips_dir: Path, labels: list[PitchLabel]
) -> dict[int, VideoProcessor]:
    """Map each pitch_id to a per-clip VideoProcessor.

    Expects files named '{pitch_id}.mp4' (or .mov/.avi) under clips_dir.
    """
    clips_dir = Path(clips_dir)
    if not clips_dir.is_dir():
        raise NotADirectoryError(f"Clips directory not found: {clips_dir}")

    extensions = (".mp4", ".mov", ".avi", ".MP4", ".MOV", ".AVI")
    out: dict[int, VideoProcessor] = {}
    for label in labels:
        match = None
        for ext in extensions:
            candidate = clips_dir / f"{label.pitch_id}{ext}"
            if candidate.exists():
                match = candidate
                break
        if match is None:
            raise FileNotFoundError(
                f"No clip file for pitch_id={label.pitch_id} in {clips_dir} "
                f"(looked for {label.pitch_id}.{{mp4,mov,avi}})"
            )
        out[label.pitch_id] = VideoProcessor(match)
    return out
