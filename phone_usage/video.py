"""Video input, annotated output and drawing helpers."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .rules import FACE, Person

GREEN, RED = (0, 200, 0), (0, 0, 200)


class VideoError(RuntimeError):
    pass


class Reader:
    def __init__(self, path: str | Path):
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise VideoError(f"Cannot open video: {path}")
        self.fps = self._capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.size = (
            int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def __iter__(self):
        while True:
            ok, frame = self._capture.read()
            if not ok:
                return
            yield frame

    def close(self) -> None:
        self._capture.release()


class Writer:
    """Writes H.264 video and copies the audio track of `source`, if it has one."""

    def __init__(self, path: str | Path, source: str | Path, fps: float, size: tuple[int, int]):
        self.path, self.source = Path(path), Path(source)
        self._silent = self.path.with_name(self.path.stem + ".silent.mp4")
        self._writer = cv2.VideoWriter(str(self._silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise VideoError(f"Cannot write video: {self.path}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-i", str(self._silent), "-i", str(self.source),
            "-map", "0:v:0", "-map", "1:a:0?",  # "?" = audio is optional
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:a", "aac", "-movflags", "+faststart", str(self.path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode:
            raise VideoError(f"ffmpeg failed, silent video kept at {self._silent}:\n{result.stderr}")
        os.remove(self._silent)


def draw_phone(frame: np.ndarray, box, label: str, active: bool) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    color = GREEN if active else RED
    scale = max(frame.shape[:2]) / 1600
    thickness = max(1, round(2 * scale))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(frame, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.7 * scale, color, thickness, cv2.LINE_AA)


def blur_faces(frame: np.ndarray, people: list[Person], min_confidence: float = 0.2) -> None:
    """Blur the head of every person, using the nose, eye and ear keypoints."""
    height, width = frame.shape[:2]
    for person in people:
        head = person.keypoints[: max(FACE) + 1]
        head = head[head[:, 2] >= min_confidence]
        if len(head) == 0:
            continue
        cx, cy = head[:, 0].mean(), head[:, 1].mean()
        radius = max(0.12 * person.size, 12)
        x1, x2 = int(max(cx - radius, 0)), int(min(cx + radius, width))
        y1, y2 = int(max(cy - radius, 0)), int(min(cy + radius, height))
        if x2 <= x1 or y2 <= y1:
            continue
        small = cv2.resize(frame[y1:y2, x1:x2], (6, 6), interpolation=cv2.INTER_AREA)
        frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
