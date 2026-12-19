"""Turn per-frame "in use" flags into start/end spans for each tracked phone."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Span:
    track_id: int
    start_frame: int
    end_frame: int  # last frame in use, inclusive


class SpanRecorder:
    """Collects usage spans.

    A span survives short gaps (a missed detection or a hand passing in front)
    of up to `max_gap` frames. Spans shorter than `min_length` are dropped.
    """

    def __init__(self, max_gap: int = 8, min_length: int = 3):
        self.max_gap = max_gap
        self.min_length = min_length
        self._open: dict[int, Span] = {}
        self._closed: list[Span] = []

    def update(self, frame: int, active_ids: set[int]) -> None:
        for track_id in active_ids:
            span = self._open.get(track_id)
            if span is not None and frame - span.end_frame - 1 > self.max_gap:
                self._closed.append(self._open.pop(track_id))
                span = None
            if span is None:
                self._open[track_id] = Span(track_id, frame, frame)
            else:
                span.end_frame = frame

    def finish(self) -> list[Span]:
        """Close every span, including those still in use when the video ends."""
        spans = self._closed + list(self._open.values())
        self._closed, self._open = [], {}
        spans = [s for s in spans if s.end_frame - s.start_frame + 1 >= self.min_length]
        return sorted(spans, key=lambda s: (s.start_frame, s.track_id))


def to_rows(spans: list[Span], fps: float) -> list[dict]:
    return [
        {
            "track_id": s.track_id,
            "start_frame": s.start_frame,
            "end_frame": s.end_frame,
            "start_sec": round(s.start_frame / fps, 3),
            "end_sec": round((s.end_frame + 1) / fps, 3),
            "duration_sec": round((s.end_frame + 1 - s.start_frame) / fps, 3),
        }
        for s in spans
    ]
