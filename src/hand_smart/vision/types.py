"""Vision data types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HandDetection:
    gesture_name: str
    gesture_id: int
    confidence: float
    bbox: tuple[int, int, int, int]
    keypoints: list[tuple[float, float, float]] | None = None
    source_engine: str = "detect"
