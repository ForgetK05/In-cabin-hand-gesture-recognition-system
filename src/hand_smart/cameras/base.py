"""Base camera interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CameraStatus:
    camera_id: str
    name: str
    room: str
    source_type: str
    source: str
    is_open: bool
    is_fallback_mock: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "name": self.name,
            "room": self.room,
            "source_type": self.source_type,
            "source": self.source,
            "is_open": self.is_open,
            "is_fallback_mock": self.is_fallback_mock,
            "error": self.error,
        }


class BaseCameraSource(ABC):
    """Abstract video frame source (webcam, RTSP, MJPEG, video file, mock)."""

    def __init__(
        self,
        camera_id: str,
        name: str,
        room: str,
        source_type: str,
        source: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        self.camera_id = camera_id
        self.name = name
        self.room = room
        self.source_type = source_type
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self._is_open = False
        self._last_error = ""

    @abstractmethod
    def open(self) -> bool:
        """Open the underlying camera stream."""

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the latest BGR frame."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying resources."""

    def get_status(self) -> CameraStatus:
        return CameraStatus(
            camera_id=self.camera_id,
            name=self.name,
            room=self.room,
            source_type=self.source_type,
            source=self.source,
            is_open=self._is_open,
            error=self._last_error,
        )
