"""Looping video file camera source for offline testing and demos."""

from __future__ import annotations

import time
import cv2
import numpy as np

from .base import BaseCameraSource


class VideoFileSource(BaseCameraSource):
    def __init__(
        self,
        camera_id: str,
        name: str,
        room: str,
        source: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        super().__init__(camera_id, name, room, "video_file", source, width, height, fps)
        self._cap: cv2.VideoCapture | None = None
        self._last_read_t = 0.0

    def open(self) -> bool:
        self.close()
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            self._is_open = False
            self._last_error = f"Không mở được file video: {self.source}"
            return False
        self._cap = cap
        self._is_open = True
        self._last_error = ""
        self._last_read_t = time.time()
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._cap or not self._is_open:
            return False, None

        interval = 1.0 / max(1, self.fps)
        elapsed = time.time() - self._last_read_t
        if elapsed < interval:
            time.sleep(interval - elapsed)
        self._last_read_t = time.time()

        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok or frame is None:
            self._last_error = "Không đọc được khung hình từ video"
            return False, None
        return True, frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._is_open = False
