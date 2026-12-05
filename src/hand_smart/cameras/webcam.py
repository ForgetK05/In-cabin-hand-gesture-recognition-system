"""Local USB / laptop webcam source."""

from __future__ import annotations

import os
import cv2
import numpy as np

from .base import BaseCameraSource


class WebcamSource(BaseCameraSource):
    def __init__(
        self,
        camera_id: str,
        name: str,
        room: str,
        source: str = "0",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        super().__init__(camera_id, name, room, "webcam", source, width, height, fps)
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        self.close()
        try:
            idx = int(self.source)
        except ValueError:
            idx = 0

        if os.name == "nt":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx)
        else:
            cap = cv2.VideoCapture(idx)

        if not cap.isOpened():
            cap.release()
            self._is_open = False
            self._last_error = f"Không mở được webcam index={idx}"
            return False

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._is_open = True
        self._last_error = ""
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._cap or not self._is_open:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._last_error = "Mất tín hiệu webcam"
            return False, None
        return True, frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._is_open = False
