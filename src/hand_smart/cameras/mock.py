"""Mock camera source generating synthetic frames for headless demos and tests."""

from __future__ import annotations

import time
import cv2
import numpy as np

from .base import BaseCameraSource


class MockCameraSource(BaseCameraSource):
    def __init__(
        self,
        camera_id: str = "mock_cam",
        name: str = "Camera Giả lập",
        room: str = "living_room",
        source: str = "mock",
        width: int = 640,
        height: int = 480,
        fps: int = 15,
        banner: str = "MOCK CAMERA (DEMO MODE)",
    ) -> None:
        super().__init__(camera_id, name, room, "mock", source, width, height, fps)
        self.banner = banner
        self._tick = 0

    def open(self) -> bool:
        self._is_open = True
        self._last_error = ""
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._is_open:
            return False, None
        self._tick += 1
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :] = (24, 28, 38)

        # Subtle animated scan bar so MJPEG stream clearly shows liveness
        bar_y = (self._tick * 6) % max(1, self.height - 20)
        cv2.line(frame, (0, bar_y), (self.width, bar_y), (45, 70, 110), 2)
        cv2.rectangle(frame, (24, 24), (self.width - 24, self.height - 24), (65, 95, 140), 1)

        cv2.putText(
            frame,
            self.banner,
            (48, self.height // 2 - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (120, 215, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Room: {self.room} | {time.strftime('%H:%M:%S')} | Frame #{self._tick}",
            (48, self.height // 2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 195, 215),
            1,
            cv2.LINE_AA,
        )
        time.sleep(1.0 / max(1, self.fps))
        return True, frame

    def close(self) -> None:
        self._is_open = False
