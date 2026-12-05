"""Network stream camera sources (RTSP and HTTP MJPEG) with latest-frame buffering."""

from __future__ import annotations

import threading
import time
import cv2
import numpy as np

from .base import BaseCameraSource


class _LatestFrameStreamSource(BaseCameraSource):
    """Background reader thread retaining only the freshest network frame."""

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
        super().__init__(camera_id, name, room, source_type, source, width, height, fps)
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None

    def open(self) -> bool:
        self.close()
        self._stop_event.clear()
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            self._is_open = False
            self._last_error = f"Không kết nối được luồng {self.source_type}: {self.source}"
            return False

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._is_open = True
        self._last_error = ""
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True

    def _reader_loop(self) -> None:
        backoff = 0.5
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 8.0)
                cap = cv2.VideoCapture(self.source)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self._cap = cap
                    self._is_open = True
                    self._last_error = ""
                    backoff = 0.5
                else:
                    cap.release()
                    self._is_open = False
                    self._last_error = f"Đang thử kết nối lại {self.source_type}..."
                continue

            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._cap.release()
                self._cap = None
                self._is_open = False
                self._last_error = f"Mất kết nối {self.source_type}, đang kết nối lại..."
                continue

            with self._lock:
                self._latest_frame = frame
            time.sleep(0.005)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._latest_frame = None
        self._is_open = False


class RtspCameraSource(_LatestFrameStreamSource):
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
        super().__init__(camera_id, name, room, "rtsp", source, width, height, fps)


class MjpegCameraSource(_LatestFrameStreamSource):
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
        super().__init__(camera_id, name, room, "mjpeg", source, width, height, fps)
