"""Camera manager handling multiple sources and fallback to mock mode."""

from __future__ import annotations

import threading
from pathlib import Path

from hand_smart.config import CameraEntry, CamerasConfig, save_cameras_config

from .base import BaseCameraSource, CameraStatus
from .mjpeg import MjpegCameraSource
from .mock import MockCameraSource
from .rtsp import RtspCameraSource
from .video_file import VideoFileSource
from .webcam import WebcamSource


class CameraManager:
    def __init__(
        self,
        cameras_cfg: CamerasConfig,
        *,
        project_root: Path | None = None,
        force_mock: bool = False,
    ) -> None:
        self._cfg = cameras_cfg
        self._project_root = project_root
        self._force_mock = force_mock
        self._lock = threading.RLock()
        self._active_source: BaseCameraSource | None = None
        self._is_fallback_mock = False
        self._last_error = ""

    @staticmethod
    def _build_source(entry: CameraEntry) -> BaseCameraSource:
        if entry.source_type == "webcam":
            return WebcamSource(
                entry.camera_id, entry.name, entry.room, entry.source, entry.width, entry.height, entry.fps
            )
        if entry.source_type == "rtsp":
            return RtspCameraSource(
                entry.camera_id, entry.name, entry.room, entry.source, entry.width, entry.height, entry.fps
            )
        if entry.source_type == "mjpeg":
            return MjpegCameraSource(
                entry.camera_id, entry.name, entry.room, entry.source, entry.width, entry.height, entry.fps
            )
        if entry.source_type == "video_file":
            return VideoFileSource(
                entry.camera_id, entry.name, entry.room, entry.source, entry.width, entry.height, entry.fps
            )
        return MockCameraSource(
            entry.camera_id, entry.name, entry.room, entry.source, entry.width, entry.height, entry.fps
        )

    def start(self, camera_id: str | None = None) -> CameraStatus:
        with self._lock:
            target_id = camera_id or self._cfg.active_camera_id
            entry = next((c for c in self._cfg.cameras if c.camera_id == target_id), None)
            if entry is None and self._cfg.cameras:
                entry = self._cfg.cameras[0]
            if entry is None:
                entry = CameraEntry(camera_id="mock_cam", name="Camera Giả lập", source_type="mock", source="mock")

            if self._active_source is not None:
                self._active_source.close()

            if self._force_mock:
                src = MockCameraSource(
                    camera_id=entry.camera_id,
                    name=f"{entry.name} (Mock)",
                    room=entry.room,
                    width=entry.width,
                    height=entry.height,
                    fps=min(entry.fps, 15),
                )
                src.open()
                self._active_source = src
                self._is_fallback_mock = entry.source_type != "mock"
                self._last_error = ""
                return self.get_active_status()

            src = self._build_source(entry)
            opened = src.open()
            if not opened and entry.fallback_to_mock:
                err_msg = src.get_status().error or "Không mở được camera"
                src.close()
                fallback = MockCameraSource(
                    camera_id=entry.camera_id,
                    name=f"{entry.name} (Fallback Mock)",
                    room=entry.room,
                    width=entry.width,
                    height=entry.height,
                    fps=15,
                    banner="NO WEBCAM DETECTED - DEMO MODE",
                )
                fallback.open()
                self._active_source = fallback
                self._is_fallback_mock = True
                self._last_error = err_msg
            else:
                self._active_source = src
                self._is_fallback_mock = False
                self._last_error = "" if opened else src.get_status().error

            self._cfg.active_camera_id = entry.camera_id
            return self.get_active_status()

    def read_frame(self):
        with self._lock:
            if self._active_source is None:
                return False, None
            return self._active_source.read()

    def stop(self) -> None:
        with self._lock:
            if self._active_source is not None:
                self._active_source.close()
                self._active_source = None

    def list_cameras(self) -> list[dict]:
        return [
            {
                **c.model_dump(mode="json"),
                "is_active": c.camera_id == self._cfg.active_camera_id,
            }
            for c in self._cfg.cameras
        ]

    def get_active_entry(self) -> CameraEntry | None:
        return next((c for c in self._cfg.cameras if c.camera_id == self._cfg.active_camera_id), None)

    def get_active_status(self) -> CameraStatus:
        with self._lock:
            if self._active_source is None:
                return CameraStatus(
                    camera_id=self._cfg.active_camera_id,
                    name="",
                    room="living_room",
                    source_type="mock",
                    source="",
                    is_open=False,
                    is_fallback_mock=self._is_fallback_mock,
                    error=self._last_error,
                )
            st = self._active_source.get_status()
            st.is_fallback_mock = self._is_fallback_mock
            if self._last_error:
                st.error = self._last_error
            return st

    def select_camera(self, camera_id: str, *, persist: bool = True) -> CameraStatus:
        with self._lock:
            if not any(c.camera_id == camera_id for c in self._cfg.cameras):
                raise KeyError(f"Không tìm thấy camera '{camera_id}'.")
            self._cfg.active_camera_id = camera_id
            if persist and self._project_root is not None:
                save_cameras_config(self._cfg, self._project_root)
            return self.start(camera_id)

    def add_camera(self, entry: CameraEntry, *, persist: bool = True) -> CameraEntry:
        with self._lock:
            if any(c.camera_id == entry.camera_id for c in self._cfg.cameras):
                raise ValueError(f"Camera ID '{entry.camera_id}' đã tồn tại.")
            self._cfg.cameras.append(entry)
            if persist and self._project_root is not None:
                save_cameras_config(self._cfg, self._project_root)
            return entry

    def remove_camera(self, camera_id: str, *, persist: bool = True) -> None:
        with self._lock:
            if camera_id == self._cfg.active_camera_id:
                raise ValueError("Không thể xóa camera đang được sử dụng.")
            before = len(self._cfg.cameras)
            self._cfg.cameras = [c for c in self._cfg.cameras if c.camera_id != camera_id]
            if len(self._cfg.cameras) == before:
                raise KeyError(f"Không tìm thấy camera '{camera_id}'.")
            if persist and self._project_root is not None:
                save_cameras_config(self._cfg, self._project_root)
