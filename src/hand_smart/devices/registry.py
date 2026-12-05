"""Simulated Smart Home Device Registry with scenes and bounded event log."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from hand_smart.config import DevicesConfig
from hand_smart.rules.actions import ACTION_META, SmartAction


@dataclass
class ExecutionOutcome:
    executed: bool
    action: str
    device: str
    title: str
    message: str
    level: str
    event_id: int | None = None
    state_snapshot: dict[str, Any] = field(default_factory=dict)


class DeviceRegistry:
    """Thread-safe state store for simulated AC, Light, Call, Media, and Scenes."""

    def __init__(
        self,
        devices_cfg: DevicesConfig | None = None,
        *,
        call_end_reset_sec: float = 3.0,
        strict_call_context: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.call_end_reset_sec = call_end_reset_sec
        self.strict_call_context = strict_call_context

        ac_cfg = self._find_device(devices_cfg, "climate")
        light_cfg = self._find_device(devices_cfg, "light")
        media_cfg = self._find_device(devices_cfg, "media")

        self.ac_min_temp = ac_cfg.min_temp if ac_cfg else 16
        self.ac_max_temp = ac_cfg.max_temp if ac_cfg else 30
        self.ac_default_temp = ac_cfg.default_temp if ac_cfg else 25

        self.light_min_brightness = light_cfg.min_brightness if light_cfg else 10
        self.light_max_brightness = light_cfg.max_brightness if light_cfg else 100
        self.light_step = light_cfg.brightness_step if light_cfg else 15
        self.light_default_brightness = light_cfg.default_brightness if light_cfg else 60

        self.media_default_volume = media_cfg.default_volume if media_cfg else 50

        self._event_seq = 0
        self.event_log: deque[dict[str, Any]] = deque(maxlen=100)
        self.reset()

    @staticmethod
    def _find_device(cfg: DevicesConfig | None, kind: str):
        if cfg is None:
            return None
        return next((d for d in cfg.devices if d.kind == kind), None)

    def reset(self) -> None:
        with self._lock:
            self.ac_on = False
            self.ac_temp = self.ac_default_temp

            self.light_on = False
            self.light_brightness = self.light_default_brightness

            self.call_state = "IDLE"
            self.call_ended_at: float | None = None

            self.media_playing = False
            self.media_volume = self.media_default_volume

            self.active_function_code = "IDLE"
            self.active_function_title = "Chờ lệnh cử chỉ..."
            self.active_device = "HỆ THỐNG"
            self.status_message = "Hệ thống sẵn sàng"
            self.status_level = "info"
            self.last_action_time = 0.0

    def tick(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            if self.call_state == "ENDED" and self.call_ended_at is not None:
                if now - self.call_ended_at >= self.call_end_reset_sec:
                    self.call_state = "IDLE"
                    self.call_ended_at = None

    def set_status_banner(self, message: str, level: str = "info") -> None:
        with self._lock:
            self.status_message = message
            self.status_level = level

    def trigger_incoming_call(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            self.call_state = "INCOMING"
            self.call_ended_at = None
            self.active_function_code = "CALL_RINGING"
            self.active_function_title = "Có cuộc gọi đến!"
            self.active_device = "CUỘC GỌI"
            self.status_message = "Giơ 'call' (Nghe) hoặc 'mute' (Từ chối)"
            self.status_level = "warning"
            self.last_action_time = now
            self._append_event(
                action="CALL_RINGING",
                device="CUỘC GỌI",
                gesture="system",
                source="system",
                message=self.status_message,
                level="warning",
                now=now,
            )

    def toggle_call_context(self) -> bool:
        with self._lock:
            self.strict_call_context = not self.strict_call_context
            mode_str = "BẬT (Chỉ khi có gọi)" if self.strict_call_context else "TẮT (Test tự do)"
            self.status_message = f"Ngữ cảnh gọi: {mode_str}"
            self.status_level = "info"
            return self.strict_call_context

    def _append_event(
        self,
        *,
        action: str,
        device: str,
        gesture: str,
        source: str,
        message: str,
        level: str,
        now: float,
    ) -> int:
        self._event_seq += 1
        eid = self._event_seq
        self.event_log.appendleft(
            {
                "id": eid,
                "timestamp": now,
                "time_str": time.strftime("%H:%M:%S", time.localtime(now)),
                "action": action,
                "device": device,
                "gesture": gesture,
                "source": source,
                "message": message,
                "level": level,
                "adapters": [],
            }
        )
        return eid

    def attach_adapter_results(self, event_id: int, results: list[dict[str, Any]]) -> None:
        with self._lock:
            for item in self.event_log:
                if item["id"] == event_id:
                    item["adapters"] = results
                    break

    def execute_action(
        self,
        action: str,
        *,
        gesture: str = "",
        source: str = "gesture",
        now: float | None = None,
    ) -> ExecutionOutcome:
        now = time.time() if now is None else now
        with self._lock:
            self.tick(now)
            meta = ACTION_META.get(action)
            dev_name = meta.device if meta else "HỆ THỐNG"
            fn_label = meta.label if meta else action

            if action in (SmartAction.CALL_ACCEPT.value, SmartAction.CALL_REJECT.value):
                if self.strict_call_context and self.call_state not in ("INCOMING", "IN_CALL"):
                    self.status_message = "Chưa có cuộc gọi! Bấm 'Giả lập cuộc gọi đến' để thử"
                    self.status_level = "warning"
                    return ExecutionOutcome(
                        executed=False,
                        action=action,
                        device=dev_name,
                        title=fn_label,
                        message=self.status_message,
                        level="warning",
                        state_snapshot=self.get_devices_state(),
                    )

            self.active_function_code = action
            self.active_function_title = fn_label
            self.active_device = dev_name
            self.last_action_time = now
            self.status_level = "success"

            if action == SmartAction.AC_ON.value:
                self.ac_on = True
                self.status_message = f"Đã BẬT điều hòa ({self.ac_temp}°C)"
            elif action == SmartAction.AC_OFF.value:
                self.ac_on = False
                self.status_message = "Đã TẮT điều hòa"
            elif action == SmartAction.AC_TEMP_UP.value:
                if self.ac_temp < self.ac_max_temp:
                    self.ac_temp += 1
                    note = "" if self.ac_on else " (ĐH đang TẮT)"
                    self.status_message = f"Tăng nhiệt độ: {self.ac_temp}°C{note}"
                else:
                    self.status_message = f"Nhiệt độ tối đa ({self.ac_max_temp}°C)"
                    self.status_level = "warning"
            elif action == SmartAction.AC_TEMP_DOWN.value:
                if self.ac_temp > self.ac_min_temp:
                    self.ac_temp -= 1
                    note = "" if self.ac_on else " (ĐH đang TẮT)"
                    self.status_message = f"Giảm nhiệt độ: {self.ac_temp}°C{note}"
                else:
                    self.status_message = f"Nhiệt độ tối thiểu ({self.ac_min_temp}°C)"
                    self.status_level = "warning"
            elif action == SmartAction.CALL_ACCEPT.value:
                if self.call_state == "IN_CALL":
                    self.status_message = "Đang trong cuộc gọi"
                    self.status_level = "info"
                else:
                    self.call_state = "IN_CALL"
                    self.call_ended_at = None
                    self.status_message = "Đã NGHE MÁY cuộc gọi"
            elif action == SmartAction.CALL_REJECT.value:
                was_incoming = self.call_state == "INCOMING"
                self.call_state = "ENDED"
                self.call_ended_at = now
                self.status_message = "Đã TỪ CHỐI cuộc gọi" if was_incoming else "Đã KẾT THÚC cuộc gọi"
            elif action == SmartAction.LIGHT_ON.value:
                self.light_on = True
                self.status_message = f"Đã BẬT đèn ({self.light_brightness}%)"
            elif action == SmartAction.LIGHT_OFF.value:
                self.light_on = False
                self.status_message = "Đã TẮT đèn"
            elif action == SmartAction.LIGHT_BRIGHTNESS_UP.value:
                if self.light_brightness < self.light_max_brightness:
                    self.light_brightness = min(self.light_max_brightness, self.light_brightness + self.light_step)
                    note = "" if self.light_on else " (Đèn đang TẮT)"
                    self.status_message = f"Độ sáng đèn: {self.light_brightness}%{note}"
                else:
                    self.status_message = f"Độ sáng đã tối đa ({self.light_max_brightness}%)"
                    self.status_level = "warning"
            elif action == SmartAction.LIGHT_BRIGHTNESS_DOWN.value:
                if self.light_brightness > self.light_min_brightness:
                    self.light_brightness = max(self.light_min_brightness, self.light_brightness - self.light_step)
                    note = "" if self.light_on else " (Đèn đang TẮT)"
                    self.status_message = f"Độ sáng đèn: {self.light_brightness}%{note}"
                else:
                    self.status_message = f"Độ sáng đã tối thiểu ({self.light_min_brightness}%)"
                    self.status_level = "warning"
            elif action == SmartAction.MEDIA_TOGGLE.value:
                self.media_playing = not self.media_playing
                self.status_message = "Đang PHÁT nhạc/media" if self.media_playing else "Đã TẠM DỪNG media"
            elif action == SmartAction.MEDIA_VOL_UP.value:
                self.media_volume = min(100, self.media_volume + 10)
                self.status_message = f"Âm lượng media: {self.media_volume}%"
            elif action == SmartAction.MEDIA_VOL_DOWN.value:
                self.media_volume = max(0, self.media_volume - 10)
                self.status_message = f"Âm lượng media: {self.media_volume}%"
            elif action == SmartAction.SCENE_RELAX.value:
                self.light_on = True
                self.light_brightness = 30
                self.ac_on = True
                self.ac_temp = 26
                self.media_playing = True
                self.status_message = "Kịch bản Thư giãn: Đèn 30%, ĐH 26°C, Bật nhạc"
            elif action == SmartAction.SCENE_SLEEP.value:
                self.light_on = False
                self.ac_on = True
                self.ac_temp = 27
                self.media_playing = False
                self.status_message = "Kịch bản Đi ngủ: Tắt đèn, ĐH 27°C, Dừng nhạc"
            elif action == SmartAction.SCENE_ALL_OFF.value:
                self.light_on = False
                self.ac_on = False
                self.media_playing = False
                self.status_message = "Đã TẮT toàn bộ thiết bị (Đèn, ĐH, Media)"
            elif action == SmartAction.CAMERA_SNAPSHOT.value:
                self.status_message = "Đã lưu ảnh chụp từ camera"
            else:
                self.status_message = f"Đã kích hoạt {action}"

            snap = self.get_devices_state()
            eid = self._append_event(
                action=action,
                device=dev_name,
                gesture=gesture,
                source=source,
                message=self.status_message,
                level=self.status_level,
                now=now,
            )
            return ExecutionOutcome(
                executed=True,
                action=action,
                device=dev_name,
                title=fn_label,
                message=self.status_message,
                level=self.status_level,
                event_id=eid,
                state_snapshot=snap,
            )

    def get_devices_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ac": {
                    "on": self.ac_on,
                    "temp": self.ac_temp,
                    "min_temp": self.ac_min_temp,
                    "max_temp": self.ac_max_temp,
                },
                "light": {
                    "on": self.light_on,
                    "brightness": self.light_brightness,
                    "min_brightness": self.light_min_brightness,
                    "max_brightness": self.light_max_brightness,
                },
                "call": {
                    "state": self.call_state,
                    "strict_context": self.strict_call_context,
                },
                "media": {
                    "playing": self.media_playing,
                    "volume": self.media_volume,
                },
                "system": {
                    "active_function_code": self.active_function_code,
                    "active_function_title": self.active_function_title,
                    "active_device": self.active_device,
                    "status_message": self.status_message,
                    "status_level": self.status_level,
                    "last_action_time": self.last_action_time,
                },
            }

    def get_events(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.event_log)[:limit]
