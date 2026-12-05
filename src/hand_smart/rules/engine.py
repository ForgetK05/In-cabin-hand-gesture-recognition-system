"""Contextual gesture-to-action rule engine with lock, confirmation, and device slot selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hand_smart.config import RulesConfig
from hand_smart.vision.types import HandDetection

from .actions import ACTION_META, SmartAction

_SLOT_RETARGET_MAP: dict[int, dict[str, str]] = {
    1: {
        "like": SmartAction.AC_ON.value,
        "dislike": SmartAction.AC_OFF.value,
        "two_up": SmartAction.AC_TEMP_UP.value,
        "two_up_inverted": SmartAction.AC_TEMP_DOWN.value,
    },
    2: {
        "like": SmartAction.LIGHT_ON.value,
        "dislike": SmartAction.LIGHT_OFF.value,
        "two_up": SmartAction.LIGHT_BRIGHTNESS_UP.value,
        "two_up_inverted": SmartAction.LIGHT_BRIGHTNESS_DOWN.value,
    },
    3: {
        "like": SmartAction.CALL_ACCEPT.value,
        "dislike": SmartAction.CALL_REJECT.value,
    },
    4: {
        "like": SmartAction.MEDIA_TOGGLE.value,
        "dislike": SmartAction.MEDIA_TOGGLE.value,
        "two_up": SmartAction.MEDIA_VOL_UP.value,
        "two_up_inverted": SmartAction.MEDIA_VOL_DOWN.value,
    },
}


@dataclass
class RuleDecision:
    execute_actions: list[str]
    status_message: str | None = None
    status_level: str = "info"


class RuleEngine:
    """Resolves gestures into SmartActions considering lock state, slots, and confirmations."""

    def __init__(
        self,
        rules_cfg: RulesConfig,
        *,
        slot_timeout_sec: float = 10.0,
        confirm_timeout_sec: float = 6.0,
    ) -> None:
        self._pipelines: dict[str, dict[str, str]] = {
            k: dict(v) for k, v in rules_cfg.pipelines.items()
        }
        self._presets: dict[str, dict[str, str]] = {
            k: dict(v) for k, v in rules_cfg.presets.items()
        }
        self.slot_timeout_sec = slot_timeout_sec
        self.confirm_timeout_sec = confirm_timeout_sec

        self.gesture_locked: bool = False
        self.selected_slot: int | None = None
        self.slot_selected_at: float = 0.0
        self.pending_confirmation_action: str | None = None
        self.confirmation_requested_at: float = 0.0

    def get_mappings(self, pipeline: str) -> dict[str, str]:
        return dict(self._pipelines.get(pipeline, {}))

    def get_all_pipelines(self) -> dict[str, dict[str, str]]:
        return {k: dict(v) for k, v in self._pipelines.items()}

    def set_mappings(self, pipeline: str, mappings: dict[str, str]) -> dict[str, str]:
        cleaned = {
            str(gesture): str(action)
            for gesture, action in mappings.items()
            if action and action != SmartAction.NO_ACTION.value
        }
        self._pipelines[pipeline] = cleaned
        return dict(cleaned)

    def reset_from_config(self, rules_cfg: RulesConfig) -> None:
        self._pipelines = {k: dict(v) for k, v in rules_cfg.pipelines.items()}
        self._presets = {k: dict(v) for k, v in rules_cfg.presets.items()}

    def list_presets(self) -> list[str]:
        return sorted(self._presets.keys())

    def apply_preset(self, preset_name: str, pipeline: str) -> dict[str, str]:
        if preset_name not in self._presets:
            raise KeyError(f"Không tìm thấy bộ preset '{preset_name}'.")
        return self.set_mappings(pipeline, self._presets[preset_name])

    def refresh_timeouts(self, now: float) -> None:
        if self.selected_slot is not None and (now - self.slot_selected_at) >= self.slot_timeout_sec:
            self.selected_slot = None
        if (
            self.pending_confirmation_action is not None
            and (now - self.confirmation_requested_at) >= self.confirm_timeout_sec
        ):
            self.pending_confirmation_action = None

    def resolve_action(self, gesture_name: str | None, pipeline: str, now: float | None = None) -> str:
        if not gesture_name or gesture_name == "no_gesture":
            return SmartAction.NO_ACTION.value
        if now is not None:
            self.refresh_timeouts(now)

        if self.selected_slot is not None:
            slot_map = _SLOT_RETARGET_MAP.get(self.selected_slot, {})
            if gesture_name in slot_map:
                return slot_map[gesture_name]

        pipe_map = self._pipelines.get(pipeline, {})
        return pipe_map.get(gesture_name, SmartAction.NO_ACTION.value)

    def select_primary_detection(
        self,
        detections: list[HandDetection],
        pipeline: str,
        now: float | None = None,
    ) -> tuple[int | None, HandDetection | None]:
        if not detections:
            return None, None

        scored: list[tuple[int, float, int, HandDetection]] = []
        for idx, det in enumerate(detections):
            action = self.resolve_action(det.gesture_name, pipeline, now=now)
            if action != SmartAction.NO_ACTION.value:
                priority = 2
            elif det.gesture_name != "no_gesture":
                priority = 1
            else:
                priority = 0
            scored.append((priority, det.confidence, idx, det))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        _, _, best_idx, best_det = scored[0]
        return best_idx, best_det

    def evaluate_trigger(self, action: str, now: float) -> RuleDecision:
        """Process a confirmed gesture action through lock, slot, and confirmation gates."""
        self.refresh_timeouts(now)
        meta = ACTION_META.get(action)

        if action == SmartAction.SYSTEM_TOGGLE_LOCK.value:
            self.gesture_locked = not self.gesture_locked
            self.pending_confirmation_action = None
            msg = "Đã KHÓA điều khiển cử chỉ (giơ timeout để mở)" if self.gesture_locked else "Đã MỞ KHÓA điều khiển cử chỉ"
            return RuleDecision(execute_actions=[], status_message=msg, status_level="warning" if self.gesture_locked else "success")

        if self.gesture_locked and not (meta and meta.bypasses_lock):
            return RuleDecision(
                execute_actions=[],
                status_message="Hệ thống đang KHÓA cử chỉ! Giơ 'timeout' để mở khóa",
                status_level="warning",
            )

        if action == SmartAction.SYSTEM_CANCEL.value:
            self.pending_confirmation_action = None
            self.selected_slot = None
            return RuleDecision(execute_actions=[], status_message="Đã hủy lệnh chờ / bỏ chọn thiết bị", status_level="info")

        if action == SmartAction.SYSTEM_CONFIRM.value:
            if self.pending_confirmation_action is not None:
                confirmed = self.pending_confirmation_action
                self.pending_confirmation_action = None
                return RuleDecision(execute_actions=[confirmed])
            return RuleDecision(execute_actions=[], status_message="Không có lệnh nhạy cảm nào đang chờ xác nhận", status_level="info")

        if action.startswith("SELECT_SLOT_"):
            slot_num = int(action.rsplit("_", 1)[1])
            self.selected_slot = slot_num
            self.slot_selected_at = now
            label = meta.label if meta else f"Slot {slot_num}"
            return RuleDecision(
                execute_actions=[],
                status_message=f"{label} (dùng like/dislike/two_up trong {int(self.slot_timeout_sec)}s)",
                status_level="info",
            )

        if meta and meta.requires_confirmation:
            self.pending_confirmation_action = action
            self.confirmation_requested_at = now
            return RuleDecision(
                execute_actions=[],
                status_message=f"Chờ xác nhận '{meta.label}': giơ 'ok' để thực hiện hoặc 'stop' để hủy",
                status_level="warning",
            )

        return RuleDecision(execute_actions=[action])

    def get_status(self, now: float) -> dict[str, Any]:
        self.refresh_timeouts(now)
        return {
            "gesture_locked": self.gesture_locked,
            "selected_slot": self.selected_slot,
            "pending_confirmation": self.pending_confirmation_action,
        }
