"""Smart Home actions enum and Vietnamese display metadata."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class SmartAction(str, Enum):
    NO_ACTION = "NO_ACTION"

    # Điều hòa (Slot 1)
    AC_ON = "AC_ON"
    AC_OFF = "AC_OFF"
    AC_TEMP_UP = "AC_TEMP_UP"
    AC_TEMP_DOWN = "AC_TEMP_DOWN"

    # Đèn (Slot 2)
    LIGHT_ON = "LIGHT_ON"
    LIGHT_OFF = "LIGHT_OFF"
    LIGHT_BRIGHTNESS_UP = "LIGHT_BRIGHTNESS_UP"
    LIGHT_BRIGHTNESS_DOWN = "LIGHT_BRIGHTNESS_DOWN"

    # Cuộc gọi (Slot 3)
    CALL_ACCEPT = "CALL_ACCEPT"
    CALL_REJECT = "CALL_REJECT"

    # Nhạc & Media (Slot 4)
    MEDIA_TOGGLE = "MEDIA_TOGGLE"
    MEDIA_VOL_UP = "MEDIA_VOL_UP"
    MEDIA_VOL_DOWN = "MEDIA_VOL_DOWN"

    # Kịch bản & Camera
    SCENE_RELAX = "SCENE_RELAX"
    SCENE_SLEEP = "SCENE_SLEEP"
    SCENE_ALL_OFF = "SCENE_ALL_OFF"
    CAMERA_SNAPSHOT = "CAMERA_SNAPSHOT"

    # Hệ thống & Chọn thiết bị
    SYSTEM_TOGGLE_LOCK = "SYSTEM_TOGGLE_LOCK"
    SYSTEM_CONFIRM = "SYSTEM_CONFIRM"
    SYSTEM_CANCEL = "SYSTEM_CANCEL"
    SELECT_SLOT_1 = "SELECT_SLOT_1"
    SELECT_SLOT_2 = "SELECT_SLOT_2"
    SELECT_SLOT_3 = "SELECT_SLOT_3"
    SELECT_SLOT_4 = "SELECT_SLOT_4"


@dataclass(frozen=True)
class ActionMeta:
    device: str
    label: str
    requires_confirmation: bool = False
    bypasses_lock: bool = False


ACTION_META: dict[str, ActionMeta] = {
    SmartAction.AC_ON.value: ActionMeta("ĐIỀU HÒA", "Bật điều hòa"),
    SmartAction.AC_OFF.value: ActionMeta("ĐIỀU HÒA", "Tắt điều hòa"),
    SmartAction.AC_TEMP_UP.value: ActionMeta("ĐIỀU HÒA", "Tăng nhiệt độ (+1°C)"),
    SmartAction.AC_TEMP_DOWN.value: ActionMeta("ĐIỀU HÒA", "Giảm nhiệt độ (-1°C)"),
    SmartAction.LIGHT_ON.value: ActionMeta("ĐÈN", "Bật đèn"),
    SmartAction.LIGHT_OFF.value: ActionMeta("ĐÈN", "Tắt đèn"),
    SmartAction.LIGHT_BRIGHTNESS_UP.value: ActionMeta("ĐÈN", "Tăng độ sáng (+15%)"),
    SmartAction.LIGHT_BRIGHTNESS_DOWN.value: ActionMeta("ĐÈN", "Giảm độ sáng (-15%)"),
    SmartAction.CALL_ACCEPT.value: ActionMeta("CUỘC GỌI", "Nghe máy"),
    SmartAction.CALL_REJECT.value: ActionMeta("CUỘC GỌI", "Từ chối / Kết thúc"),
    SmartAction.MEDIA_TOGGLE.value: ActionMeta("MEDIA", "Phát / Tạm dừng nhạc"),
    SmartAction.MEDIA_VOL_UP.value: ActionMeta("MEDIA", "Tăng âm lượng (+10%)"),
    SmartAction.MEDIA_VOL_DOWN.value: ActionMeta("MEDIA", "Giảm âm lượng (-10%)"),
    SmartAction.SCENE_RELAX.value: ActionMeta("KỊCH BẢN", "Chế độ Thư giãn"),
    SmartAction.SCENE_SLEEP.value: ActionMeta("KỊCH BẢN", "Chế độ Đi ngủ"),
    SmartAction.SCENE_ALL_OFF.value: ActionMeta("KỊCH BẢN", "Tắt toàn bộ thiết bị", requires_confirmation=True),
    SmartAction.CAMERA_SNAPSHOT.value: ActionMeta("CAMERA", "Chụp ảnh màn hình"),
    SmartAction.SYSTEM_TOGGLE_LOCK.value: ActionMeta("HỆ THỐNG", "Khóa / Mở khóa cử chỉ", bypasses_lock=True),
    SmartAction.SYSTEM_CONFIRM.value: ActionMeta("HỆ THỐNG", "Xác nhận lệnh chờ"),
    SmartAction.SYSTEM_CANCEL.value: ActionMeta("HỆ THỐNG", "Hủy lệnh chờ"),
    SmartAction.SELECT_SLOT_1.value: ActionMeta("CHỌN THIẾT BỊ", "Chọn Slot 1: Điều hòa"),
    SmartAction.SELECT_SLOT_2.value: ActionMeta("CHỌN THIẾT BỊ", "Chọn Slot 2: Đèn phòng"),
    SmartAction.SELECT_SLOT_3.value: ActionMeta("CHỌN THIẾT BỊ", "Chọn Slot 3: Cuộc gọi"),
    SmartAction.SELECT_SLOT_4.value: ActionMeta("CHỌN THIẾT BỊ", "Chọn Slot 4: Media"),
}


def get_action_catalog() -> list[dict]:
    return [
        {
            "code": code,
            "device": meta.device,
            "label": meta.label,
            "requires_confirmation": meta.requires_confirmation,
        }
        for code, meta in ACTION_META.items()
    ]
