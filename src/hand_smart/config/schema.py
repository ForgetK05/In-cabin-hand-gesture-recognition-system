"""Pydantic configuration schemas for Hand_smart."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class VisionConfig(BaseModel):
    active_pipeline: Literal["detect", "pose_mlp"] = "detect"
    active_detector_id: str = "yolo11_gesture_34"
    active_pose_id: str = "yolo11_hand_pose"
    active_mlp_id: str = "hagrid_gesture_mlp"
    device: str = "auto"
    use_half: bool = True
    conf: float = Field(default=0.50, ge=0.05, le=0.99)
    pose_det_conf: float = Field(default=0.25, ge=0.05, le=0.99)
    mlp_conf: float = Field(default=0.55, ge=0.05, le=0.99)
    max_det: int = Field(default=2, ge=1, le=10)
    draw_overlay: bool = True
    mirror: bool = True


class ControlConfig(BaseModel):
    vote_window: int = Field(default=5, ge=1, le=30)
    hold_duration: float = Field(default=0.80, ge=0.1, le=5.0)
    release_duration: float = Field(default=0.35, ge=0.05, le=3.0)
    call_end_reset_sec: float = Field(default=3.0, ge=0.5, le=30.0)
    strict_call_context: bool = True
    slot_timeout_sec: float = Field(default=10.0, ge=1.0, le=60.0)
    confirm_timeout_sec: float = Field(default=6.0, ge=1.0, le=30.0)


class WebConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    jpeg_quality: int = Field(default=80, ge=20, le=100)
    ws_hz: int = Field(default=15, ge=1, le=60)


class SimulatedAdapterConfig(BaseModel):
    enabled: bool = True


class HomeAssistantAdapterConfig(BaseModel):
    enabled: bool = False
    url: str = ""
    token: str = ""
    timeout_sec: float = Field(default=2.5, ge=0.2, le=30.0)
    service_map: dict[str, dict[str, Any]] = Field(default_factory=dict)


class MqttAdapterConfig(BaseModel):
    enabled: bool = False
    broker: str = ""
    port: int = Field(default=1883, ge=1, le=65535)
    base_topic: str = "hand_smart"
    username: str = ""
    password: str = ""


class HttpWebhookAdapterConfig(BaseModel):
    enabled: bool = False
    timeout_sec: float = Field(default=2.0, ge=0.2, le=30.0)
    endpoints: dict[str, dict[str, Any]] = Field(default_factory=dict)


class AdaptersConfig(BaseModel):
    simulated: SimulatedAdapterConfig = Field(default_factory=SimulatedAdapterConfig)
    homeassistant: HomeAssistantAdapterConfig = Field(default_factory=HomeAssistantAdapterConfig)
    mqtt: MqttAdapterConfig = Field(default_factory=MqttAdapterConfig)
    http_webhook: HttpWebhookAdapterConfig = Field(default_factory=HttpWebhookAdapterConfig)


class AppConfig(BaseModel):
    vision: VisionConfig = Field(default_factory=VisionConfig)
    control: ControlConfig = Field(default_factory=ControlConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    adapters: AdaptersConfig = Field(default_factory=AdaptersConfig)


class CameraEntry(BaseModel):
    camera_id: str
    name: str
    room: str = "living_room"
    source_type: Literal["webcam", "rtsp", "mjpeg", "video_file", "mock"] = "webcam"
    source: str = "0"
    width: int = Field(default=640, ge=160, le=3840)
    height: int = Field(default=480, ge=120, le=2160)
    fps: int = Field(default=30, ge=1, le=120)
    fallback_to_mock: bool = True


class CamerasConfig(BaseModel):
    active_camera_id: str = "webcam_0"
    cameras: list[CameraEntry] = Field(default_factory=list)


class DeviceEntry(BaseModel):
    device_id: str
    name: str
    room: str = "living_room"
    slot: int = Field(default=1, ge=1, le=9)
    kind: Literal["climate", "light", "call", "media", "switch"]
    capabilities: list[str] = Field(default_factory=list)
    min_temp: int = 16
    max_temp: int = 30
    default_temp: int = 25
    min_brightness: int = 10
    max_brightness: int = 100
    brightness_step: int = 15
    default_brightness: int = 60
    default_volume: int = 50


class DevicesConfig(BaseModel):
    devices: list[DeviceEntry] = Field(default_factory=list)


class RulesConfig(BaseModel):
    pipelines: dict[str, dict[str, str]] = Field(default_factory=dict)
    presets: dict[str, dict[str, str]] = Field(default_factory=dict)
