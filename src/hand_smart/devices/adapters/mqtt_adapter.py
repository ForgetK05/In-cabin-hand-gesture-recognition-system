"""Optional MQTT adapter (gracefully degrades if paho-mqtt is not installed)."""

from __future__ import annotations

import json
from typing import Any

from hand_smart.config.schema import MqttAdapterConfig
from .base import ActionEvent, AdapterResult, BaseDeviceAdapter

try:
    import paho.mqtt.client as mqtt_client  # type: ignore
    HAS_PAHO_MQTT = True
except ImportError:
    mqtt_client = None
    HAS_PAHO_MQTT = False


class MqttAdapter(BaseDeviceAdapter):
    name = "mqtt"

    def __init__(self, cfg: MqttAdapterConfig) -> None:
        super().__init__(enabled=cfg.enabled)
        self.broker = cfg.broker
        self.port = cfg.port
        self.base_topic = cfg.base_topic.strip("/")
        self.username = cfg.username
        self.password = cfg.password

    def health(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "enabled": self.enabled,
            "dependency_installed": HAS_PAHO_MQTT,
            "broker": self.broker,
        }

    def dispatch(self, event: ActionEvent) -> AdapterResult:
        if not HAS_PAHO_MQTT:
            return AdapterResult(adapter=self.name, ok=False, message="Chưa cài thư viện paho-mqtt")
        if not self.broker:
            return AdapterResult(adapter=self.name, ok=False, message="Chưa cấu hình MQTT_BROKER")

        topic = f"{self.base_topic}/{event.action.lower()}"
        payload = json.dumps(
            {
                "action": event.action,
                "device": event.device,
                "gesture": event.gesture,
                "state": event.device_state,
                "timestamp": event.timestamp,
            },
            ensure_ascii=False,
        )
        try:
            client = mqtt_client.Client()
            if self.username:
                client.username_pw_set(self.username, self.password)
            client.connect(self.broker, self.port, keepalive=10)
            info = client.publish(topic, payload)
            info.wait_for_publish(timeout=2.0)
            client.disconnect()
            return AdapterResult(adapter=self.name, ok=True, message=f"MQTT -> {topic}")
        except Exception as exc:
            return AdapterResult(adapter=self.name, ok=False, message=f"MQTT error: {exc}")
