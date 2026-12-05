"""Home Assistant REST API device adapter."""

from __future__ import annotations

from typing import Any
import requests

from hand_smart.config.schema import HomeAssistantAdapterConfig
from .base import ActionEvent, AdapterResult, BaseDeviceAdapter


class HomeAssistantAdapter(BaseDeviceAdapter):
    name = "homeassistant"

    def __init__(self, cfg: HomeAssistantAdapterConfig) -> None:
        super().__init__(enabled=cfg.enabled)
        self.url = cfg.url.rstrip("/")
        self.token = cfg.token
        self.timeout_sec = cfg.timeout_sec
        self.service_map: dict[str, dict[str, Any]] = dict(cfg.service_map)
        self._session = requests.Session()

    def dispatch(self, event: ActionEvent) -> AdapterResult:
        if not self.url or not self.token:
            return AdapterResult(adapter=self.name, ok=False, message="Thiếu HA_URL hoặc HA_TOKEN")
        mapping = self.service_map.get(event.action)
        if not mapping:
            return AdapterResult(adapter=self.name, ok=True, message="No HA mapping configured")

        domain = mapping.get("domain", "homeassistant")
        service = mapping.get("service", "turn_on")
        payload = mapping.get("data", {})
        endpoint = f"{self.url}/api/services/{domain}/{service}"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        try:
            resp = self._session.post(endpoint, json=payload, headers=headers, timeout=self.timeout_sec)
            resp.raise_for_status()
            return AdapterResult(adapter=self.name, ok=True, message=f"HA {domain}.{service} OK")
        except Exception as exc:
            return AdapterResult(adapter=self.name, ok=False, message=f"HA error: {exc}")
