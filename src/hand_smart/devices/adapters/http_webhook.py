"""HTTP Webhook device adapter (ESP32 HTTP server / generic REST)."""

from __future__ import annotations

from typing import Any
import requests

from hand_smart.config.schema import HttpWebhookAdapterConfig
from .base import ActionEvent, AdapterResult, BaseDeviceAdapter


class HttpWebhookAdapter(BaseDeviceAdapter):
    name = "http_webhook"

    def __init__(self, cfg: HttpWebhookAdapterConfig) -> None:
        super().__init__(enabled=cfg.enabled)
        self.timeout_sec = cfg.timeout_sec
        self.endpoints: dict[str, dict[str, Any]] = dict(cfg.endpoints)
        self._session = requests.Session()

    def dispatch(self, event: ActionEvent) -> AdapterResult:
        target = self.endpoints.get(event.action)
        if not target or not target.get("url"):
            return AdapterResult(adapter=self.name, ok=True, message="No webhook configured")

        url = str(target["url"])
        method = str(target.get("method", "POST")).upper()
        headers = target.get("headers") or {}
        payload = target.get("payload") or {
            "action": event.action,
            "device": event.device,
            "state": event.device_state,
        }
        try:
            resp = self._session.request(method, url, json=payload, headers=headers, timeout=self.timeout_sec)
            resp.raise_for_status()
            return AdapterResult(adapter=self.name, ok=True, message=f"HTTP {resp.status_code}")
        except Exception as exc:
            return AdapterResult(adapter=self.name, ok=False, message=f"Webhook error: {exc}")
