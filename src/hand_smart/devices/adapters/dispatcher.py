"""Asynchronous ThreadPool dispatcher for enabled IoT adapters."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from hand_smart.config.schema import AdaptersConfig
from .base import ActionEvent, AdapterResult, BaseDeviceAdapter
from .homeassistant import HomeAssistantAdapter
from .http_webhook import HttpWebhookAdapter
from .mqtt_adapter import MqttAdapter
from .simulated import SimulatedAdapter


class AdapterDispatcher:
    def __init__(self, adapters_cfg: AdaptersConfig) -> None:
        self._adapters: list[BaseDeviceAdapter] = [
            SimulatedAdapter(enabled=adapters_cfg.simulated.enabled),
            HomeAssistantAdapter(adapters_cfg.homeassistant),
            MqttAdapter(adapters_cfg.mqtt),
            HttpWebhookAdapter(adapters_cfg.http_webhook),
        ]
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="iot-adapter")

    def list_adapters(self) -> list[dict]:
        return [adapter.health() for adapter in self._adapters]

    def dispatch_async(
        self,
        event: ActionEvent,
        callback: Callable[[int, list[dict]], None] | None = None,
    ) -> None:
        enabled_adapters = [a for a in self._adapters if a.enabled]
        if not enabled_adapters:
            return

        def _run() -> list[AdapterResult]:
            results: list[AdapterResult] = []
            for adapter in enabled_adapters:
                try:
                    results.append(adapter.dispatch(event))
                except Exception as exc:  # pragma: no cover
                    results.append(AdapterResult(adapter=adapter.name, ok=False, message=str(exc)))
            if callback is not None:
                callback(event.event_id, [r.to_dict() for r in results])
            return results

        self._pool.submit(_run)

    def dispatch_sync(self, event: ActionEvent) -> list[AdapterResult]:
        results: list[AdapterResult] = []
        for adapter in self._adapters:
            if adapter.enabled:
                results.append(adapter.dispatch(event))
        return results

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
