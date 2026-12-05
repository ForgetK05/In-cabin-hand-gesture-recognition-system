"""Local simulated device adapter."""

from __future__ import annotations

from .base import ActionEvent, AdapterResult, BaseDeviceAdapter


class SimulatedAdapter(BaseDeviceAdapter):
    name = "simulated"

    def __init__(self, enabled: bool = True) -> None:
        super().__init__(enabled=enabled)
        self.history: list[ActionEvent] = []

    def dispatch(self, event: ActionEvent) -> AdapterResult:
        self.history.append(event)
        if len(self.history) > 100:
            self.history.pop(0)
        return AdapterResult(adapter=self.name, ok=True, message=f"Simulated {event.action}")
