"""Base device adapter contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActionEvent:
    event_id: int
    action: str
    device: str
    gesture: str
    source: str
    timestamp: float
    device_state: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdapterResult:
    adapter: str
    ok: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"adapter": self.adapter, "ok": self.ok, "message": self.message}


class BaseDeviceAdapter(ABC):
    name: str = "base"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    @abstractmethod
    def dispatch(self, event: ActionEvent) -> AdapterResult:
        """Send an ActionEvent to the target device/platform."""

    def health(self) -> dict[str, Any]:
        return {"name": self.name, "enabled": self.enabled}
