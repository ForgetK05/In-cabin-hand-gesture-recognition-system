"""Abstract base class for gesture recognition pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from .types import HandDetection


class BaseGestureRecognizer(ABC):
    """Unified interface for Pipeline A (YOLO Detect) and Pipeline B (Pose + MLP)."""

    pipeline_type: str = "base"
    display_name: str = "Base Recognizer"

    @property
    @abstractmethod
    def model_ids(self) -> list[str]:
        """IDs of models currently backing this recognizer."""

    @property
    @abstractmethod
    def supported_gestures(self) -> list[str]:
        """Gesture class names produced by this recognizer."""

    @abstractmethod
    def load(self) -> None:
        """Load weights into memory / GPU."""

    @abstractmethod
    def predict(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        """Run inference on a single BGR frame."""

    @abstractmethod
    def unload(self) -> None:
        """Release models and GPU memory."""
