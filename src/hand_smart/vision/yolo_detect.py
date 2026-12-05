"""Pipeline A: Single-stage YOLO / RT-DETR gesture detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import torch

from hand_smart.models_hub.inspector import load_ultralytics_model
from .base import BaseGestureRecognizer
from .types import HandDetection


def resolve_torch_device(device_pref: str) -> str:
    if device_pref != "auto":
        return device_pref
    return "0" if torch.cuda.is_available() else "cpu"


class YoloDetectRecognizer(BaseGestureRecognizer):
    pipeline_type = "detect"
    display_name = "YOLO / RT-DETR Detect (Trực tiếp)"

    def __init__(
        self,
        model_id: str,
        model_path: Path,
        *,
        imgsz: int = 512,
        conf: float = 0.50,
        max_det: int = 2,
        device: str = "auto",
        use_half: bool = True,
        architecture: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._model_path = Path(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.max_det = max_det
        self._device = resolve_torch_device(device)
        self._use_half = bool(use_half and self._device != "cpu" and torch.cuda.is_available())
        self._architecture = architecture
        self._model: Any = None
        self._names: list[str] = []

    @property
    def model_ids(self) -> list[str]:
        return [self._model_id]

    @property
    def supported_gestures(self) -> list[str]:
        return list(self._names)

    def load(self) -> None:
        self.unload()
        self._model = load_ultralytics_model(self._model_path, architecture=self._architecture)
        raw_names = self._model.names
        if isinstance(raw_names, dict):
            self._names = [str(raw_names[k]) for k in sorted(raw_names.keys())]
        else:
            self._names = [str(x) for x in raw_names]

    def predict(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        if self._model is None:
            return []
        results = self._model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self._device,
            half=self._use_half,
            max_det=self.max_det,
            verbose=False,
        )
        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy_list = res.boxes.xyxy.cpu().numpy()
        cls_list = res.boxes.cls.int().cpu().tolist()
        conf_list = res.boxes.conf.cpu().tolist()

        detections: list[HandDetection] = []
        for box, cid, cconf in zip(xyxy_list, cls_list, conf_list):
            if isinstance(self._model.names, dict):
                cname = str(self._model.names.get(int(cid), str(cid)))
            else:
                cname = str(self._model.names[int(cid)])
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            detections.append(
                HandDetection(
                    gesture_name=cname,
                    gesture_id=int(cid),
                    confidence=float(cconf),
                    bbox=(x1, y1, x2, y2),
                    keypoints=None,
                    source_engine="detect",
                )
            )
        return detections

    def unload(self) -> None:
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
