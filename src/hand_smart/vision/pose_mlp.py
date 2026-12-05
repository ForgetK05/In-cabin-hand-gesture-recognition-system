"""Pipeline B: Two-stage YOLO11-Pose (21 keypoints) + HaGRID GestureMLP classifier."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

from .base import BaseGestureRecognizer
from .features import GestureMLP, extract_features_single, resolve_keypoints
from .types import HandDetection
from .yolo_detect import resolve_torch_device


class PoseMlpRecognizer(BaseGestureRecognizer):
    pipeline_type = "pose_mlp"
    display_name = "YOLO11-Pose + HaGRID MLP (21 khớp)"

    def __init__(
        self,
        pose_model_id: str,
        pose_model_path: Path,
        mlp_model_id: str,
        mlp_model_path: Path,
        *,
        imgsz: int = 640,
        det_conf: float = 0.25,
        mlp_conf: float = 0.55,
        max_det: int = 2,
        device: str = "auto",
        use_half: bool = True,
    ) -> None:
        self._pose_model_id = pose_model_id
        self._pose_model_path = Path(pose_model_path)
        self._mlp_model_id = mlp_model_id
        self._mlp_model_path = Path(mlp_model_path)
        self.imgsz = imgsz
        self.det_conf = det_conf
        self.mlp_conf = mlp_conf
        self.max_det = max_det
        self._device = resolve_torch_device(device)
        self._use_half = bool(use_half and self._device != "cpu" and torch.cuda.is_available())
        self._torch_device = torch.device("cuda" if self._device != "cpu" and torch.cuda.is_available() else "cpu")

        self._pose_model: YOLO | None = None
        self._mlp: GestureMLP | None = None
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None
        self._idx_to_class: dict[int, str] = {}
        self._names: list[str] = []

    @property
    def model_ids(self) -> list[str]:
        return [self._pose_model_id, self._mlp_model_id]

    @property
    def supported_gestures(self) -> list[str]:
        return list(self._names)

    def load(self) -> None:
        self.unload()
        self._pose_model = YOLO(str(self._pose_model_path))

        ckpt = torch.load(str(self._mlp_model_path), map_location="cpu", weights_only=False)
        in_features = int(ckpt.get("in_features", 89))
        num_classes = int(ckpt["num_classes"])
        mlp = GestureMLP(in_features=in_features, num_classes=num_classes)
        mlp.load_state_dict(ckpt["model_state_dict"])
        mlp.to(self._torch_device)
        mlp.eval()

        self._mlp = mlp
        self._feat_mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
        self._feat_std = np.asarray(ckpt["feat_std"], dtype=np.float32)
        raw_idx = ckpt["idx_to_class"]
        self._idx_to_class = {int(k): str(v) for k, v in raw_idx.items()}
        self._names = [self._idx_to_class[k] for k in sorted(self._idx_to_class.keys())]

    def predict(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        if self._pose_model is None or self._mlp is None or self._feat_mean is None or self._feat_std is None:
            return []

        results = self._pose_model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.det_conf,
            device=self._device,
            half=self._use_half,
            max_det=self.max_det,
            verbose=False,
        )
        res = results[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []

        h, w = frame_bgr.shape[:2]
        norm_div = np.array([max(1.0, float(w)), max(1.0, float(h))], dtype=np.float32)

        boxes = res.boxes.xyxy.cpu().numpy()
        kpt_xy = res.keypoints.xy.cpu().numpy()
        kpt_conf = (
            res.keypoints.conf.cpu().numpy()
            if res.keypoints.conf is not None
            else np.ones((len(boxes), 21), dtype=np.float32)
        )

        detections: list[HandDetection] = []
        for idx, (box, pts_px, confs) in enumerate(zip(boxes, kpt_xy, kpt_conf)):
            if pts_px.shape != (21, 2):
                continue
            fixed_pts, fixed_confs = resolve_keypoints(pts_px, confs)
            norm_pts = fixed_pts / norm_div
            feat = extract_features_single(norm_pts)
            feat_norm = (feat - self._feat_mean) / self._feat_std

            with torch.no_grad():
                tensor_in = torch.from_numpy(feat_norm[None, :]).to(self._torch_device)
                probs = torch.softmax(self._mlp(tensor_in), dim=1)[0]
                best_prob, best_cid = torch.max(probs, dim=0)

            prob_val = float(best_prob.item())
            cid_val = int(best_cid.item())
            cname = self._idx_to_class.get(cid_val, "no_gesture")
            if prob_val < self.mlp_conf:
                cname = "no_gesture"

            x1, y1, x2, y2 = [int(round(v)) for v in box]
            kpts_list = [(float(p[0]), float(p[1]), float(c)) for p, c in zip(fixed_pts, fixed_confs)]
            detections.append(
                HandDetection(
                    gesture_name=cname,
                    gesture_id=cid_val,
                    confidence=prob_val,
                    bbox=(x1, y1, x2, y2),
                    keypoints=kpts_list,
                    source_engine="pose_mlp",
                )
            )
        return detections

    def unload(self) -> None:
        self._pose_model = None
        self._mlp = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
