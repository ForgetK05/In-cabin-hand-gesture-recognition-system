"""Checkpoint inspection, role classification, and smoke testing for Model Hub."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import ultralytics
from pydantic import BaseModel, Field

ModelRole = Literal[
    "gesture_detector",
    "hand_detector",
    "hand_pose",
    "gesture_classifier",
    "custom_mlp",
]


class ModelManifest(BaseModel):
    model_id: str
    display_name: str
    role: ModelRole
    task: str
    architecture: str = "yolo"
    source_filename: str
    model_path: str
    num_classes: int = 0
    classes: dict[int, str] = Field(default_factory=dict)
    kpt_shape: list[int] | None = None
    imgsz: int = 640
    in_features: int | None = None
    train_metrics: dict[str, float] = Field(default_factory=dict)
    trained_at: str = ""
    imported_at: str = ""
    ultralytics_version: str = ""
    is_last_checkpoint: bool = False
    smoke_test_ok: bool = False
    smoke_test_message: str = ""
    warnings: list[str] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)


def sanitize_model_id(name: str) -> str:
    stem = Path(name).stem.lower()
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_")
    return cleaned or f"model_{int(datetime.now().timestamp())}"


def _normalize_names(raw_names: Any) -> dict[int, str]:
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in sorted(raw_names.items(), key=lambda kv: int(kv[0]))}
    if isinstance(raw_names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(raw_names)}
    return {}


def _extract_metrics(raw_metrics: Any) -> dict[str, float]:
    if not isinstance(raw_metrics, dict):
        return {}
    picked: dict[str, float] = {}
    for key, val in raw_metrics.items():
        if isinstance(val, (int, float)):
            picked[str(key)] = round(float(val), 5)
    return picked


def _classify_ultralytics_role(
    task: str,
    num_classes: int,
    kpt_shape: list[int] | None,
) -> ModelRole:
    if task == "pose" or kpt_shape is not None:
        return "hand_pose"
    if task == "classify":
        return "gesture_classifier"
    if task == "detect":
        if num_classes <= 1:
            return "hand_detector"
        return "gesture_detector"
    raise ValueError(f"Unsupported Ultralytics task '{task}' for hand_smart Model Hub.")


def detect_ultralytics_architecture(ckpt: dict[str, Any], model_obj: Any = None) -> str:
    """Detect whether an Ultralytics checkpoint belongs to RT-DETR or YOLO."""
    obj = model_obj or ckpt.get("model") or ckpt.get("ema")
    train_args = ckpt.get("train_args") or {}
    model_yaml = getattr(obj, "yaml", None) or {}
    candidates = [
        type(obj).__name__.lower() if obj is not None else "",
        str(train_args.get("model", "")).lower() if isinstance(train_args, dict) else "",
        str(model_yaml.get("yaml_file", "")).lower() if isinstance(model_yaml, dict) else "",
    ]
    if any("rtdetr" in item for item in candidates):
        return "rtdetr"
    return "yolo"


def load_ultralytics_model(pt_path: Path, architecture: str | None = None) -> Any:
    """Instantiate the appropriate Ultralytics wrapper (RTDETR or YOLO) for a checkpoint."""
    arch = (architecture or "").strip().lower()
    if arch not in ("yolo", "rtdetr"):
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        arch = detect_ultralytics_architecture(ckpt) if isinstance(ckpt, dict) else "yolo"
    if arch == "rtdetr":
        return ultralytics.RTDETR(str(pt_path))
    return ultralytics.YOLO(str(pt_path))


def inspect_checkpoint(
    pt_path: Path,
    *,
    original_filename: str | None = None,
    model_id: str | None = None,
) -> ModelManifest:
    """Inspect a .pt checkpoint (Ultralytics YOLO or HaGRID GestureMLP) without running training."""
    pt_path = Path(pt_path)
    if not pt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {pt_path}")

    orig_name = original_filename or pt_path.name
    resolved_id = sanitize_model_id(model_id or orig_name)
    warnings: list[str] = []
    is_last = Path(orig_name).name.lower() == "last.pt"
    if is_last:
        warnings.append(
            "Model được nhập từ last.pt (epoch cuối). Khuyến nghị dùng best.pt nếu có."
        )

    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint structure in {orig_name}: expected dict.")

    now_iso = datetime.now(timezone.utc).isoformat()

    # Case 1: HaGRID GestureMLP checkpoint
    if "model_state_dict" in ckpt and "idx_to_class" in ckpt:
        classes = _normalize_names(ckpt.get("idx_to_class"))
        best_acc = ckpt.get("best_test_acc")
        metrics = {"best_test_acc": round(float(best_acc), 4)} if isinstance(best_acc, (int, float)) else {}
        return ModelManifest(
            model_id=resolved_id,
            display_name=model_id or Path(orig_name).stem,
            role="custom_mlp",
            task="mlp_classify",
            architecture="mlp",
            source_filename=orig_name,
            model_path=str(pt_path),
            num_classes=int(ckpt.get("num_classes") or len(classes)),
            classes=classes,
            kpt_shape=None,
            imgsz=0,
            in_features=int(ckpt.get("in_features", 89)),
            train_metrics=metrics,
            trained_at="",
            imported_at=now_iso,
            ultralytics_version="",
            is_last_checkpoint=is_last,
            warnings=warnings,
        )

    # Case 2: Ultralytics YOLO checkpoint
    model_obj = ckpt.get("model") or ckpt.get("ema")
    if model_obj is None:
        raise ValueError(
            f"Không nhận diện được định dạng checkpoint '{orig_name}' (thiếu 'model' của YOLO hoặc 'model_state_dict' của MLP)."
        )

    train_args = ckpt.get("train_args") or {}
    model_yaml = getattr(model_obj, "yaml", None) or {}
    task = str(train_args.get("task") or getattr(model_obj, "task", "") or "detect")
    names = _normalize_names(getattr(model_obj, "names", None))
    num_classes = len(names) if names else int(model_yaml.get("nc") or 0)
    raw_kpt = model_yaml.get("kpt_shape")
    kpt_shape = [int(x) for x in raw_kpt] if isinstance(raw_kpt, (list, tuple)) else None

    role = _classify_ultralytics_role(task, num_classes, kpt_shape)
    arch = detect_ultralytics_architecture(ckpt, model_obj)
    raw_imgsz = train_args.get("imgsz", 640)
    if isinstance(raw_imgsz, (list, tuple)) and raw_imgsz:
        imgsz = int(raw_imgsz[0])
    else:
        imgsz = int(raw_imgsz or 640)

    ckpt_ver = str(ckpt.get("version") or "")
    local_ver = str(ultralytics.__version__)
    if ckpt_ver and ckpt_ver != local_ver:
        warnings.append(
            f"Phiên bản Ultralytics khi train ({ckpt_ver}) khác với máy hiện tại ({local_ver})."
        )

    if role == "hand_pose" and kpt_shape != [21, 3]:
        warnings.append(f"kpt_shape={kpt_shape}, chuẩn bàn tay là [21, 3].")

    return ModelManifest(
        model_id=resolved_id,
        display_name=model_id or Path(orig_name).stem,
        role=role,
        task=task,
        architecture=arch,
        source_filename=orig_name,
        model_path=str(pt_path),
        num_classes=num_classes,
        classes=names,
        kpt_shape=kpt_shape,
        imgsz=imgsz,
        train_metrics=_extract_metrics(ckpt.get("train_metrics")),
        trained_at=str(ckpt.get("date") or ""),
        imported_at=now_iso,
        ultralytics_version=ckpt_ver,
        is_last_checkpoint=is_last,
        warnings=warnings,
    )


def smoke_test_model(pt_path: Path, manifest: ModelManifest) -> tuple[bool, str]:
    """Run a single dummy inference pass to verify the checkpoint loads and runs cleanly."""
    try:
        device = "0" if torch.cuda.is_available() else "cpu"
        if manifest.role == "custom_mlp":
            from hand_smart.vision.features import GestureMLP

            ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
            in_features = int(ckpt.get("in_features", 89))
            num_classes = int(ckpt.get("num_classes", len(manifest.classes) or 19))
            model = GestureMLP(in_features=in_features, num_classes=num_classes)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            with torch.no_grad():
                dummy = torch.zeros((1, in_features), dtype=torch.float32)
                out = model(dummy)
            return True, f"MLP smoke test OK (output shape={tuple(out.shape)})"

        detector = load_ultralytics_model(pt_path, architecture=manifest.architecture or None)
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        detector.predict(
            dummy_img,
            imgsz=max(128, min(manifest.imgsz or 512, 640)),
            device=device,
            half=(device == "0"),
            verbose=False,
        )
        del detector
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        arch_label = (manifest.architecture or "yolo").upper()
        return True, f"{arch_label} {manifest.task} smoke test OK on device={device}"
    except Exception as exc:  # pragma: no cover - defensive fallback
        return False, f"Smoke test failed: {exc}"
