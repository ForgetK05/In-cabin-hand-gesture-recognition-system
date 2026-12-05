"""Tests for Model Hub inspection, Colab zip import, Zip Slip guard, and registry."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pytest
import torch
import ultralytics

from hand_smart.models_hub import (
    ModelRegistry,
    import_model_file,
    inspect_checkpoint,
    load_ultralytics_model,
)
from hand_smart.vision import YoloDetectRecognizer

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"


def test_real_migrated_models_registered():
    registry = ModelRegistry(MODELS_DIR)
    models = {m.model_id: m for m in registry.list_models()}

    assert "yolo11_gesture_34" in models
    det = models["yolo11_gesture_34"]
    assert det.role == "gesture_detector"
    assert det.num_classes == 34
    assert det.classes[0] == "call"
    assert det.classes[33] == "no_gesture"
    assert det.smoke_test_ok is True

    assert "yolo11_hand_pose" in models
    pose = models["yolo11_hand_pose"]
    assert pose.role == "hand_pose"
    assert pose.kpt_shape == [21, 3]
    assert pose.smoke_test_ok is True

    assert "hagrid_gesture_mlp" in models
    mlp = models["hagrid_gesture_mlp"]
    assert mlp.role == "custom_mlp"
    assert mlp.num_classes == 19
    assert mlp.in_features == 89
    assert mlp.smoke_test_ok is True


def test_import_colab_zip_bundle_with_artifacts(tmp_path: Path):
    src_mlp = MODELS_DIR / "hagrid_gesture_mlp" / "model.pt"
    assert src_mlp.exists()

    zip_path = tmp_path / "colab_run_bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(src_mlp, arcname="train/weights/best.pt")
        zf.writestr("train/args.yaml", "imgsz: 512\nepochs: 30\n")
        zf.writestr("train/results.csv", "epoch,mAP50\n1,0.95\n")

    dest_models = tmp_path / "models"
    manifest = import_model_file(zip_path, dest_models, custom_name="colab_mlp_v2", run_smoke_test=True)
    assert manifest.model_id == "colab_mlp_v2"
    assert manifest.role == "custom_mlp"
    assert manifest.smoke_test_ok is True
    assert "args.yaml" in manifest.artifacts
    assert "results.csv" in manifest.artifacts
    assert (dest_models / "colab_mlp_v2" / "manifest.yaml").exists()


def test_last_pt_records_warning(tmp_path: Path):
    src_mlp = MODELS_DIR / "hagrid_gesture_mlp" / "model.pt"
    last_pt = tmp_path / "last.pt"
    shutil.copy2(src_mlp, last_pt)

    manifest = inspect_checkpoint(last_pt)
    assert manifest.is_last_checkpoint is True
    assert any("last.pt" in w for w in manifest.warnings)


def test_zip_slip_is_rejected(tmp_path: Path):
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.pt", "bad")

    with pytest.raises(ValueError, match="Zip Slip"):
        import_model_file(bad_zip, tmp_path / "models", run_smoke_test=False)


class RTDETRDetectionModel:
    """Top-level picklable stub mimicking Ultralytics RT-DETR model object."""

    def __init__(self, names: dict[int, str]) -> None:
        self.task = "detect"
        self.names = names
        self.yaml = {"yaml_file": "rtdetr-l.yaml", "nc": len(names)}


def test_rtdetr_checkpoint_detection_and_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    incabin_names = {
        0: "call", 1: "dislike", 2: "fist", 3: "like", 4: "little_finger",
        5: "mute", 6: "ok", 7: "palm", 8: "point", 9: "rock",
        10: "two_up", 11: "two_up_inverted", 12: "no_gesture",
    }
    rtdetr_pt = tmp_path / "incabin_rtdetr_best.pt"
    torch.save(
        {
            "model": RTDETRDetectionModel(incabin_names),
            "train_args": {"model": "rtdetr-l.pt", "task": "detect", "imgsz": 640},
            "version": str(ultralytics.__version__),
        },
        str(rtdetr_pt),
    )

    manifest = inspect_checkpoint(rtdetr_pt)
    assert manifest.architecture == "rtdetr"
    assert manifest.role == "gesture_detector"
    assert manifest.num_classes == 13
    assert manifest.imgsz == 640

    calls: list[tuple[str, str]] = []

    class _FakeWrapper:
        def __init__(self, kind: str, path: str) -> None:
            calls.append((kind, path))
            self.names = incabin_names

    monkeypatch.setattr(ultralytics, "RTDETR", lambda p: _FakeWrapper("rtdetr", p))
    monkeypatch.setattr(ultralytics, "YOLO", lambda p: _FakeWrapper("yolo", p))

    load_ultralytics_model(rtdetr_pt)
    assert calls[-1][0] == "rtdetr"

    rec = YoloDetectRecognizer("incabin_rtdetr", rtdetr_pt, imgsz=640, architecture="rtdetr")
    rec.load()
    assert calls[-1][0] == "rtdetr"
    assert len(rec.supported_gestures) == 13

    yolo_pt = MODELS_DIR / "yolo11_gesture_34" / "model.pt"
    load_ultralytics_model(yolo_pt)
    assert calls[-1][0] == "yolo"
