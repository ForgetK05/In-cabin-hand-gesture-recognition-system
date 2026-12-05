"""Tests for Model Hub inspection, Colab zip import, Zip Slip guard, and registry."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pytest

from hand_smart.models_hub import ModelRegistry, import_model_file, inspect_checkpoint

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
