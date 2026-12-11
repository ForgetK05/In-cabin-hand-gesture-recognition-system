"""Tests for the 13-class In-Cabin preset, Colab training notebook, and preset API."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from hand_smart.models_hub import ModelRegistry
from hand_smart.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_incabin_classes_yaml_matches_detector():
    cfg_path = REPO_ROOT / "configs" / "incabin_classes.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    classes = {int(k): str(v) for k, v in data["classes"].items()}
    assert len(classes) == 13
    assert classes[12] == "no_gesture"

    # Ensure zero two-hand unsafe classes appear in target classes
    unsafe = set(data["excluded_classes"]["two_hand_unsafe"])
    assert unsafe.isdisjoint(set(classes.values()))

    # Every mapping gesture must be in the 12 non-idle target classes
    mappings = data["mappings"]
    assert len(mappings) == 12
    assert set(mappings.keys()) == set(classes.values()) - {"no_gesture"}

    # Check compatibility with existing yolo11_gesture_34 model
    reg = ModelRegistry(REPO_ROOT / "models")
    missing = reg.missing_gestures("yolo11_gesture_34", mappings.keys())
    assert missing == []


def test_colab_incabin_notebook_valid_and_synced():
    nb_path = REPO_ROOT / "colab" / "train_incabin_hagridv2.ipynb"
    if not nb_path.exists():
        pytest.skip("Legacy notebook colab/train_incabin_hagridv2.ipynb is not present.")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4

    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 7

    for idx, src in enumerate(code_cells):
        compile(src, f"colab_cell_{idx + 1}", "exec")

    # Verify Cell 2 TARGET_CLASSES matches configs/incabin_classes.yaml
    target_block = "\n".join(
        line for line in code_cells[1].splitlines()
        if not line.startswith("subprocess.") and not line.startswith("import torch") and not line.startswith("import ultralytics") and not line.startswith("print(")
    )
    ns_targets: dict = {}
    exec(compile(target_block, "colab_targets", "exec"), ns_targets)

    yaml_classes = yaml.safe_load((REPO_ROOT / "configs" / "incabin_classes.yaml").read_text(encoding="utf-8"))["classes"]
    expected = [yaml_classes[i] for i in range(13)]
    assert ns_targets["TARGET_CLASSES"] == expected


def test_apply_incabin_preset_via_web_api(tmp_path: Path):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    (tmp_path / "models" / "inbox").mkdir(parents=True, exist_ok=True)
    (tmp_path / "snapshots").mkdir(parents=True, exist_ok=True)

    app = create_app(project_root=tmp_path, mock_camera=True, skip_model_load=True)
    with TestClient(app) as client:
        resp = client.post("/api/rules/preset/incabin_13")
        assert resp.status_code == 200
        body = resp.json()
        mappings = body["rules"]["active_mappings"]
        assert len(mappings) == 12
        assert mappings["ok"] == "SYSTEM_TOGGLE_LOCK"
        assert mappings["rock"] == "MEDIA_TOGGLE"
        assert "hand_heart" not in mappings
        assert "incabin_13" in body["rules"]["available_presets"]

        missing_resp = client.post("/api/rules/preset/nonexistent_preset")
        assert missing_resp.status_code == 404


def test_colab_pro_background_notebook_valid_and_synced():
    nb_path = REPO_ROOT / "colab" / "train_incabin_pro_background.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4

    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 3

    for idx, src in enumerate(code_cells):
        compile(src, f"colab_pro_cell_{idx + 1}", "exec")

    # Verify Cell 1 TARGET_CLASSES and MODEL_PRESETS without executing Drive/pip steps
    cell1_prefix = code_cells[0].split("# Mount Google Drive")[0]
    ns: dict = {}
    exec(compile(cell1_prefix, "colab_pro_cfg", "exec"), ns)

    yaml_classes = yaml.safe_load((REPO_ROOT / "configs" / "incabin_classes.yaml").read_text(encoding="utf-8"))["classes"]
    expected = [yaml_classes[i] for i in range(13)]
    assert ns["TARGET_CLASSES"] == expected
    for key in ("rtdetr-l", "yolo12m", "yolo11m"):
        assert key in ns["MODEL_PRESETS"]

    assert ns["DATA_SOURCE"] == "hagridv2_10gb"
    assert ns["MODEL_PRESETS"]["rtdetr-l"]["imgsz"] == 512
    assert "IMAGE_SHORT_SIDE" in code_cells[0]

    trainer_src = code_cells[1]
    for marker in (
        "on_fit_epoch_end",
        "createCLAHE",
        "runtime.unassign",
        "eval_day_vs_night.json",
        "hagridv2_full_13",
        "dataset_cache",
        "empty_cache",
        "__MACOSX",
        "UnicodeDecodeError",
    ):
        assert marker in trainer_src
