"""Tests for 89-dim geometric features and Vision recognizer pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hand_smart.vision import (
    PoseMlpRecognizer,
    YoloDetectRecognizer,
    extract_features_batch,
    extract_features_single,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"


def _sample_hand_landmarks() -> np.ndarray:
    rng = np.random.default_rng(42)
    pts = np.linspace(0.2, 0.7, 42, dtype=np.float32).reshape(21, 2)
    pts += rng.normal(0.0, 0.02, size=(21, 2)).astype(np.float32)
    return pts


def test_feature_extractor_shape_and_invariance():
    pts = _sample_hand_landmarks()
    f_orig = extract_features_single(pts)
    assert f_orig.shape == (89,)
    assert np.all(np.isfinite(f_orig))

    # Translation + uniform scaling invariance
    pts_shifted_scaled = (pts * 1.75) + np.array([0.3, -0.15], dtype=np.float32)
    f_trans = extract_features_single(pts_shifted_scaled)
    np.testing.assert_allclose(f_orig, f_trans, atol=1e-4)

    batch = extract_features_batch(np.stack([pts, pts_shifted_scaled], axis=0))
    assert batch.shape == (2, 89)


def test_pipeline_a_yolo_detect_inference():
    model_path = MODELS_DIR / "yolo11_gesture_34" / "model.pt"
    rec = YoloDetectRecognizer("yolo11_gesture_34", model_path, imgsz=512, conf=0.50)
    rec.load()
    try:
        assert len(rec.supported_gestures) == 34
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = rec.predict(dummy)
        assert isinstance(dets, list)
    finally:
        rec.unload()


def test_pipeline_b_pose_mlp_inference():
    pose_path = MODELS_DIR / "yolo11_hand_pose" / "model.pt"
    mlp_path = MODELS_DIR / "hagrid_gesture_mlp" / "model.pt"
    rec = PoseMlpRecognizer("yolo11_hand_pose", pose_path, "hagrid_gesture_mlp", mlp_path)
    rec.load()
    try:
        assert len(rec.supported_gestures) == 19
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = rec.predict(dummy)
        assert isinstance(dets, list)
    finally:
        rec.unload()
