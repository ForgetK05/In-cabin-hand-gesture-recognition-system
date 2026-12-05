"""Integration tests for FastAPI REST API, MJPEG stream, and WebSocket without physical webcam."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from hand_smart.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _prepare_isolated_root(tmp_path: Path) -> Path:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    (tmp_path / "models" / "inbox").mkdir(parents=True, exist_ok=True)
    (tmp_path / "snapshots").mkdir(parents=True, exist_ok=True)
    return tmp_path


def test_web_api_and_websocket(tmp_path: Path):
    iso_root = _prepare_isolated_root(tmp_path)
    app = create_app(project_root=iso_root, mock_camera=True, skip_model_load=True)

    with TestClient(app) as client:
        # Health & State
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        assert "devices" in r_state.json()

        # Upload a real model (.pt) via multipart form
        src_mlp = REPO_ROOT / "models" / "hagrid_gesture_mlp" / "model.pt"
        with src_mlp.open("rb") as f:
            r_up = client.post(
                "/api/models/import",
                files={"file": ("uploaded_mlp.pt", f, "application/octet-stream")},
                data={"custom_name": "test_mlp", "activate": "false"},
            )
        assert r_up.status_code == 200
        assert r_up.json()["manifest"]["model_id"] == "test_mlp"

        # Add mock camera & remove it
        r_add_cam = client.post(
            "/api/cameras",
            json={
                "camera_id": "cam_test_2",
                "name": "Test RTSP Mock",
                "room": "kitchen",
                "source_type": "mock",
                "source": "mock",
            },
        )
        assert r_add_cam.status_code == 200
        assert any(c["camera_id"] == "cam_test_2" for c in r_add_cam.json()["cameras"])

        r_del_cam = client.delete("/api/cameras/cam_test_2")
        assert r_del_cam.status_code == 200

        # Manual device control & call simulation
        r_ac = client.post("/api/devices/action", json={"action": "AC_ON"})
        assert r_ac.status_code == 200
        assert r_ac.json()["devices"]["ac"]["on"] is True

        r_call = client.post("/api/devices/call/incoming")
        assert r_call.status_code == 200
        assert r_call.json()["devices"]["call"]["state"] == "INCOMING"

        # Rules mapping update & reset
        r_map = client.put(
            "/api/rules/mappings",
            json={"pipeline": "detect", "mappings": {"like": "LIGHT_ON"}},
        )
        assert r_map.status_code == 200
        assert r_map.json()["rules"]["active_mappings"]["like"] == "LIGHT_ON"

        r_reset = client.post("/api/rules/reset")
        assert r_reset.status_code == 200
        assert r_reset.json()["rules"]["active_mappings"]["like"] == "AC_ON"

        # WebSocket receives real-time JSON
        with client.websocket_connect("/ws/state") as ws:
            msg = ws.receive_json()
            assert "devices" in msg
            assert "fps" in msg

        # MJPEG stream yields a JPEG boundary chunk
        with client.stream("GET", "/api/video/feed") as stream_resp:
            assert stream_resp.status_code == 200
            first_chunk = next(stream_resp.iter_bytes())
            assert b"--frame" in first_chunk or b"\xff\xd8" in first_chunk
