"""FastAPI REST API, MJPEG video stream, and WebSocket state routes."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from hand_smart.config import CameraEntry
from hand_smart.runtime import SystemOrchestrator


class ActivateModelRequest(BaseModel):
    pipeline: Literal["detect", "pose_mlp"] | None = None
    detector_id: str | None = None
    pose_id: str | None = None
    mlp_id: str | None = None


class AddCameraRequest(BaseModel):
    camera_id: str
    name: str
    room: str = "living_room"
    source_type: Literal["webcam", "rtsp", "mjpeg", "video_file", "mock"]
    source: str
    width: int = 640
    height: int = 480
    fps: int = 30
    fallback_to_mock: bool = True


class ManualActionRequest(BaseModel):
    action: str


class MappingsRequest(BaseModel):
    pipeline: str | None = None
    mappings: dict[str, str] = Field(default_factory=dict)


class SettingsPatchRequest(BaseModel):
    vision: dict[str, Any] = Field(default_factory=dict)
    control: dict[str, Any] = Field(default_factory=dict)


def build_router(orchestrator: SystemOrchestrator, static_dir: Path) -> APIRouter:
    router = APIRouter()

    @router.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @router.get("/api/health")
    def health() -> dict[str, Any]:
        return orchestrator.get_health()

    @router.get("/api/state")
    def state() -> dict[str, Any]:
        return orchestrator.get_state_snapshot()

    @router.get("/api/video/feed")
    async def video_feed() -> StreamingResponse:
        async def _frame_generator():
            orchestrator.register_stream_client(1)
            try:
                while not orchestrator._stop_event.is_set():
                    jpg = orchestrator.get_latest_jpeg()
                    if jpg:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                        )
                    await asyncio.sleep(0.04)
            finally:
                orchestrator.register_stream_client(-1)

        return StreamingResponse(
            _frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @router.websocket("/ws/state")
    async def ws_state(websocket: WebSocket) -> None:
        await websocket.accept()
        interval = 1.0 / max(1, orchestrator.app_cfg.web.ws_hz)
        try:
            while not orchestrator._stop_event.is_set():
                await websocket.send_json(orchestrator.get_state_snapshot())
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    # -------------------- Model Hub --------------------
    @router.get("/api/models")
    def list_models() -> dict[str, Any]:
        return {
            "models": orchestrator.list_models_enriched(),
            "has_rollback": orchestrator.model_registry.has_rollback,
        }

    @router.post("/api/models/import")
    async def import_model(
        file: UploadFile = File(...),
        custom_name: str | None = Form(default=None),
        activate: bool = Form(default=False),
    ) -> dict[str, Any]:
        filename = file.filename or "uploaded_model.pt"
        suffix = Path(filename).suffix.lower()
        if suffix not in (".pt", ".zip"):
            raise HTTPException(status_code=400, detail="Chỉ hỗ trợ file .pt hoặc .zip từ Colab.")

        with tempfile.TemporaryDirectory(prefix="hand_smart_upload_") as tmp_str:
            tmp_path = Path(tmp_str) / Path(filename).name
            with tmp_path.open("wb") as out_f:
                shutil.copyfileobj(file.file, out_f)
            try:
                manifest = orchestrator.model_registry.import_file(
                    tmp_path,
                    custom_name=custom_name.strip() if custom_name else None,
                    run_smoke_test=not orchestrator.skip_model_load,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        if activate and not orchestrator.skip_model_load:
            try:
                if manifest.role == "gesture_detector":
                    orchestrator.switch_pipeline(pipeline="detect", detector_id=manifest.model_id)
                elif manifest.role == "hand_pose":
                    orchestrator.switch_pipeline(pipeline="pose_mlp", pose_id=manifest.model_id)
                elif manifest.role == "custom_mlp":
                    orchestrator.switch_pipeline(pipeline="pose_mlp", mlp_id=manifest.model_id)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Đã nhập nhưng lỗi kích hoạt: {exc}") from exc

        return {"manifest": manifest.model_dump(mode="json"), "state": orchestrator.get_state_snapshot()}

    @router.post("/api/models/scan")
    def scan_inbox() -> dict[str, Any]:
        imported = orchestrator.model_registry.scan_inbox(
            run_smoke_test=not orchestrator.skip_model_load
        )
        return {
            "imported": [m.model_dump(mode="json") for m in imported],
            "state": orchestrator.get_state_snapshot(),
        }

    @router.post("/api/models/activate")
    def activate_model(req: ActivateModelRequest) -> dict[str, Any]:
        try:
            return orchestrator.switch_pipeline(
                pipeline=req.pipeline,
                detector_id=req.detector_id,
                pose_id=req.pose_id,
                mlp_id=req.mlp_id,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/models/rollback")
    def rollback_model() -> dict[str, Any]:
        try:
            return orchestrator.rollback_model()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/api/models/{model_id}")
    def delete_model(model_id: str) -> dict[str, Any]:
        vcfg = orchestrator.app_cfg.vision
        active_ids = (
            {vcfg.active_detector_id}
            if vcfg.active_pipeline == "detect"
            else {vcfg.active_pose_id, vcfg.active_mlp_id}
        )
        try:
            orchestrator.model_registry.delete_model(model_id, active_ids=active_ids)
            return orchestrator.get_state_snapshot()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -------------------- Cameras --------------------
    @router.get("/api/cameras")
    def list_cameras() -> dict[str, Any]:
        return {
            "active": orchestrator.camera_manager.get_active_status().to_dict(),
            "cameras": orchestrator.camera_manager.list_cameras(),
        }

    @router.post("/api/cameras")
    def add_camera(req: AddCameraRequest) -> dict[str, Any]:
        try:
            entry = CameraEntry(**req.model_dump())
            orchestrator.camera_manager.add_camera(entry)
            return orchestrator.get_state_snapshot()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/cameras/{camera_id}/select")
    def select_camera(camera_id: str) -> dict[str, Any]:
        try:
            orchestrator.camera_manager.select_camera(camera_id)
            return orchestrator.get_state_snapshot()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.delete("/api/cameras/{camera_id}")
    def remove_camera(camera_id: str) -> dict[str, Any]:
        try:
            orchestrator.camera_manager.remove_camera(camera_id)
            return orchestrator.get_state_snapshot()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/camera/toggle")
    def toggle_camera_pause() -> dict[str, Any]:
        orchestrator.camera_paused = not orchestrator.camera_paused
        return orchestrator.get_state_snapshot()

    @router.post("/api/camera/snapshot")
    def take_snapshot() -> dict[str, Any]:
        saved = orchestrator.save_snapshot()
        return {"saved_path": saved, "state": orchestrator.get_state_snapshot()}

    # -------------------- Devices --------------------
    @router.post("/api/devices/action")
    def device_action(req: ManualActionRequest) -> dict[str, Any]:
        return orchestrator.trigger_manual_action(req.action)

    @router.post("/api/devices/call/incoming")
    def incoming_call() -> dict[str, Any]:
        orchestrator.device_registry.trigger_incoming_call()
        return orchestrator.get_state_snapshot()

    @router.post("/api/devices/call/context")
    def toggle_call_context() -> dict[str, Any]:
        new_val = orchestrator.device_registry.toggle_call_context()
        return orchestrator.update_settings({"control": {"strict_call_context": new_val}})

    @router.post("/api/devices/reset")
    def reset_devices() -> dict[str, Any]:
        orchestrator.device_registry.reset()
        orchestrator.stabilizer.reset()
        orchestrator.rule_engine.gesture_locked = False
        orchestrator.rule_engine.pending_confirmation_action = None
        orchestrator.rule_engine.selected_slot = None
        return orchestrator.get_state_snapshot()

    # -------------------- Rules & Settings --------------------
    @router.put("/api/rules/mappings")
    def update_mappings(req: MappingsRequest) -> dict[str, Any]:
        pipeline = req.pipeline or orchestrator.app_cfg.vision.active_pipeline
        return orchestrator.update_mappings(pipeline, req.mappings)

    @router.post("/api/rules/reset")
    def reset_mappings() -> dict[str, Any]:
        return orchestrator.reset_mappings()

    @router.post("/api/rules/preset/{preset_name}")
    def apply_preset(preset_name: str) -> dict[str, Any]:
        try:
            return orchestrator.apply_rule_preset(preset_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.put("/api/settings")
    def update_settings(req: SettingsPatchRequest) -> dict[str, Any]:
        try:
            return orchestrator.update_settings(req.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
