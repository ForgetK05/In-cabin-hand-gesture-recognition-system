"""Main runtime orchestrator tying cameras, AI pipelines, stabilizer, rules, and IoT adapters."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import ultralytics

from hand_smart.cameras import CameraManager
from hand_smart.config import (
    AppConfig,
    CameraEntry,
    load_app_config,
    load_cameras_config,
    load_devices_config,
    load_rules_config,
    reset_rules_override,
    resolve_project_root,
    save_rules_override,
    save_user_overrides,
)
from hand_smart.devices import ActionEvent, AdapterDispatcher, DeviceRegistry
from hand_smart.gestures import GestureStabilizer
from hand_smart.models_hub import ModelManifest, ModelRegistry
from hand_smart.rules import RuleEngine, SmartAction, get_action_catalog
from hand_smart.vision import (
    BaseGestureRecognizer,
    HandDetection,
    PoseMlpRecognizer,
    YoloDetectRecognizer,
    draw_detections_overlay,
)


class SystemOrchestrator:
    """Thread-safe coordinator running the background vision loop and exposing control APIs."""

    def __init__(
        self,
        *,
        project_root: Path | None = None,
        mock_camera: bool = False,
        skip_model_load: bool = False,
    ) -> None:
        self.root = resolve_project_root(project_root)
        self.mock_camera = mock_camera
        self.skip_model_load = skip_model_load

        self.app_cfg: AppConfig = load_app_config(self.root)
        self.cameras_cfg = load_cameras_config(self.root)
        self.devices_cfg = load_devices_config(self.root)
        self.rules_cfg = load_rules_config(self.root)

        self.model_registry = ModelRegistry(self.root / "models")
        self.camera_manager = CameraManager(
            self.cameras_cfg,
            project_root=self.root,
            force_mock=mock_camera,
        )
        self.rule_engine = RuleEngine(
            self.rules_cfg,
            slot_timeout_sec=self.app_cfg.control.slot_timeout_sec,
            confirm_timeout_sec=self.app_cfg.control.confirm_timeout_sec,
        )
        self.stabilizer = GestureStabilizer(
            vote_window=self.app_cfg.control.vote_window,
            hold_duration=self.app_cfg.control.hold_duration,
            release_duration=self.app_cfg.control.release_duration,
        )
        self.device_registry = DeviceRegistry(
            self.devices_cfg,
            call_end_reset_sec=self.app_cfg.control.call_end_reset_sec,
            strict_call_context=self.app_cfg.control.strict_call_context,
        )
        self.dispatcher = AdapterDispatcher(self.app_cfg.adapters)

        self._vision_lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._loop_thread: threading.Thread | None = None

        self._recognizer: BaseGestureRecognizer | None = None
        self._vision_error: str = ""
        self.camera_paused: bool = False
        self.fps: float = 0.0

        self._latest_raw_frame: np.ndarray | None = None
        self._latest_annotated_frame: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None
        self._last_jpeg_encode_t: float = 0.0
        self._stream_clients: int = 0

        self._current_gesture_name: str | None = None
        self._current_gesture_conf: float = 0.0
        self._current_candidate_action: str = SmartAction.NO_ACTION.value
        self._last_hold_progress: float = 0.0
        self._last_is_locked: bool = False

    def start(self) -> None:
        if self._loop_thread is not None and self._loop_thread.is_alive():
            return
        self._stop_event.clear()
        self.model_registry.scan_inbox(run_smoke_test=not self.skip_model_load)
        self.camera_manager.start()
        if not self.skip_model_load:
            self._load_configured_recognizer()
        self._loop_thread = threading.Thread(target=self._vision_loop, daemon=True, name="vision-loop")
        self._loop_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._loop_thread is not None and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=2.0)
        self._loop_thread = None
        with self._vision_lock:
            if self._recognizer is not None:
                self._recognizer.unload()
                self._recognizer = None
        self.camera_manager.stop()
        self.dispatcher.shutdown()

    def _build_recognizer(
        self,
        pipeline: str,
        detector_id: str,
        pose_id: str,
        mlp_id: str,
    ) -> BaseGestureRecognizer:
        vcfg = self.app_cfg.vision
        if pipeline == "detect":
            manifest = self.model_registry.get(detector_id)
            if manifest is None:
                candidates = self.model_registry.list_models(role="gesture_detector")
                if not candidates:
                    raise FileNotFoundError("Chưa có model detect cử chỉ nào trong Model Hub.")
                manifest = candidates[0]
            return YoloDetectRecognizer(
                manifest.model_id,
                Path(manifest.model_path),
                imgsz=manifest.imgsz or 512,
                conf=vcfg.conf,
                max_det=vcfg.max_det,
                device=vcfg.device,
                use_half=vcfg.use_half,
                architecture=manifest.architecture,
            )

        if pipeline == "pose_mlp":
            pose_m = self.model_registry.get(pose_id) or next(
                iter(self.model_registry.list_models(role="hand_pose")), None
            )
            mlp_m = self.model_registry.get(mlp_id) or next(
                iter(self.model_registry.list_models(role="custom_mlp")), None
            )
            if pose_m is None or mlp_m is None:
                raise FileNotFoundError(
                    "Pipeline 'pose_mlp' cần đủ 1 model hand_pose và 1 model custom_mlp trong Model Hub."
                )
            return PoseMlpRecognizer(
                pose_m.model_id,
                Path(pose_m.model_path),
                mlp_m.model_id,
                Path(mlp_m.model_path),
                imgsz=pose_m.imgsz or 640,
                det_conf=vcfg.pose_det_conf,
                mlp_conf=vcfg.mlp_conf,
                max_det=vcfg.max_det,
                device=vcfg.device,
                use_half=vcfg.use_half,
            )

        raise ValueError(f"Unsupported pipeline '{pipeline}'")

    def _load_configured_recognizer(self) -> None:
        vcfg = self.app_cfg.vision
        with self._vision_lock:
            try:
                rec = self._build_recognizer(
                    vcfg.active_pipeline,
                    vcfg.active_detector_id,
                    vcfg.active_pose_id,
                    vcfg.active_mlp_id,
                )
                rec.load()
                if self._recognizer is not None:
                    self._recognizer.unload()
                self._recognizer = rec
                self._vision_error = ""
            except Exception as exc:
                self._vision_error = str(exc)

    def switch_pipeline(
        self,
        *,
        pipeline: str | None = None,
        detector_id: str | None = None,
        pose_id: str | None = None,
        mlp_id: str | None = None,
    ) -> dict[str, Any]:
        vcfg = self.app_cfg.vision
        prev_state = {
            "active_pipeline": vcfg.active_pipeline,
            "active_detector_id": vcfg.active_detector_id,
            "active_pose_id": vcfg.active_pose_id,
            "active_mlp_id": vcfg.active_mlp_id,
        }
        new_pipeline = pipeline or vcfg.active_pipeline
        new_det = detector_id or vcfg.active_detector_id
        new_pose = pose_id or vcfg.active_pose_id
        new_mlp = mlp_id or vcfg.active_mlp_id

        with self._vision_lock:
            new_rec = self._build_recognizer(new_pipeline, new_det, new_pose, new_mlp)
            new_rec.load()
            if self._recognizer is not None:
                self._recognizer.unload()
            self._recognizer = new_rec
            self._vision_error = ""

        self.model_registry.save_rollback_point(prev_state)
        self.app_cfg = save_user_overrides(
            {
                "vision": {
                    "active_pipeline": new_pipeline,
                    "active_detector_id": new_rec.model_ids[0] if new_pipeline == "detect" else new_det,
                    "active_pose_id": new_rec.model_ids[0] if new_pipeline == "pose_mlp" else new_pose,
                    "active_mlp_id": new_rec.model_ids[1] if new_pipeline == "pose_mlp" else new_mlp,
                }
            },
            self.root,
        )
        self.stabilizer.reset()
        return self.get_state_snapshot()

    def rollback_model(self) -> dict[str, Any]:
        prev = self.model_registry.pop_rollback_point()
        if prev is None:
            raise ValueError("Không có cấu hình model trước đó để quay lại.")
        return self.switch_pipeline(
            pipeline=prev["active_pipeline"],
            detector_id=prev["active_detector_id"],
            pose_id=prev["active_pose_id"],
            mlp_id=prev["active_mlp_id"],
        )

    def _dispatch_outcome(self, action: str, gesture: str, source: str, now: float) -> None:
        outcome = self.device_registry.execute_action(
            action,
            gesture=gesture,
            source=source,
            now=now,
        )
        if outcome.executed and action == SmartAction.CAMERA_SNAPSHOT.value:
            self.save_snapshot()
        if outcome.executed and outcome.event_id is not None:
            event = ActionEvent(
                event_id=outcome.event_id,
                action=outcome.action,
                device=outcome.device,
                gesture=gesture,
                source=source,
                timestamp=now,
                device_state=outcome.state_snapshot,
            )
            self.dispatcher.dispatch_async(event, callback=self.device_registry.attach_adapter_results)

    def _vision_loop(self) -> None:
        prev_t = time.time()
        frame_idx = 0
        while not self._stop_event.is_set():
            if self.camera_paused:
                time.sleep(0.05)
                continue

            ok, frame = self.camera_manager.read_frame()
            if not ok or frame is None:
                time.sleep(0.03)
                continue

            if self.app_cfg.vision.mirror:
                frame = cv2.flip(frame, 1)

            now = time.time()
            frame_idx += 1
            if frame_idx > 1:
                inst_fps = 1.0 / max(now - prev_t, 1e-4)
                self.fps = 0.9 * self.fps + 0.1 * inst_fps if self.fps > 0 else inst_fps
            prev_t = now

            self.device_registry.tick(now)
            detections: list[HandDetection] = []
            active_pipeline = self.app_cfg.vision.active_pipeline

            with self._vision_lock:
                rec = self._recognizer
                if rec is not None:
                    try:
                        detections = rec.predict(frame)
                    except Exception as exc:
                        self._vision_error = str(exc)

            primary_idx, primary_det = self.rule_engine.select_primary_detection(
                detections,
                active_pipeline,
                now=now,
            )
            if primary_det is not None:
                self._current_gesture_name = primary_det.gesture_name
                self._current_gesture_conf = primary_det.confidence
                candidate = self.rule_engine.resolve_action(primary_det.gesture_name, active_pipeline, now=now)
            else:
                self._current_gesture_name = None
                self._current_gesture_conf = 0.0
                candidate = SmartAction.NO_ACTION.value

            self._current_candidate_action = candidate
            stab = self.stabilizer.update(candidate, now=now)
            self._last_hold_progress = stab.hold_progress
            self._last_is_locked = stab.is_locked

            if stab.triggered_action is not None:
                decision = self.rule_engine.evaluate_trigger(stab.triggered_action, now=now)
                if decision.status_message:
                    self.device_registry.set_status_banner(decision.status_message, decision.status_level)
                for act in decision.execute_actions:
                    self._dispatch_outcome(
                        act,
                        gesture=self._current_gesture_name or "",
                        source="gesture",
                        now=now,
                    )

            display = frame.copy()
            if self.app_cfg.vision.draw_overlay and detections:
                draw_detections_overlay(
                    display,
                    detections,
                    primary_idx,
                    lambda g: self.rule_engine.resolve_action(g, active_pipeline, now=now),
                )

            with self._frame_lock:
                self._latest_raw_frame = frame
                self._latest_annotated_frame = display
                if self._stream_clients > 0:
                    ok_jpg, buf = cv2.imencode(
                        ".jpg",
                        display,
                        [int(cv2.IMWRITE_JPEG_QUALITY), int(self.app_cfg.web.jpeg_quality)],
                    )
                    if ok_jpg:
                        self._latest_jpeg = buf.tobytes()

    def get_latest_jpeg(self) -> bytes:
        with self._frame_lock:
            if self._latest_jpeg is not None:
                return self._latest_jpeg
            frame = self._latest_annotated_frame
            if frame is None:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                blank[:, :] = (24, 28, 38)
                cv2.putText(blank, "Starting camera...", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 200, 230), 2)
                frame = blank
            ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            return buf.tobytes() if ok_jpg else b""

    def register_stream_client(self, delta: int) -> None:
        with self._frame_lock:
            self._stream_clients = max(0, self._stream_clients + delta)

    def save_snapshot(self) -> str | None:
        with self._frame_lock:
            frame = self._latest_annotated_frame
            if frame is None:
                return None
            snap_dir = self.root / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            filename = f"snap_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            out_path = snap_dir / filename
            cv2.imwrite(str(out_path), frame)
            return str(out_path)

    def trigger_manual_action(self, action: str) -> dict[str, Any]:
        now = time.time()
        self._dispatch_outcome(action, gesture="manual_ui", source="manual_ui", now=now)
        return self.get_state_snapshot()

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        vision_patch = patch.get("vision") or {}
        control_patch = patch.get("control") or {}

        clean_patch: dict[str, Any] = {}
        if vision_patch:
            clean_patch["vision"] = vision_patch
        if control_patch:
            clean_patch["control"] = control_patch

        self.app_cfg = save_user_overrides(clean_patch, self.root)

        with self._vision_lock:
            if isinstance(self._recognizer, YoloDetectRecognizer):
                self._recognizer.conf = self.app_cfg.vision.conf
                self._recognizer.max_det = self.app_cfg.vision.max_det
            elif isinstance(self._recognizer, PoseMlpRecognizer):
                self._recognizer.det_conf = self.app_cfg.vision.pose_det_conf
                self._recognizer.mlp_conf = self.app_cfg.vision.mlp_conf
                self._recognizer.max_det = self.app_cfg.vision.max_det

        self.stabilizer.reconfigure(
            vote_window=self.app_cfg.control.vote_window,
            hold_duration=self.app_cfg.control.hold_duration,
            release_duration=self.app_cfg.control.release_duration,
        )
        self.device_registry.strict_call_context = self.app_cfg.control.strict_call_context
        return self.get_state_snapshot()

    def update_mappings(self, pipeline: str, mappings: dict[str, str]) -> dict[str, Any]:
        cleaned = self.rule_engine.set_mappings(pipeline, mappings)
        all_pipelines = self.rule_engine.get_all_pipelines()
        all_pipelines[pipeline] = cleaned
        self.rules_cfg = save_rules_override(all_pipelines, self.root)
        return self.get_state_snapshot()

    def reset_mappings(self) -> dict[str, Any]:
        self.rules_cfg = reset_rules_override(self.root)
        self.rule_engine.reset_from_config(self.rules_cfg)
        return self.get_state_snapshot()

    def apply_rule_preset(self, preset_name: str, pipeline: str | None = None) -> dict[str, Any]:
        target_pipeline = pipeline or self.app_cfg.vision.active_pipeline
        cleaned = self.rule_engine.apply_preset(preset_name, target_pipeline)
        all_pipelines = self.rule_engine.get_all_pipelines()
        all_pipelines[target_pipeline] = cleaned
        self.rules_cfg = save_rules_override(all_pipelines, self.root)
        self.device_registry.set_status_banner(f"Đã áp dụng bộ cử chỉ '{preset_name}'", "success")
        return self.get_state_snapshot()

    def list_models_enriched(self) -> list[dict[str, Any]]:
        vcfg = self.app_cfg.vision
        active_ids = (
            {vcfg.active_detector_id}
            if vcfg.active_pipeline == "detect"
            else {vcfg.active_pose_id, vcfg.active_mlp_id}
        )
        active_mappings = self.rule_engine.get_mappings(vcfg.active_pipeline)
        required_gestures = set(active_mappings.keys())

        items: list[dict[str, Any]] = []
        for m in self.model_registry.list_models():
            d = m.model_dump(mode="json")
            d["is_active"] = m.model_id in active_ids
            if m.role in ("gesture_detector", "custom_mlp", "gesture_classifier"):
                d["missing_gestures"] = self.model_registry.missing_gestures(m.model_id, required_gestures)
            else:
                d["missing_gestures"] = []
            items.append(d)
        return items

    def get_supported_gestures(self) -> list[str]:
        with self._vision_lock:
            if self._recognizer is not None and self._recognizer.supported_gestures:
                return self._recognizer.supported_gestures

        vcfg = self.app_cfg.vision
        if vcfg.active_pipeline == "detect":
            m = self.model_registry.get(vcfg.active_detector_id)
        else:
            m = self.model_registry.get(vcfg.active_mlp_id)
        if m is not None and m.classes:
            return [m.classes[k] for k in sorted(m.classes.keys())]
        return sorted(self.rule_engine.get_mappings(vcfg.active_pipeline).keys())

    def get_health(self) -> dict[str, Any]:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        return {
            "status": "ok",
            "gpu_available": torch.cuda.is_available(),
            "device_name": gpu_name,
            "ultralytics_version": ultralytics.__version__,
            "active_pipeline": self.app_cfg.vision.active_pipeline,
            "vision_error": self._vision_error,
            "camera": self.camera_manager.get_active_status().to_dict(),
            "model_count": len(self.model_registry.list_models()),
        }

    def get_state_snapshot(self) -> dict[str, Any]:
        now = time.time()
        vcfg = self.app_cfg.vision
        active_pipeline = vcfg.active_pipeline
        return {
            "timestamp": now,
            "fps": round(self.fps, 1),
            "camera_paused": self.camera_paused,
            "camera": self.camera_manager.get_active_status().to_dict(),
            "cameras": self.camera_manager.list_cameras(),
            "vision": {
                "active_pipeline": active_pipeline,
                "active_detector_id": vcfg.active_detector_id,
                "active_pose_id": vcfg.active_pose_id,
                "active_mlp_id": vcfg.active_mlp_id,
                "conf": vcfg.conf,
                "pose_det_conf": vcfg.pose_det_conf,
                "mlp_conf": vcfg.mlp_conf,
                "mirror": vcfg.mirror,
                "draw_overlay": vcfg.draw_overlay,
                "error": self._vision_error,
                "supported_gestures": self.get_supported_gestures(),
            },
            "control": {
                "vote_window": self.app_cfg.control.vote_window,
                "hold_duration": self.app_cfg.control.hold_duration,
                "release_duration": self.app_cfg.control.release_duration,
                "strict_call_context": self.device_registry.strict_call_context,
            },
            "gesture": {
                "name": self._current_gesture_name,
                "confidence": round(self._current_gesture_conf, 3),
                "candidate_action": self._current_candidate_action,
                "hold_progress": round(self._last_hold_progress, 3),
                "is_locked_repeat": self._last_is_locked,
            },
            "rules": {
                **self.rule_engine.get_status(now),
                "active_mappings": self.rule_engine.get_mappings(active_pipeline),
                "available_presets": self.rule_engine.list_presets(),
                "action_catalog": get_action_catalog(),
            },
            "devices": self.device_registry.get_devices_state(),
            "adapters": self.dispatcher.list_adapters(),
            "models": self.list_models_enriched(),
            "has_rollback": self.model_registry.has_rollback,
            "events": self.device_registry.get_events(limit=30),
        }
