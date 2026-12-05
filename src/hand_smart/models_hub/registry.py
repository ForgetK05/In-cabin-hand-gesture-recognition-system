"""Model Hub registry for listing, validating, switching, and rolling back models."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

import yaml

from .importer import import_model_file, scan_inbox
from .inspector import ModelManifest, ModelRole


class ModelRegistry:
    """Manages imported models under models/<model_id>/."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        (self.models_dir / "inbox").mkdir(parents=True, exist_ok=True)
        self._rollback_state: dict[str, str] | None = None

    def list_models(self, role: ModelRole | None = None) -> list[ModelManifest]:
        manifests: list[ModelManifest] = []
        for entry in sorted(self.models_dir.iterdir()):
            if not entry.is_dir() or entry.name == "inbox":
                continue
            manifest_file = entry / "manifest.yaml"
            if not manifest_file.exists():
                continue
            raw = yaml.safe_load(manifest_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                continue
            manifest = ModelManifest.model_validate(raw)
            # Ensure model_path resolves to local directory even if project moved
            local_pt = entry / "model.pt"
            if local_pt.exists():
                manifest.model_path = str(local_pt)
            if role is None or manifest.role == role:
                manifests.append(manifest)
        return manifests

    def get(self, model_id: str) -> ModelManifest | None:
        manifest_file = self.models_dir / model_id / "manifest.yaml"
        if not manifest_file.exists():
            return None
        raw = yaml.safe_load(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        manifest = ModelManifest.model_validate(raw)
        local_pt = self.models_dir / model_id / "model.pt"
        if local_pt.exists():
            manifest.model_path = str(local_pt)
        return manifest

    def import_file(
        self,
        source_path: Path,
        *,
        custom_name: str | None = None,
        run_smoke_test: bool = True,
        overwrite: bool = False,
    ) -> ModelManifest:
        return import_model_file(
            source_path,
            self.models_dir,
            custom_name=custom_name,
            run_smoke_test=run_smoke_test,
            overwrite=overwrite,
        )

    def scan_inbox(self, *, run_smoke_test: bool = True) -> list[ModelManifest]:
        return scan_inbox(self.models_dir, run_smoke_test=run_smoke_test)

    def delete_model(self, model_id: str, *, active_ids: set[str] | None = None) -> None:
        if active_ids and model_id in active_ids:
            raise ValueError(f"Không thể xóa model '{model_id}' vì đang được kích hoạt.")
        target = self.models_dir / model_id
        if not target.exists() or model_id == "inbox":
            raise FileNotFoundError(f"Không tìm thấy model '{model_id}'.")
        shutil.rmtree(target)

    def save_rollback_point(self, state: dict[str, str]) -> None:
        self._rollback_state = dict(state)

    def pop_rollback_point(self) -> dict[str, str] | None:
        prev = self._rollback_state
        self._rollback_state = None
        return prev

    @property
    def has_rollback(self) -> bool:
        return self._rollback_state is not None

    def missing_gestures(self, model_id: str, required_gestures: Iterable[str]) -> list[str]:
        manifest = self.get(model_id)
        if manifest is None:
            return sorted(set(required_gestures))
        supported = set(manifest.classes.values())
        return sorted(g for g in set(required_gestures) if g not in supported)
