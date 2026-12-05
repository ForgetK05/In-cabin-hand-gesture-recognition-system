"""Import .pt checkpoints or Colab .zip training bundles into Model Hub."""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

import yaml

from .inspector import ModelManifest, inspect_checkpoint, sanitize_model_id, smoke_test_model

_OPTIONAL_ARTIFACTS = (
    "args.yaml",
    "results.csv",
    "results.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
)


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Safely extract zip contents while preventing Zip Slip traversal."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_resolved / member.filename).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise ValueError(f"Unsafe zip entry detected (Zip Slip): {member.filename}")
        zf.extractall(dest_resolved)


def _pick_weight_in_extracted_dir(extract_dir: Path) -> tuple[Path, str]:
    """Select weights/best.pt -> best.pt -> weights/last.pt -> last.pt -> first .pt."""
    all_pts = sorted(extract_dir.rglob("*.pt"))
    if not all_pts:
        raise ValueError("Không tìm thấy file .pt nào bên trong gói zip từ Colab.")

    priority_checks = [
        lambda p: p.name.lower() == "best.pt" and p.parent.name.lower() == "weights",
        lambda p: p.name.lower() == "best.pt",
        lambda p: p.name.lower() == "last.pt" and p.parent.name.lower() == "weights",
        lambda p: p.name.lower() == "last.pt",
    ]
    for predicate in priority_checks:
        for candidate in all_pts:
            if predicate(candidate):
                return candidate, candidate.name
    return all_pts[0], all_pts[0].name


def _unique_model_dir(models_dir: Path, base_id: str, overwrite: bool) -> tuple[str, Path]:
    if overwrite:
        return base_id, models_dir / base_id
    candidate_id = base_id
    suffix = 2
    while (models_dir / candidate_id).exists():
        candidate_id = f"{base_id}_{suffix}"
        suffix += 1
    return candidate_id, models_dir / candidate_id


def import_model_file(
    source_path: Path,
    models_dir: Path,
    *,
    custom_name: str | None = None,
    run_smoke_test: bool = True,
    overwrite: bool = False,
) -> ModelManifest:
    """Import a .pt file or Colab .zip bundle into models/<model_id>/."""
    source_path = Path(source_path)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    suffix = source_path.suffix.lower()
    if suffix not in (".pt", ".zip"):
        raise ValueError(f"Chỉ hỗ trợ nhập file .pt hoặc .zip (nhận được '{suffix}').")

    base_id = sanitize_model_id(custom_name or source_path.name)
    model_id, target_dir = _unique_model_dir(models_dir, base_id, overwrite=overwrite)

    with tempfile.TemporaryDirectory(prefix="hand_smart_import_") as tmp_str:
        tmp_dir = Path(tmp_str)
        copied_artifacts: list[str] = []

        if suffix == ".pt":
            staged_pt = tmp_dir / "model.pt"
            shutil.copy2(source_path, staged_pt)
            original_filename = source_path.name
        else:
            extract_dir = tmp_dir / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            _safe_extract_zip(source_path, extract_dir)
            picked_pt, original_filename = _pick_weight_in_extracted_dir(extract_dir)
            staged_pt = tmp_dir / "model.pt"
            shutil.copy2(picked_pt, staged_pt)

            for art_name in _OPTIONAL_ARTIFACTS:
                found = next(iter(extract_dir.rglob(art_name)), None)
                if found is not None and found.is_file():
                    shutil.copy2(found, tmp_dir / art_name)
                    copied_artifacts.append(art_name)

        manifest = inspect_checkpoint(
            staged_pt,
            original_filename=original_filename,
            model_id=model_id,
        )
        manifest.display_name = custom_name or Path(source_path.name).stem
        manifest.artifacts = copied_artifacts

        if run_smoke_test:
            ok, msg = smoke_test_model(staged_pt, manifest)
            manifest.smoke_test_ok = ok
            manifest.smoke_test_message = msg
            if not ok:
                manifest.warnings.append(msg)
        else:
            manifest.smoke_test_ok = True
            manifest.smoke_test_message = "Smoke test skipped"

        if target_dir.exists() and overwrite:
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        final_pt = target_dir / "model.pt"
        shutil.copy2(staged_pt, final_pt)
        for art_name in copied_artifacts:
            shutil.copy2(tmp_dir / art_name, target_dir / art_name)

        manifest.model_path = str(final_pt)
        manifest_path = target_dir / "manifest.yaml"
        manifest_path.write_text(
            yaml.safe_dump(manifest.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return manifest


def scan_inbox(models_dir: Path, *, run_smoke_test: bool = True) -> list[ModelManifest]:
    """Scan models/inbox for .pt and .zip files, import them, and archive originals."""
    models_dir = Path(models_dir)
    inbox_dir = models_dir / "inbox"
    processed_dir = inbox_dir / "processed"
    inbox_dir.mkdir(parents=True, exist_ok=True)

    imported: list[ModelManifest] = []
    candidates = sorted(
        [p for p in inbox_dir.iterdir() if p.is_file() and p.suffix.lower() in (".pt", ".zip")]
    )
    if not candidates:
        return imported

    processed_dir.mkdir(parents=True, exist_ok=True)
    for item in candidates:
        overwrite = not (models_dir / sanitize_model_id(item.name)).exists()
        manifest = import_model_file(
            item,
            models_dir,
            run_smoke_test=run_smoke_test,
            overwrite=overwrite,
        )
        dest = processed_dir / item.name
        if dest.exists():
            dest.unlink()
        shutil.move(str(item), str(dest))
        imported.append(manifest)
    return imported
