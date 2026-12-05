"""Configuration loading, env expansion, and YAML persistence."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from .schema import AppConfig, CamerasConfig, DevicesConfig, RulesConfig

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z0-9_]+)(?::-(.*?))?\}")


def resolve_project_root(root: Path | None = None) -> Path:
    """Resolve the repository root directory."""
    if root is not None:
        return Path(root).resolve()
    env_root = os.environ.get("HAND_SMART_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[3]


def parse_env_file(env_path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without extra dependencies."""
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def load_env_map(root: Path) -> dict[str, str]:
    """Combine .env files with process environment variables."""
    merged: dict[str, str] = {}
    for candidate in (root / ".env", root / "configs" / ".env"):
        merged.update(parse_env_file(candidate))
    merged.update(os.environ)
    return merged


def expand_env_placeholders(data: Any, env_map: dict[str, str]) -> Any:
    """Recursively expand ${VAR} placeholders in loaded YAML data."""
    if isinstance(data, dict):
        return {k: expand_env_placeholders(v, env_map) for k, v in data.items()}
    if isinstance(data, list):
        return [expand_env_placeholders(item, env_map) for item in data]
    if isinstance(data, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            return env_map.get(var_name, default_val)

        return _ENV_PATTERN.sub(_replace, data)
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep merge override dict onto base dict without mutating inputs."""
    result = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def load_app_config(root: Path | None = None) -> AppConfig:
    """Load AppConfig from configs/default.yaml merged with user_overrides.yaml."""
    project_root = resolve_project_root(root)
    env_map = load_env_map(project_root)
    default_data = _read_yaml(project_root / "configs" / "default.yaml")
    override_data = _read_yaml(project_root / "configs" / "user_overrides.yaml")
    merged = deep_merge(default_data, override_data)
    expanded = expand_env_placeholders(merged, env_map)
    return AppConfig.model_validate(expanded)


def save_user_overrides(patch: dict[str, Any], root: Path | None = None) -> AppConfig:
    """Persist partial settings changes into configs/user_overrides.yaml."""
    project_root = resolve_project_root(root)
    override_path = project_root / "configs" / "user_overrides.yaml"
    current = _read_yaml(override_path)
    updated = deep_merge(current, patch)
    _write_yaml(override_path, updated)
    return load_app_config(project_root)


def load_cameras_config(root: Path | None = None) -> CamerasConfig:
    project_root = resolve_project_root(root)
    env_map = load_env_map(project_root)
    raw = expand_env_placeholders(_read_yaml(project_root / "configs" / "cameras.yaml"), env_map)
    return CamerasConfig.model_validate(raw)


def save_cameras_config(cfg: CamerasConfig, root: Path | None = None) -> None:
    project_root = resolve_project_root(root)
    _write_yaml(project_root / "configs" / "cameras.yaml", cfg.model_dump(mode="json"))


def load_devices_config(root: Path | None = None) -> DevicesConfig:
    project_root = resolve_project_root(root)
    raw = _read_yaml(project_root / "configs" / "devices.yaml")
    return DevicesConfig.model_validate(raw)


def load_rules_config(root: Path | None = None, *, use_overrides: bool = True) -> RulesConfig:
    project_root = resolve_project_root(root)
    base_raw = _read_yaml(project_root / "configs" / "rules.yaml")
    if use_overrides:
        user_override = _read_yaml(project_root / "configs" / "user_overrides.yaml")
        if isinstance(user_override.get("rules"), dict):
            base_raw = deep_merge(base_raw, user_override["rules"])
    return RulesConfig.model_validate(base_raw)


def save_rules_override(pipelines: dict[str, dict[str, str]], root: Path | None = None) -> RulesConfig:
    project_root = resolve_project_root(root)
    override_path = project_root / "configs" / "user_overrides.yaml"
    current = _read_yaml(override_path)
    current["rules"] = {"pipelines": pipelines}
    _write_yaml(override_path, current)
    return load_rules_config(project_root)


def reset_rules_override(root: Path | None = None) -> RulesConfig:
    project_root = resolve_project_root(root)
    override_path = project_root / "configs" / "user_overrides.yaml"
    current = _read_yaml(override_path)
    if "rules" in current:
        current.pop("rules", None)
        _write_yaml(override_path, current)
    return load_rules_config(project_root)
