"""Strict YAML configuration loader for VXN-RAMNet v1.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class VxnConfig:
    schema_version: str = "1.0.0"
    raw: dict[str, Any] = field(default_factory=dict)
    config_dir: Path = field(default_factory=Path.cwd)

    def section(self, name: str) -> dict[str, Any]:
        val = self.raw.get(name, {})
        if not isinstance(val, dict):
            raise ValueError(f"Config section '{name}' must be a mapping")
        return val

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        # Resolve relative to repo root if config sits inside configs/
        base = self.config_dir.parent if self.config_dir.name == "configs" else self.config_dir
        return (base / p).resolve()


def load_config(path: str | Path) -> VxnConfig:
    cfg_path = Path(path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Config file must parse to a YAML mapping")
    return VxnConfig(
        schema_version=str(data.get("schema_version", "1.0.0")),
        raw=data,
        config_dir=cfg_path.parent,
    )
