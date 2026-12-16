"""Configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the root directory of the solar-anomaly project."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve relative directory paths."""
    root = get_project_root()
    path = Path(config_path) if config_path is not None else root / "config.yaml"
    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    cfg["_project_root"] = str(root)
    paths = cfg.get("paths", {})
    cfg["_resolved_paths"] = {
        key: str((root / rel).resolve()) for key, rel in paths.items()
    }
    return cfg
