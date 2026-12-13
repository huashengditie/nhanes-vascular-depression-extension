"""Configuration loading and path helpers. [reconstructed]"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "analysis_config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = REPO_ROOT
    return cfg


def path(cfg: dict, key: str) -> Path:
    p = REPO_ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True) if not p.suffix else p.parent.mkdir(parents=True, exist_ok=True)
    return p


def config_dir(cfg: dict, name: str) -> Path:
    """Output folder for one analysis configuration (replication / corrected)."""
    if name not in cfg["configurations"]:
        raise KeyError(f"unknown configuration {name!r}; choose from {list(cfg['configurations'])}")
    d = REPO_ROOT / cfg["paths"]["output_dir"] / name
    for sub in ("tables", "figures", "verification", "models"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def settings(cfg: dict, name: str) -> dict:
    return cfg["configurations"][name]
