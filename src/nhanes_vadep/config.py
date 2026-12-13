"""Configuration loading and path helpers. [reconstructed]"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "analysis_config.yaml"


def _merge(base: dict, over: dict) -> dict:
    """Recursive dict merge: `over` wins; lists and scalars are replaced, not merged."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config. A file with `extends: <other.yaml>` is merged on top of that file
    (used by outcome profiles such as configs/positive_control_diabetes.yaml)."""
    p = Path(path or DEFAULT_CONFIG)
    if not p.is_absolute():
        p = (Path.cwd() / p) if (Path.cwd() / p).exists() else REPO_ROOT / p
    with open(p, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if "extends" in cfg:
        base = load_config(p.parent / cfg.pop("extends"))
        base.pop("_root", None)
        cfg = _merge(base, cfg)
    cfg.setdefault("outcome", {})
    cfg["outcome"].setdefault("profile", "depression")
    cfg["outcome"].setdefault("label_column", "depressed")
    cfg["outcome"].setdefault("population_column", "vascular_stratum")
    cfg["_root"] = REPO_ROOT
    cfg["_file"] = str(p)
    return cfg


def label_col(cfg: dict) -> str:
    return cfg["outcome"]["label_column"]


def pop_col(cfg: dict) -> str:
    return cfg["outcome"]["population_column"]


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
