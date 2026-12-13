"""Load the intermediate tables written by scripts 02-04. [reconstructed]"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import REPO_ROOT


def interim(cfg: dict) -> Path:
    p = REPO_ROOT / cfg["paths"]["interim_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def _need(p: Path, script: str) -> Path:
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run {script} first (or run_pipeline.py)")
    return p


def load_cohort(cfg) -> pd.DataFrame:
    """All derived (pre-imputation) variables for the 6,674-person cohort, incl. PHQ-9 items,
    hs-CRP, cognition and fasting lipids."""
    return pd.read_csv(_need(interim(cfg) / "cohort.csv", "scripts/03_construct_phenotype.py"))


def load_analytic(cfg, imputed: bool = True) -> pd.DataFrame:
    name = "analytic_imputed.csv" if imputed else "analytic_unimputed.csv"
    return pd.read_csv(_need(interim(cfg) / name, "scripts/04_preprocess.py"))


def load_features(cfg) -> list[str]:
    return pd.read_csv(_need(interim(cfg) / "features.csv", "scripts/04_preprocess.py")).feature.tolist()


def stratum(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """The modelling population: the vascular stratum for the depression profile, or the
    profile's own population column (config `outcome.population_column`)."""
    col = cfg["outcome"]["population_column"] if cfg else "vascular_stratum"
    return df[df[col] == 1].reset_index(drop=True)
