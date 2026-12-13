"""Shared bootstrap for the numbered scripts: puts src/ on sys.path and parses --config."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nhanes_vadep.config import config_dir, load_config, settings  # noqa: E402


def parse(description: str, needs_config: bool = True):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config-file", default=None, help="YAML file (default configs/analysis_config.yaml)")
    if needs_config:
        ap.add_argument("--config", default="replication", choices=["replication", "corrected"],
                        help="analysis configuration")
    args, _extra = ap.parse_known_args()
    cfg = load_config(args.config_file)
    if needs_config:
        return cfg, args.config, settings(cfg, args.config), config_dir(cfg, args.config)
    return cfg


def stratum_xy(cfg, s, features=None, extra_cols=()):
    """Vascular-stratum design matrix for a configuration: imputed on the full cohort
    (replication) or un-imputed for within-fold imputation (corrected)."""
    from nhanes_vadep.data import load_analytic, load_features, stratum
    feats = features or load_features(cfg)
    df = stratum(load_analytic(cfg, imputed=not s["impute_within_folds"]), cfg)
    lab = cfg["outcome"]["label_column"]
    keep = ["SEQN", "cycle", "sfx", "wt8yr", "SDMVSTRA", "SDMVPSU", *extra_cols]
    meta = df[keep].copy()
    meta["label"] = df[lab].astype(int).values   # generic outcome column used by steps 05-10
    return df[feats].copy(), meta["label"].values, meta


def modal(out, model="XGBoost", cfg=None):
    """Full hyper-parameters (fixed + modal tuned) for a model, from step 05."""
    import json
    from nhanes_vadep.modeling import full_params
    tuned = json.loads((out / "models" / "modal_params.json").read_text())[model]
    return full_params(cfg, model, tuned)


def boot(cfg, s, meta):
    from nhanes_vadep.survey import replicate_multipliers
    return replicate_multipliers(meta.SDMVSTRA.values, meta.SDMVPSU.values, s["bootstrap"],
                                 cfg["bootstrap"]["n_boot"], cfg["seed"])


def increment_ci(cfg, s, meta, y, w, p_base, p_full):
    """Weighted AUROC increment (full - base) with a design-based bootstrap CI and p-value."""
    from nhanes_vadep.survey import bootstrap_stat, paired_boot_p, percentile_ci, wauc
    reps = bootstrap_stat(wauc, y, {"base": p_base, "full": p_full}, w, boot(cfg, s, meta))
    d = reps.full - reps.base
    lo, hi = percentile_ci(d, cfg["bootstrap"]["ci_level"])
    return wauc(y, p_full, w) - wauc(y, p_base, w), lo, hi, paired_boot_p(d), d.values
