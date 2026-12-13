"""Missingness filter, imputation, one-hot encoding and VIF screen. [reconstructed]

Documented order (REPORT.md section 1): skip patterns -> drop > 20% missing -> median/mode
imputation -> one-hot encoding -> VIF > 10 screen. Verified against the published dataset:
the missingness rates and the imputed values are those of the FULL analytic cohort (n = 6,674),
i.e. imputation was not fitted within training folds. `FoldImputer` provides the corrected,
within-fold alternative.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CATEGORICAL = ["sex", "race_eth", "education", "marital", "smoke_status"]
# Reference levels follow pandas.get_dummies(drop_first=True), i.e. the alphabetically first level.
NUMERIC_CANDIDATES = [
    "age", "income_pir", "phys_active", "sleep_hours", "trouble_sleep", "bmi", "waist",
    "current_drinker", "drinks_per_day",
    "hx_stroke", "hx_chf", "hx_chd", "hx_angina", "hx_mi", "hx_cancer", "dx_htn", "med_bp",
    "dx_dm", "med_insulin", "dx_hichol", "med_chol", "dx_kidney", "sbp", "dbp", "pulse_pressure",
    "vb_count",
    "hba1c", "glucose", "chol_total", "chol_hdl", "chol_ldl", "triglycerides", "creatinine",
    "egfr", "acr", "albumin_serum", "uric_acid", "wbc", "neut_pct", "lymph_pct", "nlr",
    "platelets", "sii", "rdw", "hemoglobin", "hscrp",
    "cerad_total", "cerad_recall", "animal_fluency", "dsst",
]
DESIGN = ["SEQN", "cycle", "sfx", "WTMEC2YR", "wt8yr", "WTSAF8YR", "SDMVSTRA", "SDMVPSU", "psu_id",
          "phq9_total", "depressed", "vascular_stratum"]


def is_binary(s: pd.Series) -> bool:
    v = s.dropna().unique()
    return len(v) <= 2 and set(np.round(v, 8)).issubset({0.0, 1.0})


def missingness_filter(df: pd.DataFrame, cols: list[str], threshold: float) -> tuple[list[str], pd.DataFrame]:
    rate = df[cols].isna().mean()
    dropped = rate[rate > threshold]
    report = pd.DataFrame({"variable": dropped.index, "missing_fraction": dropped.round(3).values,
                           "reason": f">{int(threshold * 100)}% missing"})
    return [c for c in cols if c not in dropped.index], report


class FoldImputer(BaseEstimator, TransformerMixin):
    """Median for continuous, mode for binary columns; fitted on whatever data it is fit on.
    Used inside CV pipelines by the corrected configuration."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.fill_ = {}
        for c in X.columns:
            s = X[c]
            self.fill_[c] = s.mode(dropna=True).iloc[0] if is_binary(s) else s.median()
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c, v in self.fill_.items():
            X[c] = X[c].fillna(v)
        return X


def impute_global(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Original behaviour: median/mode over the whole analytic cohort."""
    out = df.copy()
    for c in numeric:
        fill = out[c].mode().iloc[0] if is_binary(out[c]) else out[c].median()
        out[c] = out[c].fillna(fill)
    for c in categorical:
        out[c] = out[c].fillna(out[c].mode().iloc[0])
    return out


def encode(df: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    dummies = pd.get_dummies(df[categorical], prefix=categorical, drop_first=True, dtype=float)
    return pd.concat([df.drop(columns=categorical), dummies], axis=1)


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factors via the inverse correlation matrix (equivalent to statsmodels'
    variance_inflation_factor with an intercept). Perfect collinearity gives inf."""
    Xc = X - X.mean()
    Xc = Xc.loc[:, Xc.std() > 0]
    R = np.corrcoef(Xc.values, rowvar=False)
    with np.errstate(all="ignore"):
        try:
            inv = np.linalg.inv(R)
            v = np.diag(inv)
        except np.linalg.LinAlgError:
            v = np.full(R.shape[0], np.inf)
    # VIF > 1e4 only arises from exact linear dependence (e.g. sbp = dbp + pulse_pressure) up to
    # floating-point error; treat it as infinite so the documented tie-break decides which goes
    v = np.where((v < 0) | ~np.isfinite(v) | (v > 1e4), np.inf, v)
    return pd.Series(v, index=Xc.columns)


def vif_screen(X: pd.DataFrame, threshold: float, priority: list[str] | None = None) -> tuple[list[str], pd.DataFrame]:
    """Iteratively drop the feature with the largest VIF until all are <= threshold.

    Ties at infinity (exact linear dependence, e.g. sbp = dbp + pulse_pressure) are broken by
    `priority` (earliest listed is dropped first), else by column order. [reconstructed]
    """
    cols = list(X.columns)
    log = []
    priority = priority or []
    while True:
        v = vif(X[cols])
        top = v.max()
        if not (top > threshold):
            break
        cands = list(v[v == top].index)
        pick = next((p for p in priority if p in cands), cands[0])
        log.append({"variable": pick, "vif": float(top), "n_remaining": len(cols) - 1})
        cols.remove(pick)
    return cols, pd.DataFrame(log)


def build_analytic(coh: pd.DataFrame, cfg: dict) -> dict:
    """Run the documented preprocessing on the full cohort. Returns a dict with the imputed+encoded
    analytic frame (original behaviour), the un-imputed encoded frame (for within-fold imputation),
    the final feature list and the audit tables."""
    p = cfg["preprocessing"]
    # outcome-defining variables are never candidate predictors (label leakage; PROBAST+AI domain 3)
    candidates = [c for c in NUMERIC_CANDIDATES if c not in p.get("exclude_features", [])]
    kept, miss_report = missingness_filter(coh, candidates, p["missingness_threshold"])
    for c in p.get("force_exclude", []):
        if c in kept:
            kept.remove(c)
            miss_report = pd.concat([miss_report, pd.DataFrame([{
                "variable": c, "missing_fraction": round(float(coh[c].isna().mean()), 3),
                "reason": "force_exclude (documented as excluded; see config)"}])], ignore_index=True)
    design = DESIGN + [c for c in (cfg["outcome"]["label_column"], cfg["outcome"]["population_column"],
                                   *cfg["outcome"].get("extra_columns", [])) if c not in DESIGN]
    raw = coh[design + kept + CATEGORICAL].copy()
    imputed = impute_global(raw, kept, CATEGORICAL)
    enc_imp = encode(imputed, CATEGORICAL)
    # the un-imputed version keeps NaN in categorical dummies as NaN rows
    enc_raw = encode(raw, CATEGORICAL)
    cat_na = raw[CATEGORICAL].isna()
    for c in CATEGORICAL:
        dcols = [k for k in enc_raw.columns if k.startswith(c + "_")]
        enc_raw.loc[cat_na[c], dcols] = np.nan
    candidate = [c for c in enc_imp.columns if c not in design]
    # VIF on the full imputed cohort (n = 6,674). Verified: this removes exactly sbp, sii and
    # dx_htn as documented; computed on the vascular stratum it would keep dx_htn (VIF 6.8).
    features, vif_log = vif_screen(enc_imp[candidate], p["vif_threshold"],
                                   priority=p.get("vif_tie_break"))
    return {"analytic": enc_imp, "analytic_unimputed": enc_raw, "features": features,
            "missingness_report": miss_report, "vif_log": vif_log, "kept_numeric": kept}
