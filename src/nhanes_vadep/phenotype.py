"""Phenotype construction: PHQ-9, eGFR (CKD-EPI 2021) and the six-component vascular burden score.

[reconstructed] Definitions follow REPORT.md section 1 and WALKTHROUGH section 2. Where the
documentation is silent (e.g. the operational definition of dyslipidaemia) the chosen definition is
stated here and checked against the published analytic dataset by scripts/03_construct_phenotype.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PHQ9_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]


def phq9(df: pd.DataFrame) -> pd.DataFrame:
    """PHQ-9 total and completeness. Items are 0-3; 7 (refused) and 9 (don't know) are missing.
    A PHQ-9 is complete only when all nine items are valid (documented: 'complete PHQ-9')."""
    items = df[PHQ9_ITEMS].where(df[PHQ9_ITEMS].isin([0, 1, 2, 3]))
    out = pd.DataFrame(index=df.index)
    out["phq9_complete"] = items.notna().all(axis=1)
    out["phq9_total"] = items.sum(axis=1, min_count=9)
    for c in PHQ9_ITEMS:
        out[c] = items[c]
    return out


def egfr_ckd_epi_2021(scr_mg_dl, age, male) -> np.ndarray:
    """CKD-EPI 2021 race-free creatinine equation (Inker et al., NEJM 2021)."""
    scr = np.asarray(scr_mg_dl, dtype=float)
    age = np.asarray(age, dtype=float)
    male = np.asarray(male, dtype=bool)
    kappa = np.where(male, 0.9, 0.7)
    alpha = np.where(male, -0.302, -0.241)
    ratio = scr / kappa
    e = 142 * np.minimum(ratio, 1) ** alpha * np.maximum(ratio, 1) ** -1.200 * 0.9938 ** age
    return np.where(male, e, e * 1.012)


def yes(s: pd.Series) -> pd.Series:
    """NHANES yes/no item: 1 = yes -> 1, 2 = no -> 0, anything else (7, 9, missing) -> NaN."""
    return s.map({1: 1.0, 2: 0.0})


def vascular_components(d: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Six binary components. Each component is 1 if any indicator is positive, 0 otherwise
    (a missing indicator does not count as positive; documented as a count of components).

    Expects derived columns: hx_stroke, hx_chf, hx_chd, hx_angina, hx_mi, dx_htn, med_bp, sbp, dbp,
    dx_dm, med_insulin, hba1c, egfr, acr, dx_kidney, dx_hichol, med_chol.
    """
    p = cfg["phenotype"]
    pos = lambda s: (s == 1)
    c = pd.DataFrame(index=d.index)
    c["vb_stroke"] = pos(d.hx_stroke)
    c["vb_cardiac"] = pos(d.hx_chf) | pos(d.hx_chd) | pos(d.hx_angina) | pos(d.hx_mi)
    c["vb_htn"] = (pos(d.dx_htn) | pos(d.med_bp) | (d.sbp >= p["hypertension_sbp"])
                   | (d.dbp >= p["hypertension_dbp"]))
    c["vb_dm"] = pos(d.dx_dm) | pos(d.med_insulin) | (d.hba1c >= p["diabetes_hba1c"])
    c["vb_ckd"] = (d.egfr < p["ckd_egfr"]) | (d.acr >= p["ckd_acr"]) | pos(d.dx_kidney)
    rule = p.get("dyslipidaemia_definition", "self_report_or_medication")
    if rule == "self_report_medication_or_measured":
        # reproduces the published vb_count for 6,674 / 6,674 participants (see verification)
        c["vb_lipid"] = (pos(d.dx_hichol) | pos(d.med_chol) | (d.chol_total >= 240)
                         | (d.chol_ldl >= 160))
    elif rule == "self_report_or_medication":
        c["vb_lipid"] = pos(d.dx_hichol) | pos(d.med_chol)
    else:
        raise ValueError(f"unknown dyslipidaemia rule {rule}")
    c = c.astype(int)
    c["vb_count"] = c.sum(axis=1)
    return c
