"""Outcome profiles: which participants form the cohort and what the label is. [new, Dec 2026]

`depression` is the original analysis (assemble.select_cohort, unchanged).
`undiagnosed_diabetes` is the positive-control outcome of the methodological extension:
  - cohort: adults aged >= 60 with a positive MEC weight, a measured HbA1c, and NO diagnosed
    diabetes (told by a doctor, DIQ010 = 1; or taking insulin, DIQ050 = 1; or taking diabetic
    pills, DIQ070 = 1). Borderline (DIQ010 = 3) counts as not diagnosed.
  - label: HbA1c >= 6.5% (undiagnosed diabetes); secondary label HbA1c >= 5.7% (dysglycaemia).
  - the vascular-burden count is rebuilt WITHOUT its diabetes component, which is defined by
    HbA1c >= 6.5% and would otherwise encode the label (label leakage).
See docs/positive_control_protocol.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .assemble import select_cohort as select_depression_cohort

VB_COMPONENTS = ["vb_stroke", "vb_cardiac", "vb_htn", "vb_dm", "vb_ckd", "vb_lipid"]


def diagnosed_diabetes(d: pd.DataFrame) -> pd.Series:
    return (d.dx_dm == 1) | (d.med_insulin == 1) | (d.med_oral_dm == 1)


def select_undiagnosed_diabetes_cohort(d: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    c, o = cfg["cohort"], cfg["outcome"]
    flow = [("NHANES 2011-2018 participants", len(d))]
    x = d[d.age >= c["min_age"]]
    flow.append((f"aged >= {c['min_age']}", len(x)))
    x = x[x.WTMEC2YR > 0]
    flow.append(("positive MEC examination weight", len(x)))
    x = x[~diagnosed_diabetes(x)]
    flow.append(("no diagnosed diabetes (doctor, insulin or pills)", len(x)))
    x = x[x.hba1c.notna()].copy()
    flow.append(("HbA1c measured", len(x)))
    x[o["label_column"]] = (x.hba1c >= o["hba1c_cutoff"]).astype(int)
    x["dysglycaemia"] = (x.hba1c >= o["hba1c_cutoff_secondary"]).astype(int)
    x[o["population_column"]] = 1
    # rebuild the burden count without the HbA1c-defined diabetes component
    x["vb_count_with_dm"] = x.vb_count
    x["vb_count"] = x[[v for v in VB_COMPONENTS if v != "vb_dm"]].sum(axis=1)
    flow.append((f"  of whom HbA1c >= {o['hba1c_cutoff']}%", int(x[o["label_column"]].sum())))
    flow.append((f"  of whom HbA1c >= {o['hba1c_cutoff_secondary']}%", int(x.dysglycaemia.sum())))
    return x.reset_index(drop=True), pd.DataFrame(flow, columns=["step", "n"])


def select_cohort(d: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    profile = cfg["outcome"]["profile"]
    if profile == "depression":
        return select_depression_cohort(d, cfg)
    if profile == "undiagnosed_diabetes":
        return select_undiagnosed_diabetes_cohort(d, cfg)
    raise ValueError(f"unknown outcome profile {profile!r}")


def label_leak_check(features: list[str], cfg: dict) -> None:
    """Fail loudly if any outcome-defining variable is among the model features."""
    banned = set(cfg["preprocessing"].get("exclude_features", []))
    leaked = sorted(banned & set(features))
    if leaked:
        raise AssertionError(f"label-defining variables among the predictors: {leaked}")


def ada_risk_score(d: pd.DataFrame) -> pd.Series:
    """ADA diabetes risk score as published by Bang et al., Ann Intern Med 2009 (Table 2):
    age <40/40-49/50-59/>=60 -> 0/1/2/3; male +1; family history +1; hypertension +1 (self-report,
    medication, or measured >= 140/90); obesity from BMI or waist: overweight +1, obese +2,
    extremely obese +3; physically active -1.
    Deviation: Bang's activity item ('more active than others your age') is not in NHANES
    2011-2018, so `phys_active` (any vigorous or moderate work or recreational activity) is used.
    Missing items score 0, as the questionnaire does for unknown answers."""
    age = d.age
    pts = np.select([age >= 60, age >= 50, age >= 40], [3, 2, 1], 0).astype(float)
    pts += (d.sex == "Male").astype(float)
    pts += (d.fam_hx_dm == 1).astype(float)
    htn = (d.dx_htn == 1) | (d.med_bp == 1) | (d.sbp >= 140) | (d.dbp >= 90)
    pts += htn.astype(float)
    male = d.sex == "Male"
    w = d.waist / 2.54  # cm -> inches, as in Bang 2009
    bmi = d.bmi
    ext = (bmi >= 40) | (male & (w >= 50)) | (~male & (w >= 49))
    obese = (bmi >= 30) | (male & (w >= 40)) | (~male & (w >= 35))
    over = (bmi >= 25) | (male & (w >= 37)) | (~male & (w >= 31.5))
    pts += np.select([ext, obese, over], [3, 2, 1], 0)
    pts -= (d.phys_active == 1).astype(float)
    return pd.Series(pts, index=d.index, name="ada_score")
