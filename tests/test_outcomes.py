import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nhanes_vadep.config import load_config  # noqa: E402
from nhanes_vadep.outcomes import (ada_risk_score, label_leak_check,  # noqa: E402
                                   select_undiagnosed_diabetes_cohort)

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "positive_control_diabetes.yaml")


def _person(**kw):
    base = dict(age=65, sex="Female", fam_hx_dm=0, dx_htn=0, med_bp=0, sbp=120, dbp=70, bmi=22,
                waist=80, phys_active=0)
    base.update(kw)
    return pd.DataFrame([base])


@pytest.mark.parametrize("kw,expected", [
    ({}, 3),                                   # age >= 60 only
    ({"age": 45}, 1),
    ({"sex": "Male"}, 4),
    ({"fam_hx_dm": 1}, 4),
    ({"sbp": 140}, 4),                         # measured hypertension counts
    ({"bmi": 27}, 4), ({"bmi": 33}, 5), ({"bmi": 41}, 6),
    ({"waist": 125}, 6),                       # 49.2 in, woman: extremely obese
    ({"phys_active": 1}, 2),
])
def test_ada_score_points(kw, expected):
    assert ada_risk_score(_person(**kw)).iloc[0] == expected


def test_profile_inherits_frozen_pipeline():
    base = load_config()
    for key in ("seed", "models", "cv", "bootstrap", "configurations"):
        assert CFG[key] == base[key], key
    assert CFG["preprocessing"]["missingness_threshold"] == base["preprocessing"]["missingness_threshold"]


def test_label_leak_guard():
    with pytest.raises(AssertionError):
        label_leak_check(["age", "hba1c"], CFG)
    label_leak_check(["age", "bmi"], CFG)


def test_undiagnosed_cohort_and_rebuilt_burden():
    d = pd.DataFrame({
        "age": [70, 70, 70, 50, 70], "WTMEC2YR": [1, 1, 1, 1, 1],
        "dx_dm": [0, 1, 0, 0, 0], "med_insulin": [0, 0, 0, 0, 0], "med_oral_dm": [0, 0, 1, 0, 0],
        "hba1c": [6.8, 7.0, 6.0, 7.0, np.nan],
        "vb_stroke": [0] * 5, "vb_cardiac": [1] * 5, "vb_htn": [1] * 5, "vb_dm": [1, 1, 0, 1, 0],
        "vb_ckd": [0] * 5, "vb_lipid": [0] * 5, "vb_count": [3, 3, 2, 3, 2]})
    coh, flow = select_undiagnosed_diabetes_cohort(d, CFG)
    assert len(coh) == 1                       # diagnosed, on pills, under 60, missing HbA1c all out
    assert coh.undx_diabetes.iloc[0] == 1 and coh.dysglycaemia.iloc[0] == 1
    assert coh.vb_count.iloc[0] == 2 and coh.vb_count_with_dm.iloc[0] == 3
