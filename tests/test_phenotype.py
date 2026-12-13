import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nhanes_vadep.config import load_config  # noqa: E402
from nhanes_vadep.phenotype import PHQ9_ITEMS, egfr_ckd_epi_2021, phq9, vascular_components  # noqa: E402

CFG = load_config()


def test_phq9_complete_and_total():
    df = pd.DataFrame([[0, 1, 2, 3, 0, 1, 2, 3, 0], [0, 1, 2, 3, 0, 1, 2, 7, 0], [3] * 9], columns=PHQ9_ITEMS)
    out = phq9(df)
    assert out.phq9_complete.tolist() == [True, False, True]
    assert out.phq9_total.iloc[0] == 12
    assert np.isnan(out.phq9_total.iloc[1])  # 7 = refused -> incomplete
    assert out.phq9_total.iloc[2] == 27


def test_egfr_matches_published_row():
    # SEQN 62174 in the published analytic dataset: creatinine 0.87, age 80, male -> 87.2276
    assert egfr_ckd_epi_2021([0.87], [80], [True])[0] == pytest.approx(87.22764766967676, rel=1e-9)


def test_egfr_female_factor():
    m = egfr_ckd_epi_2021([0.7], [60], [False])[0]
    assert m == pytest.approx(142 * 0.9938 ** 60 * 1.012, rel=1e-9)


def _row(**kw):
    base = dict(hx_stroke=0, hx_chf=0, hx_chd=0, hx_angina=0, hx_mi=0, dx_htn=0, med_bp=0, sbp=120,
                dbp=70, dx_dm=0, med_insulin=0, hba1c=5.5, egfr=90, acr=5, dx_kidney=0, dx_hichol=0,
                med_chol=0, chol_total=180, chol_ldl=np.nan)
    base.update(kw)
    return pd.DataFrame([base])


@pytest.mark.parametrize("kw,expected", [
    ({}, 0),
    ({"sbp": 140}, 1),                         # measured hypertension
    ({"hba1c": 6.5}, 1),                       # measured diabetes
    ({"egfr": 59.9}, 1), ({"acr": 30}, 1),     # CKD
    ({"chol_total": 240}, 1), ({"chol_ldl": 160}, 1),  # measured dyslipidaemia
    ({"hx_chf": 1, "hx_mi": 1}, 1),            # cardiac is ONE component
    ({"hx_stroke": 1, "dx_dm": 1, "med_bp": 1}, 3),
    ({"hx_stroke": np.nan}, 0),                # missing indicator is not positive
])
def test_vascular_components(kw, expected):
    assert vascular_components(_row(**kw), CFG).vb_count.iloc[0] == expected
