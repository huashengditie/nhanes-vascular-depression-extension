"""Step 03b - dataset-shift report (TRIPOD+AI item 20c). [new, Dec 2026]

Compares predictor and outcome distributions (survey-weighted means, or proportions for 0/1
variables, and standardised mean differences) between:
  * 2011-2014 and 2015-2018 cycles within this profile's modelling population (temporal shift);
  * for a non-depression profile, the depression vascular stratum and this profile's population.
A logistic 'membership model' (5-fold CV AUROC) summarises how separable each pair is
(Debray 2015; Steingrimsson 2022): 0.5 = indistinguishable, 1 = no overlap.
Writes outputs/<profile>/verification/shift_report.csv and shift_membership_auroc.csv.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import numpy as np
import pandas as pd
from _common import ROOT, parse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from nhanes_vadep.config import load_config
from nhanes_vadep.data import interim
from nhanes_vadep.survey import wauc

cfg = parse(__doc__, needs_config=False)
VARS = ["age", "income_pir", "bmi", "waist", "sleep_hours", "trouble_sleep", "phys_active", "sbp", "dbp",
        "hx_stroke", "hx_chf", "hx_chd", "dx_hichol", "med_bp", "dx_kidney", "egfr", "acr", "chol_total",
        "chol_hdl", "uric_acid", "wbc", "hemoglobin", "vb_count", "phq9_total", "hba1c"]


def wstats(df, v):
    x, w = df[v], df.wt8yr
    ok = x.notna()
    m = np.average(x[ok], weights=w[ok]) if ok.any() else np.nan
    sd = np.sqrt(np.average((x[ok] - m) ** 2, weights=w[ok])) if ok.any() else np.nan
    return m, sd, float(1 - ok.mean())


def compare(a, b, la, lb, label_a, label_b):
    rows = []
    for v in VARS + [c for c in (label_a, label_b) if c]:
        if v not in a or v not in b:
            continue
        ma, sa, missa = wstats(a, v)
        mb, sb, missb = wstats(b, v)
        smd = (mb - ma) / np.sqrt((sa ** 2 + sb ** 2) / 2) if sa + sb > 0 else np.nan
        rows.append({"comparison": f"{la} vs {lb}", "variable": v, f"mean_A": ma, f"mean_B": mb,
                     "smd": smd, "missing_A": missa, "missing_B": missb})
    feats = [v for v in VARS if v in a and v in b and v not in ("phq9_total", "hba1c")]
    X = pd.concat([a[feats], b[feats]], ignore_index=True)
    s = np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int)
    w = np.r_[a.wt8yr.values, b.wt8yr.values]
    mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    p = cross_val_predict(mdl, X, s, cv=5, method="predict_proba")[:, 1]
    return pd.DataFrame(rows), {"comparison": f"{la} vs {lb}", "n_A": len(a), "n_B": len(b),
                                "membership_AUROC": wauc(s, p), "membership_AUROC_weighted": wauc(s, p, w),
                                "predictors": len(feats)}


coh = pd.read_csv(interim(cfg) / "cohort.csv")
pop = coh[coh[cfg["outcome"]["population_column"]] == 1]
lab = cfg["outcome"]["label_column"]
tables, aucs = [], []
t, a = compare(pop[pop.sfx.isin(["G", "H"])], pop[pop.sfx.isin(["I", "J"])], "2011-2014", "2015-2018", lab, None)
tables.append(t); aucs.append(a)
if cfg["outcome"]["profile"] != "depression":
    # rebuild the depression vascular stratum from this profile's merged file, so this step does
    # not depend on the depression pipeline having been run first
    from nhanes_vadep.assemble import derive
    from nhanes_vadep.outcomes import select_cohort
    dep_cfg = load_config()
    dep, _ = select_cohort(derive(pd.read_csv(interim(cfg) / "merged.csv"), dep_cfg), dep_cfg)
    dep = dep[dep.vascular_stratum == 1]
    t, a = compare(dep, pop, "depression vascular stratum", cfg["outcome"]["profile"] + " cohort", "depressed", lab)
    tables.append(t); aucs.append(a)
ver = ROOT / cfg["paths"]["output_dir"] / "verification"
ver.mkdir(parents=True, exist_ok=True)
pd.concat(tables).to_csv(ver / "shift_report.csv", index=False)
pd.DataFrame(aucs).to_csv(ver / "shift_membership_auroc.csv", index=False)
print(pd.DataFrame(aucs).round(3).to_string(index=False))
big = pd.concat(tables).query("abs(smd) > 0.2")
print("variables with |SMD| > 0.2:\n" + big[["comparison", "variable", "mean_A", "mean_B", "smd"]].round(3).to_string(index=False))
