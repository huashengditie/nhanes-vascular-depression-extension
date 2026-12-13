"""Step 04 - missingness filter, median/mode imputation, one-hot encoding, VIF screen. [reconstructed]

Writes outputs/interim/analytic_imputed.csv (original behaviour: imputed on the full cohort),
outputs/interim/analytic_unimputed.csv (for within-fold imputation in the corrected configuration),
features.csv, excluded_variables.csv, vif_log.csv, and
outputs/verification/analytic_dataset_check.csv (cell-by-cell comparison with the published file).
"""
import numpy as np
import pandas as pd
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from _common import ROOT, parse

from nhanes_vadep.data import interim, load_cohort
from nhanes_vadep.preprocess import build_analytic

cfg = parse(__doc__, needs_config=False)
coh = load_cohort(cfg)
res = build_analytic(coh, cfg)
out = interim(cfg)
res["analytic"].to_csv(out / "analytic_imputed.csv", index=False)
res["analytic_unimputed"].to_csv(out / "analytic_unimputed.csv", index=False)
pd.DataFrame({"feature": res["features"]}).to_csv(out / "features.csv", index=False)
res["missingness_report"].to_csv(out / "excluded_variables.csv", index=False)
res["vif_log"].to_csv(out / "vif_log.csv", index=False)
ver = ROOT / cfg["paths"]["output_dir"] / "verification"
ver.mkdir(parents=True, exist_ok=True)
for name, df in [("excluded_variables.csv", res["missingness_report"]), ("vif_log.csv", res["vif_log"]),
                 ("features.csv", pd.DataFrame({"feature": res["features"]}))]:
    df.to_csv(ver / name, index=False)   # small copies kept under version control
print(res["missingness_report"].to_string(index=False))
print(res["vif_log"].to_string(index=False))
print(f"{len(res['features'])} features")
from nhanes_vadep.outcomes import label_leak_check
label_leak_check(res["features"], cfg)
print("label-leak check passed: no outcome-defining variable among the features")

ref_path = ROOT / (cfg["paths"].get("reference_analytic") or "__none__")
if ref_path.exists():
    ref = pd.read_csv(ref_path)
    reff = pd.read_csv(ROOT / "data" / "features.csv").feature.tolist()
    A = res["analytic"].merge(ref, on="SEQN", suffixes=("", "_ref"))
    cols = [c for c in ref.columns if c not in ("SEQN", "cycle", "sfx")]
    rows = [{"check": "rows matched on SEQN", "value": f"{len(A)} of {len(ref)}"},
            {"check": "feature list identical (names and order)", "value": str(res["features"] == reff)}]
    ndiff = 0
    for c in cols:
        bad = int((~np.isclose(A[c].astype(float), A[c + "_ref"].astype(float), rtol=1e-9, atol=1e-9)).sum())
        ndiff += bad
        if bad:
            rows.append({"check": f"cells differing in {c}", "value": str(bad)})
    rows.append({"check": f"cells differing across {len(cols)} columns", "value": str(ndiff)})
    chk = pd.DataFrame(rows)
    (ROOT / cfg["paths"]["output_dir"] / "verification").mkdir(parents=True, exist_ok=True)
    chk.to_csv(ROOT / cfg["paths"]["output_dir"] / "verification" / "analytic_dataset_check.csv", index=False)
    print(chk.to_string(index=False))
