"""Step 03 - harmonise, derive variables, PHQ-9 outcome, vascular burden, cohort selection. [reconstructed]

Writes outputs/interim/cohort.csv, outputs/interim/cohort_flow.csv and
outputs/verification/variable_agreement.csv (agreement of every derived variable with the ORIGINAL
published analytic dataset, matched on SEQN, where the reconstruction observes a value).
"""
import numpy as np
import pandas as pd
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from _common import ROOT, parse

from nhanes_vadep.assemble import derive
from nhanes_vadep.outcomes import select_cohort
from nhanes_vadep.data import interim

cfg = parse(__doc__, needs_config=False)
m = pd.read_csv(interim(cfg) / "merged.csv")
d = derive(m, cfg)
coh, flow = select_cohort(d, cfg)
coh.to_csv(interim(cfg) / "cohort.csv", index=False)
flow.to_csv(interim(cfg) / "cohort_flow.csv", index=False)
print(flow.to_string(index=False))

ver = ROOT / cfg["paths"]["output_dir"] / "verification"
ver.mkdir(parents=True, exist_ok=True)
flow.to_csv(ver / "cohort_flow.csv", index=False)   # small copy kept under version control
ref_path = ROOT / (cfg["paths"].get("reference_analytic") or "__none__")
if ref_path.exists():
    ref = pd.read_csv(ref_path)
    j = coh.merge(ref, on="SEQN", how="outer", suffixes=("", "_ref"), indicator=True)
    rows = [{"variable": "SEQN (cohort membership)", "n_compared": len(j),
             "agreement": float((j._merge == "both").mean())}]
    both = j[j._merge == "both"]
    for c in ref.columns:
        if c in ("SEQN", "cycle", "sfx") or c not in coh.columns:
            continue
        a, b = both[c].astype(float), both[c + "_ref"].astype(float)
        obs = a.notna()
        rows.append({"variable": c, "n_compared": int(obs.sum()),
                     "agreement": float(np.isclose(a[obs], b[obs], rtol=1e-9, atol=1e-9).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(ver / "variable_agreement.csv", index=False)
    print(f"variables compared with the published dataset: {len(out)}; "
          f"all identical where observed: {bool((out.agreement == 1).all())}")
    if not (out.agreement == 1).all():
        print(out[out.agreement < 1].to_string(index=False))
else:
    print(f"reference dataset {ref_path} not found; skipping verification")
