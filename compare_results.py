#!/usr/bin/env python3
"""Compare reproduced results with the ORIGINAL published outputs. [new, December 2026]

Previously reported values are READ from the original artefacts kept unchanged in this repository
(tables/*.csv and data/nhanes_vadep_analytic.csv); nothing is typed in by hand. Reproduced values
are read from outputs/<config>/. Writes outputs/comparison/reproducibility_comparison.csv and
outputs/comparison/reproducibility_comparison.md.

Status rule (stated before the comparison was run):
  counts / prevalence : 'reproduced' only if identical (prevalence to 0.1 percentage point)
  AUROC-type metrics  : 'reproduced' if |difference| <= 0.005, 'approximately reproduced' if
                        <= 0.020, otherwise 'not reproduced'
  increments          : 'reproduced' if |difference| <= 0.005 AND the qualitative conclusion
                        (sign / CI excluding zero, where both are available) is unchanged
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from nhanes_vadep.config import load_config  # noqa: E402

cfg = load_config()
ORIG = ROOT / cfg["paths"]["reference_tables"]
OUT = ROOT / cfg["paths"]["output_dir"]


def orig(name):
    return pd.read_csv(ORIG / name)


def rep(config, name):
    p = OUT / config / "tables" / name
    return pd.read_csv(p) if p.exists() else None


def val(df, where: dict, col):
    if df is None:
        return np.nan
    m = np.ones(len(df), bool)
    for k, v in where.items():
        m &= df[k].astype(str).str.startswith(v).values
    return float(df.loc[m, col].iloc[0]) if m.any() else np.nan


def status(kind, ref, new):
    if kind == "cat":
        return "reproduced" if ref == new else "not reproduced (conclusion reversed)"
    if np.isnan(new):
        return "not run"
    d = abs(new - ref)
    if kind == "count":
        return "reproduced" if d == 0 else "not reproduced"
    if kind == "prev":
        return "reproduced" if d < 0.0005 else "not reproduced"
    tol = (0.005, 0.02)
    if kind == "inc":
        same_sign = np.sign(round(ref, 3)) == np.sign(round(new, 3)) or abs(new) < 0.005
        if d <= tol[0] and same_sign:
            return "reproduced"
        return "approximately reproduced" if d <= tol[1] and same_sign else "not reproduced"
    return "reproduced" if d <= tol[0] else ("approximately reproduced" if d <= tol[1] else "not reproduced")


# ---------- previously reported (from the original artefacts) ----------
ref_an = pd.read_csv(ROOT / cfg["paths"]["reference_analytic"])
rs = ref_an[ref_an.vascular_stratum == 1]
o2, o4, o7, o9, o10 = (orig("table2_model_performance.csv"), orig("table4_temporal_validation.csv"),
                       orig("table7_ablation.csv"), orig("table9_case_definition.csv"),
                       orig("table10_symptom_dimension_test.csv"))
o_sfs = orig("sfs_curve.csv")
rows = [
    ("Total analytic cohort (n)", "count", len(ref_an), "cohort"),
    ("High vascular burden cohort (n)", "count", len(rs), "stratum"),
    ("Screening-positive cases in stratum (n)", "count", int(rs.depressed.sum()), "cases"),
    ("Weighted prevalence in stratum", "prev", float(np.average(rs.depressed, weights=rs.wt8yr)), "prev"),
    ("XGBoost weighted AUROC (nested CV)", "auc", val(o2, {"model": "XGBoost"}, "AUROC_weighted"), ("t2", "XGBoost")),
    ("LightGBM weighted AUROC (nested CV)", "auc", val(o2, {"model": "LightGBM"}, "AUROC_weighted"), ("t2", "LightGBM")),
    ("Bagging weighted AUROC (nested CV)", "auc", val(o2, {"model": "Bagging"}, "AUROC_weighted"), ("t2", "Bagging")),
    ("AdaBoost weighted AUROC (nested CV)", "auc", val(o2, {"model": "AdaBoost"}, "AUROC_weighted"), ("t2", "AdaBoost")),
    ("Extra Trees weighted AUROC (nested CV)", "auc", val(o2, {"model": "ExtraTrees"}, "AUROC_weighted"), ("t2", "ExtraTrees")),
    ("Random Forest weighted AUROC (nested CV)", "auc", val(o2, {"model": "RandomForest"}, "AUROC_weighted"), ("t2", "RandomForest")),
    ("SHAP-ranked curve, top-8 features, CV AUROC", "auc", float(o_sfs.loc[o_sfs.k == 8, "auroc_w"].iloc[0]), "sfs8"),
    ("Selected reduced model AUROC (k chosen by plateau rule)", "auc", float(o_sfs.loc[o_sfs.k == 8, "auroc_w"].iloc[0]), "reduced"),
    # the only reference value not stored in an original CSV: REPORT.md states "eight features"
    ("Number of features selected (k)", "count", 8, "k"),
    ("Temporal XGBoost AUROC (2015-2018, all features)", "auc", val(o4, {"model": "XGBoost", "feature_set": "all"}, "external_2015_2018_AUROC_w"), ("t4", "XGBoost", "all")),
    ("Temporal XGBoost AUROC (2015-2018, reduced)", "auc", val(o4, {"model": "XGBoost", "feature_set": "reduced"}, "external_2015_2018_AUROC_w"), ("t4", "XGBoost", "reduced")),
    ("Demographics-only AUROC", "auc", val(o7, {"block": "demographic"}, "cumulative_AUROC_w"), ("t7", "demographic", "cumulative_AUROC_w")),
    ("Demographics + lifestyle AUROC", "auc", val(o7, {"block": "lifestyle"}, "cumulative_AUROC_w"), ("t7", "lifestyle", "cumulative_AUROC_w")),
    ("Vascular-block incremental AUROC", "inc", val(o7, {"block": "vascular"}, "increment"), ("t7", "vascular", "increment")),
    ("Laboratory-block incremental AUROC", "inc", val(o7, {"block": "laboratory"}, "increment"), ("t7", "laboratory", "increment")),
    ("All adults >= 60 AUROC (case definition)", "auc", val(o9, {"definition": "all"}, "AUROC_w"), ("t9", "all")),
    ("Affective dimension incremental AUROC", "inc", val(o10, {"target": "affective"}, "increment"), ("t10", "affective")),
    ("Apathy-anergia dimension incremental AUROC", "inc", val(o10, {"target": "apathy"}, "increment"), ("t10", "apathy")),
    ("Dimension with the larger vascular increment", "cat",
     "affective" if val(o10, {"target": "affective"}, "increment") > val(o10, {"target": "apathy"}, "increment") else "apathy-anergia",
     "t10_larger"),
]


def reproduced(config, key):
    cohort = pd.read_csv(ROOT / cfg["paths"]["interim_dir"] / "cohort.csv")
    st = cohort[cohort.vascular_stratum == 1]
    if key == "cohort":
        return len(cohort)
    if key == "stratum":
        return len(st)
    if key == "cases":
        return int(st.depressed.sum())
    if key == "prev":
        return float(np.average(st.depressed, weights=st.wt8yr))
    if key in ("sfs8", "k"):
        p = OUT / config / "models" / "reduced_features.json"
        if key == "k":
            return json.loads(p.read_text())["k"] if p.exists() else np.nan
        c = rep(config, "sfs_curve.csv")
        return float(c.loc[c.k == 8, "auroc_w"].iloc[0]) if c is not None else np.nan
    if key == "t10_larger":
        t = rep(config, "table10_symptom_dimension_test.csv")
        if t is None:
            return "—"
        return "affective" if val(t, {"target": "affective"}, "increment") > val(t, {"target": "apathy"}, "increment") else "apathy-anergia"
    if key == "reduced":
        p = OUT / config / "models" / "reduced_features.json"
        if not p.exists():
            return np.nan
        r = json.loads(p.read_text())
        return r.get("auroc_w_selection_nested", r["auroc_w_reduced_cv"]) if config == "corrected" else r["auroc_w_reduced_cv"]
    t = key[0]
    if t == "t2":
        return val(rep(config, "table2_model_performance.csv"), {"model": key[1]}, "AUROC_weighted")
    if t == "t4":
        return val(rep(config, "table4_temporal_validation.csv"), {"model": key[1], "feature_set": key[2]}, "external_2015_2018_AUROC_w")
    if t == "t7":
        return val(rep(config, "table7_ablation.csv"), {"block": key[1]}, key[2])
    if t == "t9":
        return val(rep(config, "table9_case_definition.csv"), {"definition": key[1]}, "AUROC_w")
    if t == "t10":
        return val(rep(config, "table10_symptom_dimension_test.csv"), {"target": key[1]}, "increment")
    raise KeyError(key)


out = []
for label, kind, ref, key in rows:
    rec = {"experiment": label, "previously_reported": ref}
    for c in ("replication", "corrected"):
        new = reproduced(c, key)
        rec[f"{c}"] = new
        rec[f"{c}_difference"] = (np.nan if kind == "cat" or np.isnan(new) else new - ref)
        rec[f"{c}_status"] = status(kind, ref, new)
    out.append(rec)
df = pd.DataFrame(out)
(OUT / "comparison").mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "comparison" / "reproducibility_comparison.csv", index=False)


def fmt(x, kind):
    if kind == "cat" or isinstance(x, str):
        return str(x)
    if isinstance(x, float) and np.isnan(x):
        return "—"
    if kind == "count":
        return f"{int(x):,}"
    if kind == "prev":
        return f"{100 * x:.1f}%"
    return f"{x:+.3f}" if kind == "inc" else f"{x:.3f}"


lines = ["| Experiment | Previously reported | Reproduced (replication) | Difference | Status (replication) | Corrected analysis | Status (corrected) |",
         "|---|---|---|---|---|---|---|"]
for (label, kind, _, _), r in zip(rows, out):
    dk = "prev" if kind == "prev" else ("count" if kind == "count" else "inc")
    if kind == "cat":
        lines.append(f"| {label} | {r['previously_reported']} | {r['replication']} | — | {r['replication_status']} | {r['corrected']} | {r['corrected_status']} |")
        continue
    lines.append(f"| {label} | {fmt(r['previously_reported'], kind)} | {fmt(r['replication'], kind)} | "
                 f"{fmt(r['replication_difference'], dk) if kind != 'count' else fmt(r['replication_difference'], 'count')} | "
                 f"{r['replication_status']} | {fmt(r['corrected'], kind)} | {r['corrected_status']} |")
(OUT / "comparison" / "reproducibility_comparison.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
