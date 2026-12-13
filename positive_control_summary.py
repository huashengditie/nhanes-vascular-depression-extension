#!/usr/bin/env python3
"""Evaluate the pre-registered success criteria C1-C5 (docs/positive_control_protocol.md) and
build the depression-versus-diabetes comparison. [new, Dec 2026]

Reads only files written by the pipeline; writes outputs/positive_control/criteria.csv,
outputs/positive_control/depression_vs_diabetes.csv and a markdown version of each.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PC, DEP = ROOT / "outputs" / "positive_control", ROOT / "outputs"


def t(base, cfg, name):
    return pd.read_csv(base / cfg / "tables" / name)


def criteria(cfg: str) -> pd.DataFrame:
    t2 = t(PC, cfg, "table2_model_performance.csv").set_index("model")
    shap = t(PC, cfg, "shap_importance.csv")
    t7 = t(PC, cfg, "table7_ablation.csv").set_index("block")
    t4 = t(PC, cfg, "table4_temporal_validation.csv")
    t11 = t(PC, cfg, "table11_ada_benchmark.csv").set_index("model")
    auc = t2.loc["XGBoost", "AUROC_weighted"]
    top5 = shap.feature.head(5).tolist()
    lab = t7.loc["laboratory"]
    x = t4[(t4.model == "XGBoost") & t4.feature_set.str.startswith("all")].iloc[0]
    d = t11.loc["difference (XGBoost - ADA)"]
    rows = [
        ("C1", "XGBoost weighted AUROC (nested CV) >= 0.70", f"{auc:.3f} ({t2.loc['XGBoost', 'AUROC_CI_low']:.3f}-{t2.loc['XGBoost', 'AUROC_CI_high']:.3f})", auc >= 0.70),
        ("C2", "bmi or waist in SHAP top 5", ", ".join(top5), bool({"bmi", "waist"} & set(top5))),
        ("C3", "laboratory-block increment CI excludes 0", f"{lab.increment:+.4f} ({lab.inc_CI_low:+.4f}, {lab.inc_CI_high:+.4f})", bool(lab.inc_CI_low > 0 or lab.inc_CI_high < 0)),
        ("C4", "temporal drop <= 0.03", f"{x['drop']:+.3f} (internal {x.internal_2011_2014_AUROC_w:.3f}, external {x.external_2015_2018_AUROC_w:.3f})", x["drop"] <= 0.03),
        ("C5", "XGBoost - ADA AUROC >= -0.02", f"{d.AUROC_w:+.3f} ({d.CI_low:+.3f}, {d.CI_high:+.3f}); ADA {t11.loc['ADA risk score', 'AUROC_w']:.3f}", d.AUROC_w >= -0.02),
    ]
    out = pd.DataFrame(rows, columns=["criterion", "definition", "result", "met"])
    out.insert(0, "configuration", cfg)
    return out


def comparison(cfg: str) -> pd.DataFrame:
    rows = []
    for lab, base in [("depression (PHQ-9 >= 10, vascular stratum)", DEP), ("undiagnosed diabetes (HbA1c >= 6.5%)", PC)]:
        t2 = t(base, cfg, "table2_model_performance.csv").set_index("model")
        t7 = t(base, cfg, "table7_ablation.csv").set_index("block")
        t7b = t(base, cfg, "table7b_leave_one_block_out.csv").set_index("removed_block")
        t4 = t(base, cfg, "table4_temporal_validation.csv")
        t5 = t(base, cfg, "table5_calibration.csv")
        x4 = t4[(t4.model == "XGBoost") & t4.feature_set.str.startswith("all")].iloc[0]
        x5 = t5[(t5.model == "XGBoost") & t5.feature_set.str.startswith("all") & (t5.calibration == "uncalibrated")].iloc[0]
        red = json.loads((base / cfg / "models" / "reduced_features.json").read_text())
        oof = pd.read_csv(base / cfg / "models" / "oof_nested.csv")
        lcol = "label" if "label" in oof else "depressed"
        rows.append({
            "outcome": lab, "n": len(oof), "cases": int(oof[lcol].sum()),
            "weighted_prevalence": float(np.average(oof[lcol], weights=oof.wt8yr)),
            "XGBoost_AUROC_w": t2.loc["XGBoost", "AUROC_weighted"],
            "AUROC_CI": f"{t2.loc['XGBoost', 'AUROC_CI_low']:.3f}-{t2.loc['XGBoost', 'AUROC_CI_high']:.3f}",
            "demographic_AUROC": t7.loc["demographic", "cumulative_AUROC_w"],
            "lifestyle_increment": t7.loc["lifestyle", "increment"],
            "vascular_increment": f"{t7.loc['vascular', 'increment']:+.4f} ({t7.loc['vascular', 'inc_CI_low']:+.4f}, {t7.loc['vascular', 'inc_CI_high']:+.4f})",
            "laboratory_increment": f"{t7.loc['laboratory', 'increment']:+.4f} ({t7.loc['laboratory', 'inc_CI_low']:+.4f}, {t7.loc['laboratory', 'inc_CI_high']:+.4f})",
            "LOBO_loss_vascular": t7b.loc["vascular", "loss"], "LOBO_loss_laboratory": t7b.loc["laboratory", "loss"],
            "SHAP_top5": ", ".join(red["features"][:5]) if "features" in red else "",
            "temporal_external_AUROC": x4.external_2015_2018_AUROC_w, "temporal_drop": x4["drop"],
            "calibration_slope_external": x5.slope,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    crit = pd.concat([criteria(c) for c in ("corrected", "replication")], ignore_index=True)
    crit.to_csv(PC / "criteria.csv", index=False)
    comp = pd.concat([comparison(c).assign(configuration=c) for c in ("corrected", "replication")], ignore_index=True)
    comp.to_csv(PC / "depression_vs_diabetes.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(crit.to_string(index=False))
    print(comp.T.to_string())
    primary = crit[crit.configuration == "corrected"]
    print("\nPOSITIVE CONTROL (corrected configuration):", "PASS" if primary.met.all() else
          f"FAIL on {', '.join(primary.loc[~primary.met, 'criterion'])}")
