"""Step 11 - sequential feature-block ablation and leave-one-block-out. [reconstructed]

Blocks (documented sizes 17 / 7 / 15 / 16): demographic, lifestyle, vascular, laboratory.
XGBoost with the modal nested-CV hyper-parameters, 5-fold CV, survey-weighted AUROC/AUPRC.
Increments carry design-based bootstrap CIs (naive PSU bootstrap in replication, Rao-Wu in
corrected); the original reported point estimates only.
Writes tables/table7_ablation.csv and tables/table7b_leave_one_block_out.csv.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import pandas as pd
from _common import increment_ci, modal, parse, stratum_xy

from nhanes_vadep.modeling import cv_oof
from nhanes_vadep.survey import wauc, wauprc

cfg, name, s, out = parse(__doc__)
X, y, meta = stratum_xy(cfg, s)
w = meta.wt8yr.values
params = modal(out, "XGBoost", cfg)
k, seed, impute = cfg["cv"]["fixed_eval_folds"], cfg["seed"], s["impute_within_folds"]
blocks = {b: [f for f in cfg["feature_blocks"][b] if f in X.columns] for b in ["demographic", "lifestyle", "vascular", "laboratory"]}
assert sorted(f for v in blocks.values() for f in v) == sorted(X.columns), "blocks must partition the features"
oof = lambda cols: cv_oof("XGBoost", params, X[cols], y, k, seed, impute)

rows, cum, prev = [], [], None
for b, cols in blocks.items():
    alone = oof(cols)
    cum = cum + cols
    p = oof(cum)
    r = {"block": b, "n_features": len(cols), "block_alone_AUROC_w": wauc(y, alone, w),
         "cumulative": "+" + b, "cumulative_AUROC_w": wauc(y, p, w), "cumulative_AUPRC_w": wauprc(y, p, w)}
    if prev is None:
        r.update({"increment": r["cumulative_AUROC_w"], "inc_CI_low": None, "inc_CI_high": None, "inc_p": None})
    else:
        inc, lo, hi, pv, _ = increment_ci(cfg, s, meta, y, w, prev, p)
        r.update({"increment": inc, "inc_CI_low": lo, "inc_CI_high": hi, "inc_p": pv})
    rows.append(r); prev = p
    print(f"  +{b}: {r['cumulative_AUROC_w']:.4f} (increment {r['increment']:+.4f})", flush=True)
t7 = pd.DataFrame(rows)
t7.to_csv(out / "tables" / "table7_ablation.csv", index=False)

full = prev
rows = []
for b in blocks:
    cols = [c for bb, cc in blocks.items() if bb != b for c in cc]
    p = oof(cols)
    inc, lo, hi, pv, _ = increment_ci(cfg, s, meta, y, w, p, full)
    rows.append({"removed_block": b, "AUROC_w": wauc(y, p, w), "loss": inc, "loss_CI_low": lo,
                 "loss_CI_high": hi, "loss_p": pv})
t7b = pd.DataFrame(rows)
t7b.to_csv(out / "tables" / "table7b_leave_one_block_out.csv", index=False)
print(t7.round(4).to_string(index=False)); print(t7b.round(4).to_string(index=False))
