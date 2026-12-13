"""Step 10 - decision-curve analysis in the held-out 2015-2018 cycles, plus Figure 2. [reconstructed]

Survey-weighted net benefit of the uncalibrated temporal-validation predictions against
screen-everyone and screen-no-one, thresholds 0.02-0.50. Writes tables/table6_decision_curve.csv
(reference model, all features: the published layout), tables/table6b_decision_curve_all_models.csv
and figures/fig2_calibration_dca.png.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import parse

from nhanes_vadep.evaluation import calibration_curve_w, net_benefit

cfg, name, s, out = parse(__doc__)
tp = pd.read_csv(out / "models" / "temporal_predictions.csv")
te = tp[tp.split == "test"]
g = cfg["decision_curve"]["thresholds"]
thr = np.arange(g["start"], g["stop"] + 1e-9, g["step"])
cols = [c for c in tp.columns if "|" in c]
long = []
for col in cols:
    nb = net_benefit(te.depressed, te[col], te.wt8yr, thr)
    nb.insert(0, "model_feature_set", col)
    long.append(nb)
long = pd.concat(long)
long.to_csv(out / "tables" / "table6b_decision_curve_all_models.csv", index=False)
ref_col = next(c for c in cols if c.startswith(cfg["reference_model"] + "|all"))
t6 = long[long.model_feature_set == ref_col].drop(columns="model_feature_set")
t6.to_csv(out / "tables" / "table6_decision_curve.csv", index=False)
above_all = t6[t6.model > t6.treat_all + 1e-12].threshold
above_none = t6[t6.model > 1e-12].threshold
print(f"{ref_col}: net benefit > screen-everyone from {above_all.min()}, > screen-no-one up to {above_none.max()}")

# Methods: fig2_calibration_dca.png
# 1. Models trained on the 2011-2014 cycles and applied to the held-out 2015-2018 cycles (step 08).
# 2. Left: survey-weighted observed risk against mean predicted risk in deciles of predicted risk.
# 3. Right: survey-weighted net benefit across threshold probabilities, against screen-everyone and screen-no-one.
# 4. Only XGBoost (all features and the reduced set) is shown; other models are in table6b.
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
xgb_cols = [c for c in cols if c.startswith(cfg["reference_model"] + "|")]
colors = ["#4C72B0", "#DD8452"]
for c, col in zip(colors, xgb_cols):
    cc = calibration_curve_w(te.depressed.values, te[col].values, te.wt8yr.values)
    ax[0].plot(cc.pred, cc.obs, marker="o", color=c, label=col.split("|")[1])
    nb = long[long.model_feature_set == col]
    ax[1].plot(nb.threshold, nb.model, color=c, label=col.split("|")[1])
lim = max(ax[0].get_xlim()[1], ax[0].get_ylim()[1])
ax[0].plot([0, lim], [0, lim], ls="--", color="grey", lw=1)
ax[0].set_xlabel("Mean predicted risk"); ax[0].set_ylabel("Observed risk (weighted)")
ax[0].set_title("Calibration, 2015-2018"); ax[0].legend(frameon=False)
ax[1].plot(t6.threshold, t6.treat_all, color="grey", ls="--", label="Screen everyone")
ax[1].axhline(0, color="black", lw=1, label="Screen no one")
ax[1].set_ylim(-0.02, max(0.1, long.model.max() * 1.1))
ax[1].set_xlabel("Threshold probability"); ax[1].set_ylabel("Net benefit (weighted)")
ax[1].set_title("Decision curve, 2015-2018"); ax[1].legend(frameon=False)
fig.suptitle(f"[{name}] XGBoost transported to held-out cycles", fontsize=11)
fig.tight_layout()
fig.savefig(out / "figures" / "fig2_calibration_dca.png", dpi=150)
plt.close(fig)
