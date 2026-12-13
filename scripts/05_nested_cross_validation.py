"""Step 05 - nested 5 x 3 cross-validation of six tree ensembles. [reconstructed]

Writes outputs/<config>/models/oof_nested.csv (outer out-of-fold predicted risk per model and,
for the corrected configuration, the training-side Youden threshold applied to each row),
outputs/<config>/models/nested_params.csv (hyper-parameters chosen in each outer fold) and
outputs/<config>/models/modal_params.json (modal choice, used by the downstream analyses).
"""
import json
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import time

import pandas as pd
from _common import parse, stratum_xy

from nhanes_vadep.modeling import MODEL_NAMES, modal_params, nested_cv

cfg, name, s, out = parse(__doc__)
X, y, meta = stratum_xy(cfg, s)
w = meta.wt8yr.values
print(f"[{name}] stratum n={len(y)}, cases={y.sum()}, features={X.shape[1]}, "
      f"impute_within_folds={s['impute_within_folds']}", flush=True)
oof = meta.copy()
rows, modal = [], {}
only = [m for m in sys.argv[1:] if m in MODEL_NAMES]  # optional subset, e.g. "XGBoost"
for model in (only or MODEL_NAMES):
    t0 = time.time()
    r = nested_cv(model, cfg, X, y, w, cfg["seed"], s["impute_within_folds"], s["threshold"],
                  train_weights=w if s["train_with_survey_weights"] else None)
    oof[model] = r["oof"]
    oof[f"thr_train_{model}"] = r["threshold_train"]
    for p in r["params"]:
        rows.append({"model": model, **{k: json.dumps(v) if not isinstance(v, (int, float, str)) else v
                                        for k, v in p.items()}})
    modal[model] = modal_params(r["params"])
    print(f"  {model}: {time.time() - t0:.0f}s, modal {modal[model]}", flush=True)
oof.to_csv(out / "models" / "oof_nested.csv", index=False)
pd.DataFrame(rows).to_csv(out / "models" / "nested_params.csv", index=False)
(out / "models" / "modal_params.json").write_text(json.dumps(modal, indent=2))
