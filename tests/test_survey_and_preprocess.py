import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nhanes_vadep.evaluation import net_benefit, threshold_metrics  # noqa: E402
from nhanes_vadep.modeling import modal_params  # noqa: E402
from nhanes_vadep.preprocess import FoldImputer, vif, vif_screen  # noqa: E402
from nhanes_vadep.selection import plateau_k  # noqa: E402
from nhanes_vadep.survey import delong_test, replicate_multipliers, wauc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_weighted_auc_integer_weights_equal_replication():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200); p = rng.random(200); w = rng.integers(1, 4, 200)
    rep = np.repeat(np.arange(200), w)
    assert wauc(y, p, w) == pytest.approx(roc_auc_score(y[rep], p[rep]))


def test_rao_wu_two_psu_strata():
    strata = np.repeat([1, 2, 3], 4); psu = np.tile([1, 1, 2, 2], 3)
    m = replicate_multipliers(strata, psu, "rao_wu", 500, 1)
    # n_h = 2 -> draw 1 PSU, rescale by 2: each PSU gets 0 or 2, the pair sums to 2
    assert set(np.unique(m)) <= {0.0, 2.0}
    assert np.allclose(m[:, 0] + m[:, 2], 2.0)
    n = replicate_multipliers(strata, psu, "naive_psu", 500, 1)
    assert set(np.unique(n)) <= {0.0, 1.0, 2.0}
    # the naive bootstrap halves the between-PSU variance relative to Rao-Wu for n_h = 2
    assert np.var(n[:, 0]) == pytest.approx(0.5, abs=0.1) and np.var(m[:, 0]) == pytest.approx(1.0, abs=0.1)


def test_delong_identical_predictions():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300); p = rng.random(300) + y * 0.3
    a1, a2, _ = delong_test(y, p, p + 1e-12 * rng.random(300))
    assert a1 == pytest.approx(roc_auc_score(y, p))


def test_vif_drops_exact_sum():
    rng = np.random.default_rng(2)
    a, b, c = rng.normal(size=(3, 500))
    X = pd.DataFrame({"sbp": a + b, "dbp": a, "pp": b, "other": c})
    assert np.isinf(vif(X)["sbp"])
    kept, log = vif_screen(X, 10, priority=["sbp"])
    assert kept == ["dbp", "pp", "other"] and log.variable.tolist() == ["sbp"]


def test_fold_imputer_uses_training_values_only():
    tr = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan], "b": [1.0, 1.0, 0.0, np.nan]})
    te = pd.DataFrame({"x": [np.nan], "b": [np.nan]})
    out = FoldImputer().fit(tr).transform(te)
    assert out.x.iloc[0] == 2.0 and out.b.iloc[0] == 1.0


def test_net_benefit_treat_all():
    y = np.array([1, 0, 0, 0]); w = np.ones(4)
    nb = net_benefit(y, np.ones(4), w, [0.2])
    assert nb.treat_all.iloc[0] == pytest.approx(0.25 - 0.75 * 0.25)
    assert nb.model.iloc[0] == pytest.approx(nb.treat_all.iloc[0])


def test_threshold_metrics_perfect():
    tm = threshold_metrics([0, 1], [0.1, 0.9], [1, 1], 0.5)
    assert tm["Sensitivity"] == 1 and tm["Specificity"] == 1


def test_plateau_rule_reproduces_published_k():
    curve = pd.read_csv(ROOT / "tables" / "sfs_curve.csv")
    assert plateau_k(curve, 0.01) == 8


def test_modal_params():
    chosen = [{"fold": i, "inner_auroc": a, "d": d} for i, (a, d) in enumerate([(0.7, 2), (0.8, 3), (0.7, 2), (0.9, 3)])]
    assert modal_params(chosen) == {"d": 3}  # tie 2-2 broken by higher mean inner AUROC
