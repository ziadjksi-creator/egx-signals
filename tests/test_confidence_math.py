import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import confidence as cf  # noqa: E402

K = len(cf.KEYS)


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, K))
    X[:, cf.KEYS.index("atrp")] = rng.uniform(0.01, 0.08, n)
    z = 1.5 * X[:, 0] - 1.0 * X[:, 1]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(float)
    ret = 3 * (y - 0.5) + rng.normal(0, 1, n)
    return X, y, ret


def test_logistic_fit_learns_signal_and_auc_is_good():
    X, y, _ = _data()
    m = cf.fit(X, y)
    p = cf.predict(m, X)
    assert 0 <= p.min() and p.max() <= 1 and (cf.auc(p, y) or 0) > 0.7
    # the two informative features get the largest-magnitude weights, with the right signs
    w = np.array(m["w"][1:])
    assert w[0] > 0 and w[1] < 0 and set(np.argsort(-np.abs(w))[:2]) == {0, 1}


def test_ridge_predicts_returns_and_handles_nan_and_constant_columns():
    X, y, ret = _data()
    X[:, 5] = 3.0              # constant column: sd would be 0
    X[::7, 2] = np.nan         # missing values become the feature mean
    m = cf.fit_ridge(X, ret)
    pred = cf.predict(m, X)
    assert m["kind"] == "ridge" and np.isfinite(pred).all() and np.corrcoef(pred, ret)[0, 1] > 0.3


def test_predict_accepts_a_model_trained_on_fewer_features():
    X, y, _ = _data()
    m = cf.fit(X[:, :10], y)
    assert cf.predict(m, X).shape == (len(X),)          # extra columns are ignored, not an error


def test_predict_with_column_subset():
    X, y, _ = _data()
    cols = [0, 1, 2, 3]
    m = dict(cf.fit(X[:, cols], y), cols=cols)
    assert cf.predict(m, X).shape == (len(X),)


def test_boosted_model_is_plain_json_and_matches_sklearn_exactly():
    import json

    from sklearn.ensemble import HistGradientBoostingRegressor
    X, y, ret = _data(1500)
    X[::11, 4] = np.nan                                    # missing values must follow the learned direction
    m = cf.fit_boost(X, ret)
    json.dumps(m)                                          # serialisable: no pickle, no objects
    ref = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=200,
                                        l2_regularization=1.0, random_state=0).fit(X, ret)
    assert np.allclose(cf.predict(m, X), ref.predict(X), atol=1e-9) and m["kind"] == "boost"
    assert "pkl" not in m and "pickle" not in json.dumps(m)
    up, down = cf.reasons(m, X[0])
    assert len(up) <= 3 and len(down) <= 2


def test_auc_edge_cases():
    y = np.array([0, 0, 1, 1.0])
    assert cf.auc(np.array([.1, .2, .8, .9]), y) == 1.0
    assert cf.auc(np.array([.9, .8, .2, .1]), y) == 0.0
    assert cf.auc(np.array([.1, .2, .3]), np.zeros(3)) is None


def test_pav_is_monotone_and_pools_violations():
    out = cf._pav([0.2, 0.6, 0.4, 0.8], [10, 10, 10, 10])
    assert out == sorted(out) and abs(out[1] - 0.5) < 1e-9 and out[1] == out[2]
    assert cf._pav([0.1, 0.2], [5, 5]) == [0.1, 0.2]


def test_calibration_buckets_and_mapping():
    X, y, ret = _data(3000)
    p = cf.predict(cf.fit(X, y), X)
    cal = cf.calibration(p, y, ret, bins=5)
    assert len(cal) == 5 and sum(r["n"] for r in cal) == len(p)
    assert cal[-1]["win_pct"] > cal[0]["win_pct"]
    model = {"calibration": cal}
    lo, hi = cf.calibrated(model, 0.01), cf.calibrated(model, 0.99)
    assert 0 <= lo <= hi <= 1 and cf.calibrated({}, 0.37) == 0.37
    assert cf.expected_ret({}, 0.5) is None and cf.expected_ret(model, 0.99) >= cf.expected_ret(model, 0.01)


def test_hold_table_and_hold_days_lookup():
    X, y, _ = _data(3000)
    held = np.random.default_rng(1).integers(1, 11, len(y))
    rows = {"X": X, "y": y, "held": held}
    tab = cf.hold_table(rows)
    assert 1 <= len(tab) <= 4 and all(r["p25"] <= r["median"] <= r["p75"] for r in tab)
    model = {"hold": tab}
    assert cf.hold_days(model, tab[0]["atr_lo"] + 1e-6)["atr_lo"] == tab[0]["atr_lo"]
    assert cf.hold_days(model, None) == tab[len(tab) // 2] and cf.hold_days({}, 0.02) is None


def test_reasons_only_use_features_with_a_positive_learned_direction():
    X, y, _ = _data()
    m = cf.fit(X, y)
    x_good = np.zeros(K)
    x_good[0], x_good[1] = 3, -3                         # strong edge, and feature 1 (negative weight) very low
    up, down = cf.reasons(m, x_good)
    assert cf.FEATS[0][1] in up
    assert all(isinstance(t, str) for t in up + down)
    up2, down2 = cf.reasons(m, -x_good)
    assert cf.FEATS[0][2] in down2


def test_percentile_and_card():
    X, y, ret = _data(3000)
    m = cf.fit(X, y)
    p = cf.predict(m, X)
    m["score_q"] = [float(v) for v in np.quantile(p, np.linspace(0, 1, 11))]
    m["calibration"] = cf.calibration(p, (ret > 0).astype(float), ret)   # as in the real rows: win = ret > 0
    m["hold"] = cf.hold_table({"X": X, "y": y, "held": np.full(len(y), 5)})
    assert cf.percentile({}, 0.5) is None
    assert cf.percentile(m, -1) == 0 and cf.percentile(m, 2) == 100
    c = cf.card(m, X[0], 0.03)
    assert 0 <= c["conf"] <= 100 and 0 <= c["beats_pct"] <= 100 and c["hold"]["median"] == 5
    assert set(c) == {"conf", "conf_ref", "conf_real", "beats_pct", "exp_ret", "exp_ret_ref", "hold", "why_up", "why_down"}
    # shown at Thndr's real cost: never better than the reference-cost numbers the ranking uses
    assert c["conf_real"] and c["conf"] <= c["conf_ref"] and c["exp_ret"] < c["exp_ret_ref"]


def test_real_cost_numbers_are_the_reference_ones_minus_the_exact_cost_gap():
    from engine import costs, strategy
    assert costs.real_side_pct() == 0.235                     # 2 EGP + 0.175% + 1 EGP FRA on 5,000 EGP
    assert strategy.REAL_EXTRA_RT_PCT == 0.27
    X, y, ret = _data(3000)
    m = cf.fit(X, y)
    p = cf.predict(m, X)
    cal = cf.calibration(p, (ret > 0).astype(float), ret)
    for r in cal:
        assert abs(r["avg_ret_real_pct"] - (r["avg_ret_pct"] - 0.27)) <= 0.011
        assert r["win_real_pct"] <= r["win_pct"]
    m["calibration"] = cal
    # a model trained before 0.83.0 has no real columns: the average is shifted by the exact gap, the win rate
    # is not guessed
    old = dict(m, calibration=[{k: v for k, v in r.items() if not k.endswith("real_pct")} for r in cal])
    q = float(p[0])
    assert cf.expected_ret(old, q, real=True) == round(cf.expected_ret(old, q) - 0.27, 2)
    assert cf.calibrated(old, q, real=True) is None
    c = cf.card(old, X[0], 0.03)
    assert c["conf"] == c["conf_ref"] and c["conf_real"] is False


def test_hmm_filter_gives_probabilities_and_add_hmm_is_a_noop_without_params():
    rng = np.random.default_rng(3)
    r = np.r_[rng.normal(0.002, 0.005, 300), rng.normal(-0.003, 0.02, 300)]
    params = cf.fit_hmm(r)
    pb = cf.hmm_filter(params, r)
    assert len(pb) == len(r) and np.nanmin(pb) >= 0 and np.nanmax(pb) <= 1
    idx = pd.bdate_range("2024-01-01", periods=len(r))
    mkt = {"ew": pd.Series(100 * np.exp(np.cumsum(r)), index=idx)}
    assert cf.add_hmm(mkt, None) is mkt and "hmm" in cf.add_hmm(mkt, params)


def test_legacy_pickled_boost_model_is_never_loaded_and_falls_back_to_ridge():
    X, y, ret = _data(800)
    legacy = {"kind": "boost", "pkl": "AAAA-not-a-pickle", "explain": cf.fit_ridge(X, ret)}
    assert np.allclose(cf.predict(legacy, X[:5]), cf.predict(legacy["explain"], X[:5]))
