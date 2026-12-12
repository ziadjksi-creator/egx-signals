"""The outlook must quote a real edge when there is one, the plain base rate when there is none, and never leak."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import outlook  # noqa: E402


def mk(n_stocks=50, n=1500, drift_after_drop=0.0, seed=0):
    """Random walks; with `drift_after_drop`, a 5-day drop of more than 4% is followed by that daily drift for 5 days."""
    r = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-08", periods=n)
    out = {}
    for k in range(n_stocks):
        ret = r.normal(0.0003, 0.015, n)
        c = np.empty(n)
        c[0] = 100
        left = 0
        for i in range(1, n):
            if left:
                ret[i] += drift_after_drop
                left -= 1
            elif drift_after_drop and i > 5 and c[i - 1] / c[i - 6] - 1 < -0.04:
                left = 5
            c[i] = c[i - 1] * (1 + ret[i])
        o = np.r_[c[0], c[:-1]]
        out[f"S{k}.CA"] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.003, "low": np.minimum(o, c) * 0.997, "close": c,
                                       "volume": r.integers(500_000, 2_000_000, n).astype(float)}, index=idx)
    return out


def test_wilson_interval_is_sane():
    lo, hi = outlook.wilson(0.6, 400)
    assert 0.5 < lo < 0.6 < hi < 0.7
    lo2, hi2 = outlook.wilson(0.6, 40)
    assert hi2 - lo2 > hi - lo                      # fewer cases, wider range
    assert outlook.wilson(0.5, 0) == (0.0, 1.0)


def test_a_real_edge_is_detected_and_scored_on_unseen_years():
    out = outlook.build(mk(drift_after_drop=0.01, seed=1), horizons=(5,))
    m = out["model"]["5"]
    assert m["verdict"] == "edge" and m["auc"] > 0.53 and m["skill"] > 0
    assert m["cutoff"] and m["n_test"] > 3000
    ps = [v["p"]["5"][0] for v in out["stocks"].values() if "5" in v["p"]]
    assert max(ps) - min(ps) > 3                     # it actually separates stocks
    assert all(0 <= x <= 100 for x in ps)


def test_noise_gets_the_plain_base_rate_not_a_made_up_edge():
    out = outlook.build(mk(seed=3), horizons=(5,))
    m = out["model"]["5"]
    assert m["verdict"] == "no_edge"
    ps = {v["p"]["5"][0] for v in out["stocks"].values() if "5" in v["p"]}
    assert len(ps) == 1 and abs(ps.pop() / 100 - m["base_test"]) < 0.002     # everyone shows the base rate
    assert out["model"]["5"]["brier"] >= out["model"]["5"]["brier_base"] - 0.002


def test_the_gap_keeps_the_future_out_of_training():
    per, mkt = outlook._frames(mk(n_stocks=8, n=700, seed=4))
    D = outlook._dataset(per, mkt, 5)
    res = outlook.fit_horizon(per, mkt, 5, mins=(100, 100))
    cut = pd.Timestamp(res["cutoff"])
    assert (D.index >= cut).sum() >= res["n_test"] - 1
    assert res["n_train"] + res["n_test"] <= len(D[D["fwd"].notna()])


def test_forward_ledger_scores_issued_probabilities_later(tmp_path):
    dfs = mk(n_stocks=12, n=1500, seed=5)
    cut = {s: d.iloc[:-30] for s, d in dfs.items()}           # "today" is 30 sessions ago
    out = outlook.build(cut, horizons=(5,), mins=(500, 500))
    log = outlook.record({"pending": [], "scored": {}}, out)
    assert len(log["pending"]) == 1
    assert outlook.record(log, out)["pending"] == log["pending"]      # the same bar is not stored twice
    assert outlook.resolve(json.loads(json.dumps(log)), cut)["pending"] == log["pending"]   # no future yet: nothing scored
    log2 = outlook.resolve(log, dfs)                                   # the days have now passed
    assert not log2["pending"] and log2["scored"]["5"]["n"] > 0
    live = outlook.live_summary(log2)["5"]
    assert 0 < live["brier"] < 0.4 and live["bins"]


def test_run_writes_the_file(tmp_path):
    out = outlook.run(mk(n_stocks=20, n=1400, seed=6), str(tmp_path), str(tmp_path / "d" / "log.json"), mins=(500, 500))
    assert out and os.path.exists(tmp_path / "outlook.json") and os.path.exists(tmp_path / "d" / "log.json")
    j = json.load(open(tmp_path / "outlook.json", encoding="utf-8"))
    assert j["bar_date"] and j["stocks"] and j["features"]["ret5"]


def test_a_lucky_looking_market_line_is_not_called_an_edge():
    # seed 2's equal-weight index scores AUC 0.65 over 20 sessions by luck: few independent blocks, so no edge is claimed
    out = outlook.build(mk(n_stocks=30, n=1500, seed=2), horizons=(20,), mins=(2000, 1000))
    assert out["market"]["20"]["verdict"] == "no_edge" and out["market"]["20"]["auc"] > 0.6
    assert out["model"]["20"]["verdict"] == "no_edge"
