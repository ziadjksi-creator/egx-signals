"""2.38.0: توقع بكرة ranks "beat the market" by the next-day trees' scores, calibrated year by year."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import nextday as N  # noqa: E402


def _frames(n=30, start="2017-01-01", end="2021-06-30"):
    rng = np.random.default_rng(5)
    idx = pd.bdate_range(start, end)
    out = {}
    for k in range(n):
        c = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx))))
        out[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                                        "volume": rng.integers(100_000, 1_000_000, len(idx)).astype(float)}, index=idx)
    return out


def test_tree_scores_that_know_tomorrow_rank_and_calibrate():
    fr = _frames()
    X = N.features(fr)
    X = X[X["nxt"].notna()]
    rng = np.random.default_rng(1)
    s1 = (X["nxt"] - X["mkt_nxt"]) + rng.normal(0, 0.02, len(X))   # a score that partly knows tomorrow
    model, rep = N.add_tree({"feats": [], "beat": {"w": [0.0], "cal": None}}, {"targets": {"beat": {"ic_mean": 0.0}}}, X, s1)
    m = rep["targets"]["beat"]
    assert rep["beat_source"] == "trees" and rep["targets"]["beat_logit"] == {"ic_mean": 0.0}
    assert m["ic_mean"] > 0.2 and m["top_hit_pct"] > m["base_pct"] + 10
    assert model["beat_tree"]["cal"]["x"] and m["first_year"] >= 2019
    said = [r["said_pct"] for r in m["reliability"]]
    real = [r["real_pct"] for r in m["reliability"]]
    assert abs(np.mean(said) - np.mean(real)) < 5


def test_today_uses_tonights_tree_scores():
    fr = _frames()
    X = N.features(fr)
    nm, nrep = N.study(fr, X=X)
    last = X.index.get_level_values("date").max()
    T = X.xs(last, level="date")
    tree = {s: float(i) for i, s in enumerate(T.index)}            # the last symbol is the trees' best
    nm["beat_tree"] = {"cal": {"x": [0.0, 1.0], "y": [0.2, 0.8]}}
    out = N.today(nm, fr, nrep, X=X, tree=tree)
    assert out[0]["s"] == T.index[-1] and out[0]["beat"] == 80.0 and out[-1]["s"] == T.index[0]
    plain = N.today({k: v for k, v in nm.items() if k != "beat_tree"}, fr, nrep, X=X, tree=tree)
    assert [x["beat"] for x in plain] != [x["beat"] for x in out]
