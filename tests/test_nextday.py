import json

import numpy as np
import pandas as pd

from engine import nextday as nd


def _frames(n_st=40, n=1300, seed=3, plant=True):
    """Random walks; with plant=True a stock that fell hard today tends to beat the others tomorrow."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2017-01-02", periods=n)
    R = rng.normal(0.0002, 0.02, (n, n_st))
    if plant:
        for t in range(1, n):
            R[t] += -0.15 * (R[t - 1] - R[t - 1].mean())
    out = {}
    for k in range(n_st):
        c = 10 * np.exp(np.cumsum(R[:, k]))
        o = np.r_[c[0], c[:-1]]
        v = rng.lognormal(12, 0.3, n)
        out[f"S{k}.CA"] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004, "low": np.minimum(o, c) * 0.996,
                                        "close": c, "volume": v}, index=idx)
    return out, idx


def test_features_never_use_tomorrow():
    fr, idx = _frames(n_st=8, n=400, plant=False)
    a = nd.features(fr)
    fr2 = {s: f.copy() for s, f in fr.items()}
    for f in fr2.values():
        f.iloc[300:, :4] *= 1.5
    b = nd.features(fr2)
    cut = idx[299]
    cols = nd.FEATS + nd.MKT_FEATS
    A = a[a.index.get_level_values("date") <= cut][cols]
    B = b[b.index.get_level_values("date") <= cut][cols]
    pd.testing.assert_frame_equal(A, B)


def test_isotonic_is_monotone_and_honest():
    rng = np.random.default_rng(1)
    p = rng.random(5000)
    y = (rng.random(5000) < 0.3 + 0.2 * p).astype(float)
    cal = nd.fit_isotonic(p, y)
    assert all(b >= a for a, b in zip(cal["y"], cal["y"][1:]))
    q = nd.calibrate(p, cal)
    assert abs(q.mean() - y.mean()) < 0.02


def test_planted_edge_found_out_of_sample_and_noise_finds_none():
    fr, _ = _frames()
    m, rep = nd.study(fr, first_year=2019)
    b = rep["targets"]["beat"]
    assert b["ic_mean"] > 0.05 and b["top_hit_pct"] > b["base_pct"] + 3
    json.dumps(m)   # the model is plain numbers: stored as JSON, never pickled
    fr0, _ = _frames(plant=False, seed=9)
    _, rep0 = nd.study(fr0, first_year=2019)
    b0 = rep0["targets"]["beat"]
    assert abs(b0["ic_mean"]) < 0.02 and abs(b0["top_hit_pct"] - b0["base_pct"]) < 4


def test_tonight_and_forward_record():
    fr, idx = _frames(n_st=20, n=900)
    m, rep = nd.study(fr, first_year=2019)
    day = str(idx[-2].date())
    cut = {s: f.iloc[:-1] for s, f in fr.items()}
    preds = nd.today(m, cut, rep, day)
    assert preds and all(0 <= x["beat"] <= 100 for x in preds) and preds[0]["rank"] == 1
    assert nd.today(m, cut, rep, "1999-01-01") == []          # a stale bar is never tonight's prediction
    st = nd.log({}, day, preds, cut)
    assert st["live"]["days"] == 0                             # tomorrow hasn't closed yet
    st = nd.log(st, day, preds, fr)
    assert st["live"]["days"] == 1 and st["live"]["top_picks"] == nd.TOP
    st2 = nd.log(json.loads(json.dumps(st)), day, preds, fr)   # booked once, judged once
    assert st2["live"]["days"] == 1 and len(st2["days"]) == 1


def test_price_limit_tier_and_locks():
    idx = pd.bdate_range("2020-01-01", periods=200)
    r = np.tile([0.04, -0.04], 100)          # a stock that never moves more than 4% sits in the 5% band
    r[150] = 0.05                             # closes locked at +5%
    r[160] = 0.03                             # ordinary day
    c = pd.Series(10 * np.cumprod(1 + r), index=idx)
    C = pd.DataFrame({"A": c})
    H = C * 1.0
    H.iloc[170, 0] = C.iloc[169, 0] * 1.05    # touched +5% intraday ...
    C.iloc[170, 0] = C.iloc[169, 0] * 1.01    # ... and closed only 1% up
    lim, tier = nd._limits(C, H)
    assert tier["A"].iloc[150] == 0.05
    assert lim["lim_up"]["A"].iloc[150] == 1 and lim["lim_up"]["A"].iloc[160] == 0
    assert lim["lim_fail"]["A"].iloc[170] == 1 and abs(lim["lim_pos"]["A"].iloc[160] - 0.6) < 1e-9


def test_every_prediction_carries_its_error_range():
    fr, idx = _frames(n_st=20, n=900)
    m, rep = nd.study(fr, first_year=2019)
    rel = rep["targets"]["beat"]["reliability"]
    assert all(r["lo_pct"] <= r["real_pct"] <= r["hi_pct"] for r in rel if r["lo_pct"] is not None)
    preds = nd.today(m, fr, rep)
    assert preds and all(x["lo"] <= x["hi"] for x in preds if "lo" in x) and sum("lo" in x for x in preds) >= len(preds) // 2
