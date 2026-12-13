import numpy as np
import pandas as pd

from engine import jumpcast as jc


def _frames(n_st=30, n=700, seed=4, plant=True):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    out = {}
    for k in range(n_st):
        r = rng.normal(0.0003, 0.02, n)
        v = rng.lognormal(12, 0.3, n)
        if plant:   # a volume burst is followed by a 6% jump half of the time
            for d in rng.choice(np.arange(30, n - 2), 25, replace=False):
                v[d] *= 4
                if rng.random() < 0.5:
                    r[d + 1] = 0.06
        c = 10 * np.exp(np.cumsum(r))
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
        out[f"S{k}.CA"] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.003, "low": np.minimum(o, c) * 0.997,
                                        "close": c, "volume": v}, index=idx)
    return out, idx


def test_features_never_use_tomorrow():
    fr, idx = _frames(n_st=6, n=300, plant=False)
    a = jc.features(fr)
    fr2 = {s: f.copy() for s, f in fr.items()}
    for f in fr2.values():
        f.iloc[250:, :4] *= 1.4
    b = jc.features(fr2)
    cut = idx[249]
    A = a[a.index.get_level_values("date") <= cut][jc.FEATS]
    B = b[b.index.get_level_values("date") <= cut][jc.FEATS]
    pd.testing.assert_frame_equal(A, B)


def test_planted_signal_is_learned_and_calibrated():
    fr, idx = _frames()
    m, rep = jc.study(fr, idx[420])
    assert rep["auc"] > 0.6 and rep["top"]["lift"] > 2
    assert rep["calibration"][-1]["hit_pct"] > rep["base_rate_pct"]
    picks = jc.today(m, fr, rep, str(idx[-1].date()))
    assert len(picks) == jc.TOP and all(x["chance_pct"] is not None for x in picks)


def test_log_judges_next_session_only():
    fr, idx = _frames(n_st=3, n=60, plant=False)
    d0 = str(idx[-1].date())
    st = jc.log({}, d0, [{"s": "S0.CA", "chance_pct": 20}], fr)
    assert not st["days"][0].get("done") and st["live"]["days"] == 0
    d1 = str(idx[-2].date())
    st = jc.log({}, d1, [{"s": "S0.CA", "chance_pct": 20}], fr)
    assert st["days"][0]["done"] and st["live"]["picks"] == 1


def test_tonight_says_which_list_is_judged_after_a_retrain():
    st = {"days": [{"date": "2026-12-10", "picks": [{"s": "A.CA", "chance_pct": None}, {"s": "B.CA", "chance_pct": None}]}]}
    same = jc.tonight(st, "2026-12-10", [{"s": "B.CA"}, {"s": "A.CA"}])
    assert "booked" not in same                       # same stocks, other order: nothing to explain
    new = jc.tonight(st, "2026-12-10", [{"s": "C.CA"}, {"s": "A.CA"}])
    assert new["booked"] == ["A.CA", "B.CA"] and new["picks"][0]["s"] == "C.CA"
    assert "booked" not in jc.tonight(st, "2026-12-13", [{"s": "C.CA"}])   # a new day has no booked list yet
    # the booked record itself is never rewritten by a later list of the same day
    fr, idx = _frames(n_st=3, n=40, plant=False)
    st2 = jc.log({}, str(idx[-2].date()), [{"s": "S0.CA", "chance_pct": 10}], fr)
    st2 = jc.log(st2, str(idx[-2].date()), [{"s": "S1.CA", "chance_pct": 30}], fr)
    assert [x["s"] for x in st2["days"][0]["picks"]] == ["S0.CA"]


def test_a_void_day_is_kept_but_never_judged_and_can_be_booked_again():
    fr, idx = _frames(n_st=3, n=40, plant=False)
    d = str(idx[-2].date())
    st = {"days": [{"date": d, "picks": [{"s": "S0.CA", "chance_pct": None}], "void": "test model"}]}
    st = jc.log(st, d, [{"s": "S1.CA", "chance_pct": 12}], fr)
    assert len(st["days"]) == 2 and st["days"][0]["void"] and not st["days"][0].get("done")   # kept, not judged
    assert st["days"][1]["done"] and st["live"]["days"] == 1 and st["live"]["picks"] == 1     # only the real list counts
    assert "booked" not in jc.tonight(st, d, [{"s": "S1.CA"}])
