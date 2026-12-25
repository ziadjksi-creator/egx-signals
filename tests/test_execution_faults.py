"""2.70.0: the two labs. Nader's: how an order should be placed and whether the price the tests assume is real.
Rashid's: which kinds of stocks the forecast's best ten do well or badly in."""
import json

import numpy as np
import pandas as pd

from engine import council, execution, faults, referee


def _market(n=40, t=1500, seed=1, slide=0.0):
    """Random walks. `slide`: every session starts high and ends low by this much, so waiting for the end is cheaper."""
    r = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-08", periods=t)
    out = {}
    for k in range(n):
        c = 50 * np.exp(np.cumsum(r.normal(0, 0.015, t)))
        pc = np.r_[c[0], c[:-1]]
        hi, lo = np.maximum(pc, c) * (1 + slide + abs(r.normal(0, 0.004, t))), np.minimum(pc, c) * (1 - abs(r.normal(0, 0.004, t)))
        out[f"S{k}.CA"] = pd.DataFrame({"open": pc, "high": hi, "low": lo, "close": c, "volume": 1e6}, index=idx)
    return out


def _score(F, seed=5, peek=0.0):
    C = pd.DataFrame({s: d["close"] for s, d in F.items()})
    S = pd.DataFrame(np.random.default_rng(seed).normal(0, 1, C.shape), C.index, C.columns)
    S = S + peek * (C.shift(-6) / C.shift(-1) - 1).fillna(0) * 30
    return S.iloc[300:].stack().rename_axis(["date", "sym"])


def _way(S, side, x):
    return next(w for w in S[side]["ways"] if w["x"] == x)


def test_a_limit_at_the_last_close_buys_on_the_days_it_falls():
    """Even in pure noise: such an order fills when the price drops through it and pays the close when it runs away."""
    F = _market()
    S = execution.study(F, _score(F))
    assert _way(S, "buy", 0.0)["seen"]["pct"] == 0 and _way(S, "buy", "close")["seen"]["pct"] > 0.1
    assert _way(S, "buy", 1.0)["sealed"]["pct"] < 0 and _way(S, "sell", -1.0)["sealed"]["pct"] < 0
    assert S["buy"]["best"] in ("close", -1.0, -2.0, -3.0) and S["sell"]["best"] in ("close", 1.0, 2.0, 3.0)
    f = [w["filled"] for w in S["buy"]["ways"] if w["x"] != "close"]
    assert f == sorted(f)                                                     # the higher the limit the more often it fills
    t = execution.sentence({"study": S})
    assert "في الشرا" in t and "إقفال امبارح" in t


def test_a_touch_is_not_a_fill():
    ref, lo, hi, cl = (np.array([[x]]) for x in (100.0, 100.0, 103.0, 102.0))
    W = execution._ways(ref, hi, lo, cl, 1)
    assert not W[("hit", 0.0)][0, 0] and W[0.0][0, 0] == 102.0
    W = execution._ways(ref, hi, np.array([[99.5]]), cl, 1)
    assert W[("hit", 0.0)][0, 0] and W[0.0][0, 0] == 100.0


def _q(p, hm, h, lo, prev=100.0, day="2026-12-27"):
    return {"S1.CA": {"price": p, "high": h, "low": lo, "prev_close": prev, "day": day, "at": f"{day}T{hm}+02:00"}}


def test_the_real_session_is_compared_with_the_assumed_price_and_its_prices_are_dropped():
    st, ten = {}, {"date": "2026-12-24", "ten": [{"s": "S1.CA"}]}
    path = [("10:15", 104.0), ("10:45", 103.0), ("11:15", 102.0), ("12:00", 101.0), ("13:00", 101.0), ("13:45", 100.5), ("14:15", 100.2), ("14:30", 100.0)]
    for hm, p in path:
        execution.track(st, ten, _q(p, hm, 104.5, 99.5))
    execution.track(st, ten, _q(999.0, "14:30", 999.0, 1.0))                  # the same look again is not counted twice
    assert st["today"]["s"]["S1.CA"]["n"] == len(path)
    execution.settle(st)
    d = st["days"][0]
    a = (104.5 + 99.5 + 100.0) / 3
    assert abs(d["avg"] - (np.mean([p for _, p in path]) / a - 1) * 100) < 0.01
    assert d["late"] < d["avg"] < d["first"] and abs(d["limit"] - (100 / a - 1) * 100) < 0.01
    assert "s" not in st["today"] and "price" not in json.dumps(st)           # only percentages are kept
    execution.track(st, ten, _q(100.0, "14:45", 104.5, 99.5))                 # a late run after the session was settled
    assert len(st["days"]) == 1 and st["live"]["days"] == 1 and "ok" not in st["live"]


def test_tests_that_are_too_kind_are_said_out_loud():
    st = {"days": [{"d": f"d{i}", "avg": 0.3 + 0.05 * (i % 3), "n": 10} for i in range(execution.ENOUGH)]}
    assert execution.live(st)["ok"] is False
    st = {"days": [{"d": f"d{i}", "avg": 0.02 * (-1) ** i, "n": 10} for i in range(execution.ENOUGH)]}
    assert execution.live(st)["ok"] is True


def test_the_map_of_the_forecast_knows_a_good_score_from_a_random_one():
    F = _market(seed=3)
    good, luck = faults.study(F, _score(F, peek=1.0)), faults.study(F, _score(F))
    assert good["all"]["seen"]["t"] > 5 and good["all"]["sealed"]["t"] > 5 and abs(luck["all"]["seen"]["t"]) < 3
    assert good["kinds"] and all(k["seen"]["pct"] > 0 for k in good["kinds"])
    assert "سبقوا السوق في" in faults.sentence(good) and faults.sentence(None) is None
    k = {x["k"]: x for x in luck["kinds"]}
    assert k["wild"]["seen"]["drop"] >= k["calm"]["seen"]["drop"]


def test_the_kinds_of_tonights_stocks():
    F = _market(n=12, seed=4)
    d = F["S0.CA"]
    d.iloc[-1, d.columns.get_indexer(["high", "low", "close"])] = d["close"].iloc[-6] * np.array([1.31, 1.29, 1.30])
    T = faults.tag(F, ["S0.CA", "S1.CA", "NOPE.CA"])
    assert "ran" in T["S0.CA"] and "NOPE.CA" not in T and set(T["S1.CA"]) <= set(faults.AR)


def test_the_labs_are_read_and_said_once_a_week(tmp_path):
    F = _market(seed=3)
    lab = {"execution": execution.study(F, _score(F)), "faults": faults.study(F, _score(F, peek=1.0))}
    (tmp_path / "teamlab.json").write_text(json.dumps(lab, ensure_ascii=False))
    st = {}
    L = council.read_labs(st, str(tmp_path), "2026-12-27", "2026-12-27T01:00:00+00:00")
    who = [m["from"] for m in st["team"]["room"]]
    assert who == [council.RASHID, council.NADER] and L["faults"]["good"] == L["faults"]["of"] and L["execution"]["buy"]["seen"] > 0
    council.read_labs(st, str(tmp_path), "2026-12-28", "2026-12-28T01:00:00+00:00")
    assert len(st["team"]["room"]) == 2
    assert council.lab_stats(st, "faults") and council.lab_stats(st, "execution")
    assert council.read_labs({}, str(tmp_path / "none"), "2026-12-27", "x")["said"] == {}


def test_the_labs_touch_no_rule_and_call_no_model():
    import ast
    for f in ("execution", "faults", "referee"):
        t = ast.parse(open(f"engine/{f}.py", encoding="utf-8").read())
        mods = {a.name for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names} | {
            (n.module or "") + ":" + a.name for n in ast.walk(t) if isinstance(n, ast.ImportFrom) for a in n.names}
        assert mods <= {"math", "numpy", "pandas", ":referee", ":costs", "shadia:content_key"}, (f, mods)
    assert referee.SEAL == "2024-01-01"                                       # moving it would open the sealed history by the back door
