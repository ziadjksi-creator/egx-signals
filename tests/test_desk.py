import json

import pandas as pd

from engine import desk


def _snaps(n=12):
    return {f"S{i}.CA": {"c": 10.0, "adv": 1e6 * (n - i), "ch5": 1, "ch20": 2, "ch60": 3, "rsi": 50, "hi52": 12,
                         "fund": {"value": [2, 1, []]}} for i in range(n)}


def test_gate_keeps_pool_stocks_caps_weights_and_drops_junk():
    P = ["AAA.CA", "BBB.CA", "CCC.CA", "DDD.CA"]
    g = desk.gate({"picks": [{"s": "aaa", "w": 0.9, "p": 0.7}, {"s": "ZZZ", "w": 1}, {"s": "AAA"},
                             {"s": "BBB.CA", "w": 0.1, "p": 3}, "junk", {"s": "CCC", "w": 0}, {"s": "DDD", "w": 1}]}, P)
    assert [x["s"] for x in g] == ["AAA.CA", "BBB.CA", "CCC.CA"]
    assert abs(sum(x["w"] for x in g) - 1) < 0.01 and max(x["w"] for x in g) <= desk.MAX_W + 1e-6
    assert g[1]["p"] is None   # an impossible probability is dropped, not trusted
    assert desk.gate({"picks": []}, P) == [] and desk.gate({}, P) == []


def test_desk_books_once_then_scores_against_the_pool(tmp_path):
    snaps = _snaps()
    idx = pd.bdate_range("2026-01-01", periods=30)
    days = [str(d.date()) for d in idx]
    closes = {s: pd.Series([10.0] * 30, index=idx) for s in snaps}
    closes["S0.CA"] = pd.Series([10.0 + 0.1 * i for i in range(30)], index=idx)   # the desk's pick rises
    calls = []

    def ask(text):
        calls.append(text)
        return json.dumps({"picks": [{"s": "S0", "w": 1, "p": 0.6, "why": "x"}], "view": "v"}), "gemini-test"
    p = tmp_path / "desk.json"
    st = desk.run(str(p), "KEY", days[2], snaps, {}, {}, closes, ["S1.CA"], ask=ask)
    st = desk.run(str(p), "KEY", days[2], snaps, {}, {}, closes, ["S1.CA"], ask=ask)
    assert len(calls) == 1 and len(st["days"]) == 1 and st["days"][0]["done"] is True
    e = st["days"][0]
    assert e["picks_excess"] > 0 and abs(e["system_excess"] + e["pool_ret"]) < 1e-6
    assert st["summary"]["picks"]["days"] == 1


def test_a_day_is_not_judged_before_its_holding_period_ends(tmp_path):
    snaps = _snaps()
    idx = pd.bdate_range("2026-01-01", periods=5)
    closes = {s: pd.Series([10.0] * 5, index=idx) for s in snaps}
    st = desk.run(str(tmp_path / "d.json"), "KEY", str(idx[1].date()), snaps, {}, {}, closes, [],
                  ask=lambda t: ('{"picks":[{"s":"S2","w":1}]}', "m"))
    assert st["days"][0].get("done") is not True and st["summary"]["pending"] == 1


def test_no_key_means_no_call_and_no_fake_day(tmp_path):
    st = desk.run(str(tmp_path / "d.json"), "", "2026-01-05", _snaps(), {}, {}, {}, [], ask=lambda t: 1 / 0)
    assert st["days"] == []
