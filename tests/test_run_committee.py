import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run  # noqa: E402
from engine import data  # noqa: E402

GOOD_PROFILE = {"net_income": 5, "price_earnings_ttm": 10, "return_on_equity": 20, "debt_to_equity": 0.5,
                "rev_growth": 5, "ni_growth": 5}


def _card(**kw):
    c = {"symbol": "A.CA", "beats_pct": 80, "exp_ret": 1.5, "profile": dict(GOOD_PROFILE), "risk_pct": 3, "adv": 5e6, "warn": []}
    c.update(kw)
    return c


def _votes(c, gate=False):
    r = run.committee(c, gate)
    return {v["who"]: v["vote"] for v in r["votes"]}, r["verdict"]


def test_committee_enters_only_when_nobody_vetoes_and_two_agree():
    v, verdict = _votes(_card())
    assert v == {"spec": "ok", "fund": "ok", "risk": "ok"} and verdict == "ادخل"


def test_committee_each_veto_blocks_entry():
    for kw, gate in ((dict(warn=["نتائج أعمال بعد يومين"]), False), (dict(warn=["قفزة غير طبيعية في السعر"]), False), ({}, True)):
        v, verdict = _votes(_card(**kw), gate)
        assert v["risk"] == "no" and verdict == "ابعد"
    v, verdict = _votes(_card(profile={"net_income": -1}))
    assert v["fund"] == "no" and verdict == "ابعد"                       # a loss-making company is a veto


def test_committee_watches_when_support_is_thin():
    v, verdict = _votes(_card(beats_pct=10, exp_ret=0.1, profile={}))
    assert v["spec"] == "caution" and v["fund"] == "caution" and verdict == "راقب"
    c = _card(warn=["اجتماع البنك المركزي", "توزيع أرباح قريب"], risk_pct=8, adv=1e6)
    r = run.committee(c, False)
    why = [x for x in r["votes"] if x["who"] == "risk"][0]["why"]
    assert r["votes"][2]["vote"] == "caution" and all(t in why for t in ("البنك المركزي", "توزيع", "8.0%", "السيولة"))


def test_committee_spec_middle_band_and_fund_vs_sector():
    v, _ = _votes(_card(beats_pct=40, exp_ret=0.6))
    assert v["spec"] == "ok"
    v, _ = _votes(_card(beats_pct=40, exp_ret=0.2))
    assert v["spec"] == "caution"
    r = run.committee(_card(peers={"pe_med": 8}), False)             # P/E 10 vs sector 8: one check fails, still two thirds good
    assert [x for x in r["votes"] if x["who"] == "fund"][0]["vote"] == "ok"


def test_decision_alert_rings_once_per_change_and_expires():
    now = dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.timezone.utc)
    final = {"date": "2026-12-10", "watchlist": [{"symbol": "A.CA", "committee": {"verdict": "ادخل"}}]}
    st = {}
    assert run.decision_alert(st, final, now) == []                          # first ever run: remember, don't ring
    a = run.decision_alert(st, {"date": "2026-12-10", "watchlist": []}, now + dt.timedelta(minutes=15))
    assert a and "مفيش صفقات" in a[0]["body"]
    same = run.decision_alert(st, {"date": "2026-12-10", "watchlist": []}, now + dt.timedelta(hours=1))
    assert same[0]["id"] == a[0]["id"]                                       # stable id: a phone rings once
    assert run.decision_alert(st, {"date": "2026-12-10", "watchlist": []}, now + dt.timedelta(hours=8)) == []
    b = run.decision_alert(st, final, now + dt.timedelta(hours=9))
    assert "A (ادخل)" in b[0]["body"] and b[0]["id"] != a[0]["id"]


def test_shady_tick_records_movers_breadth_and_keeps_today_only(tmp_path):
    now = dt.datetime(2026, 12, 10, 8, 0, tzinfo=dt.timezone.utc)
    quotes = {"UP.CA": {"change_pct": 5.0}, "DN.CA": {"change_pct": -3.0}, "NA.CA": {"change_pct": None}}
    alerts = [{"id": "x", "title": "تنبيه"}]
    run.shady_tick(str(tmp_path), now, "open", {"market": {"breadth50": 60}}, {}, quotes, alerts)
    run.shady_tick(str(tmp_path), now + dt.timedelta(minutes=15), "open", {"market": {"breadth50": 62.5}}, {}, quotes, alerts)
    live = json.load(open(tmp_path / "shady_live.json", encoding="utf-8"))
    t0, t1 = live["ticks"]
    assert "UP أكتر سهم طالع (+5.0%)" in t0["text"] and "DN أكتر نازل (-3.0%)" in t0["text"] and "تنبيه جديد: تنبيه" in t0["text"]
    assert "(+2.5 من آخر مرة)" in t1["text"] and "تنبيه جديد" not in t1["text"]    # same alert is not "new" twice
    run.shady_tick(str(tmp_path), now + dt.timedelta(days=1), "closed", {"market": {}}, {"summary_ar": "قرار"}, {}, [])
    live = json.load(open(tmp_path / "shady_live.json", encoding="utf-8"))
    assert len(live["ticks"]) == 1 and live["ticks"][0]["kind"] == "decide" and live["ticks"][0]["text"] == "قرار"
    for _ in range(70):
        run.shady_tick(str(tmp_path), now + dt.timedelta(days=1), "open", {}, {}, {}, [])
    assert len(json.load(open(tmp_path / "shady_live.json", encoding="utf-8"))["ticks"]) == 60


def test_add_insight_and_score_cards_without_a_model():
    dfs = {s: data.synthetic(s, n=300, seed=i) for i, s in enumerate(("A.CA", "B.CA", "C.CA"))}
    cards = [{"symbol": "A.CA"}, {"symbol": "B.CA", "profile": GOOD_PROFILE}]
    kb = {"stock_track": {"A.CA": {"n": 30, "wins": 18, "years": 8}}, "stock_track_all": {"win_pct": 50}}
    run.score_cards(cards, dfs, kb, today=dt.date(2026, 12, 10), gate_closed=False, profiles={})
    a, b = cards
    assert set(a["insight"]["parts"]) == {"history", "liquidity", "clean", "fundamentals", "signals"}
    assert a["insight"]["raw_win"] == 60.0 and a["insight"]["parts"]["signals"] == 20
    assert b["insight"]["parts"]["fundamentals"] == 12 and a["insight"]["parts"]["fundamentals"] == 0 and "committee" in a and "committee" in b
    assert a["peers"]["pe_med"] is None and isinstance(a["warn"], list)


def test_score_cards_live_path_applies_judgement_adjustments():
    import numpy as np

    from engine import confidence as cf
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, len(cf.KEYS)))
    y = (rng.random(3000) < 1 / (1 + np.exp(-0.8 * X[:, 0]))).astype(float)
    model = cf.fit(X, y)
    p = cf.predict(model, X)
    model["calibration"] = cf.calibration(p, y, y - 0.5)
    model["score_q"] = [float(v) for v in np.quantile(p, np.linspace(0, 1, 11))]
    model["hold"] = cf.hold_table({"X": X, "y": y, "held": np.full(len(y), 4)})
    dfs = {s: data.synthetic(s, n=400, seed=i) for i, s in enumerate(("A.CA", "B.CA", "C.CA", "D.CA"))}
    kb = {"confidence": model, "live_selection": {}, "stock_track": {}, "stock_track_all": {}}

    def cards():
        return [{"symbol": "A.CA", "gain_pct": 6, "risk_pct": 3, "warn": []},
                {"symbol": "B.CA", "gain_pct": 6, "risk_pct": 3, "warn": ["نتائج أعمال بعد 3 أيام"]},
                {"symbol": "C.CA", "gain_pct": 6, "risk_pct": 3, "warn": []}]
    plain = cards()
    run.score_cards(plain, dfs, kb, gate_closed=False, profiles={})
    news_map = {"A.CA": {"score": 0.5, "summary": "x"}, "C.CA": {"score": -2.0, "summary": "y"}}
    adj = cards()
    run.score_cards(adj, dfs, kb, news_map=news_map, gate_closed=False, profiles={})
    a0, b0, c0 = plain
    a1, b1, c1 = adj
    for c in plain:
        assert 1 <= c["conf"] <= 99 and c["conf_base"] == c["conf"] + (5 if c is b0 else 0) and c["committee"]["verdict"]
    assert b0["conf_notes"] == ["-5 نتائج أعمال قريبة"]
    assert a1["conf"] == a0["conf"] + 4 and "+4 الأخبار" in a1["conf_notes"] and a1["news"]["score"] == 0.5
    assert c1["conf"] == max(1, c0["conf"] - 8) and "-8 الأخبار" in c1["conf_notes"]    # a score of -2 is clamped to -1
    assert set(a0) >= {"conf", "beats_pct", "exp_ret", "hold", "why_up", "why_down", "insight", "peers"}


def test_real_cost_numbers_change_what_is_shown_not_what_is_decided():
    # same setup, before 0.83.0 (one number) and after (real-cost number shown, reference number decides)
    old = _card(exp_ret=0.9)
    new = _card(exp_ret=0.63, exp_ret_ref=0.9)
    assert _votes(old) == _votes(new)                                   # the vote reads the reference average
    spec = next(v for v in run.committee(new, False)["votes"] if v["who"] == "spec")
    assert "+0.63%" in spec["why"] and "ثاندر" in spec["why"]         # the text shows the real-cost one
    w = {"symbol": "HRHO.CA", "beats_pct": 92, "exp_ret": 1.3, "exp_ret_ref": 1.57, "conf": 49, "conf_rank": 53,
         "committee": {"verdict": "ادخل"}, "entry_max": 1, "stop": 1, "target": 1}
    a = run.strong_alerts({"date": "2026-12-11", "watchlist": [w]}, {}, "closed")
    assert len(a) == 1 and "+1.30%" in a[0]["body"]                     # fires as before, says the real number
