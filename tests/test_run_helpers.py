import datetime as dt
import json
import os
import sys
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import run  # noqa: E402
from engine import data  # noqa: E402

NOW = dt.datetime(2026, 12, 10, 8, 0, tzinfo=dt.timezone.utc)   # 10:00 in Cairo, a Thursday session


# ---------- monthly paper record ----------
def test_mom_paper_opens_a_month_then_closes_it_with_costs():
    state = {}
    quotes = {"AAA.CA": {"price": 10.0}, "BBB.CA": {"price": 20.0}}
    mom = {"market_ok": True, "picks": [{"symbol": "AAA.CA"}, {"symbol": "BBB.CA"}]}
    out = run.mom_paper(state, mom, quotes, {}, NOW, "open")
    cur = state["mom_paper"]["months"][-1]
    assert cur["month"] == "2026-12" and [p["entry"] for p in cur["picks"]] == [10.0, 20.0] and not cur["cash"]
    assert out["open_ret_pct"] == 0.0
    # same month again: nothing new opens
    run.mom_paper(state, mom, quotes, {}, NOW, "open")
    assert len(state["mom_paper"]["months"]) == 1
    # next month: the old picks close at the new prices, minus round-trip costs, and equity compounds
    nxt = NOW + dt.timedelta(days=31)
    q2 = {"AAA.CA": {"price": 11.0}, "BBB.CA": {"price": 22.0}}
    run.mom_paper(state, mom, q2, {}, nxt, "open")
    old = state["mom_paper"]["months"][0]
    assert old["closed"] and 9.0 < old["ret_pct"] < 10.0          # +10% gross minus costs
    assert state["mom_paper"]["equity"] == round(100 * (1 + old["ret_pct"] / 100), 2)
    assert len(state["mom_paper"]["months"]) == 2


def test_mom_paper_stays_in_cash_when_market_is_not_ok_or_outside_open():
    state = {}
    run.mom_paper(state, {"market_ok": False, "picks": [{"symbol": "A.CA"}]}, {"A.CA": {"price": 1}}, {}, NOW, "open")
    assert state["mom_paper"]["months"][-1]["cash"] is True
    state2 = {}
    run.mom_paper(state2, {"market_ok": True, "picks": [{"symbol": "A.CA"}]}, {"A.CA": {"price": 1}}, {}, NOW, "closed")
    assert state2["mom_paper"]["months"] == []


def test_mom_paper_falls_back_to_last_close():
    df = data.synthetic("A.CA", n=80)
    state = {}
    run.mom_paper(state, {"market_ok": True, "picks": [{"symbol": "A.CA"}]}, {}, {"A.CA": df}, NOW, "open")
    assert state["mom_paper"]["months"][-1]["picks"][0]["entry"] == pytest.approx(float(df["close"].iloc[-1]))


# ---------- strong alerts / brief alerts ----------
def _w(**kw):
    w = {"symbol": "HRHO.CA", "beats_pct": 95, "exp_ret": 2.0, "conf": 60, "entry_max": 20, "stop": 19, "target": 23,
         "committee": {"verdict": "ادخل"}}
    w.update(kw)
    return w


def test_strong_alerts_need_every_condition():
    final = {"date": "2026-12-10", "watchlist": [_w(), _w(symbol="X.CA", conf=40), _w(symbol="Y.CA", committee={"verdict": "راقب"})]}
    a = run.strong_alerts(final, {}, "closed")
    assert [x["symbol"] for x in a] == ["HRHO.CA"] and a[0]["id"] == "strong:2026-12-10:HRHO.CA" and "+2.00%" in a[0]["body"]
    assert run.strong_alerts(final, {}, "open") == [] and run.strong_alerts(final, {"gate_closed": True}, "closed") == []
    assert run.strong_alerts(None, {}, "closed") == []


def test_brief_alert_only_for_todays_report():
    b = {"date": "2026-12-10", "text": "\n**الخلاصة:** سوق هادي\nباقي"}
    a = run.brief_alert(b, "2026-12-10")
    assert a[0]["id"] == "brief:2026-12-10" and "الخلاصة: سوق هادي" in a[0]["body"] and "**" not in a[0]["body"]
    assert run.brief_alert(b, "2026-12-09") == [] and run.brief_alert(None, "x") == [] and run.brief_alert(b, None) == []


# ---------- data sanity ----------
def test_jump_warning_flags_unadjusted_split_only_when_recent():
    df = data.synthetic("J.CA", n=120, seed=1)
    assert run.jump_warning(df) == [] and run.jump_warning(None) == []
    d2 = df.copy()
    d2.iloc[-10:, :4] = d2.iloc[-10:, :4] * 0.4                    # a 60% one-day drop, ten bars ago
    w = run.jump_warning(d2)
    assert len(w) == 1 and str(d2.index[-10].date()) in w[0]
    assert run.jump_warning(d2.iloc[:-5], n=3) == []               # outside the window


def test_corp_actions_parsing_ignores_garbage():
    out = run._corp_actions(["ADIB.CA 2025-05-26 x1/2", "COSG.CA 2025-08-31 x5/1", "bad", "Z.CA 2025-01-01 x1/0", "Q.CA d xa/b"])
    assert out == {"ADIB.CA": [{"date": "2025-05-26", "ratio": 0.5}], "COSG.CA": [{"date": "2025-08-31", "ratio": 5.0}]}


def test_source_check_flags_only_real_disagreements_on_the_same_day():
    df = pd.DataFrame({"close": [10.0, 10.0], "open": [10, 10.0], "high": [10, 10.0], "low": [10, 10.0], "volume": [1, 1]},
                      index=pd.to_datetime(["2026-12-09", "2026-12-10"]))
    quotes = {"OK.CA": {"price": 10.1, "day": "2026-12-10"}, "BAD.CA": {"price": 8.0, "day": "2026-12-10"},
              "OLD.CA": {"price": 5.0, "day": "2026-12-09"}, "ZERO.CA": {"price": 0, "day": "2026-12-10"},
              "TXT.CA": {"price": "x", "day": "2026-12-10"}, "NODF.CA": {"price": 1, "day": "2026-12-10"}}
    dfs = {s: df for s in ("OK.CA", "BAD.CA", "OLD.CA", "ZERO.CA", "TXT.CA")}
    r = run.source_check(dfs, quotes)
    assert r["compared"] == 2 and [m["symbol"] for m in r["mismatch"]] == ["BAD.CA"] and r["mismatch"][0]["diff_pct"] == 25.0


# ---------- peers ----------
def test_add_peers_needs_enough_profitable_peers():
    prof = {f"S{i}.CA": {"industry": "Banks", "price_earnings_ttm": pe, "pb": 1.0 + i} for i, pe in enumerate([5, 7, 9, 11, -3, 500])}
    prof["LONE.CA"] = {"industry": "Solo", "price_earnings_ttm": 8}
    cards = [{"symbol": "S0.CA"}, {"symbol": "LONE.CA"}]
    run.add_peers(cards, prof)
    assert cards[0]["peers"]["pe_med"] == 9 and cards[0]["peers"]["pe_n"] == 3   # 7, 9, 11 (loss and absurd P/E dropped)
    assert cards[1]["peers"]["pe_med"] is None and cards[1]["peers"]["pe_n"] == 0


# ---------- IO helpers ----------
def test_save_load_and_numpy_types(tmp_path):
    p = tmp_path / "x.json"
    run._save(str(p), {"a": np.int64(3), "b": np.bool_(True), "c": np.float64(1.5)})
    assert run._load(str(p)) == {"a": 3, "b": True, "c": 1.5}
    assert run._load(str(tmp_path / "missing.json")) is None
    with pytest.raises(TypeError):
        run._jsonable(object())


def test_strategy_validated_requires_exactly_true(tmp_path):
    assert run.strategy_validated(str(tmp_path)) is False
    for v, want in ((True, True), ("yes", False), (1, False)):
        (tmp_path / "backtest.json").write_text(json.dumps({"validated": v}))
        assert run.strategy_validated(str(tmp_path)) is want


def test_bootstrap_final_adopts_only_a_post_close_decision():
    prev = {"agents": {}, "watchlist": [{"symbol": "A.CA"}], "generated_at": "2026-12-10T15:00:00Z"}   # 17:00 Cairo: closed
    st = {}
    assert run._bootstrap_final(st, prev) == "2026-12-10" and st["final"]["watchlist"] == prev["watchlist"]
    assert run._bootstrap_final(st, prev) is None                                                   # already has one
    assert run._bootstrap_final({}, dict(prev, generated_at="2026-12-10T08:00:00Z")) is None        # made in session
    assert run._bootstrap_final({}, {"watchlist": []}) is None and run._bootstrap_final({}, None) is None


# ---------- phone push ----------
def test_push_alerts_sends_once_respects_time_and_stops_on_error(monkeypatch):
    sent_bodies = []

    def ok(req, timeout=0):
        sent_bodies.append(json.loads(req.data))
    monkeypatch.setattr("urllib.request.urlopen", ok)
    monkeypatch.setenv("NTFY_TOPIC", "t-test")
    state, errs = {}, []
    alerts = [{"id": "a", "type": "exit", "title": "T", "body": "B", "at": 0},
              {"id": "future", "type": "entry", "at": 9_999_999_999_999},
              {"id": "b", "type": "decision", "at": 0}]
    assert run.push_alerts(alerts, state, 1_000, errs) == 2
    assert [b["topic"] for b in sent_bodies] == ["t-test", "t-test"] and sent_bodies[0]["priority"] == 5
    assert state["pushed"] == ["a", "b"] and run.push_alerts(alerts, state, 1_000, errs) == 0   # never twice

    def down(req, timeout=0):
        raise urllib.error.URLError("offline")
    monkeypatch.setattr("urllib.request.urlopen", down)
    st2, errs2 = {}, []
    assert run.push_alerts([{"id": "x", "at": 0}, {"id": "y", "at": 0}], st2, 1, errs2) == 0
    assert len(errs2) == 1 and st2["pushed"] == []               # one failure stops the batch, nothing marked sent
    monkeypatch.delenv("NTFY_TOPIC")
    assert run.push_topic() == run.DEFAULT_NTFY_TOPIC
