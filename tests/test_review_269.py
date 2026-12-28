"""2.69.0, the line-by-line review: the live program does what was tested, and the owner's own trades are counted right."""
import datetime as dt
import re
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run
from engine import book, data, forecast, jumpcast, nextday, overfit, top10

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def _frames(n=60, days=160, seed=1):
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range("2026-01-04", periods=days)
    out = {}
    for i in range(n):
        c = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, days)))
        out[f"S{i}.CA"] = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e4 * (i + 1.0)}, index=ix)
    return out


def test_the_books_market_rule_is_the_one_it_was_tested_with():
    fr = _frames()
    fr["S3.CA"].iloc[100:, :4] *= 5                                              # a wild small stock the tested rule never looks at
    C = nextday._panel(fr, "close")
    V = nextday._panel(fr, "volume")
    pc = C.ffill().shift(1)                                                      # tools/lab_book.py, word for word
    elig = ((C * V).rolling(20, min_periods=10).mean().rank(axis=1, pct=True) >= book.LIQ) & (C >= 1)
    move = (C / pc - 1).where(elig.shift(1).fillna(False).astype(bool)).clip(-.25, .25).mean(axis=1).fillna(0)
    idx = (1 + move).cumprod()
    assert book.market(fr).equals(idx > idx.rolling(book.MA).mean())
    assert np.sign(book.market(fr, gap=True).iloc[-1]) == (1 if book.market(fr).iloc[-1] else -1)
    src = (ROOT / "run.py").read_text(encoding="utf-8")
    assert "book.market(fresh_all)" in src and "_bk.market(fresh_all)" in src and 'mk_b["on"]' not in src


def test_the_evening_models_rank_inside_the_whole_market(monkeypatch, tmp_path):
    full = _frames(12, 80)
    day, before = (str(full["S0.CA"].index[i].date()) for i in (-1, -2))
    cached = {"S0.CA": full["S0.CA"].iloc[:-1], "S1.CA": full["S1.CA"].iloc[:-5]}   # one only lacks tonight, one is old
    asked, near = {}, float(cached["S0.CA"]["close"].iloc[-1]) * 1.05     # 2.79.2: a price that fits its history
    monkeypatch.setattr(data, "_cache_load", lambda d, s, **k: cached.get(s))
    monkeypatch.setattr(data, "fetch_universe", lambda p, per, syms, **k: (asked.update(net=list(syms)) or {s: full[s].iloc[:-1] for s in syms}, None, "", ["n"]))
    monkeypatch.setattr(data, "tradingview_live", lambda syms, d: asked.update(tv=sorted(syms)) or {
        "S0.CA": {"open": near, "high": near, "low": near, "close": near, "volume": 5.0}})
    out, notes = data.rest_of_market(["S0.CA", "S1.CA", "S2.CA"], day, before, str(tmp_path))
    assert asked["net"] == ["S1.CA", "S2.CA"] and asked["tv"] == ["S0.CA", "S1.CA", "S2.CA"] and notes == ["n"]
    assert str(out["S0.CA"].index[-1].date()) == day and out["S0.CA"]["close"].iloc[-1] == near
    assert run.session_before(full, day) == before and run.session_before({}, day) == "9999"
    # the list shows only the followed stocks, but each one's place comes from everybody
    seen = {}

    class M:
        def predict_proba(self, X):
            seen["liq"] = X["liq"].to_dict()
            return np.column_stack([1 - X["liq"], X["liq"]])
    fr = _frames(40, 120)
    d = str(fr["S0.CA"].index[-1].date())
    few = [f"S{i}.CA" for i in range(20, 26)]
    got = jumpcast.today(M(), fr, {}, d, only=few)
    assert {x["s"] for x in got} <= set(few) and set(seen["liq"]) == set(few)
    val = pd.Series({s: (f["close"] * f["volume"]).iloc[-20:].mean() for s, f in fr.items()}).rank(pct=True)
    assert seen["liq"] == pytest.approx({s: val[s] for s in few})                # ranked among the 40, not among the six


def test_a_month_in_cash_pays_no_fees():
    utc = dt.timezone.utc
    st = {"mom_paper": {"months": [{"month": "2026-12", "date": "2026-12-10", "picks": [], "cash": True}], "equity": 100.0}}
    run.mom_paper(st, {"picks": [], "market_ok": False}, {}, {}, dt.datetime(2027, 1, 3, 9, 0, tzinfo=utc), "open")
    assert st["mom_paper"]["equity"] == 100.0 and st["mom_paper"]["months"][0]["ret_pct"] == 0


def test_dividends_and_splits_survive_a_missed_download():
    kept = run._keep_feed({"A.CA": [("2026-12-20", 1.0)]}, {"A.CA": [["2026-12-01", 9.0]], "B.CA": [["2026-11-01", 2.0], ["2024-01-01", 5.0]]}, "2025-12-01")
    assert kept == {"A.CA": [["2026-12-20", 1.0]], "B.CA": [["2026-11-01", 2.0]]}
    acts = run._corp_actions(["A.CA 2026-12-20 x1/2"], {"A.CA": [["2026-12-21", 0.5]], "B.CA": [["2027-01-05", 0.25]], "C.CA": [["2027-01-05", 0.98]]})
    assert acts == {"A.CA": [{"date": "2026-12-20", "ratio": 0.5}], "B.CA": [{"date": "2027-01-05", "ratio": 0.25}]}   # once; a rights issue is left alone


def test_the_ordinary_stock_of_the_ten_is_from_the_studys_own_pool():
    fr = _frames(30, 60)
    ix = fr["S0.CA"].index
    for i in range(6):                                                           # the least traded six jump 40% after the entry
        fr[f"S{i}.CA"].iloc[-3:, :4] *= 1.4
    d = str(ix[-6].date())
    ten = [{"s": f"S{i}.CA", "place": i - 19, "lo": -9, "hi": 9, "t50": 1, "t70": 1} for i in range(20, 30)]
    st = top10.judge({"days": [{"date": d, "on": True, "ten": ten}]}, fr)
    r = st["days"][0]
    val = pd.Series({s: (f["close"] * f["volume"]).iloc[-25:-5].mean() for s, f in fr.items()}).rank(pct=True)
    net = {s: (f["close"].iloc[-1] / f[["high", "low", "close"]].iloc[-5].mean() - 1) * 100 - top10.FEE for s, f in fr.items()}
    want = np.mean([net[s] for s in val.index[val >= 0.3]])
    assert r["done"] and r["mkt"] == pytest.approx(want, abs=0.02) and abs(np.mean(list(net.values())) - want) > 5


def test_a_year_teaches_the_next_only_what_was_known_by_then():
    ix = pd.MultiIndex.from_product([pd.bdate_range("2024-12-01", "2024-12-31"), ["A"]], names=["date", "sym"])
    p = pd.DataFrame({"x": 1.0}, index=ix)
    cut = forecast._until(p, {2024: np.datetime64("2024-12-20")})
    assert cut.index.get_level_values("date").max() == pd.Timestamp("2024-12-20")
    assert overfit.CBE_DEPOSIT[-1] == ("2026-11", 20.0) and dict(overfit.CBE_DEPOSIT)["2026-02"] == 19.0


def _node(js):
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_an_open_trade_counts_its_dividend_and_starts_the_day_it_was_bought():
    a, b = HTML.index("const DIV_TAX=0.05;"), HTML.index("/* 2.68.0: cash dividends on the stock itself")
    c, d = HTML.index("function openEGP("), HTML.index("/* a bonus issue or split happened while you held")
    js = ("const DATA={dividends:{'A.CA':[['2026-12-21',4]]}},cairoDay=()=>'2026-12-25',orderCost=v=>0,netAt=(q,b,s)=>q*(s-b);" + HTML[a:b] + HTML[c:d]
          + "const t=o=>({sym:'A',q:100,buy:50,...o});console.log(JSON.stringify(["
            "openEGP(t({start:'2026-12-14',date:'2026-12-13'}),46),openEGP(t({start:'2026-12-21',date:'2026-12-20'}),46),"
            "openEGP(t({start:'2026-12-14'}),46,'2026-12-20'),fillEGP(t({start:'2026-12-14',sell:46,sold:'2026-12-22'})),fillEGP(t({start:'2026-12-14',sell:46,sold:'2026-12-20'}))]))")
    assert _node(js) == [-20, -400, -400, -20, -400]                             # held over it; bought on the ex-day; before it; sold after; sold before
    for t in ("reduce((a,x)=>a+openEGP(x,pxo(x)),0)", "from=x.start||x.date", "openEGP(x,px):null"):
        assert t in HTML, t


def test_the_last_day_reminder_comes_before_the_close_in_ramadan_too():
    a, b = HTML.index("function closeHM(ds)"), HTML.index("const closeTxt=")
    c, d = HTML.index("function dueMs(ds)"), HTML.index("const localT=ms=>")
    js = ("const DATA={calendar:{ramadan:[['2027-02-08','2027-03-09']]}},cairoMs=(d,h,m)=>(h*60+m)*6e4;" + HTML[a:b] + HTML[c:d]
          + "console.log(JSON.stringify(['2026-12-28','2027-02-10'].map(x=>dueMs(x)/6e4)))")
    assert _node(js) == [14 * 60, 13 * 60] and "cairoMs(due,14,0)" not in HTML


def test_every_idea_in_the_log_says_accepted_or_rejected():
    L = json.loads((ROOT / "docs" / "research_log.json").read_text(encoding="utf-8"))
    assert all(type(x.get("ok")) is not bool for x in L)                         # true/false were drawn as «no data»


def test_the_research_jobs_own_test_file_needs_nothing_extra():
    # research.yml runs tests/test_engine.py with the program's packages only: a pytest import at the top stopped the nightly study
    top = [x for x in (ROOT / "tests" / "test_engine.py").read_text(encoding="utf-8").splitlines() if x.startswith(("import ", "from "))]
    assert not [x for x in top if re.search(r"\bpytest\b", x.split("#")[0])]
    from engine import events
    assert events.warnings(dt.date(2027, 1, 20)) and not events.warnings(dt.date(2027, 2, 20))      # the 2027 rate meetings are known
