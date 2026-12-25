"""2.62.0: every trade is priced at what a person can get, and the paper book that follows the forecast."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import book, fair, forecast  # noqa: E402

PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def _frames(n=90, k=12, seed=0):
    rng, idx, out = np.random.default_rng(seed), pd.bdate_range("2026-01-01", periods=n), {}
    for i in range(k):
        c = 10 * np.exp(np.cumsum(rng.normal(0.001, 0.015, n)))
        out[f"S{i}.CA"] = pd.DataFrame({"open": np.r_[c[0], c[:-1]], "high": c * 1.01, "low": c * 0.99, "close": c,
                                        "volume": 1e5 * (i + 1.0)}, index=idx)
    return out


def test_fair_price_and_the_stale_open():
    fr = _frames()
    f = fr["S0.CA"]
    assert np.allclose(fair.price(f), (f.high + f.low + f.close) / 3)
    assert fair.stale_open_pct(fr) == 100.0                          # these frames copy the feed's habit: open = yesterday's close
    assert fair.stale_open_pct(fair.with_fair_open(fr)) == 0.0


def test_daily_list_is_priced_at_the_average_and_never_at_the_feed_open():
    fr = _frames()
    idx = fr["S0.CA"].index
    score = pd.Series({(d, s): float(int(s[1:-3])) for d in idx[60:-3] for s in fr}).rename_axis(["date", "sym"])
    a = forecast._day_rows(score, fr, 2)
    b = forecast._day_rows(score, {s: f.assign(open=1e-6) for s, f in fr.items()}, 2)
    pd.testing.assert_frame_equal(a, b)                             # the open has no say in the record any more
    on, _ = forecast.market_on(fr)
    d = next(x for x in a.index if on[x])
    i = idx.get_loc(d)
    p = [fair.price(fr[s]) for s in ("S11.CA", "S10.CA")]
    assert a.loc[d, "gross"] == pytest.approx(np.mean([(x.iloc[i + 2] / x.iloc[i + 1] - 1) * 100 for x in p]))
    assert forecast.day_by_capital(score, fr, caps=(5000,))["fair"] == 1


def test_nights_booked_at_the_old_price_are_repriced_once():
    fr = _frames()
    d = str(fr["S0.CA"].index[-10].date())
    st = {"days": [{"date": d, "x1_done": True, "dn": ["S1.CA", "S2.CA"], "day_pct": 9.99, "day_turn": 1.0, "h1_done": True, "h5_done": True}]}
    forecast.judge(st, fr)
    i = fr["S0.CA"].index.get_loc(pd.Timestamp(d))
    want = np.mean([(fair.price(fr[s]).iloc[i + 2] / fair.price(fr[s]).iloc[i + 1] - 1) * 100 for s in ("S1.CA", "S2.CA")])
    assert st["days"][0]["day_pct"] == pytest.approx(want, abs=0.01) and st["days"][0]["fp"] == 1


def test_book_buys_the_next_session_at_its_average_and_pays_real_fees():
    fr = _frames()
    S = [str(x.date()) for x in fr["S0.CA"].index]
    st = book.new(S[70])
    book.plan(st, S[70], {"S1.CA": 1.0, "S2.CA": 0.95, "S3.CA": 0.5}, True, {}, fr)
    assert [b["s"] for b in st["plan"]["buy"]] == ["S1.CA", "S2.CA"] and st["pos"] == []      # decided tonight, nothing bought yet
    before = json.dumps(st)
    cut = {s: f.iloc[:71] for s, f in fr.items()}
    assert json.dumps(book.advance(st, S[70], cut)) == before                                  # the same night again changes nothing
    book.advance(st, S[71], fr)
    p = {x["s"]: x for x in st["pos"]}
    assert set(p) == {"S1.CA", "S2.CA"}
    assert p["S1.CA"]["buy"] == pytest.approx(float(fair.price(fr["S1.CA"]).iloc[71]) * 1.001)
    paid = sum(x["paid"] for x in st["pos"])
    assert st["cash"] == pytest.approx(5000 - paid) and all(x["paid"] > x["n"] * x["buy"] + 3 for x in st["pos"])   # 2 EGP + 1 EGP and more
    book.plan(st, S[71], {"S1.CA": 0.1, "S2.CA": 0.9}, True, {}, fr)
    assert st["plan"]["sell"] == {}                                                            # five sessions at least
    book.advance(st, S[76], fr)
    book.plan(st, S[76], {"S1.CA": 0.1, "S2.CA": 0.9}, True, {}, fr)
    assert list(st["plan"]["sell"]) == ["S1.CA"]
    book.advance(st, S[77], fr)
    assert [t["s"] for t in st["trades"]] == ["S1.CA"] and st["trades"][0]["sell"] == pytest.approx(float(fair.price(fr["S1.CA"]).iloc[77]) * 0.999, abs=0.001)
    book.plan(st, S[77], {"S2.CA": 0.9}, False, {}, fr)
    assert list(st["plan"]["sell"]) == ["S2.CA"] and st["plan"]["buy"] == []                   # the market rule closes everything
    assert book.summary(st)["state"] == "paper"


def test_book_never_holds_past_the_users_limit_and_skips_a_runaway():
    fr = _frames()
    S = [str(x.date()) for x in fr["S0.CA"].index]
    st = book.new(S[60])
    fr["S1.CA"].iloc[61, :4] *= 1.05                                                           # ran 5%: left alone
    book.plan(st, S[60], {"S1.CA": 1.0, "S2.CA": 0.95}, True, {}, fr)
    book.advance(st, S[61], fr)
    assert [p["s"] for p in st["pos"]] == ["S2.CA"]
    for i in range(61, 80):
        book.plan(st, S[i], {"S2.CA": 0.99}, True, {}, fr)
        book.advance(st, S[i + 1], fr)
    assert st["trades"] and all(S.index(t["out"]) - S.index(t["in"]) <= book.HMAX for t in st["trades"])


def test_a_split_keeps_the_positions_worth():
    fr = _frames()
    S = [str(x.date()) for x in fr["S0.CA"].index]
    st = book.new(S[70])
    book.plan(st, S[70], {"S1.CA": 1.0}, True, {}, fr)
    book.advance(st, S[71], fr)
    v = book._value(st)
    half = dict(fr, **{"S1.CA": fr["S1.CA"].assign(**{k: fr["S1.CA"][k] / 2 for k in ("open", "high", "low", "close")})})
    book._rescale(st, half)
    assert book._value(st) == pytest.approx(v) and st["pos"][0]["n"] == pytest.approx(2 * round(st["pos"][0]["n"] / 2))


def test_target_looks_only_at_prices_after_the_night_and_page_agrees():
    fr = _frames()
    idx = pd.MultiIndex.from_product([fr["S0.CA"].index, list(fr)], names=["date", "sym"])
    y = book.target(fr, idx)
    d = fr["S0.CA"].index[40]
    r = {s: float(fair.price(f).iloc[46] / fair.price(f).iloc[41] - 1) for s, f in fr.items()}
    assert y.xs(d, level="date").rank().to_dict() == pd.Series(r).rank().to_dict()
    assert y.xs(fr["S0.CA"].index[-3], level="date").isna().all()                              # no price yet, no label
    for t in ("ما تمشيش وراه بفلوس حقيقية لسه", "الأرقام الكبيرة اللي كانت هنا كانت غلط", "FR.ok===false", "v.mid-c-0.2-(v.gap||0)"):
        assert t in PAGE, t
    assert re.search(r"return dayOff\(\)", PAGE)
    wf = (ROOT / ".github" / "workflows" / "signals.yml").read_text() + (ROOT / ".github" / "workflows" / "research.yml").read_text()
    assert "docs/book.json" in wf and "data/book_model.json.gz" in wf


def test_paused_patterns_are_not_announced():
    src = (ROOT / "run.py").read_text(encoding="utf-8")
    assert src.count('(bt.get("fair") or {}).get("ok") is False') == 2 and 'account["pause_reason"] = "أنماط الدخول خسرت' in src


def test_prices_seen_through_the_session_are_compared_with_the_booked_ones():
    fr = _frames()
    S = [str(x.date()) for x in fr["S0.CA"].index]
    st = book.new(S[70])
    book.plan(st, S[70], {"S1.CA": 1.0}, True, {}, fr)
    p = float(fair.price(fr["S1.CA"]).iloc[71])
    q = lambda d, t, px: {"S1.CA": {"price": px, "day": d, "at": f"{d}T{t}+02:00"}}
    book.watch(st, q(S[70], "14:30", 1.0))                                                    # last night's close is not a look
    assert not st.get("seen")
    for t in ("10:15", "10:15", "11:00", "12:00", "13:00"):                                    # the same quote twice counts once
        book.watch(st, q(S[71], t, p * 1.002))
    assert st["seen"]["px"]["S1.CA"][1] == 4
    book.advance(st, S[71], fr)
    assert st["pos"][0]["slip"] == pytest.approx(0.2, abs=0.01)
    s = book.summary(st)
    assert s["slip_seen"] == pytest.approx(0.2, abs=0.01) and s["slip_n"] == 1 and s["state"] == "paper"


def test_a_dividend_is_paid_to_whoever_held_over_the_night_and_is_not_a_loss():
    fr = _frames()
    S = [str(x.date()) for x in fr["S0.CA"].index]
    fr["S1.CA"].iloc[74:, :4] *= 0.95                                                          # goes ex on session 74: -5% that morning
    cash = float(fr["S1.CA"]["close"].iloc[73]) * 0.05
    div = {"S1.CA": [(S[74], cash)], "S0.CA": [(S[74], 0.0)]}

    def run(known_from):
        st = book.new(S[70])
        book.plan(st, S[70], {"S1.CA": 1.0}, True, {}, fr)
        for i in range(71, 80):
            book.advance(st, S[i], fr, div=div if i >= known_from else {})
            assert bool(st.get("div")) == (i >= max(known_from, 74))                           # never before the ex-date
            if i == 73:
                book.plan(st, S[73], {"S1.CA": 1.0}, False, {}, fr)                            # sold on the ex-day itself: still paid
        book.advance(st, S[79], fr, div=div)                                                   # the same night again: paid only once
        return st
    ontime, late = run(0), run(77)                                                             # the feed often names it days later
    plain = book.new(S[70])
    book.plan(plain, S[70], {"S1.CA": 1.0}, True, {}, fr)
    book.advance(plain, S[73], fr)
    book.plan(plain, S[73], {"S1.CA": 1.0}, False, {}, fr)
    book.advance(plain, S[79], fr)
    got = plain["trades"][0]["n"] * cash * 0.95
    for st in (ontime, late):
        assert st["cash"] - plain["cash"] == pytest.approx(got, abs=0.01) and book.summary(st)["div"] == pytest.approx(got, abs=0.01)
        t = st["trades"][0]
        assert t["egp"] == pytest.approx(st["cash"] - 5000, abs=0.1) and t["ret"] > plain["trades"][0]["ret"]
        assert t["ret"] == pytest.approx(t["egp"] / t["paid"] * 100, abs=0.02)
        assert st["eq"][-1][1] == pytest.approx(st["cash"], abs=0.02) and st["eq"][3][1] - plain["eq"][3][1] == pytest.approx(got, abs=0.02)
    assert [e[1:3] for e in late["eq"]] == [pytest.approx(e[1:3], abs=0.02) for e in ontime["eq"]]        # late or not, the same account
    after = book.new(S[73])                                                                     # bought on the ex-day itself: nothing is due
    book.plan(after, S[73], {"S1.CA": 1.0}, True, {}, fr)
    book.advance(after, S[75], fr, div=div)
    assert after["pos"] and not after.get("div")
    d0, d1 = pd.Timestamp(S[73]), pd.Timestamp(S[74])
    assert book._market_move(fr, d1, d0, only={k: 0.5 for k in fr}) > 0                         # the market it is compared with is paid as well
