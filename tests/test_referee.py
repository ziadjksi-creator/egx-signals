"""2.70.0: the one referee (engine/referee.py) and the new era it opened (engine/team.new_era)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import costs, referee, shadia, team

ROOT = Path(__file__).resolve().parents[1]
NOW = "2026-12-26T01:00:00+00:00"


@pytest.fixture(autouse=True)
def _clean():
    referee.clear()
    shadia._CACHE.clear()
    yield
    referee.clear()
    shadia._CACHE.clear()


def _bars(c, vol=1e6, wick=0.004):
    c = np.asarray(c, float)
    pc = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": pc, "high": np.maximum(pc, c) * (1 + wick), "low": np.minimum(pc, c) * (1 - wick), "close": c,
                         "volume": np.full(len(c), float(vol))}, index=pd.bdate_range(end="2026-12-08", periods=len(c)))


def _market(n=30, t=1500, seed=2, drift=0.0, plant=0.0):
    """Random walks that share a market. `plant`: after a session closing in the top quarter of its range, the next 6 sessions gain this much a day."""
    r = np.random.default_rng(seed)
    m = r.normal(drift, 0.01, t)
    out = {}
    for k in range(n):
        e = m + r.normal(0, 0.015, t)
        clv = r.uniform(0, 100, t)
        if plant:
            for i in np.flatnonzero(clv > 75):
                e[i + 1:i + 7] += plant
        c = 50 * np.exp(np.cumsum(e))
        rng = c * 0.02
        d = _bars(c)
        d["high"], d["low"] = c + rng * (1 - clv / 100), c - rng * clv / 100
        d["open"] = c
        out[f"S{k}.CA"] = d
    return out


def test_the_price_is_one_a_buyer_can_get():
    """Signal on day i: bought at the average of day i+1, sold at the average of day i+1+h. The close of day i is never used."""
    d = _bars(50 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.02, 300))))
    referee.use({"A.CA": d})
    a = ((d["high"] + d["low"] + d["close"]) / 3).to_numpy()
    got = referee.raw(d, 5)
    i = 100
    assert abs(got[i] - (a[i + 6] / a[i + 1] - 1)) < 1e-12 and np.isnan(got[-6:]).all()


def test_a_rising_market_is_not_an_edge():
    F = _market(drift=0.004)
    referee.use(F)
    x = np.concatenate([referee.ret(d, 5) for d in F.values()])
    r = np.concatenate([referee.raw(d, 5) for d in F.values()])
    assert np.nanmean(r) > 0.015 and abs(np.nanmean(x)) < 1e-6


def test_nobody_buys_a_stock_locked_at_its_limit_or_one_that_does_not_trade():
    F = _market()
    d = F["S0.CA"]
    i = 700
    up = d["close"].iloc[i - 1] * 1.10
    d.iloc[i, d.columns.get_indexer(["open", "high", "low", "close"])] = up        # one price all day, 10% up
    d.iloc[800, d.columns.get_loc("volume")] = 0
    F["THIN.CA"] = _bars(50 + np.arange(1500) * 0.001, vol=10)
    referee.use(F)
    x = referee.ret(d, 5)
    assert np.isnan(x[i - 1]) and np.isnan(x[799]) and np.isfinite(x[i - 3])
    assert np.isnan(referee.ret(F["THIN.CA"], 5)).all()


def test_the_cost_grows_as_a_stock_trades_less():
    c = [float(referee.cost_pct(v)) for v in (30e6, 10e6, 1e6)]
    fee = costs.round_trip_pct(costs.REF_POSITION_EGP)
    assert np.allclose(c, [fee + 0.2, fee + 0.5, fee + 1.0])


def test_the_same_day_twice_is_not_two_proofs():
    """Twenty stocks that move together, held 5 days: the old t (each row a proof) was many times the honest one."""
    r = np.random.default_rng(3)
    days = np.arange(600)
    m = pd.Series(r.normal(0.001, 0.02, 600)).rolling(5, min_periods=1).mean().to_numpy()
    x, dd = np.tile(m, 20), np.tile(days, 20)
    avg, t, n = referee.block_t(x, dd, 5)
    naive = x.mean() / (x.std() / np.sqrt(len(x)))
    assert n == 60 and abs(avg - m.mean()) < 1e-12 and abs(naive) > 5 * abs(t)
    assert abs(referee.block_t(m, days, 5)[1] - t) < 1e-9                            # copies of a day add nothing
    assert referee.block_t(m[:50], days[:50], 5)[1] == 0.0                            # too few blocks: no t


def test_the_seal_and_its_embargo():
    d = pd.bdate_range("2019-01-01", "2026-12-08").values.astype("datetime64[D]").astype(np.int64)
    seen, sealed = referee.parts(d)
    s = int(np.datetime64(referee.SEAL, "D").astype(np.int64))
    assert referee.cut(d) == s and d[sealed].min() >= s and (~seen & ~sealed).sum() == referee.EMBARGO
    assert not (seen & sealed).any()
    short = d[-300:]                                                                 # all after the seal: the last 40% instead
    assert referee.parts(short)[1].sum() == 120


def test_the_bar_rises_with_every_idea_opened():
    assert referee.need_t([]) == referee.SEAL_T
    luck = [0.3, 0.5, 0.7, 0.9]
    assert referee.need_t(luck) > referee.need_t(luck[:1]) >= referee.SEAL_T
    assert referee.need_t(luck + [1e-5, 1e-5, 1e-5]) < referee.need_t(luck + [0.4, 0.6, 0.8])   # true finds make room (Benjamini-Hochberg)
    assert referee.fdr_line([0.001, 0.5, 0.9]) == 0.001 and referee.fdr_line([0.5, 0.9]) == 0.0


IDEA = {"key": "close_pos>75|5", "title": "إقفال قريب من أعلى سعر", "when": [{"f": "close_pos", "op": ">", "v": 75}], "horizon": 5}


def test_shadia_finds_a_real_edge_and_no_edge_in_noise():
    for plant, want in ((0.012, True), (0.0, False)):
        F = _market(n=30, t=1900, plant=plant)
        referee.clear()
        shadia._CACHE.clear()
        res = shadia.check(dict(IDEA), F, 0)
        assert res["ok"] is want, (plant, [c["ar"] for c in res["checks"]])
        keys = [c["key"] for c in res["checks"]]
        assert ("sealed" in keys) is want                                            # the sealed part is not opened for an idea that already failed


def test_the_new_era_judges_the_old_ideas_again_once():
    F = _market(n=30, t=1900)
    P = [dict(IDEA, key=f"k{i}", status="متابعة", found_by="شاديه", check={"ok": True, "t": 10.6, "checks": [{"key": "t", "ok": True, "ar": ""}]}) for i in range(3)]
    st = {"pipeline": P, "curiosity": [{"q": "هل RSI بيكسب؟", "from": "فضوله"}, {"q": "سؤال صاحب البرنامج", "from": "عربي علّمني"}], "shadia": {"tests_total": 900}, "evo": {"gen": 40, "tests": 5000}, "counts": {"experiment": 100}}
    assert team.new_era(st, F, "2026-12-26", NOW) == 3
    assert st["era"]["was"] == 3 and st["era"]["kept"] == 0 and st["era"]["judged"] == 3
    for p in st["pipeline"]:
        assert p["status"] == "مش ثابتة" and p["old_check"]["t"] == 10.6 and p["check"]["ref"] == 2
    assert st["evo"]["tests"] == 0 and st["evo"]["old"]["tests"] == 5000 and shadia.tests_run(st) == 0
    assert [q["q"] for q in st["curiosity"]] == ["سؤال صاحب البرنامج"]                # the old queue is set aside, the owner's question is not
    assert st["parked_questions"] == [{"q": "هل RSI بيكسب؟", "from": "فضوله"}]
    n = len(st["team"]["room"])
    assert n == 2 and team.new_era(st, F, "2026-12-27", NOW) == 0 and len(st["team"]["room"]) == n


def test_every_member_reads_the_one_referee():
    """No module of the team measures a trade from the close of the signal's own day any more."""
    for m in ("shady_mind", "shadia", "evolution", "council", "quant", "understand", "team", "alpha_lab", "employee_life"):
        s = (ROOT / "engine" / f"{m}.py").read_text(encoding="utf-8")
        assert "referee" in s, m
        assert not re.search(r"\[h:\]\s*/\s*c\[:-h\]", s), m
