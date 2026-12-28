"""2.65.0 الرئيسية: the night's ten: nothing from the future, honest confidence, one range everywhere, and a fair judge."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import costs, forecast, nextday, top10  # noqa: E402

PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def _frames(n=1150, k=44, seed=5):
    """A made-up market with one real effect: a stock's hidden drift persists for a while, and each stock has its own wildness."""
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range("2019-06-02", periods=n)
    mk = rng.normal(0.0002, 0.008, n)
    out = {}
    for j in range(k):
        vol = 0.008 + 0.022 * j / k
        r = np.clip(mk + rng.normal(0, vol, n), -.18, .18)
        c = 20 * np.exp(np.cumsum(r - vol ** 2 / 2))
        hi, lo = c * (1 + np.abs(rng.normal(0, vol / 2, n))), c * (1 - np.abs(rng.normal(0, vol / 2, n)))
        out[f"S{j:02d}.CA"] = pd.DataFrame({"open": np.r_[c[0], c[:-1]], "high": np.maximum(hi, np.r_[c[0], c[:-1]]),
                                            "low": np.minimum(lo, np.r_[c[0], c[:-1]]), "close": c,
                                            "volume": rng.integers(2e5, 9e5, n).astype(float)}, index=ix)
    return out


@pytest.fixture(scope="module")
def world():
    pytest.importorskip("lightgbm")
    fr = _frames()
    X = forecast.add_targets(nextday.features(fr), fr)
    d = X.index.get_level_values("date")
    rng = np.random.default_rng(1)
    J = X[d.year >= 2020]
    dj = J.index.get_level_values("date")
    s = pd.Series(J["n5"].fillna(0).to_numpy() * 4 + rng.normal(0, .35, len(J)), index=J.index)      # a weak but real forecast
    k5 = pd.DataFrame({"score": s, "pct": forecast.day_pct(s, dj), "avg_r": 0.002}, index=J.index)
    keep = {(5, "lgbm"): k5, (1, "gbm"): pd.DataFrame({"score": rng.normal(0, 1, len(J))}, index=J.index)}
    m, st = top10.train(fr, X, keep, ("gbm", "lgbm"))
    assert m, "the study must run on four years of data"
    return fr, m, st


def test_measures_use_nothing_after_the_day():
    fr = _frames(330, 14)
    X = nextday.features(fr)
    M = top10.measures(fr, X.index)
    cut = sorted(set(X.index.get_level_values("date")))[-40]
    f2 = {s: f.loc[:cut] for s, f in fr.items()}
    Xc = nextday.features(f2)
    M2 = top10.measures(f2, Xc.index)
    a, b = M.xs(cut, level="date"), M2.xs(cut, level="date")
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)


def test_outcomes_are_what_a_buyer_gets():
    ix = pd.bdate_range("2026-01-04", periods=30)
    c = np.full(30, 100.0)
    c[21:26] = [101, 103, 102, 104, 106]
    f = pd.DataFrame({"open": c, "high": c + 2, "low": c - 1, "close": c, "volume": 1e5}, index=ix)
    o = top10.outcomes({"A.CA": f, "B.CA": f}, pd.MultiIndex.from_product([[ix[20]], ["A.CA"]], names=["date", "sym"])).iloc[0]
    assert o["r5"] == pytest.approx(.06) and o["hi5"] == pytest.approx(.08)
    av = (103 + 100 + 101) / 3                                               # the next session's average price, not tonight's close
    assert o["net"] == pytest.approx(106 / av - 1 - top10.FEE / 100)
    assert top10.FEE == pytest.approx(costs.round_trip_pct(2500) + .2)


def test_study_is_calibrated_and_complete(world):
    _fr, m, st = world
    assert 74 <= st["cover80_pct"] <= 86 and 44 <= st["cover50_pct"] <= 56 and 44 <= st["touch50_pct"] <= 56 and 64 <= st["touch70_pct"] <= 76
    said, real = zip(*st["conf_rel"])
    assert list(said) == sorted(said) and abs(np.mean(said) - np.mean(real)) < 5      # what it says is what happened, on average
    for k in ("all", "down", "up"):
        b = st[k]
        assert [(g["from"], g["to"]) for g in b["groups"]] == [(1, 3), (4, 7), (8, 10)] and b["nights"] > 50
    assert st["all"]["nights"] == st["down"]["nights"] + st["up"]["nights"]
    assert st["all"]["ten_pct"] > st["all"]["mkt_pct"]                                 # the planted effect is found
    json.dumps(m, allow_nan=False)


def _preds(fr, day):
    out = []
    for i, (s, f) in enumerate(fr.items()):
        px = float(f["close"].iloc[-1])
        h = {"avg": 1.0, "mid": 0.4, "lo": -5.0, "hi": 6.0, "lo50": -2, "hi50": 3, "score": 1.5 - i * .01, "up": 50.0, "big": 15.0, "drop": 12.0}
        out.append({"s": s, "px": px, "rank": i + 1, "sig": round(float((f["close"] / f["close"].shift(1) - 1).iloc[-20:].std() * 100), 2), "h1": {"score": .1 * (i % 7)}, "h5": h})
    out[2]["lock"] = "up"
    return out


def test_tonight_orders_by_confidence_and_gives_one_range(world):
    fr, m, _st = world
    day = str(fr["S00.CA"].index[-1].date())
    P = _preds(fr, day)
    ten = top10.tonight(m, fr, P, day)
    assert len(ten) == 10 and [x["place"] for x in ten] == list(range(1, 11))
    assert [x["conf"] for x in ten] == sorted((x["conf"] for x in ten), reverse=True) and all(30 < x["conf"] < 75 for x in ten)
    assert {x["rank"] for x in ten} == {1, 2, 4, 5, 6, 7, 8, 9, 10, 11}                # the first ten, without the one locked at its limit
    by = {x["s"]: x["h5"] for x in P}
    for x in ten:
        h = by[x["s"]]
        assert x["lo"] < x["lo50"] < x["mid"] < x["hi50"] < x["hi"] and x["t70"] < x["t50"]
        assert all(x[k] == h[k] for k in ("lo", "lo50", "mid", "hi50", "hi", "avg"))   # the forecasts page shows the same numbers
        assert h["px_mid"] == pytest.approx(x["px"] * (1 + x["mid"] / 100), abs=.002) and h["up"] == 50.0
    calm, wild = by["S03.CA"], by["S43.CA"]
    assert wild["hi"] - wild["lo"] > 1.5 * (calm["hi"] - calm["lo"])
    assert top10.tonight(m, fr, P, "2031-01-01") == [] and top10.tonight(None, fr, P, day) == []


def test_booked_before_the_session_and_judged_after_five():
    ix = pd.bdate_range("2026-12-01", periods=12)
    fr = {}
    for j in range(30):
        c = 10 + np.arange(12) * (0.05 if j < 10 else -0.02)
        fr[f"S{j:02d}.CA"] = pd.DataFrame({"open": c, "high": c + .1, "low": c - .1, "close": c, "volume": 1e5}, index=ix)
    day = str(ix[4].date())
    ten = [{"s": f"S{j:02d}.CA", "rank": j + 1, "place": j + 1, "px": 10.2, "conf": 60 - j, "lo": -5, "hi": 5, "t50": 1.0} for j in range(10)]
    at = lambda i: {s: f.iloc[:i + 1] for s, f in fr.items()}  # noqa: E731
    st = top10.judge(top10.log({"v": 1}, day, ten, False), at(4))
    st = top10.judge(top10.log(st, day, list(reversed(ten)), False), at(4))
    assert len(st["days"]) == 1 and st["days"][0]["ten"][0]["place"] == 10 and st["live"] == {"nights": 0}     # same night, still unseen: replaced
    st = top10.judge(st, at(5))
    st = top10.log(st, day, ten, False)
    assert st["days"][0]["ten"][0]["place"] == 10                                                                # the session started: locked
    st = top10.judge(st, at(8))
    assert not st["days"][0].get("done")
    st = top10.judge(st, at(9))
    r = st["days"][0]["res"]["S00.CA"]
    assert st["days"][0]["done"] and r["r"] == pytest.approx((10.45 / 10.2 - 1) * 100, abs=.01)
    assert r["net"] == pytest.approx((10.45 / 10.25 - 1) * 100 - top10.FEE, abs=.01) and r["h"] == pytest.approx((10.55 / 10.2 - 1) * 100, abs=.01)
    lv = st["live"]
    assert lv["nights"] == 1 and lv["won_nights"] == 1 and lv["cover80_pct"] == 100 and lv["touch50_pct"] == 100
    json.dumps(st, allow_nan=False)


def test_files_travel_with_the_runs():
    wf = ROOT / ".github" / "workflows"
    assert "docs/top10.json" in (wf / "signals.yml").read_text(encoding="utf-8")
    assert "data/top10_model.json.gz" in (wf / "research.yml").read_text(encoding="utf-8")
    run = (ROOT / "run.py").read_text(encoding="utf-8")
    assert run.index("top10.update(") < run.index("forecast.judge(forecast.log(fst, bar_date, fp_")            # the night is booked with the range it shows


def test_the_home_tab_opens_on_the_ten():
    dash = PAGE[PAGE.index("async function renderDash(){"):PAGE.index("/* 2.44.0: the market as a ring")]
    assert "el.innerHTML=`${rmC}${bento(M,open,unreal)}${tenC}${mktRing(" in dash
    assert "VTITLE={dash:'الرئيسية'" in PAGE and "'top10.json':[renderDash]" in PAGE
    card = PAGE[PAGE.index("let T10=null"):PAGE.index("async function renderDash(){")]
    assert "الثقة مش فرصة المكسب" in card and "مش مضمون" in card and "أسوأ ليلة من كل 20" in card


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_wording_follows_the_number():
    i = PAGE.index("const t10Say=")
    js = "const L=v=>v;" + PAGE[i:PAGE.index("\n", i)] + "console.log(JSON.stringify([0.02,-0.02,0.31,-0.26,1.4,null].map(t10Say)))"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert json.loads(out.stdout) == ["لا كسبوا ولا خسروا", "لا كسبوا ولا خسروا", "كسبوا 0.3%", "خسروا 0.3%", "كسبوا 1.4%", "—"]
