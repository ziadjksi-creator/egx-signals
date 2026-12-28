"""2.89.0: the model taught by Saudi stocks too is followed in the shade, judged fairly and moves nothing."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import duo, forecast, nextday, world

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")


def _frames(n=40, t=420, seed=1, end="2026-12-28", tag="S", suf=".CA"):
    r, idx, out = np.random.default_rng(seed), pd.bdate_range(end=end, periods=t), {}
    for k in range(n):
        c = 50 * np.exp(np.cumsum(r.normal(0, 0.015, t)))
        out[f"{tag}{k}{suf}"] = pd.DataFrame({"open": c, "high": c * 1.004, "low": c * 0.996, "close": c, "volume": 1e6 * (1 + k % 5)}, index=idx)
    return out


@pytest.fixture
def small(monkeypatch):
    g = dict(forecast.CFG_DAY_GBM, max_iter=20, min_samples_leaf=50)
    by = {5: {**forecast.CFG["by_h"][5], "gbm": g, "bag": 1}, 20: forecast.CFG["by_h"][20]}
    monkeypatch.setattr(forecast, "CFG", {**forecast.CFG, "gbm": g, "bag": 1, "by_h": by})
    monkeypatch.setattr(forecast, "_CFG", forecast.CFG)


def test_without_the_other_market_it_is_the_running_model(small):
    """The same rows, purge and weights as forecast._train: the Saudi rows are the only difference between the two."""
    F = _frames()
    X = forecast.add_targets(nextday.features(F), F)
    end = X.index.get_level_values("date").max() + pd.Timedelta(days=1)
    A = X[forecast.cols()].to_numpy()[-400:]
    for h in (1, 5):
        old = forecast._CFG
        forecast._CFG = {**forecast.CFG, **forecast.CFG["by_h"].get(h, {})}
        a = forecast._train(X, h, end, world.KIND[h])
        forecast._CFG = old
        b = world._fit(X, X.iloc[:0], h)
        assert np.allclose(forecast.predict(a, A), forecast.predict(b, A))
        assert forecast._CFG is old
        c = world._fit(X, world.table(_frames(seed=7, tag="K", suf=".SR")), h)
        assert not np.allclose(forecast.predict(a, A), forecast.predict(c, A))


def test_the_other_market_teaches_nothing_from_after_the_purge(small, monkeypatch):
    F, W = _frames(), world.table(_frames(seed=7, tag="K", suf=".SR", end="2027-01-20"))
    seen = {}
    monkeypatch.setitem(forecast.LEARNERS, "lgbm", lambda A, y, w: seen.update(n=len(y), w=w) or {"kind": "lin", "w": [0]})
    X = forecast.add_targets(nextday.features(F), F)
    world._fit(X, W, 5)
    ud = np.sort(X.index.get_level_values("date").unique())
    cut = ud[len(ud) - forecast.EMBARGO - 5]
    d, dw = X.index.get_level_values("date"), W.index.get_level_values("date")
    assert seen["n"] == int(((d < cut) & X["z5"].notna()).sum() + ((dw < cut - np.timedelta64(4, "D")) & W["z5"].notna()).sum())
    assert seen["w"].max() <= 1


def test_saved_whole_and_trained_once_a_week(small, tmp_path):
    F = _frames()
    with pytest.raises(ValueError):
        world.train(F, other=_frames(n=5, tag="K", suf=".SR"))
    m = world.train(F, other=_frames(n=100, seed=7, tag="K", suf=".SR"))
    p = str(tmp_path / "w.gz")
    world.save(p, m)
    m2 = world.load(p)
    assert m2 == json.loads(json.dumps(m)) and m2["from"]["stocks"] == 100
    assert not world.stale(p, "2027-01-03") and world.stale(p, "2027-01-04") and world.load(str(tmp_path / "no.gz")) is None
    text = json.dumps(m2)
    assert ".SR" not in text                       # the trees are kept, never the other market's prices or names
    day, only = "2026-12-28", {s: 1 for s in list(F)[:30]}
    r = world.order(m2, F, day, only)
    assert set(r) <= set(only) and len(r) >= 20 and world.order(m2, F, "2026-12-27", only) == []


def _log(days, order):
    """As the forecast keeps it: a night's ranking is dropped from its log once its 5 sessions are over (forecast.judge)."""
    return [{"date": d, "m": "a", **({"p": {s: [50, 0, 0, 0, 0, k + 1] for k, s in enumerate(order)}} if i < 6 else {})} for i, d in enumerate(reversed(days))][::-1]


def test_both_orders_are_judged_on_the_same_names_when_ten_sessions_are_over(monkeypatch):
    t, n = 200, 40
    idx = pd.bdate_range(end="2026-12-28", periods=t)
    F = {}
    for k in range(n):                             # S0 climbs most, S39 falls most: the true order is S0, S1, ...
        c = 50 * np.exp(np.arange(t) * (20 - k) * 0.0002)
        F[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6}, index=idx)
    days, true = [str(d.date()) for d in idx], list(F)
    mixed = true[20:] + true[:20]
    monkeypatch.setattr(world, "order", lambda m, f, d, only: true)
    st, model = {}, {"made": "x"}
    for i in range(-14, 0):
        G = {s: f.iloc[:t + i + 1] for s, f in F.items()}
        st = world.update(st, days[i], G, G, _log(days[-14:i + 1] if i < -1 else days[-14:], mixed), model, book=[])
    done = [x for x in st["nights"] if "ic1" in x]
    assert [x["d"] for x in done] == days[-14:-11]                       # 11 sessions after the night: bought at the first, sold at the tenth after it
    assert all(x["ic1"] > 0.95 and x["ic0"] < 0 and x["n"] == n and "r" not in x and "b" not in x for x in done)
    assert all("r" in x for x in st["nights"] if x not in done)
    L = st["live"]
    assert L["n"] == L["won"] == 3 and L["k"] == "wait"
    assert [b["s"] for b in st["book"]] == ["S0.CA", "S1.CA"] and st["book"][0]["f"]["act"] == "hold"      # held, so not booked again each night
    assert st["today"]["two"] == ["S0.CA", "S1.CA"] and st["today"]["same"] == 0
    again = world.update(json.loads(json.dumps(st)), days[-1], F, F, _log(days[-14:], mixed), model, book=[])
    assert again == json.loads(json.dumps(st))


def test_no_model_or_a_thin_night_changes_nothing():
    F = _frames(n=25, t=60)
    st = world.update({}, "2026-12-28", F, F, _log(["2026-12-28"], list(F)), None)
    assert st["nights"] == [] and "today" not in st and st["live"]["k"] == "wait"
    st = world.update({}, "2026-12-28", F, F, _log(["2026-12-28"], list(F)[:10]), {"made": "x"})
    assert "today" not in st


def test_the_verdict_was_fixed_on_the_first_day():
    L = dict(n=60, ic0=.10, ic1=.11, t=1.6, mine={"net": 2.0}, main={"net": 1.9})
    assert world.verdict(L) == "better"
    assert world.verdict(dict(L, n=59)) == "wait"
    assert world.verdict(dict(L, ic1=.10)) == "worse"
    assert world.verdict(dict(L, t=1.4)) == "wait" and world.verdict(dict(L, t=1.4, n=120)) == "unproven"
    assert world.verdict(dict(L, mine={"net": 1.8})) == "wait" and world.verdict(dict(L, t=None)) == "wait"


def test_it_is_told_and_chooses_nothing():
    """Its file is read by nothing but its own box on the page: no pick, book, alert or rule may take a name from it."""
    run = (ROOT / "run.py").read_text(encoding="utf-8")
    assert run.count("world.json") == 1 and run.index("world.update") > run.index("duo.update") > run.index("myfield.update")
    after = run[run.index("wst_ = world.update"):]
    assert len(re.findall(r"\bwst_\b", after)) == 3
    for f in (ROOT / "engine").glob("*.py"):
        assert f.name == "world.py" or not re.search(r"import .*\bworld\b", f.read_text(encoding="utf-8")), f.name
    box = PAGE[PAGE.index("function duShade()"):PAGE.index("function duDot()")]
    assert ".two" not in box and "ما بيغيّرش أي اختيار" in box and PAGE.count("world.json") == 1
    for w, name in (("signals", "docs/world.json"), ("research", "data/world_model.json.gz")):
        assert name in (ROOT / f".github/workflows/{w}.yml").read_text(encoding="utf-8")
    assert duo.ranks_of(world._as_log([{"d": "x", "r": ["A", "B"]}])[0]) == {"A": 1, "B": 2}
