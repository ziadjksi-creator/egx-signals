"""The market around a stock (engine/context.py): right values, nothing from the future, and the search can use them."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import context  # noqa: E402
from engine import evolution as ev  # noqa: E402
from engine import shady_mind as sm  # noqa: E402
from engine import shadia  # noqa: E402

NEW = ("mkt_breadth", "mkt_ret5", "rel5", "rank_ret20", "rank_vol")


def market(n_stocks=20, n=400, seed=0):
    r = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-08", periods=n)
    common = r.normal(0.0002, 0.008, n)
    out = {}
    for k in range(n_stocks):
        c = 100 * np.cumprod(1 + common + r.normal(0, 0.012, n))
        out[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                                       "volume": r.integers(500_000, 2_000_000, n).astype(float)}, index=idx)
    return out


def setup_function(_):
    context.clear()
    shadia._CACHE.clear()


def teardown_function(_):
    context.clear()
    shadia._CACHE.clear()


def test_every_stock_gets_the_market_around_it():
    dfs = market()
    assert context.use(dfs)
    F = sm._features(dfs["S3.CA"])
    for f in NEW + ("vol20", "streak"):
        assert f in F and f in sm.FEATURES
        assert np.isfinite(np.asarray(F[f], float)[-100:]).all(), f
    assert 0 <= np.nanmin(F["mkt_breadth"]) and np.nanmax(F["mkt_breadth"]) <= 100
    assert 0 < np.nanmin(F["rank_ret20"]) and np.nanmax(F["rank_ret20"]) <= 100
    # the same day reads the same market for every stock; ranks of all stocks spread over the whole range
    G = sm._features(dfs["S7.CA"])
    assert np.allclose(F["mkt_breadth"][-50:], G["mkt_breadth"][-50:]) and np.allclose(F["mkt_ret5"][-50:], G["mkt_ret5"][-50:])
    last = [sm._features(d)["rank_ret20"][-1] for d in dfs.values()]
    assert min(last) <= 10 and max(last) == 100
    # rel5 is the stock's own 5-day move against the median stock
    c = dfs["S3.CA"]["close"].to_numpy(float)
    assert abs(F["rel5"][-1] - ((c[-1] / c[-6] - 1) * 100 - F["mkt_ret5"][-1])) < 1e-9


def test_nothing_comes_from_the_future():
    dfs = market(seed=3)
    context.use(dfs)
    full = {s: dict(context.for_frame(d)) for s, d in dfs.items()}
    cut = 300
    context.clear()
    short = {s: d.iloc[:cut] for s, d in dfs.items()}
    context.use(short)
    for s, d in short.items():
        part = context.for_frame(d)
        for f in NEW:
            a, b = np.asarray(full[s][f][:cut], float), np.asarray(part[f], float)
            assert np.allclose(a, b, equal_nan=True), (s, f)


def test_too_few_stocks_or_an_unknown_one_finds_no_cases():
    dfs = market(n_stocks=5)
    assert not context.use(dfs)
    F = sm._features(dfs["S0.CA"])
    assert all(np.isnan(np.asarray(F[f], float)).all() for f in NEW)
    context.use(market())
    other = market(n_stocks=1, seed=9)["S0.CA"]
    assert np.isnan(np.asarray(sm._features(other)["rank_vol"], float)).all()


def test_the_search_can_build_ideas_with_them():
    dfs = market(n_stocks=30, n=1000, seed=5)
    context.use(dfs)
    pool = ev.Pool(dfs)
    for f in NEW + ("vol20", "streak"):
        assert f in pool.feats, f
    g = ev._evaluate({"when": [{"f": "mkt_breadth", "op": ">", "v": pool.at("mkt_breadth", 0.8)},
                               {"f": "rank_ret20", "op": "<", "v": pool.at("rank_ret20", 0.2)}], "horizon": 5}, pool)
    assert g["n"] > 0 and "fit" in g
    assert "السوق" in sm.describe_idea(g)


def test_own_rhythm_features():
    c = np.array([10, 11, 12, 11, 10, 9, 10, 10.0])
    assert list(sm._streak(c)[1:]) == [1, 2, -1, -2, -3, 1, 0]
    v = sm._vol20(np.linspace(100, 130, 40))
    assert np.isnan(v[:20]).all() and np.isfinite(v[20:]).all()
