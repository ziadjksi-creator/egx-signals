"""Leakage test (idea from fotedev/egx-ai): changing the FUTURE must not change any feature or pattern flag of
the past. A flag at day t that moves when days after t move was computed with information it couldn't have had.
Chart patterns confirmed by later bars are allowed to differ only where the flag is defined at the
confirmation day, so the check is on every bar strictly before the change."""
import numpy as np
import pandas as pd

from engine import features


def _df(n=420, seed=5):
    rng = np.random.default_rng(seed)
    c = 20 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    o = c * (1 + rng.normal(0, 0.005, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.008, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.008, n)))
    v = rng.integers(1e5, 1e6, n).astype(float)
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v}, index=pd.bdate_range("2024-01-01", periods=n))


def test_changing_the_future_does_not_change_the_past():
    a = _df()
    cut = 340
    b = a.copy()
    rng = np.random.default_rng(99)
    b.iloc[cut:, :4] = b.iloc[cut:, :4].to_numpy() * rng.uniform(0.6, 1.6, (len(b) - cut, 1))   # a different future
    b["high"] = b[["open", "high", "close"]].max(axis=1)
    b["low"] = b[["open", "low", "close"]].min(axis=1)
    da, fa, _, _ = features.compute(a)
    db, fb, _, _ = features.compute(b)
    leaks = [k for k in fa if not np.array_equal(np.asarray(fa[k])[:cut], np.asarray(fb[k])[:cut])]
    assert not leaks, f"flags that see the future: {leaks}"
    num = [c for c in da.columns if da[c].dtype.kind in "fi"]
    bad = [c for c in num if not np.allclose(da[c].iloc[:cut].to_numpy(float), db[c].iloc[:cut].to_numpy(float), equal_nan=True)]
    assert not bad, f"indicators that see the future: {bad}"
