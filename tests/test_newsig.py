import numpy as np
import pandas as pd

from engine import knowledge, newsig


def _stocks(n_st=16, n=300, plant=True, seed=2):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    out = []
    for k in range(n_st):
        r = rng.normal(0.0004, 0.015, n)
        if plant:   # big drops that bounce 4% over the next 3 sessions
            for d in rng.choice(np.arange(20, n - 10), 6, replace=False):
                r[d] = -0.09
                r[d + 1:d + 4] += 0.014
        c = 20 * np.exp(np.cumsum(r))
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
        h = np.maximum(o, c) * 1.002
        lo = np.minimum(o, c) * 0.999
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": rng.integers(1e5, 1e6, n).astype(float)}, index=idx)
        out.append(knowledge.prepare(f"S{k}.CA", df))
    return out, idx


def test_planted_rebound_is_found_and_a_random_market_is_not():
    st, idx = _stocks()
    mkt = knowledge.market(st)
    sec = {s["sym"]: ("A" if i % 2 else "B") for i, s in enumerate(st)}
    r = newsig.evaluate(st, mkt, sec, idx[150], 3.37)
    d = r["drop_rebound"]
    assert d["events"] > 50 and d["oos"]["avg_excess_pct"] > 2 and d["oos"]["t"] > 3
    st2, _ = _stocks(plant=False, seed=9)
    r2 = newsig.evaluate(st2, knowledge.market(st2), sec, idx[150], 3.37)
    assert not r2["drop_rebound"]["passed"] and not r2["sector_lag"]["passed"]
