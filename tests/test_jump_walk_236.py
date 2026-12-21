"""2.36.0: the 5%+ jump model is judged walk-forward, one refit a year, and never trained on the period it is judged on."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import jumpcast as J  # noqa: E402


def _frames(n=16, start="2021-01-01", end="2023-09-30"):
    rng = np.random.default_rng(3)
    idx = pd.bdate_range(start, end)
    out = {}
    for k in range(n):
        c = 10 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx))))
        out[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c * 1.02, "low": c * 0.98, "close": c,
                                        "volume": rng.integers(100_000, 1_000_000, len(idx)).astype(float)}, index=idx)
    return out


def test_periods_split_then_years():
    d = pd.DatetimeIndex(pd.bdate_range("2021-01-01", "2023-09-29"))
    p = J._periods(d, pd.Timestamp("2022-06-01"))
    assert p[0] == (pd.Timestamp("2022-06-01"), pd.Timestamp("2023-01-01"))
    assert p[-1][0] == pd.Timestamp("2023-01-01") and p[-1][1] > d.max()


def test_walk_never_trains_on_what_it_judges(monkeypatch):
    seen = []
    real = J._model

    class Spy:
        def __init__(self):
            self.m = real()

        def fit(self, A, y):
            seen.append(A.index.get_level_values("date").max())
            self.m.fit(A, y)
            return self

        def predict_proba(self, A):
            return self.m.predict_proba(A)

    monkeypatch.setattr(J, "_model", Spy)
    m, rep = J.study(_frames(), pd.Timestamp("2022-06-01"))
    assert rep["refit"] == "yearly" and rep["judged_from"] == "2022-06-01"
    starts = [a for a, _ in J._periods(pd.DatetimeIndex(pd.bdate_range("2021-01-01", "2023-09-29")), pd.Timestamp("2022-06-01"))]
    # one fit per judged period, each ending before its period starts, then tonight's model on everything
    assert len(seen) == len(starts) + 1
    for a, last in zip(starts, seen):
        assert last < a
    assert seen[-1] >= pd.Timestamp("2023-09-01")
    assert rep["oos_days"] > 300 and len(rep["calibration"]) >= 3


def test_page_file_carries_how_the_model_was_judged():
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run.py"), encoding="utf-8").read()
    line = next(x for x in src.splitlines() if 'jst["study"]' in x)
    assert '"refit"' in line and '"judged_from"' in line


def test_chance_table_is_finer_and_never_goes_down():
    m, rep = J.study(_frames(n=24), pd.Timestamp("2022-06-01"))
    hits = [c["hit_pct"] for c in rep["calibration"]]
    assert len(hits) >= 8 and all(b >= a for a, b in zip(hits, hits[1:]))
    assert all("raw_hit_pct" in c for c in rep["calibration"])
