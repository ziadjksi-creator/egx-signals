"""2.87.0: the range and the chances for tomorrow and 5 sessions are for the trade a person can make, after cost."""
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from engine import forecast

ROOT = Path(__file__).resolve().parents[1]


def test_bands_are_fitted_per_place_on_the_tradeable_move():
    rng = np.random.default_rng(1)
    idx = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=300), [f"S{i}" for i in range(20)]], names=["date", "s"])
    pct = pd.Series(np.tile(np.linspace(0.05, 1.0, 20), 300), index=idx)
    t = pd.Series(rng.normal(0, 0.03, len(idx)) - 0.01, index=idx)
    rows = pd.DataFrame({"pct": pct, "sig": 0.02}, index=idx)
    tb = forecast.fit_trade(rows, t, 5)
    assert tb and len(tb["a"]) == len(tb["z"]) == len(tb["win"]) >= 4
    assert all(z[0] < z[1] < z[2] for z in tb["z"]) and all(0.2 < w < 0.5 for w in tb["win"])   # a 1% cost: fewer than half win
    v = forecast.apply_trade(tb, [0.97, 0.0], [0.02 * math.sqrt(5)] * 2)
    assert v[0] and v[1] is None                      # a place outside every band shows nothing rather than a guess
    lo, mid, hi, win, big = v[0]
    assert lo < mid < hi and 0 < win < 100 and 0 <= big < 100


def test_the_saved_bands_say_fewer_make_money_than_rise():
    for h in (1, 5):
        tb = forecast.trade_seed(h)
        assert tb and max(tb["win"]) < 0.5            # after the fee and buying at the next session, under half make money
    assert forecast.trade_seed(20) is None            # the month keeps its own numbers (the new ones were no better before 2024)


def test_page_says_make_money_after_cost_where_it_has_it():
    s = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "function fcTr(v)" in s and "const v=fcTr(x['h'+h])" in s
    row = re.search(r"function fcRow\(x,h,M\)\{.*?\n(?=/\*|function )", s, re.S).group(0)
    assert "'تكسب':'يطلع'" in row
    assert "${fcCalib()}${fcUpRel(r)}" in s
