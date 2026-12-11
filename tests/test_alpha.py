import numpy as np
import pandas as pd

from engine import overfit


def test_cash_rate_follows_the_central_bank_table():
    c = overfit.cash_monthly(["2020-06", "2024-06"])
    assert abs(((1 + c.iloc[0]) ** 12 - 1) * 100 - 7.25) < 0.01    # 9.25% deposit rate minus 2 points of fees
    assert abs(((1 + c.iloc[1]) ** 12 - 1) * 100 - 25.25) < 0.01


def test_alpha_beta_recovers_a_known_mix():
    m = [str(p) for p in pd.period_range("2020-01", "2025-12", freq="M")]
    rng = np.random.default_rng(1)
    cash = overfit.cash_monthly(m)
    mk = pd.Series(rng.normal(0.02, 0.06, len(m)), index=m)
    st = cash + 0.004 + 0.6 * (mk - cash) + pd.Series(rng.normal(0, 0.005, len(m)), index=m)
    r = overfit.alpha_beta(st, mk, cash)
    assert abs(r["beta"] - 0.6) < 0.05 and 3 < r["alpha_pct"] < 7 and r["t"] > 2
    assert overfit.alpha_beta(st[:10], mk[:10], cash[:10]) is None
