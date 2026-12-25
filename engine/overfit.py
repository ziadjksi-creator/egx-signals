"""How much of a backtest result could be luck from trying many variants on the same history.

pbo():  Probability of Backtest Overfitting (Bailey, Borwein, Lopez de Prado, Zhu 2015) with combinatorially
        symmetric cross-validation: split the months into S blocks, and for every way of taking half the blocks
        as "in-sample", pick the variant that did best there and see where it ranks on the other half.
        PBO = share of splits where that winner lands in the bottom half. 0.5 = picking the best is a coin flip.
deflated_sharpe(): Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014): the probability that the true Sharpe is
        above zero after accounting for the number of variants tried, the length of the record and fat tails.
"""
import itertools
import math

import numpy as np
import pandas as pd

EULER = 0.5772156649


def _norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _norm_ppf(p):
    # Acklam's rational approximation (good to ~1e-9), avoids a scipy dependency
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > hi:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def sharpe(r):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    return float(r.mean() / r.std(ddof=1)) if len(r) > 2 and r.std(ddof=1) > 0 else 0.0


def pbo(rets: pd.DataFrame, S=8):
    """rets: periods x variants (returns). Returns dict with pbo, number of splits and the logits."""
    R = rets.dropna(how="all").fillna(0.0)
    T, N = R.shape
    if N < 4 or T < 2 * S:
        return None
    blocks = np.array_split(np.arange(T), S)
    logits, below = [], 0
    combos = list(itertools.combinations(range(S), S // 2))
    for c in combos:
        is_idx = np.concatenate([blocks[i] for i in c])
        os_idx = np.concatenate([blocks[i] for i in range(S) if i not in c])
        is_sr = np.array([sharpe(R.iloc[is_idx, j]) for j in range(N)])
        os_sr = np.array([sharpe(R.iloc[os_idx, j]) for j in range(N)])
        best = int(np.argmax(is_sr))
        rank = (os_sr < os_sr[best]).sum() + 0.5 * ((os_sr == os_sr[best]).sum() - 1)   # 0 .. N-1
        w = (rank + 1) / (N + 1)                                                          # relative rank in (0, 1)
        logits.append(math.log(w / (1 - w)))
        below += w <= 0.5
    return {"pbo": round(below / len(combos), 3), "splits": len(combos), "variants": N, "periods": T,
            "median_logit": round(float(np.median(logits)), 2)}


def deflated_sharpe(r, n_trials, sr_var):
    """r: the chosen strategy's period returns; n_trials: variants tried; sr_var: variance of the (per-period)
    Sharpe ratios across those variants. Returns the probability that the true Sharpe exceeds the luck benchmark."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 12 or n_trials < 2:
        return None
    sr = sharpe(r)
    z = (r - r.mean()) / (r.std(ddof=1) or 1)
    skew = float((z ** 3).mean())
    kurt = float((z ** 4).mean())
    sr0 = math.sqrt(max(sr_var, 1e-12)) * ((1 - EULER) * _norm_ppf(1 - 1 / n_trials) + EULER * _norm_ppf(1 - 1 / (n_trials * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-9))
    p = _norm_cdf((sr - sr0) * math.sqrt(T - 1) / den)
    return {"dsr": round(p, 3), "sharpe_period": round(sr, 3), "luck_benchmark": round(sr0, 3), "periods": T,
            "trials": int(n_trials), "skew": round(skew, 2), "kurtosis": round(kurt, 2)}


def monthly_returns(monthly_eq):
    """[[YYYY-MM, equity], ...] -> pd.Series of monthly returns."""
    if not monthly_eq:
        return pd.Series(dtype=float)
    s = pd.Series({k: v for k, v in monthly_eq}, dtype=float).sort_index()
    return s.pct_change().iloc[1:]


def curve_stats(monthly_rets):
    """CAGR and max drawdown (%) from monthly returns."""
    r = pd.Series(monthly_rets).dropna()
    if len(r) < 3:
        return None
    eq = (1 + r).cumprod()
    years = len(r) / 12
    dd = float((eq / eq.cummax() - 1).min() * 100)
    return {"cagr_pct": round(float(eq.iloc[-1] ** (1 / years) - 1) * 100, 1), "max_dd_pct": round(dd, 1),
            "months": int(len(r))}


# Egypt: the central bank's overnight deposit rate (%, from the date it took effect). A money-market fund pays
# roughly this minus ~2 points of fees, so it is what idle cash could really have earned month by month.
# After the last listed change the rate is held flat (an estimate, shown as such in the app).
CBE_DEPOSIT = [("2016-11", 14.75), ("2017-05", 16.75), ("2017-07", 18.75), ("2018-02", 17.75), ("2018-03", 16.75),
               ("2019-02", 15.75), ("2019-08", 14.25), ("2019-09", 13.25), ("2019-11", 12.25), ("2020-03", 9.25),
               ("2020-09", 8.75), ("2020-11", 8.25), ("2022-03", 9.25), ("2022-05", 11.25), ("2022-10", 13.25),
               ("2022-12", 16.25), ("2023-03", 18.25), ("2023-08", 19.25), ("2024-02", 21.25), ("2024-03", 27.25),
               ("2025-04", 25.0), ("2025-05", 24.0), ("2025-08", 22.0), ("2025-10", 21.0), ("2026-01", 20.0), ("2026-02", 19.0),
               ("2026-11", 20.0)]
FUND_FEE_PTS = 2.0


def cash_monthly(months):
    """Monthly return of a money-market fund over the given 'YYYY-MM' months (deposit rate minus fees)."""
    out = []
    for m in months:
        r = next((v for d, v in reversed(CBE_DEPOSIT) if d <= str(m)), CBE_DEPOSIT[0][1])
        out.append((1 + max(r - FUND_FEE_PTS, 0) / 100) ** (1 / 12) - 1)
    return pd.Series(out, index=[str(m) for m in months])


def alpha_beta(strat, market, cash):
    """Monthly excess returns of the strategy regressed on the market's: alpha (% a year), beta, alpha's t.
    Alpha is what the trading adds beyond riding the market; t below ~2 means it can't be told from zero."""
    df = pd.concat([pd.Series(strat), pd.Series(market), pd.Series(cash)], axis=1).dropna()
    if len(df) < 18:
        return None
    y, x = (df.iloc[:, 0] - df.iloc[:, 2]).to_numpy(float), (df.iloc[:, 1] - df.iloc[:, 2]).to_numpy(float)
    X = np.c_[np.ones(len(x)), x]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    s2 = float(resid @ resid) / max(len(y) - 2, 1)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return {"alpha_pct": round(float(coef[0]) * 1200, 1), "beta": round(float(coef[1]), 2),
            "t": round(float(coef[0] / se[0]), 2) if se[0] > 0 else None, "months": int(len(y)),
            "r2": round(float(1 - resid.var() / y.var()), 2) if y.var() > 0 else None}
