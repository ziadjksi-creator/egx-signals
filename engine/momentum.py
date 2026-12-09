"""Second strategy: monthly momentum (weeks-to-months holding), a different source of edge from the
short pattern trades.

Rules (fixed in advance, not tuned on this data, so there is nothing to overfit):
- Once a month (first session), rank the liquid stocks (top half by traded value) that close above their own
  200-day average by their 6-month return, skipping the last week (r = close[t-5] / close[t-126] - 1).
- Hold the top K, equal weight. A holding is kept while it stays in the top 2K (fewer trades, fewer fees).
- Market filter: if the equal-weight market index is below its 200-day average, hold cash (earns a money-market
  rate, CASH_YIELD of the bank rate) instead of stocks.
- Trades happen at the next session's open, with real Thndr costs on the actual order values + slippage.
The robustness grid (lookback x K) shows whether the result depends on one lucky setting.
"""
import numpy as np
import pandas as pd

from . import costs

CASH_YIELD = 0.9   # money-market funds pay a bit under the CBE overnight rate


def _frames(stocks):
    f = lambda k: pd.DataFrame({s["sym"]: pd.Series(s[k], index=s["dates"]) for s in stocks}).sort_index()
    close = f("close")
    # a stock with no trade on a day keeps its last price (an empty day must not look like a crash)
    last = close.ffill(limit=10)
    opn = f("open").reindex(close.index)
    opn = opn.where(opn > 0, last)
    return last, opn, f("sma200").reindex(close.index).ffill(limit=10)


def backtest(stocks, mkt, capital=10000, k=2, look=126, skip=5, bank_rate=20.0, slippage=0.10, start=None,
             liq_min=0.5, max_mom=None):
    close, opn, sma = _frames(stocks)
    liq = mkt["liq"].reindex(close.index)
    ew = mkt["ew"].reindex(close.index).ffill()
    ew_ok = ew > ew.rolling(200, min_periods=150).mean()
    score = close.shift(skip) / close.shift(look) - 1
    dates = close.index
    months = pd.Series(dates, index=dates).groupby([dates.year, dates.month]).first().tolist()
    if start is not None:
        months = [d for d in months if d >= start]
    cash, hold = float(capital), {}   # hold: sym -> shares
    curve, trades, fees = [], [], 0.0
    daily_cash = (1 + bank_rate * CASH_YIELD / 100) ** (1 / 252) - 1
    mi = set(months)
    prev = None
    for t in dates:
        if prev is not None:
            cash *= 1 + daily_cash
        i = dates.get_loc(t)
        if t in mi and i > 0:
            sig = dates[i - 1]                          # decided on the previous close, traded at today's open
            eligible = (liq.loc[sig] >= liq_min) & (close.loc[sig] > sma.loc[sig]) & (close.loc[sig] >= 1.0)
            if max_mom is not None:  # skip parabolic runs (on EGX these are often pumps that collapse)
                eligible = eligible & (score.loc[sig] <= max_mom)
            sc = score.loc[sig].where(eligible).dropna().sort_values(ascending=False)
            want = list(sc.index[:k]) if bool(ew_ok.loc[sig]) else []
            keep_zone = set(sc.index[:2 * k]) if want else set()
            target = [s for s in hold if s in keep_zone][:k]
            target += [s for s in want if s not in target][:k - len(target)]
            # sell what's no longer wanted
            for s in list(hold):
                if s not in target:
                    p = opn.loc[t, s] if opn.loc[t, s] > 0 else close.loc[sig, s]
                    if not p > 0:
                        continue  # no price today: sell at the next rebalance
                    v = hold.pop(s) * p * (1 - slippage / 100)
                    c = costs.order_cost(v)
                    cash += v - c
                    fees += c
                    trades.append({"date": str(t.date()), "sym": s, "side": "sell", "price": round(float(p), 3)})
            # buy the new ones with equal slices of the account
            equity = cash + sum(n * (close.loc[sig, s] if close.loc[sig, s] > 0 else 0) for s, n in hold.items())
            slot = equity / k
            for s in target:
                if s in hold:
                    continue
                p = opn.loc[t, s]
                if not p > 0:
                    continue
                px = p * (1 + slippage / 100)
                n = int(min(slot, cash) // px)
                if n < 1:
                    continue
                v = n * px
                c = costs.order_cost(v)
                if v + c > cash:
                    n = int((cash - c) // px)
                    v = n * px
                if n < 1:
                    continue
                cash -= v + c
                fees += c
                hold[s] = n
                trades.append({"date": str(t.date()), "sym": s, "side": "buy", "price": round(float(p), 3)})
        eq = cash + sum(n * (close.loc[t, s] if close.loc[t, s] > 0 else 0) for s, n in hold.items())
        curve.append((t, eq))
        prev = t
    if not curve:
        return None
    eqs = pd.Series([e for _, e in curve], index=[d for d, _ in curve])
    if start is not None:
        eqs = eqs[eqs.index >= start]
    years = max((eqs.index[-1] - eqs.index[0]).days / 365.25, 1e-9)
    cagr = (eqs.iloc[-1] / eqs.iloc[0]) ** (1 / years) - 1
    dd = float((eqs / eqs.cummax() - 1).min())
    yearly = eqs.groupby(eqs.index.year).agg(["first", "last"])
    per_year = [{"year": int(y), "pct": round((r["last"] / r["first"] - 1) * 100, 1)} for y, r in yearly.iterrows()]
    ewp = ew.reindex(eqs.index)
    idx_cagr = (ewp.iloc[-1] / ewp.iloc[0]) ** (1 / years) - 1
    return {"capital": capital, "k": k, "look": look, "years": round(years, 2), "cagr_pct": round(cagr * 100, 1),
            "max_drawdown_pct": round(dd * 100, 1), "index_cagr_pct": round(float(idx_cagr) * 100, 1),
            "trades": len(trades), "trades_per_year": round(len(trades) / years, 1),
            "fees_pct_of_capital": round(fees / capital * 100, 1), "per_year": per_year,
            "beats_bank": bool(cagr * 100 > bank_rate), "recent_trades": trades[-12:],
            "curve": [[str(d.date()), round(float(e), 0)] for d, e in eqs.iloc[::21].items()]}


def current_picks(stocks, mkt, k=2, look=126, skip=5, liq_min=0.5, max_mom=None):
    """What the strategy would hold from the next monthly rebalance, ranked."""
    close, _, sma = _frames(stocks)
    liq = mkt["liq"].reindex(close.index)
    ew = mkt["ew"].reindex(close.index).ffill()
    t = close.index[-1]
    ok = bool(ew.iloc[-1] > ew.rolling(200, min_periods=150).mean().iloc[-1])
    score = (close.shift(skip) / close.shift(look) - 1).loc[t]
    elig = (liq.loc[t] >= liq_min) & (close.loc[t] > sma.loc[t]) & (close.loc[t] >= 1.0)
    if max_mom is not None:
        elig = elig & (score <= max_mom)
    sc = score.where(elig).dropna().sort_values(ascending=False)
    nxt = (t + pd.offsets.MonthBegin(1)).date()
    return {"as_of": str(t.date()), "next_rebalance": str(nxt), "market_ok": ok,
            "picks": [{"symbol": s, "mom_pct": round(float(v) * 100, 1), "price": round(float(close.loc[t, s]), 3),
                       "sma200": round(float(sma.loc[t, s]), 3)} for s, v in sc.iloc[:k * 3].items()]}
