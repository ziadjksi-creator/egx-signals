"""Read-outs for the page: price levels per stock, and a whole-market view (sectors, sector leaders,
accumulation / distribution, unusual volume, strength against EGX30). Descriptive only: none of this changes
a decision unless it passed the backtest elsewhere."""
import numpy as np
import pandas as pd

from .signals import _poc


def levels(df):
    """Nearest support and resistance (swing lows / highs of the last ~6 months), last week's classic pivots,
    and the volume-profile point of control."""
    d = df.iloc[-130:]
    c = float(d["close"].iloc[-1])
    h, l = d["high"].to_numpy(float), d["low"].to_numpy(float)
    sw_hi = [h[i] for i in range(3, len(h) - 3) if h[i] == h[i - 3:i + 4].max()]
    sw_lo = [l[i] for i in range(3, len(l) - 3) if l[i] == l[i - 3:i + 4].min()]
    res = min([x for x in sw_hi if x > c * 1.003], default=None)
    sup = max([x for x in sw_lo if x < c * 0.997], default=None)
    wk = df.resample("W-THU").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    piv = None
    if len(wk) >= 2:
        H, L, C = wk.iloc[-1 if df.index[-1].weekday() == 3 else -2]      # after Thursday's close the week that just ended is "last week"
        P = (H + L + C) / 3
        piv = {"p": round(float(P), 3), "r1": round(float(2 * P - L), 3), "s1": round(float(2 * P - H), 3)}
    poc = _poc(df["close"], df["volume"]).iloc[-1]
    return {"support": round(float(sup), 3) if sup else None, "resistance": round(float(res), 3) if res else None,
            "pivot": piv, "poc": round(float(poc), 3) if poc == poc else None}


def beta_rs(df, idx, n=60):
    """Beta and relative strength (stock return minus index return, n sessions) against an index close series."""
    if idx is None or len(idx) < n + 5:
        return {}
    a = pd.concat([df["close"], idx], axis=1, join="inner").dropna().iloc[-(n + 1):]
    if len(a) < n // 2:
        return {}
    r = a.pct_change().dropna()
    var = r.iloc[:, 1].var()
    beta = float(r.iloc[:, 0].cov(r.iloc[:, 1]) / var) if var > 0 else None
    rs = float((a.iloc[-1, 0] / a.iloc[0, 0] - 1) - (a.iloc[-1, 1] / a.iloc[0, 1] - 1)) * 100
    return {"beta": round(beta, 2) if beta is not None else None, "rs_pct": round(rs, 1)}


def overview(dfs, profiles, idx=None):
    """Sectors (1-day and 1-month), the strongest stock in each sector, accumulation / distribution, unusual volume."""
    rows = []
    for s, df in dfs.items():
        if len(df) < 70:
            continue
        c, v = df["close"], df["volume"]
        obv = (np.sign(c.diff().fillna(0)) * v).cumsum()
        p20 = float(c.iloc[-1] / c.iloc[-21] - 1) * 100
        o20 = float(obv.iloc[-1] - obv.iloc[-21]) / max(float(v.iloc[-20:].sum()), 1.0) * 100
        vr = float(v.iloc[-1] / max(v.iloc[-21:-1].mean(), 1.0))
        ind = (profiles.get(s) or {}).get("industry") or (profiles.get(s) or {}).get("sector")
        rows.append({"symbol": s, "industry": ind, "d1": float(c.iloc[-1] / c.iloc[-2] - 1) * 100, "p20": p20,
                     "p60": float(c.iloc[-1] / c.iloc[-61] - 1) * 100, "obv20": o20, "vol_ratio": vr,
                     "above50": bool(c.iloc[-1] > c.iloc[-50:].mean()),
                     **beta_rs(df, idx)})
    if not rows:
        return {}
    t = pd.DataFrame(rows)
    sec = (t.dropna(subset=["industry"]).groupby("industry")
           .agg(n=("symbol", "size"), d1=("d1", "mean"), p20=("p20", "mean"), up=("above50", "mean"))
           .query("n >= 3").sort_values("p20", ascending=False))
    leaders = []
    for ind, g in t.dropna(subset=["industry"]).groupby("industry"):
        g = g[g["above50"]]
        if len(g):
            b = g.sort_values("p60", ascending=False).iloc[0]
            leaders.append({"industry": ind, "symbol": b["symbol"], "p60": round(b["p60"], 1)})
    leaders.sort(key=lambda x: -x["p60"])
    # accumulation: money flowing in (OBV up) while price has not run yet; distribution: the opposite
    acc = t[(t["obv20"] > 15) & (t["p20"].abs() < 4)].sort_values("obv20", ascending=False)
    dis = t[(t["obv20"] < -15) & (t["p20"] > -4)].sort_values("obv20")
    unusual = t[t["vol_ratio"] >= 3].sort_values("vol_ratio", ascending=False)
    pick = lambda df_, cols: [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k in cols}
                              for r in df_.to_dict("records")]
    return {"sectors": [{"industry": i, "n": int(r["n"]), "d1": round(r["d1"], 2), "p20": round(r["p20"], 1),
                         "breadth": round(r["up"] * 100)} for i, r in sec.iterrows()][:25],
            "leaders": leaders[:20],
            "accumulation": pick(acc.head(10), ("symbol", "obv20", "p20")),
            "distribution": pick(dis.head(10), ("symbol", "obv20", "p20")),
            "unusual_volume": pick(unusual.head(10), ("symbol", "vol_ratio", "d1")),
            "rs_leaders": pick(t.dropna(subset=["rs_pct"]).sort_values("rs_pct", ascending=False).head(10), ("symbol", "rs_pct", "beta"))
            if "rs_pct" in t else []}
