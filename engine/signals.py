"""Indicator events (moving averages, MACD, RSI, Stochastic, Bollinger, Ichimoku, ADX/DMI, OBV, MFI, breakouts)."""
import numpy as np
import pandas as pd


def _xup(a: pd.Series, b) -> pd.Series:
    """a crosses above b today (b may be a series or a constant)."""
    bp = b.shift(1) if isinstance(b, pd.Series) else b
    return (a > b) & (a.shift(1) <= bp)


def trend_scan(close: pd.Series, windows=(10, 20, 40)) -> pd.Series:
    """Trend scanning (Lopez de Prado): the t-value of a straight-line fit of log price over the last w bars,
    for several w; the one with the largest |t| wins. +3 = a clean, statistically strong uptrend."""
    lp = np.log(close.where(close > 0))
    t_idx = pd.Series(np.arange(len(close), dtype=float), index=close.index)
    best = pd.Series(0.0, index=close.index)
    for w in windows:
        r = lp.rolling(w).corr(t_idx).clip(-0.9999, 0.9999)
        t = r * np.sqrt(w - 2) / np.sqrt(1 - r * r)
        best = best.where(best.abs() >= t.abs().fillna(0), t.fillna(0))
    return best


def cusum_up(close: pd.Series, k=2.0) -> np.ndarray:
    """CUSUM event filter: fires when log returns have drifted up by more than k daily volatilities since the
    last event (a real shift, not noise). Causal."""
    r = np.log(close / close.shift(1)).to_numpy()
    vol = pd.Series(r).rolling(20, min_periods=10).std().to_numpy()
    out = np.zeros(len(r), bool)
    sp = sn = 0.0
    for i in range(len(r)):
        if not (r[i] == r[i]) or not (vol[i] == vol[i]) or vol[i] <= 0:
            continue
        sp, sn = max(0.0, sp + r[i]), min(0.0, sn + r[i])
        h = k * vol[i]
        if sp > h:
            out[i], sp = True, 0.0
        elif sn < -h:
            sn = 0.0
    return out


def _supertrend(h, l, c, atr, mult=3.0):
    """Supertrend direction (+1 up / -1 down), causal."""
    hl2 = ((h + l) / 2).to_numpy()
    up0, dn0 = hl2 - mult * atr.to_numpy(), hl2 + mult * atr.to_numpy()
    cc = c.to_numpy()
    n = len(cc)
    up, dn, dirn = up0.copy(), dn0.copy(), np.ones(n)
    for i in range(1, n):
        if np.isnan(up0[i]) or np.isnan(up[i - 1]):
            continue
        up[i] = max(up0[i], up[i - 1]) if cc[i - 1] > up[i - 1] else up0[i]
        dn[i] = min(dn0[i], dn[i - 1]) if cc[i - 1] < dn[i - 1] else dn0[i]
        dirn[i] = 1 if cc[i] > dn[i - 1] else (-1 if cc[i] < up[i - 1] else dirn[i - 1])
    return pd.Series(dirn, index=c.index)


def _psar(h, l, step=0.02, mx=0.2):
    """Parabolic SAR trend (+1 / -1), causal."""
    hh, ll = h.to_numpy(), l.to_numpy()
    n = len(hh)
    trend, out = 1, np.ones(n)
    if n < 3:
        return pd.Series(out, index=h.index)
    sar, ep, af = ll[0], hh[0], step
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if trend == 1:
            sar = min(sar, ll[i - 1], ll[i - 2] if i > 1 else ll[i - 1])
            if ll[i] < sar:
                trend, sar, ep, af = -1, ep, ll[i], step
            elif hh[i] > ep:
                ep, af = hh[i], min(af + step, mx)
        else:
            sar = max(sar, hh[i - 1], hh[i - 2] if i > 1 else hh[i - 1])
            if hh[i] > sar:
                trend, sar, ep, af = 1, ep, hh[i], step
            elif ll[i] < ep:
                ep, af = ll[i], min(af + step, mx)
        out[i] = trend
    return pd.Series(out, index=h.index)


def extra_flags(d: pd.DataFrame) -> dict:
    """More classic signals and strategies (each still has to pass the in-sample / unseen-years test):
    Connors RSI(2), Williams %R, Keltner breakout, Supertrend and Parabolic SAR flips, CCI, Aroon, Turtle
    55-day breakout, Chaikin money flow, 3-day pullback in an uptrend, Heikin-Ashi reversal, ROC thrust."""
    c, o, h, l, v = d["close"], d["open"], d["high"], d["low"], d["volume"]
    up200 = c > d["sma200"]
    dlt = c.diff()
    g2, l2 = dlt.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean(), (-dlt.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean()
    rsi2 = 100 - 100 / (1 + g2 / l2.replace(0, np.nan))
    wr = -100 * (h.rolling(14).max() - c) / (h.rolling(14).max() - l.rolling(14).min()).replace(0, np.nan)
    ema20 = c.ewm(span=20, adjust=False).mean()
    kel_up = ema20 + 2 * d["atr"]
    st = _supertrend(h, l, c, d["atr"])
    ps = _psar(h, l)
    tp = (h + l + c) / 3
    cci = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True))
    hi_age = h.rolling(26).apply(lambda x: 25 - np.argmax(x), raw=True)
    lo_age = l.rolling(26).apply(lambda x: 25 - np.argmin(x), raw=True)
    aroon_up, aroon_dn = 100 * (25 - hi_age) / 25, 100 * (25 - lo_age) / 25
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    cmf = (mfm * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    ha_c = (o + h + l + c) / 4
    ha_o = ha_c.copy()
    hv = ha_o.to_numpy().copy()
    ov, cv = o.to_numpy(), ha_c.to_numpy()
    for i in range(1, len(hv)):
        hv[i] = (hv[i - 1] + cv[i - 1]) / 2 if hv[i - 1] == hv[i - 1] else ov[i]
    ha_o = pd.Series(hv, index=c.index)
    ha_green = ha_c > ha_o
    roc10 = c / c.shift(10) - 1
    f = {
        "connors_rsi2": up200 & (rsi2 < 10) & (c > o),
        "williams_r_bounce": _xup(wr, -80.0) & up200,
        "keltner_breakout": _xup(c, kel_up),
        "supertrend_flip": (st > 0) & (st.shift(1) < 0),
        "psar_flip": (ps > 0) & (ps.shift(1) < 0),
        "cci_bounce": _xup(cci, -100.0),
        "aroon_cross": _xup(aroon_up, aroon_dn) & (aroon_up > 70),
        "turtle_55": _xup(c, h.rolling(55).max().shift(1)),
        "cmf_turn": _xup(cmf, 0.05) & up200,
        "pullback_3d": up200 & (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3)) & (c > d["sma50"]),
        "heikin_reversal": ha_green & ~ha_green.shift(1, fill_value=True) & ~ha_green.shift(2, fill_value=True),
        "roc_thrust": _xup(roc10, 0.10) & (d["vol_ratio"] >= 1.5),
        "darvas_breakout": ((h.rolling(20).max().shift(1) / l.rolling(20).min().shift(1)) < 1.15) & (c > h.rolling(20).max().shift(1))
        & (d["vol_ratio"] >= 1.3),
        "base_50_high": _xup(c, h.rolling(50).max().shift(1)) & ((h.rolling(20).max().shift(1) - l.rolling(20).min().shift(1)) / c < 0.12),
        "bb_reversal_uptrend": up200 & _xup(c, d["bb_lo"]),
        "macd_hist_turn": up200 & (d["hist"] < 0) & (d["hist"] > d["hist"].shift(1)) & (d["hist"].shift(1) < d["hist"].shift(2)),
        "chikou_confirm": _xup(c, c.shift(26)) & (c > d["cloud_top"]),
        "obv_breakout": _xup(d["obv"], d["obv"].rolling(60).max().shift(1)) & (c > d["sma50"]),
        "adx_pullback": (d["adx"] > 25) & (d["pdi"] > d["ndi"]) & (l <= ema20) & (c > ema20) & (c > o),
    }
    return {k: np.asarray(pd.Series(x).fillna(False).astype(bool)) for k, x in f.items()}


def _poc(c, v, n=60, bins=20):
    """Volume profile: the price band with the most traded volume over the last n sessions (point of control)."""
    cc, vv = c.to_numpy(float), v.to_numpy(float)
    out = np.full(len(cc), np.nan)
    for i in range(n, len(cc)):
        w, ww = cc[i - n:i], vv[i - n:i]
        lo, hi = np.nanmin(w), np.nanmax(w)
        if not hi > lo:
            continue
        hist, edges = np.histogram(w, bins=bins, range=(lo, hi), weights=np.nan_to_num(ww))
        k = int(np.argmax(hist))
        out[i] = (edges[k] + edges[k + 1]) / 2
    return pd.Series(out, index=c.index)


def level_flags(d: pd.DataFrame) -> dict:
    """Breakout quality and volume levels: false breakout (bearish), retest of a breakout, VWAP, POC, RSI bear divergence."""
    c, o, h, l, v = d["close"], d["open"], d["high"], d["low"], d["volume"]
    hh20 = h.rolling(20).max().shift(1)
    brk = c > hh20
    brk_recent = brk.shift(1, fill_value=False) | brk.shift(2, fill_value=False) | brk.shift(3, fill_value=False)
    lvl = hh20.where(brk).ffill(limit=5)            # the level broken in the last few days
    vwap20 = (c * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    poc = _poc(c, v)
    rsi = d["rsi"]
    hh = h.rolling(20).max()
    bear_div = (h >= hh) & (rsi < rsi.rolling(20).max().shift(1) - 5) & (rsi > 60)
    return {
        "false_breakout": brk_recent & (c < lvl.shift(1)) & (c < o),
        "breakout_retest": brk_recent & (l <= lvl.shift(1) * 1.01) & (c > lvl.shift(1)) & (c > o),
        "vwap_reclaim": _xup(c, vwap20) & (c > d["sma50"]),
        "poc_bounce": (l <= poc * 1.01) & (c > poc) & (c > o) & (c > d["sma200"]),
        "rsi_bear_divergence": bear_div,
    }


def indicator_flags(d: pd.DataFrame) -> dict:
    c, o, l = d["close"], d["open"], d["low"]
    bw = d["bb_width"]
    squeeze = (bw <= bw.rolling(120).min() * 1.1).astype(float).rolling(5).max() > 0
    f = {
        "golden_cross": _xup(d["sma50"], d["sma200"]),
        "ma_cross_20_50": _xup(d["sma20"], d["sma50"]),
        "macd_cross": _xup(d["macd"], d["macd_sig"]),
        "macd_cross_below0": _xup(d["macd"], d["macd_sig"]) & (d["macd"] < 0),
        "macd_zero_cross": _xup(d["macd"], 0.0),
        "rsi_oversold_bounce": _xup(d["rsi"], 30.0),
        "rsi_50_cross": _xup(d["rsi"], 50.0),
        "stoch_oversold_cross": _xup(d["stoch_k"], d["stoch_d"]) & (d["stoch_k"] < 25),
        "bb_lower_bounce": _xup(c, d["bb_lo"]),
        "bb_squeeze_breakout": _xup(c, d["bb_up"]) & squeeze,
        "kumo_breakout": _xup(c, d["cloud_top"]),
        "tk_cross": _xup(d["tenkan"], d["kijun"]) & (c > d["cloud_top"]),
        "adx_trend_start": _xup(d["adx"], 25.0) & (d["pdi"] > d["ndi"]),
        "dmi_cross": _xup(d["pdi"], d["ndi"]) & (d["adx"] > 20),
        "high_52w_breakout": _xup(c, d["hh250"]),
        "donchian_breakout": _xup(c, d["hh20"]),
        "volume_breakout": _xup(c, d["hh20"]) & (d["vol_ratio"] >= 2) & (c > o),
        "pullback_sma50": (d["sma50"] > d["sma200"]) & (c > d["sma200"]) & (l <= d["sma50"] * 1.01)
        & (c > d["sma50"]) & (c > o),
        "pullback_ema20": (d["ema20"] > d["ema50"]) & (d["ema50"] > d["sma200"]) & (l <= d["ema20"])
        & (c > d["ema20"]) & (c > o),
        "obv_accumulation": (d["obv"] >= d["obv"].rolling(60).max()) & (c < 0.95 * c.rolling(60).max()),
        "mfi_oversold_bounce": _xup(d["mfi"], 20.0),
        "trend_scan_up": _xup(d["tscan"], 3.0) if "tscan" in d else c > 1e18,
        "cusum_up": pd.Series(cusum_up(c), index=c.index) & (c > d["sma50"]),
        "vcp_breakout": (d["atr"].rolling(20).mean() < 0.7 * d["atr"].rolling(60).mean()) & _xup(c, d["hh20"])
        & (d["vol_ratio"] >= 1.5),
        "gap_and_go": (o > d["high"].shift(1) * 1.02) & (c > o) & (d["vol_ratio"] >= 1.5) & (c > d["sma50"]),
        "inside_breakout": (d["high"].shift(1) <= d["high"].shift(2)) & (l.shift(1) >= l.shift(2)) & (c > d["high"].shift(2)),
        "nr7_breakout": ((d["high"] - l).shift(1) <= (d["high"] - l).shift(1).rolling(7).min()) & (c > d["high"].shift(1)),
    }
    out = {k: np.asarray(v.fillna(False) if isinstance(v, pd.Series) else v, dtype=bool) for k, v in f.items()}
    out.update(extra_flags(d))
    out.update({k: np.asarray(pd.Series(x).fillna(False).astype(bool)) for k, x in level_flags(d).items()})
    return out
