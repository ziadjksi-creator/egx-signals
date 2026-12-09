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
    return {k: np.asarray(v.fillna(False) if isinstance(v, pd.Series) else v, dtype=bool) for k, v in f.items()}
