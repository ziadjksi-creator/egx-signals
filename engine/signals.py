"""Indicator events (moving averages, MACD, RSI, Stochastic, Bollinger, Ichimoku, ADX/DMI, OBV, MFI, breakouts)."""
import numpy as np
import pandas as pd


def _xup(a: pd.Series, b) -> pd.Series:
    """a crosses above b today (b may be a series or a constant)."""
    bp = b.shift(1) if isinstance(b, pd.Series) else b
    return (a > b) & (a.shift(1) <= bp)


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
    }
    return {k: np.asarray(v.fillna(False) if isinstance(v, pd.Series) else v, dtype=bool) for k, v in f.items()}
