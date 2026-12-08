"""Pure indicator functions (pandas). No network."""
import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder smoothing seeded with the simple mean of the first n valid values (textbook definition)."""
    v = s.dropna()
    if len(v) < n:
        return pd.Series(np.nan, index=s.index)
    pos = s.index.get_loc(v.index[n - 1])
    t = s.astype(float).copy()
    t.iloc[pos] = v.iloc[:n].mean()
    t.iloc[:pos] = np.nan
    return t.ewm(alpha=1 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = wilder(d.clip(lower=0).where(d.notna()), n)
    dn = wilder((-d.clip(upper=0)).where(d.notna()), n)
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(dn != 0, 100.0)  # no losses at all -> RSI 100


def macd_hist(close: pd.Series, fast=12, slow=26, sig=9) -> pd.Series:
    line = ema(close, fast) - ema(close, slow)
    return line - ema(line, sig)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return wilder(tr, n)


def add_all(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["sma20"] = sma(d["close"], 20)
    d["sma50"] = sma(d["close"], 50)
    d["rsi"] = rsi(d["close"])
    d["hist"] = macd_hist(d["close"])
    d["atr"] = atr(d)
    d["vol_ratio"] = d["volume"] / sma(d["volume"], 20).replace(0, np.nan)  # illiquid -> unscored
    return d
