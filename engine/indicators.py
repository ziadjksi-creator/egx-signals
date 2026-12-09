"""Indicators (pandas). Every value at bar t uses only bars <= t (causal), so the backtest cannot peek ahead."""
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


def macd(close: pd.Series, fast=12, slow=26, sig=9):
    line = ema(close, fast) - ema(close, slow)
    signal = ema(line, sig)
    return line, signal, line - signal


def macd_hist(close: pd.Series, fast=12, slow=26, sig=9) -> pd.Series:
    return macd(close, fast, slow, sig)[2]


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(df), n)


def bollinger(close: pd.Series, n=20, k=2.0):
    mid = sma(close, n)
    sd = close.rolling(n).std(ddof=0)
    up, lo = mid + k * sd, mid - k * sd
    return mid, up, lo, (up - lo) / mid


def stochastic(df: pd.DataFrame, k=14, d=3):
    ll, hh = df["low"].rolling(k).min(), df["high"].rolling(k).max()
    pk = 100 * (df["close"] - ll) / (hh - ll).replace(0, np.nan)
    return pk, pk.rolling(d).mean()


def adx(df: pd.DataFrame, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    ndm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = wilder(true_range(df), n)
    pdi = 100 * wilder(pdm, n) / tr.replace(0, np.nan)
    ndi = 100 * wilder(ndm, n) / tr.replace(0, np.nan)
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return wilder(dx, n), pdi, ndi


def obv(df: pd.DataFrame) -> pd.Series:
    return (np.sign(df["close"].diff()).fillna(0) * df["volume"]).cumsum()


def mfi(df: pd.DataFrame, n=14) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    mf = tp * df["volume"]
    pos = mf.where(tp > tp.shift(), 0.0).rolling(n).sum()
    neg = mf.where(tp < tp.shift(), 0.0).rolling(n).sum()
    out = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    return out.where(~((neg == 0) & pos.notna()), 100.0)


def ichimoku(df: pd.DataFrame):
    """Tenkan, Kijun and the cloud as it stands TODAY (spans computed 26 bars ago), so it is causal."""
    h, l = df["high"], df["low"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    return tenkan, kijun, span_a, span_b


def add_all(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["close"]
    for n in (20, 50, 100, 200):
        d[f"sma{n}"] = sma(c, n)
    d["ema20"], d["ema50"] = ema(c, 20), ema(c, 50)
    d["rsi"] = rsi(c)
    from .signals import trend_scan
    d["tscan"] = trend_scan(c)
    d["macd"], d["macd_sig"], d["hist"] = macd(c)
    d["atr"] = atr(d)
    d["vol_avg20"] = sma(d["volume"], 20)
    d["vol_ratio"] = d["volume"] / d["vol_avg20"].replace(0, np.nan)  # illiquid -> unscored
    d["value_avg20"] = sma(c * d["volume"], 20)  # traded value (EGP), for liquidity
    d["bb_mid"], d["bb_up"], d["bb_lo"], d["bb_width"] = bollinger(c)
    d["stoch_k"], d["stoch_d"] = stochastic(d)
    d["adx"], d["pdi"], d["ndi"] = adx(d)
    d["obv"] = obv(d)
    d["mfi"] = mfi(d)
    d["tenkan"], d["kijun"], d["span_a"], d["span_b"] = ichimoku(d)
    d["cloud_top"] = d[["span_a", "span_b"]].max(axis=1, skipna=False)
    d["hh20"] = d["high"].rolling(20).max().shift(1)    # previous 20-day high
    d["hh250"] = d["high"].rolling(250).max().shift(1)  # previous 52-week high
    return d
