"""Data providers. Each returns a daily DataFrame [open, high, low, close, volume], ascending, tz-naive dates."""
import time
import zlib
import numpy as np
import pandas as pd

# Yahoo-style EGX tickers. Coverage is checked on every run; failures are listed in the output "errors".
DEFAULT_SYMBOLS = [
    "COMI.CA", "TMGH.CA", "EAST.CA", "HRHO.CA", "SWDY.CA", "ABUK.CA", "FWRY.CA", "ETEL.CA", "EFIH.CA",
    "ORWE.CA", "JUFO.CA", "AMOC.CA", "ESRS.CA", "MFPC.CA", "EGAL.CA", "HELI.CA", "PHDC.CA", "OCDI.CA",
    "MASR.CA", "CIEB.CA", "ADIB.CA", "FAIT.CA", "ALCN.CA", "CCAP.CA", "BTFH.CA", "EMFD.CA", "SKPC.CA",
    "EFID.CA", "GBCO.CA", "CLHO.CA", "ISPH.CA", "EGCH.CA", "ORAS.CA", "RAYA.CA", "CNFN.CA", "ARCC.CA",
]
INDEX_SYMBOL = "^CASE30"  # EGX30 on Yahoo; if it fails, an equal-weight index of the universe is used


def _clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    d = d[d["close"] > 0].astype(float)
    for col in ("open", "high", "low"):
        bad = ~(d[col] > 0)
        d.loc[bad, col] = d.loc[bad, "close"]
    d["volume"] = d["volume"].fillna(0.0)
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    d.index = idx.normalize()
    return d[~d.index.duplicated(keep="last")].sort_index()


def yahoo(symbol: str, period="1y") -> pd.DataFrame:
    import yfinance as yf  # runs on GitHub Actions (open network); blocked in the build sandbox
    time.sleep(0.25)
    d = yf.Ticker(symbol).history(period=period, auto_adjust=False)
    if d is None or d.empty:
        raise ValueError("no data")
    return _clean(d)


def synthetic(symbol: str, n=400, seed=0, drift=0.0005, period=None) -> pd.DataFrame:
    """Offline random-walk data. ONLY for testing the code paths, never for judging performance."""
    rng = np.random.default_rng(zlib.crc32(symbol.encode()) + seed)
    ret = rng.normal(drift, 0.02, n)
    close = 10 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    vol = rng.integers(200_000, 2_000_000, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol},
                        index=pd.bdate_range(end="2026-12-08", periods=n))


def equal_weight_index(dfs) -> pd.DataFrame:
    """Fallback market index: average daily return of the universe."""
    closes = pd.DataFrame({s: d["close"] for s, d in dfs.items()}).sort_index()
    rets = (closes / closes.shift(1) - 1).mean(axis=1, skipna=True).fillna(0.0)
    return pd.DataFrame({"close": 1000.0 * (1 + rets).cumprod()})


def fetch_universe(provider="yahoo", period="1y", symbols=None):
    """Returns (dfs, index_df, index_source, errors)."""
    symbols = list(symbols or DEFAULT_SYMBOLS)
    if provider == "yahoo":
        get, get_index = yahoo, (lambda: yahoo(INDEX_SYMBOL, period))
    else:
        get, get_index = (lambda s, period=None: synthetic(s)), (lambda: synthetic("INDEX", seed=99))
    dfs, errors = {}, []
    for s in symbols:
        try:
            d = get(s, period=period)
            if len(d) < 60:
                raise ValueError(f"only {len(d)} bars")
            dfs[s] = d
        except Exception as e:  # keep going; report which symbols failed
            errors.append(f"{s}: {str(e)[:100]}")
    index_df, src = None, "none"
    try:
        index_df = get_index()
        if len(index_df) < 60:
            raise ValueError(f"only {len(index_df)} bars")
        src = INDEX_SYMBOL if provider == "yahoo" else "synthetic"
    except Exception as e:
        index_df = None
        errors.append(f"index {INDEX_SYMBOL}: {str(e)[:100]}")
    if index_df is None and len(dfs) >= 3:
        index_df, src = equal_weight_index(dfs), "equal-weight universe"
    return dfs, index_df, src, errors
