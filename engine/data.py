"""Data providers. Each returns a daily DataFrame [open, high, low, close, volume], ascending, tz-naive dates."""
import time
import zlib
import numpy as np
import os

import pandas as pd

from .universe import ALL as DEFAULT_SYMBOLS  # every EGX stock; failures are reported in "errors"
INDEX_SYMBOL = "^CASE30"  # EGX30 on Yahoo; if it fails, an equal-weight index of the universe is used


def _clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    d = d[d["close"] > 0].astype(float)
    for col in ("open", "high", "low"):
        bad = ~(d[col] > 0)
        d.loc[bad, col] = d.loc[bad, "close"]
    # 1.2.2 (owner's go-ahead): a bar has to be a candle. The close is the real price; the day's range holds it.
    # On Yahoo's EGX feed about one bar in six has an open outside its own high/low, and in nearly every such bar
    # the open is simply the previous close (the reference price, not a trade). Entries are bought at the next
    # open, so an open below the day's low bought cheaper than anyone could. The open is moved to the nearest
    # price that day really traded at; high and low are left as they came (they're the real extremes).
    d["high"] = d[["high", "close"]].max(axis=1)
    d["low"] = d[["low", "close"]].min(axis=1)
    d["open"] = d["open"].clip(lower=d["low"], upper=d["high"])
    d["volume"] = d["volume"].fillna(0.0)
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    d.index = idx.normalize()
    return d[~d.index.duplicated(keep="last")].sort_index()


# cash dividends per share as paid (ex-date, EGP), filled by yahoo(); kept apart from the price frames so
# nothing that reads prices changes. Used to credit dividends to trades held over an ex-date.
DIVIDENDS = {}
# bonus issues and splits the feed already adjusted its prices for: {sym: [(date, new price / old price)]}, filled by yahoo(). The prices
# need nothing, but a trade the owner typed in before that day does (the page re-scales it).
SPLITS = {}


def yahoo(symbol: str, period="1y") -> pd.DataFrame:
    import yfinance as yf  # runs on GitHub Actions (open network); blocked in the build sandbox
    time.sleep(0.25)
    d = yf.Ticker(symbol).history(period=period, auto_adjust=False)
    if d is None or d.empty:
        raise ValueError("no data")
    if "Dividends" in d:
        dv = d["Dividends"]
        dv = dv[dv > 0]
        if len(dv):
            DIVIDENDS[symbol] = [(str(pd.Timestamp(t).date()), round(float(v), 4)) for t, v in dv.items()]
    if "Stock Splits" in d:
        sp = d["Stock Splits"]
        sp = sp[(sp > 0) & (sp != 1)]
        if len(sp):
            SPLITS[symbol] = [(str(pd.Timestamp(t).date()), round(1 / float(v), 6)) for t, v in sp.items()]
    return _clean(d)


TV_SCAN = "https://scanner.tradingview.com/egypt/scan"


def tradingview_live(symbols, day) -> dict:
    """Today's session bar (15-min delayed) for a few EGX stocks from TradingView's public scanner.
    Yahoo has no intraday data for EGX and its daily bar only appears after the close, so this is what lets
    stop/target alarms fire during the session. Bars whose session date isn't `day` (holidays, before the
    open) are dropped. Returns {"SNFC.CA": {open, high, low, close, volume, at, source}}."""
    import json
    import urllib.request
    from zoneinfo import ZoneInfo
    if not symbols:
        return {}
    tickers = ["EGX:" + s.replace(".CA", "") for s in symbols]
    body = {"symbols": {"tickers": tickers},
            "columns": ["open", "high", "low", "close", "volume", "time", "update_time"]}
    req = urllib.request.Request(TV_SCAN, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    rows = json.load(urllib.request.urlopen(req, timeout=20)).get("data", [])
    cairo, out = ZoneInfo("Africa/Cairo"), {}
    for r in rows:
        o, h, l, c, v, t, u = (r.get("d") or [None] * 7)[:7]
        if not (t and c and o and h and l) or c <= 0:
            continue
        if pd.Timestamp(t, unit="s", tz="UTC").tz_convert(cairo).date() != day:
            continue
        out[r["s"].split(":", 1)[1] + ".CA"] = {
            "open": float(o), "high": float(max(h, o, c)), "low": float(min(l, o, c)), "close": float(c),
            "volume": float(v or 0), "source": "tradingview",
            "at": pd.Timestamp(u or t, unit="s", tz="UTC").tz_convert(cairo).isoformat(timespec="minutes")}
    return out


def tradingview_quotes(symbols) -> dict:
    """Last price of every stock on the cards (15-min delayed during the session, the close after it), with the
    day's change and the time of the quote. One request. {"SNFC.CA": {price, change_pct, open, high, low,
    volume, prev_close, day, at}}"""
    import json
    import urllib.request
    from zoneinfo import ZoneInfo
    if not symbols:
        return {}
    cols = ["close", "change", "open", "high", "low", "volume", "time", "update_time"]
    body = {"symbols": {"tickers": ["EGX:" + s.replace(".CA", "") for s in symbols]}, "columns": cols}
    req = urllib.request.Request(TV_SCAN, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    cairo, out = ZoneInfo("Africa/Cairo"), {}
    for r in json.load(urllib.request.urlopen(req, timeout=20)).get("data", []):
        d = dict(zip(cols, r.get("d") or []))
        c = d.get("close")
        if not c or c <= 0:
            continue
        t = d.get("update_time") or d.get("time")
        ch = d.get("change")
        out[r["s"].split(":", 1)[1] + ".CA"] = {
            "price": float(c), "change_pct": round(float(ch), 2) if ch is not None else None,
            "open": d.get("open"), "high": d.get("high"), "low": d.get("low"), "volume": d.get("volume"),
            "prev_close": round(float(c) / (1 + float(ch) / 100), 3) if ch is not None else None,
            "day": str(pd.Timestamp(d["time"], unit="s", tz="UTC").tz_convert(cairo).date()) if d.get("time") else None,
            "at": pd.Timestamp(t, unit="s", tz="UTC").tz_convert(cairo).isoformat(timespec="minutes") if t else None}
    return out


def tradingview_profiles() -> dict:
    """Sector, industry, next earnings date and a few fundamentals for every EGX stock (one request).
    Used for the one-position-per-industry guard and as warnings on the decision cards."""
    import json
    import urllib.request
    cols = ["description", "sector", "industry", "earnings_release_next_date", "earnings_release_date", "price_earnings_ttm",
            "return_on_equity", "debt_to_equity", "net_income", "dividends_yield", "market_cap_basic"]
    req = urllib.request.Request(TV_SCAN, data=json.dumps({"columns": cols, "range": [0, 600]}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    out = {}
    for r in json.load(urllib.request.urlopen(req, timeout=30)).get("data", []):
        d = dict(zip(cols, r.get("d") or []))
        sym = r["s"].split(":", 1)[1] + ".CA"
        for k in ("earnings_release_next_date", "earnings_release_date"):
            if d.get(k):
                d[k] = str(pd.Timestamp(d[k], unit="s").date())
        out[sym] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if v is not None}
    return out


def tradingview_column(col) -> dict:
    """One extra TradingView column for every EGX stock: {sym: value} (non-null values only)."""
    import json
    import urllib.request
    req = urllib.request.Request(TV_SCAN, data=json.dumps({"columns": [col], "range": [0, 600]}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    out = {}
    for r in json.load(urllib.request.urlopen(req, timeout=30)).get("data", []):
        v = (r.get("d") or [None])[0]
        if isinstance(v, (int, float)):
            out[r["s"].split(":", 1)[1] + ".CA"] = round(float(v), 3)
    return out


def tradingview_dividends() -> dict:
    """Upcoming / recent ex-dividend dates per EGX stock (separate request: if TradingView rejects the columns,
    the rest of the data is unaffected). {sym: {"ex_date": "YYYY-MM-DD", "amount": x}}"""
    import json
    import urllib.request
    cols = ["ex_dividend_date_upcoming", "dividends_per_share_fq"]
    req = urllib.request.Request(TV_SCAN, data=json.dumps({"columns": cols, "range": [0, 600]}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    out = {}
    for r in json.load(urllib.request.urlopen(req, timeout=30)).get("data", []):
        d = dict(zip(cols, r.get("d") or []))
        if d.get("ex_dividend_date_upcoming"):
            out[r["s"].split(":", 1)[1] + ".CA"] = {"ex_date": str(pd.Timestamp(d["ex_dividend_date_upcoming"], unit="s").date()),
                                                     "amount": d.get("dividends_per_share_fq")}
    return out


def with_live_bar(df: pd.DataFrame, day, bar: dict | None) -> pd.DataFrame:
    """Append today's partial bar when the daily history doesn't have it yet (Yahoo's daily bar lags in session)."""
    if not bar or df.empty or df.index[-1].date() >= day or not bar.get("close", 0) > 0:
        return df
    row = pd.DataFrame({k: [float(bar[k])] for k in ("open", "high", "low", "close", "volume")},
                       index=pd.DatetimeIndex([pd.Timestamp(day)]))
    return pd.concat([df, row])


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


SYNTH_BARS = {"1y": 260, "2y": 520, "3y": 780, "5y": 1300, "10y": 1600}


def _cache_path(cache_dir, s):
    return os.path.join(cache_dir, s.replace(".", "_") + ".csv.gz")


def _cache_save(cache_dir, s, d, src=None):
    try:
        os.makedirs(cache_dir, exist_ok=True)
        d.to_csv(_cache_path(cache_dir, s), compression="gzip", float_format="%.5f")
        if src:   # which feed the copy came from (the research keeps a stock on the same feed between runs)
            with open(_cache_path(cache_dir, s) + ".src", "w") as f:
                f.write(src)
    except Exception:  # noqa: BLE001 - a cache is a convenience
        pass


def egx_calendar(index, max_off=0.05):
    """EGX trades Sunday to Thursday. A history with many Friday/Saturday bars isn't a real EGX feed (test data
    once got committed into the price cache and fed the research a fake 2-year history for one stock)."""
    idx = pd.DatetimeIndex(index)
    return bool(len(idx)) and float(idx.day_of_week.isin([4, 5]).mean()) <= max_off


def _cache_load(cache_dir, s, max_age_days=10):
    """The last good history of a stock, if it isn't older than max_age_days (a source hiccup shouldn't change
    which stocks the research sees, but a stock that stopped trading must eventually drop out)."""
    try:
        p = _cache_path(cache_dir, s)
        if not os.path.exists(p):
            return None
        d = pd.read_csv(p, index_col=0, parse_dates=True, compression="gzip")
        if (pd.Timestamp.now().normalize() - d.index[-1]).days > max_age_days:
            return None
        if not egx_calendar(d.index):
            return None
        return _clean(d)
    except Exception:  # noqa: BLE001
        return None


def _cache_src(cache_dir, s):
    try:
        with open(_cache_path(cache_dir, s) + ".src") as f:
            return f.read().strip()
    except OSError:
        return None


MAX_STEP = 0.30           # the exchange stops a stock at 20% a day


def rest_of_market(symbols, day, before, cache_dir, period="2y"):
    """2.69.0: the stocks the page does not follow (the least traded 30%), only so the evening's models rank tonight inside the same
    market they were trained and tested on. day: tonight's session; before: the session before it. A copy that already reaches
    `before` is used as it is, the rest is downloaded; tonight's bar comes from TradingView where Yahoo is late. {sym: frame}, notes."""
    out, need, notes = {}, [], []
    for s in symbols:
        c = _cache_load(cache_dir, s) if cache_dir else None
        if c is not None and len(c) >= 60 and str(c.index[-1].date()) >= before:
            out[s] = c
        else:
            need.append(s)
    if need:
        got, _, _, notes = fetch_universe("yahoo", period, need, with_index=False, cache_dir=cache_dir)
        out.update(got)
    late = [s for s, f in out.items() if str(f.index[-1].date()) < day]
    if late:
        d = pd.Timestamp(day).date()
        for s, b in tradingview_live(late, d).items():
            f = with_live_bar(out[s], d, b)
            # 2.79.2: some names are quoted on another scale there (ORAS +943%, SEIGA -98% in a day). Without tonight's bar the stock is
            # simply not in tonight's pool, which is right: its price is not known.
            if len(f) > len(out[s]) and abs(float(f["close"].iloc[-1]) / float(out[s]["close"].iloc[-1]) - 1) > MAX_STEP:
                notes = [*notes, f"{s}: tonight's price does not fit its history, left out"]
                continue
            out[s] = f
    return out, notes


def fetch_universe(provider="yahoo", period="1y", symbols=None, with_index=True, cache_dir=None, stable_source=False):
    """Returns (dfs, index_df, index_source, errors). cache_dir: keep each good history and fall back to it when
    both sources fail on a run, so one flaky download doesn't change the universe the research works on."""
    symbols = list(symbols or DEFAULT_SYMBOLS)
    if provider == "yahoo":
        get, get_index = yahoo, (lambda: yahoo(INDEX_SYMBOL, period))
    else:
        nb = SYNTH_BARS.get(period, 400)
        get, get_index = (lambda s, period=None: synthetic(s, n=nb)), (lambda: synthetic("INDEX", n=nb, seed=99))
    dfs, errors = {}, []
    for s in symbols:
        try:
            try:
                d = get(s, period=period)
            except Exception:  # noqa: BLE001 - one retry: a transient Yahoo miss must not switch the stock's source
                if provider != "yahoo":
                    raise
                time.sleep(2)
                d = get(s, period=period)
            if len(d) < 60:
                raise ValueError(f"only {len(d)} bars")
            dfs[s] = d
        except Exception as e:  # keep going; report which symbols failed
            d = None
            if (stable_source and provider == "yahoo" and cache_dir and _cache_src(cache_dir, s) == "yahoo"
                    and (c_ := _cache_load(cache_dir, s, max_age_days=3)) is not None and len(c_) >= 60):
                # research: a stock Yahoo served last time keeps Yahoo's history when Yahoo misses once, instead of
                # switching to TradingView's (a different history moved the whole backtest by 11 points)
                dfs[s] = c_
                errors.append(f"{s}: from cache (Yahoo missed this run)")
            elif provider == "yahoo":  # Yahoo doesn't carry every EGX stock: try TradingView's chart history
                from . import tvhist
                bars = {"1y": 260, "2y": 520, "5y": 1300, "10y": 2600}.get(period, 520)
                d = tvhist.history(s, bars)
            if s in dfs:
                pass
            elif d is not None and len(d) >= 60:
                import datetime as _dt
                from zoneinfo import ZoneInfo
                today = _dt.datetime.now(ZoneInfo("Africa/Cairo")).date()
                d = d[d.index.date < today]  # like Yahoo: no bar for today's unfinished session
                dfs[s] = _clean(d)
                errors.append(f"{s}: from TradingView ({len(d)} bars)")
            elif cache_dir and (c_ := _cache_load(cache_dir, s)) is not None and len(c_) >= 60:
                dfs[s] = c_
                errors.append(f"{s}: from cache (sources failed this run)")
            else:
                errors.append(f"{s}: {str(e)[:100]}")
        cached = any(x.startswith(f"{s}: from cache") for x in errors[-1:])
        if provider == "yahoo" and s in dfs:
            # a bonus issue or split the feed left unadjusted: scale earlier bars so returns stay continuous.
            # Only clean fractions whose new price level holds are touched (engine/corp.py; validated on
            # Actions: 0 false hits over 15 TradingView controls, 8 real unadjusted actions found in Yahoo).
            from . import corp
            dfs[s], acts = corp.adjust(dfs[s])
            if acts:
                errors.append(f"{s}: adjusted " + ", ".join(f"{a['date']} x{a['as_fraction']}" for a in acts))
        if cache_dir and provider == "yahoo" and s in dfs and not cached:   # only real feeds go in the cache
            _cache_save(cache_dir, s, dfs[s], src="tv" if any(x.startswith(f"{s}: from TradingView") for x in errors[-2:]) else provider)
    index_df, src = None, "none"
    if not with_index:
        return dfs, None, src, errors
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
