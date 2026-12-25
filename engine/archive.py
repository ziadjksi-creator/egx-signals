"""Point-in-time archive: one small file per trading day with what the system saw that day (the day's bars for
every stock, the company numbers, market state, and every card with its confidence, committee, news and levels).

Why: price history can be re-downloaded, but company numbers, news and the committee's view can't — sources only
give today's values, so testing them on the past would use information nobody had back then. Keeping our own
daily copy builds an honest history to test those on, and keeps stocks that later get delisted (Yahoo drops them).
"""
import gzip
import json
import os

import numpy as np
import pandas as pd

from . import fair

FUND_KEYS = ("price_earnings_ttm", "pb", "eps", "return_on_equity", "roic", "rev_growth", "ni_growth",
             "debt_to_equity", "current_ratio", "dividends_yield", "market_cap_basic", "industry")
CARD_KEYS = ("symbol", "action", "entry", "entry_max", "stop", "target", "risk_pct", "gain_pct", "score",
             "patterns_ar", "conf", "conf_base", "conf_ref", "conf_rank", "beats_pct", "exp_ret", "exp_ret_ref", "hold", "warn", "peers")


def path_for(root, day):
    return os.path.join(root, str(day)[:4], f"{day}.json.gz")


def save(root, day, dfs, profiles, cards, market=None, market_extra=None, levels=None, news=None, version=None):
    """Write (or improve) the day's snapshot. Returns the path, or None when an existing file already had as
    many stocks (repeated runs after the close don't rewrite it)."""
    p = path_for(root, day)
    bars = {}
    for s, df in dfs.items():
        if len(df) and str(df.index[-1].date()) == str(day):
            r = df.iloc[-1]
            bars[s] = [round(float(r[k]), 4) for k in ("open", "high", "low", "close")] + [float(r["volume"])]
    if os.path.exists(p):
        try:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                old = json.load(f)
            if len(old.get("bars", {})) >= len(bars):
                return None
        except Exception:  # noqa: BLE001 - unreadable file: rewrite it
            pass
    out_cards = []
    for c in cards:
        x = {k: c.get(k) for k in CARD_KEYS if c.get(k) is not None}
        cm = c.get("committee") or {}
        if cm:
            x["committee"] = {"verdict": cm.get("verdict"), "votes": {v["who"]: v["vote"] for v in cm.get("votes", [])}}
        nw = c.get("news") or {}
        if nw.get("score") is not None:
            x["news_score"] = nw["score"]
        if levels and c.get("symbol") in levels:
            x["levels"] = levels[c["symbol"]]
        out_cards.append(x)
    snap = {"date": str(day), "version": version, "market": market, "market_extra": market_extra, "bars": bars,
            "fund": {s: {k: p_[k] for k in FUND_KEYS if p_.get(k) is not None} for s, p_ in (profiles or {}).items()},
            "cards": out_cards}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    raw = json.dumps(snap, ensure_ascii=False, separators=(",", ":"), default=_plain).encode("utf-8")
    with open(p, "wb") as f:  # mtime=0: the same content gives the same bytes (no empty commits)
        f.write(gzip.compress(raw, mtime=0))
    return p


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def load_all(root):
    out = []
    if not os.path.isdir(root):
        return out
    for dp, _, files in os.walk(root):
        for fn in sorted(files):
            if fn.endswith(".json.gz"):
                try:
                    with gzip.open(os.path.join(dp, fn), "rt", encoding="utf-8") as f:
                        out.append(json.load(f))
                except Exception:  # noqa: BLE001
                    continue
    return sorted(out, key=lambda s: s["date"])


def evaluate(root, dfs, hold=10):
    """What each archived card did afterwards (buy at the next session's average price, sell at the close `hold` sessions later),
    grouped by what the system knew that day. Grows by itself as days pass."""
    snaps = load_all(root)
    rows = []
    for s in snaps:
        d = pd.Timestamp(s["date"])
        for c in s.get("cards", []):
            df = dfs.get(c.get("symbol"))
            if df is None:
                continue
            after = df[df.index > d]
            if len(after) < hold:
                continue
            ret = (float(after["close"].iloc[hold - 1]) / float(fair.price(after.iloc[:1]).iloc[0]) - 1) * 100
            pe, med = None, (c.get("peers") or {}).get("pe_med")
            f = (s.get("fund") or {}).get(c["symbol"]) or {}
            if med and isinstance(f.get("price_earnings_ttm"), (int, float)) and f["price_earnings_ttm"] > 0:
                pe = "أرخص من قطاعه" if f["price_earnings_ttm"] <= med else "أغلى من قطاعه"
            conf = c.get("conf_rank", c.get("conf"))   # buckets were set on the reference-cost confidence
            ns = c.get("news_score")
            rows.append({"ret": ret,
                         "اللجنة": (c.get("committee") or {}).get("verdict"),
                         "الثقة": None if conf is None else ("عالية 55+" if conf >= 55 else "وسط" if conf >= 45 else "أقل من 45"),
                         "الأخبار": None if ns is None else ("إيجابية" if ns > 0.2 else "سلبية" if ns < -0.2 else "محايدة"),
                         "التقييم": pe})
    res = {"days": len(snaps), "first": snaps[0]["date"] if snaps else None, "cards": len(rows), "groups": {}}
    if not rows:
        return res
    t = pd.DataFrame(rows)
    for col in ("اللجنة", "الثقة", "الأخبار", "التقييم"):
        g = t.dropna(subset=[col]).groupby(col)["ret"]
        res["groups"][col] = {k: {"n": int(v.size), "avg_ret_pct": round(float(v.mean()), 2),
                                  "win_pct": round(float((v > 0).mean() * 100), 1)} for k, v in g}
    return res
