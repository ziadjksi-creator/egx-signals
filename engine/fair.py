"""2.62.0: the price a person can really get.

The daily feed's "open" for EGX equals the previous close on about 4 liquid stock-days out of 5 (the exchange publishes the
previous close when no opening auction price forms). Every test here bought "at the next open", so most of those trades were
booked at yesterday's close: a price that is gone by the time the evening's signal can be acted on. After a signal the next
session's average price is about half a percent higher, and that half percent was the whole edge the pattern system showed.

From 2.62.0 a trade decided in the evening is priced at the next session's average price, (high + low + close) / 3, both when
buying and when selling: what an ordinary order spread over the day pays. It is neither the best nor the worst of the day.
"""
import numpy as np

STALE_EPS = 1e-6


def price(df):
    """The session's average price, one number per day."""
    return (df["high"] + df["low"] + df["close"]) / 3


def with_fair_open(frames):
    """The same price frames with the open replaced by the session's average price (for measuring only)."""
    return {s: f.assign(open=price(f)) for s, f in frames.items()}


def stale_open_pct(frames, last=250):
    """Share of traded stock-days whose open is exactly the previous close, in % (the reason this file exists)."""
    same = n = 0
    for f in frames.values():
        g = f.iloc[-last - 1:]
        o, c, v = (g[k].to_numpy(float) for k in ("open", "close", "volume"))
        ok = (v[1:] > 0) & (o[1:] > 0) & (c[:-1] > 0)
        same += int((np.abs(o[1:][ok] / c[:-1][ok] - 1) < STALE_EPS).sum())
        n += int(ok.sum())
    return round(100 * same / n, 1) if n else None


def stocks_at_fair(stocks, mkt, fee):
    """Copies of the prepared stocks that buy and sell at the fair price. The skip rule (a stock opening too high) stays as
    the live system applies it, on the published open."""
    from . import knowledge
    out = []
    for st in stocks:
        s2 = dict(st, open=(st["high"] + st["low"] + st["close"]) / 3)
        knowledge.day_returns(s2, mkt["liq"][st["sym"]], fee)
        s2["valid"] = s2["valid"] & st["valid"]
        s2["gap_ok"] = st["gap_ok"]
        out.append(s2)
    return out


def _mean(a):
    a = [x for x in a if x is not None]
    return round(float(np.mean(a)), 3) if a else None


def pattern_test(stocks, mkt, kb, ykbs, real, wf_summary, capital, slots, fee, last):
    """The pattern system chosen exactly as it chooses today (each year from the years before it), but bought and sold at a
    price a person can get. real / wf_summary: research_run's own account runner and yearly summary."""
    import pandas as pd
    from . import knowledge
    S = stocks_at_fair(stocks, mkt, fee)
    ret = pd.concat([pd.Series(st["ret"][st["valid"]], index=st["dates"][st["valid"]]) for st in S])
    base = ret.groupby(level=0).mean()
    tab = {p["name"]: p for p in knowledge.pattern_table(S, base, kb["_split"])}
    used = [p for p in kb["patterns"] if p["direction"] > 0 and p["is_selected"]]
    bulls = [p for p in tab.values() if p["direction"] > 0]
    rows = []
    for y, kby, end in ykbs:
        C = knowledge._candidates(S, kby, True, end=end)
        r = real(S, mkt, kby, C, capital, slots, n_random=20)
        rows.append({"year": y, "patterns": len(C["sel"]), "trades": r.get("trades", 0), "avg_ret_pct": r.get("avg_ret_pct"),
                     "win_rate_pct": r.get("win_rate_pct"), "account_pct": r.get("total_return_pct"),
                     "index_pct": r.get("index_buy_hold_pct"), "max_drawdown_pct": r.get("max_drawdown_pct"),
                     "partial": bool(end > last)})
    ws = wf_summary(rows)
    known = bool(ws and ws.get("cagr_pct") is not None)      # too little history to say either way: None, never "lost"
    return {"walk_forward": rows, "wf_summary": ws, "tested": len(bulls), "used": len(used),
            "passed_feed": len(used), "passed_fair": sum(1 for p in bulls if p["is_selected"]),
            "edge_feed_pct": _mean([p["full"].get("edge_pct") for p in used]),
            "edge_fair_pct": _mean([(tab.get(p["name"]) or {}).get("full", {}).get("edge_pct") for p in used]),
            "ok": bool(ws["cagr_pct"] > 0 and any(tab[p["name"]]["is_selected"] for p in used if p["name"] in tab)) if known else None}
