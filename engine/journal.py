"""Paper-trading journal: every FINAL executive decision is recorded, then followed with real prices
using exactly the backtest's rules: enter at the next open unless it opens above entry_max,
exit at the stop or target (a gap through either fills at the open) or after 10 sessions."""
import datetime as dt
import math
import pandas as pd
from .strategy import FEE_PCT_PER_SIDE

MAX_HOLD = 10
MAX_POS = 2
REASON_AR = {"target": "وصل الهدف", "stop": "ضرب وقف الخسارة", "timeout": "عدّى 10 جلسات من غير هدف أو وقف",
             "skipped": "فتح فوق حد الدخول، الصفقة اتلغت"}
CLOSED = ("win", "loss", "skipped")


def new_journal():
    return {"positions": []}


def active(journal):
    return [p for p in journal["positions"] if p["status"] in ("pending", "open")]


def record(journal, eligible, signal_date, max_pos=MAX_POS):
    """Take the executive's ranked eligible list; fill free slots like the backtest (max 2 open, one per stock)."""
    have = {p["id"] for p in journal["positions"]}
    held = {p["symbol"] for p in active(journal)}
    free = max_pos - len(active(journal))
    added = []
    for d in eligible:
        if free <= 0:
            break
        pid = f"{signal_date}:{d['symbol']}"
        if pid in have or d["symbol"] in held:
            continue
        pos = {"id": pid, "symbol": d["symbol"], "signal_date": signal_date, "entry_ref": d["entry"],
               "entry_max": d["entry_max"], "risk_pct": d["risk_pct"], "gain_pct": d["gain_pct"],
               "patterns_ar": d.get("patterns_ar", []), "status": "pending"}
        journal["positions"].append(pos)
        added.append(pos)
        held.add(d["symbol"])
        free -= 1
    return added


def _close(pos, date, px, reason, k, fee):
    ret = (px / pos["entry_price"] - 1) * 100 - 2 * fee
    pos.update(status="win" if ret > 0 else "loss", exit_date=str(date.date()), exit_price=round(float(px), 4),
               exit_reason=reason, ret=round(float(ret), 2), days=int(k + 1))
    for key in ("last_price", "unrealized_pct"):
        pos.pop(key, None)
    return reason


def evaluate(pos, df, fee=FEE_PCT_PER_SIDE):
    """Update one position from daily bars. Returns the exit reason if the position closed on this update."""
    if pos["status"] in CLOSED:
        return None
    after = df[df.index > pd.Timestamp(pos["signal_date"])]
    if after.empty:
        return None
    o, h, l, c = (after[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    if pos["status"] == "pending":
        if o[0] > pos["entry_max"]:
            pos.update(status="skipped", entry_date=str(after.index[0].date()), exit_reason="skipped")
            return "skipped"
        pos.update(status="open", entry_date=str(after.index[0].date()), entry_price=round(float(o[0]), 4))
    entry = pos["entry_price"]
    stop, target = entry * (1 - pos["risk_pct"] / 100), entry * (1 + pos["gain_pct"] / 100)
    pos["stop_price"], pos["target_price"] = round(stop, 4), round(target, 4)
    for k in range(min(MAX_HOLD, len(o))):
        if o[k] <= stop:
            return _close(pos, after.index[k], o[k], "stop", k, fee)
        if l[k] <= stop:
            return _close(pos, after.index[k], stop, "stop", k, fee)
        if o[k] >= target:
            return _close(pos, after.index[k], o[k], "target", k, fee)
        if h[k] >= target:
            return _close(pos, after.index[k], target, "target", k, fee)
    if len(o) >= MAX_HOLD:
        return _close(pos, after.index[MAX_HOLD - 1], c[MAX_HOLD - 1], "timeout", MAX_HOLD - 1, fee)
    pos.update(last_price=round(float(c[-1]), 4), unrealized_pct=round(float((c[-1] / entry - 1) * 100 - 2 * fee), 2),
               days=int(len(o)))
    return None


def summary(journal, backtest_avg=None):
    P = journal["positions"]
    closed = [p for p in P if p["status"] in ("win", "loss")]
    rets = [p["ret"] for p in closed]
    eq = 1.0
    for p in sorted(closed, key=lambda p: p["exit_date"]):
        eq *= 1 + p["ret"] / 100 / MAX_POS  # each trade used half the money (2 slots), like the backtest
    return {"since": min((p["signal_date"] for p in P), default=None), "closed": len(closed),
            "wins": sum(1 for r in rets if r > 0), "win_rate_pct": round(100 * sum(1 for r in rets if r > 0) / len(rets), 1) if rets else None,
            "avg_ret_pct": round(sum(rets) / len(rets), 2) if rets else None,
            "total_pct": round((eq - 1) * 100, 2) if rets else None,
            "open": sum(1 for p in P if p["status"] == "open"), "pending": sum(1 for p in P if p["status"] == "pending"),
            "skipped": sum(1 for p in P if p["status"] == "skipped"), "backtest_avg_ret_pct": backtest_avg}


def recent_exits(journal, today, days=5):
    """Closed/cancelled positions from the last few days, for alerts (the app de-duplicates by id)."""
    cut = str((pd.Timestamp(today) - pd.Timedelta(days=days)).date())
    out = []
    for p in journal["positions"]:
        d = p.get("exit_date") or (p.get("entry_date") if p["status"] == "skipped" else None)
        if p["status"] in CLOSED and d and d >= cut:
            out.append({"id": p["id"], "symbol": p["symbol"], "reason_ar": REASON_AR.get(p.get("exit_reason"), ""),
                        "price": p.get("exit_price"), "ret": p.get("ret"), "date": d, "status": p["status"]})
    return out


def market_session(now_utc):
    """'open' during the EGX session (Sun-Thu 10:00-14:30 Cairo, plus a 15-min data-delay margin), else 'closed'."""
    from zoneinfo import ZoneInfo
    t = now_utc.astimezone(ZoneInfo("Africa/Cairo"))
    trading_day = t.weekday() in (6, 0, 1, 2, 3)  # Sun..Thu
    return "open" if trading_day and dt.time(9, 45) <= t.time() < dt.time(14, 50) else "closed"


def last_trading_day(local_date):
    d = pd.Timestamp(local_date)
    while d.weekday() in (4, 5):  # Fri, Sat
        d -= pd.Timedelta(days=1)
    return str(d.date())
