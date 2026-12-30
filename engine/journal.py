"""Paper-trading journal: every FINAL executive decision is recorded, then followed with real prices
using the plan the card gives: a limit order up to entry_max for the next session, filled at that session's average price
(at entry_max if the average was above it), cancelled if the price never came down to entry_max; then exit at the stop or
target (a gap through either fills at the open) or after 10 sessions. 2.69.0: until then the fill was the feed's open, which is
yesterday's close on about 4 days in 5 (engine/fair.py), a price nobody could still get."""
import math
import datetime as dt
import pandas as pd
from .strategy import FEE_PCT_PER_SIDE
from . import costs, money
from .calendar_egx import Calendar
from zoneinfo import ZoneInfo


def cairo_today():
    """Today's date in Cairo (the runners' clock is UTC: just after midnight in Cairo it is still yesterday there)."""
    return dt.datetime.now(ZoneInfo("Africa/Cairo")).date()

CAL = Calendar()          # run.py replaces it with the learned calendar (news + data)


def set_calendar(cal):
    global CAL
    CAL = cal

MAX_HOLD = 10
MAX_POS = 2
REASON_AR = {"target": "وصل الهدف", "stop": "ضرب وقف الخسارة", "timeout": "عدّى 10 جلسات من غير هدف أو وقف",
             "skipped": "السعر فضل فوق حد الدخول طول الجلسة، الصفقة اتلغت",
             "held": "السهم كان لسه ماسكينه من صفقة قبلها، فالتانية اتشالت",
             "corp": "الشركة عملت زيادة رأس مال أو توزيع أسهم، فالسعر اتعدّل. دي مش خسارة ولا مكسب، والصفقة اتشالت من الحساب"}
CLOSED = ("win", "loss", "skipped")


def new_journal():
    return {"positions": []}


def active(journal):
    return [p for p in journal["positions"] if p["status"] in ("pending", "open")]


def record(journal, eligible, signal_date, max_pos=MAX_POS, capital=None):
    """Take the executive's ranked approvals; fill free slots like the backtest (max positions, one per stock).
    With shares and capital known, the trade is followed with real Thndr costs on its EGP amount."""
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
               "stop_ref": d.get("stop"), "target_ref": d.get("target"),
               "patterns_ar": d.get("patterns_ar", []), "status": "pending"}
        if d.get("shares") and capital:
            pos.update(shares=int(d["shares"]), capital=float(capital))
        # what the system thought at entry, so live results can later show which signals really matter
        pos["at_entry"] = {"conf": d.get("conf"), "exp_ret": d.get("exp_ret"), "beats_pct": d.get("beats_pct"),
                           "news": (d.get("news") or {}).get("score"),
                           "committee": (d.get("committee") or {}).get("verdict"), "earnings_soon": earnings_soon(d)}
        journal["positions"].append(pos)
        added.append(pos)
        held.add(d["symbol"])
        free -= 1
    return added


def trade_cost_pct(pos, entry, exit_px, fee=FEE_PCT_PER_SIDE):
    """Round-trip cost in % of the money put in: real Thndr fees + slippage when the share count is known."""
    if pos.get("shares"):
        value = pos["shares"] * entry
        return costs.round_trip_pct(value, pos["shares"] * exit_px) + 2 * costs.SLIPPAGE_PCT
    return 2 * fee


def _close(pos, date, px, reason, k, fee):
    cost = trade_cost_pct(pos, pos["entry_price"], px, fee)
    ret = (px / pos["entry_price"] - 1) * 100 - cost
    pos["cost_pct"] = round(float(cost), 3)
    pos.update(status="win" if ret > 0 else "loss", exit_date=str(date.date()), exit_price=round(float(px), 4),
               exit_reason=reason, ret=round(float(ret), 2), days=int(k + 1))
    for key in ("last_price", "unrealized_pct"):
        pos.pop(key, None)
    return reason


def broken_day(df, since, until=None):
    """2.99.1: the first session after `since` (up to `until`) whose whole range lies further from the close before it than a session on EGX
    can go (20%): a capital increase or bonus shares the feed has not adjusted yet, not trading. ELEC went 1.56 -> 0.89 on 29 Dec 2026 that
    way and three paper trades were booked as -42%. None when there is none."""
    h, lo, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    for i in range(1, len(df)):
        d = df.index[i]
        if d <= pd.Timestamp(since) or (until and d > pd.Timestamp(until)):
            continue
        if c[i - 1] > 0 and (0 < h[i] < c[i - 1] * (1 - DAY_MOST) or lo[i] > c[i - 1] * (1 + DAY_MOST)):
            return str(d.date())
    return None


DAY_MOST = 0.22       # the exchange stops a stock at 20% a day; a little room for rounding
OUTCOME = ("entry_date", "entry_price", "exit_date", "exit_price", "ret", "days", "cost_pct", "last_price", "unrealized_pct", "due_today",
           "stop_price", "target_price")


def set_aside(pos, day):
    for k in OUTCOME:
        pos.pop(k, None)
    pos.update(status="skipped", exit_reason="corp", corp_day=day, fp=1)


def uncorp(pos, df):
    """A paper trade already closed over such a session gives no result: it is set aside, the row stays. The feed may have rescaled its history
    since, and then the jump is gone from the bars but still in the trade: bought on the old scale and sold on the new one (2.99.2)."""
    if pos.get("status") not in ("win", "loss") or df is None or df.empty or not pos.get("exit_date"):
        return False
    day = broken_day(df, pos["signal_date"], pos["exit_date"])
    if not day and pos.get("entry_date") and pos.get("entry_price") and pos.get("exit_price"):
        try:
            a, b = (float(df.loc[pd.Timestamp(pos[f"{k}_date"]), ["high", "low", "close"]].mean()) for k in ("entry", "exit"))
        except (KeyError, TypeError, ValueError):
            a = b = 0
        if a > 0 and b > 0 and abs((pos["exit_price"] / b) / (pos["entry_price"] / a) - 1) > DAY_MOST:
            day = pos["exit_date"]
    if day:
        set_aside(pos, day)
    return bool(day)


def reprice(pos, df):
    """A paper trade booked before 2.69.0 at the feed's open is followed again from its signal, once, at a price a person could get."""
    if pos.get("fp") or pos["status"] == "pending" or df is None or df.empty or df.index[0] > pd.Timestamp(pos["signal_date"]):
        return
    for k in ("entry_date", "entry_price", "exit_date", "exit_price", "exit_reason", "ret", "days", "cost_pct", "last_price",
              "unrealized_pct", "due_today", "stop_price", "target_price"):
        pos.pop(k, None)
    pos["status"] = "pending"


def one_at_a_time(positions):
    """A paper book holds a stock once. Following the old trades again (reprice) kept some of them open for longer, so a
    second trade on the same stock, booked while the first one now turns out to be still running, would never have been
    taken: it is set aside as skipped, without a result (2.69.1)."""
    last = {}
    for p in sorted(positions, key=lambda x: (x["signal_date"], str(x.get("id")))):
        if p["status"] == "skipped":
            continue
        q = last.get(p["symbol"])
        if q and (q["status"] in ("pending", "open") or (q.get("exit_date") or "") > p["signal_date"]):
            for k in ("entry_date", "entry_price", "exit_date", "exit_price", "ret", "days", "cost_pct", "last_price", "unrealized_pct",
                      "due_today", "stop_price", "target_price"):
                p.pop(k, None)
            p.update(status="skipped", exit_reason="held", fp=1)
            continue
        last[p["symbol"]] = p


def evaluate(pos, df, fee=FEE_PCT_PER_SIDE, final_bar=True):
    """Update one position from daily bars. Returns the exit reason if the position closed on this update.
    final_bar=False means the last bar is today's unfinished session: stop/target touches count (they really
    happened), but the 10-session time exit waits for the close, and the position is flagged due_today."""
    if pos["status"] in CLOSED:
        return None
    if df is None or df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return None
    after = df[df.index > pd.Timestamp(pos["signal_date"])]
    after = after[after[["open", "high", "low", "close"]].notna().all(axis=1) & (after["open"] > 0)]   # no bad bars
    if after.empty:
        return None
    day = broken_day(df, pos["signal_date"])
    if day:      # what was over before that session stands; what was still running has no result
        done = evaluate(pos, df[df.index < pd.Timestamp(day)], fee)
        if done:
            return done
        set_aside(pos, day)
        return "corp"
    o, h, l, c = (after[k].to_numpy(dtype=float, copy=True) for k in ("open", "high", "low", "close"))
    # pending AND open: the entry bar is re-read every run, so an entry first seen on the delayed live bar
    # is corrected once the official daily bar arrives
    if pos["status"] in ("pending", "open"):
        if min(o[0], l[0]) > pos["entry_max"]:
            pos.update(status="skipped", entry_date=str(after.index[0].date()), exit_reason="skipped", fp=1)
            return "skipped"
        o[0] = min((h[0] + l[0] + c[0]) / 3, pos["entry_max"])
        pos.update(status="open", entry_date=str(after.index[0].date()), entry_price=round(float(o[0]), 4), fp=1)
    mh = int(pos.get("max_hold") or MAX_HOLD)   # a book can hold shorter (the momentum-burst test: 3 sessions)
    entry = pos["entry_price"]
    stop, target = entry * (1 - pos["risk_pct"] / 100), entry * (1 + pos["gain_pct"] / 100)
    pos["stop_price"], pos["target_price"] = round(stop, 4), round(target, 4)
    for k in range(min(mh, len(o))):
        if o[k] <= stop:
            return _close(pos, after.index[k], o[k], "stop", k, fee)
        if l[k] <= stop:
            return _close(pos, after.index[k], stop, "stop", k, fee)
        if o[k] >= target:
            return _close(pos, after.index[k], o[k], "target", k, fee)
        if h[k] >= target:
            return _close(pos, after.index[k], target, "target", k, fee)
    if len(o) > mh or (len(o) == mh and final_bar):
        return _close(pos, after.index[mh - 1], c[mh - 1], "timeout", mh - 1, fee)
    pos.update(last_price=round(float(c[-1]), 4),
               unrealized_pct=round(float((c[-1] / entry - 1) * 100 - trade_cost_pct(pos, entry, c[-1], fee)), 2),
               days=int(len(o)), due_today=bool(len(o) == mh and not final_bar))
    return None


def weight(p):
    """Share of the account the trade used: its EGP amount / capital, or one slot of the old 2-slot model."""
    if p.get("shares") and p.get("capital") and p.get("entry_price"):
        return min(1.0, p["shares"] * p["entry_price"] / p["capital"])
    return 1 / MAX_POS


def curve(journal):
    """Realized account value (start = 1) after each closed trade, in exit order."""
    eq, out = 1.0, []
    for p in sorted((p for p in journal["positions"] if p["status"] in ("win", "loss")), key=lambda p: p["exit_date"]):
        eq *= 1 + p["ret"] / 100 * weight(p)
        out.append((p["exit_date"], eq))
    return out


def paused_until(journal, today):
    """Circuit breaker on the journal's own record (same rule as the backtest): end date of a pause, or None."""
    u = money.paused_until(curve(journal), today)
    return str(u) if u else None


def summary(journal, backtest_avg=None):
    P = journal["positions"]
    closed = [p for p in P if p["status"] in ("win", "loss")]
    rets = [p["ret"] for p in closed]
    cv = curve(journal)
    eq = cv[-1][1] if cv else 1.0
    peak = max([1.0] + [e for _, e in cv])
    return {"since": min((p["signal_date"] for p in P), default=None), "closed": len(closed),
            "wins": sum(1 for r in rets if r > 0), "win_rate_pct": round(100 * sum(1 for r in rets if r > 0) / len(rets), 1) if rets else None,
            "avg_ret_pct": round(sum(rets) / len(rets), 2) if rets else None,
            "total_pct": round((eq - 1) * 100, 2) if rets else None,
            "drawdown_pct": round((eq / peak - 1) * 100, 2) if rets else None,
            "avg_cost_pct": round(sum(p.get("cost_pct", 0) for p in closed) / len(closed), 2) if closed else None,
            "open": sum(1 for p in P if p["status"] == "open"), "pending": sum(1 for p in P if p["status"] == "pending"),
            "skipped": sum(1 for p in P if p["status"] == "skipped"), "backtest_avg_ret_pct": backtest_avg}


def recent_exits(journal, today, days=5):
    """Closed/cancelled positions from the last few days, for alerts (the app de-duplicates by id)."""
    cut = str((pd.Timestamp(today) - pd.Timedelta(days=days)).date())
    out = []
    for p in journal["positions"]:
        d = p.get("exit_date") or ((p.get("entry_date") or p.get("corp_day")) if p["status"] == "skipped" else None)
        if p["status"] in CLOSED and d and d >= cut:
            out.append({"id": p["id"], "symbol": p["symbol"], "reason_ar": REASON_AR.get(p.get("exit_reason"), ""),
                        "price": p.get("exit_price"), "ret": p.get("ret"), "date": d, "status": p["status"]})
    return out


def next_trading_day(after_date):
    """ISO date of the first trading day after `after_date` (weekends and known EGX holidays skipped)."""
    return CAL.next_trading_day(after_date).isoformat()


def next_open_ms(after_date):
    """Epoch ms of 09:55 Cairo on the first trading day after `after_date` (Fri/Sat skipped; holidays not)."""
    from zoneinfo import ZoneInfo
    d = CAL.next_trading_day(after_date)
    return int(dt.datetime(d.year, d.month, d.day, 9, 55, tzinfo=ZoneInfo("Africa/Cairo")).timestamp() * 1000)


def _close_txt(day=None):
    h, m = CAL.close_time(day or cairo_today())
    return f"بيع قبل نهاية الجلسة الساعة {h - 12 if h > 12 else h}:{m:02d} بتوقيت مصر، حسب الخطة."


def _f(x):
    return "-" if x is None else (f"{x:.3f}" if x < 2 else f"{x:.2f}")


def alerts(journal, session, bar_date, now_ms):
    """Alarm events for the phone: new trade, time to execute (09:55), last day, and exits. Stable ids."""
    out = []
    for p in journal["positions"]:
        sym, pid = p["symbol"].replace(".CA", ""), p["id"]
        if p["status"] == "pending":
            ref = p.get("entry_ref") or p["entry_max"] / 1.015
            stop = p.get("stop_ref") or ref * (1 - p.get("risk_pct", 0) / 100)
            tgt = p.get("target_ref") or ref * (1 + p.get("gain_pct", 0) / 100)
            plan = f"اشتري بأمر محدد لحد {_f(p['entry_max'])} • وقف {_f(stop)} • هدف {_f(tgt)}"
            if p.get("shares"):
                fee = 2 * costs.order_cost(p["shares"] * ref)
                plan += f" • الكمية {p['shares']} سهم • عمولة البيع والشراء حوالي {fee:.0f} جنيه"
            at, day = next_open_ms(p["signal_date"]), next_trading_day(p["signal_date"])
            while now_ms and now_ms > at + 8 * 3600_000:  # that open passed with no bar: holiday -> next one
                at, day = next_open_ms(day), next_trading_day(day)
            oid = "open:" + pid + ("" if day == next_trading_day(p["signal_date"]) else ":" + day)
            if not now_ms or now_ms < next_open_ms(p["signal_date"]):  # after the open time only the execution alarm is still relevant
                out.append({"id": "new:" + pid, "type": "entry", "symbol": p["symbol"], "at": 0,
                            "title": f"صفقة جديدة: {sym}", "body": "تتنفذ في افتتاح الجلسة الجاية. " + plan
                            + f" • بيانات إقفال {p['signal_date']} • تحليل آلي مش توصية"})
            out.append({"id": oid, "type": "entry", "symbol": p["symbol"], "at": at,
                        "title": f"وقت التنفيذ: {sym}", "body": "السوق بيفتح الساعة 10 الصبح بتوقيت مصر. " + plan})
        elif p["status"] == "open":
            if p.get("due_today"):
                out.append({"id": "due:" + pid, "type": "exit", "symbol": p["symbol"], "at": 0,
                            "title": f"النهارده آخر يوم: {sym}", "body": _close_txt()})
            elif p.get("days") == MAX_HOLD - 1 and session == "closed" and bar_date:
                out.append({"id": "due-am:" + pid, "type": "exit", "symbol": p["symbol"], "at": next_open_ms(bar_date),
                            "title": f"النهارده آخر يوم: {sym}", "body": _close_txt(next_trading_day(bar_date))})
    for x in recent_exits(journal, bar_date or cairo_today().isoformat(), days=3):
        sym = x["symbol"].replace(".CA", "")
        res = f" ({x['ret']:+.2f}%)" if x.get("ret") is not None else ""
        body = {"target": f"وصل الهدف عند {_f(x['price'])}{res}. لو ما حطيتش أمر بيع عند الهدف، بيع دلوقتي.",
                "stop": f"ضرب وقف الخسارة عند {_f(x['price'])}{res}. بيع دلوقتي عشان الخسارة ما تكبرش.",
                "timeout": f"عدّى 10 جلسات من غير هدف أو وقف{res}. بيع حسب الخطة.",
                "skipped": "السعر فضل فوق حد الدخول طول الجلسة. متشتريش، الصفقة اتلغت."}
        reason = next((p.get("exit_reason") for p in journal["positions"] if p["id"] == x["id"]), "")
        out.append({"id": "exit:" + x["id"], "type": "exit", "symbol": x["symbol"], "at": 0,
                    "title": ("اتلغت صفقة: " if x["status"] == "skipped" else "اخرج من: ") + sym,
                    "body": body.get(reason, x["reason_ar"])})
    return out


def market_session(now_utc):
    """'open' during the EGX session (Sun-Thu 10:00-14:30 Cairo, plus a 15-min data-delay margin), else 'closed'."""
    from zoneinfo import ZoneInfo
    t = now_utc.astimezone(ZoneInfo("Africa/Cairo"))
    if not CAL.is_trading_day(t.date()):          # weekend or a known EGX holiday
        return "closed"
    h, m = CAL.close_time(t.date())               # 14:30, or 13:30 in Ramadan; +20 min for the data delay
    end = dt.time(h, m + 20) if m + 20 < 60 else dt.time(h + 1, m - 40)
    return "open" if dt.time(9, 45) <= t.time() < end else "closed"


def last_trading_day(local_date):
    d = pd.Timestamp(local_date).date()
    while not CAL.is_trading_day(d):
        d -= dt.timedelta(days=1)
    return str(d)


def earnings_soon(d):
    """Was the company's results date (TradingView's next earnings date) within 7 days when the signal came?
    History has no earnings dates, so this can't be backtested: it is recorded on every live entry and the
    earnings filter is judged on those trades (by_factor) before it is allowed to block anything."""
    return any("نتائج أعمال" in str(w) for w in (d.get("warn") or []))


def by_factor(journal):
    """Live check of the extra signals (can't be backtested): average result of closed trades split by the
    committee verdict, the news tone and the model's ranking at entry."""
    rows = [p for p in journal["positions"] if p.get("status") in ("win", "loss") and p.get("ret") is not None and p.get("at_entry")]
    if not rows:
        return {"closed": 0}
    def grp(fn):
        g = {}
        for p in rows:
            k = fn(p["at_entry"])
            if k is None:
                continue
            g.setdefault(k, []).append(p["ret"])
        return {k: {"n": len(v), "avg_ret_pct": round(sum(v) / len(v), 2), "win_pct": round(100 * sum(x > 0 for x in v) / len(v))}
                for k, v in g.items()}
    return {"closed": len(rows),
            "committee": grp(lambda a: a.get("committee")),
            "news": grp(lambda a: None if a.get("news") is None else ("positive" if a["news"] > 0.2 else "negative" if a["news"] < -0.2 else "neutral")),
            "rank": grp(lambda a: None if a.get("beats_pct") is None else ("top" if a["beats_pct"] >= 70 else "rest")),
            "earnings": grp(lambda a: None if a.get("earnings_soon") is None else ("soon" if a["earnings_soon"] else "clear"))}


DRIFT_MIN_TRADES = 10
DRIFT_Z = -2.0


def drift(journal, bt_trades):
    """Is live (paper) trading doing what the backtest said? Compares the closed paper trades' average with the
    backtest's trade distribution at the same account size. After DRIFT_MIN_TRADES trades, an average more than
    2 standard errors below the backtest's pauses new entries until it recovers above -1."""
    rets = [p["ret"] for p in journal["positions"] if p["status"] in ("win", "loss") and p.get("ret") is not None]
    bt = [t["r"] for t in (bt_trades or []) if t.get("r") is not None]
    out = {"n": len(rets), "min_trades": DRIFT_MIN_TRADES, "live_mean": round(sum(rets) / len(rets), 2) if rets else None,
           "bt_mean": round(sum(bt) / len(bt), 2) if bt else None, "z": None, "status": "collecting", "pause": False}
    if len(bt) < 30:
        return out
    m = sum(bt) / len(bt)
    sd = (sum((x - m) ** 2 for x in bt) / (len(bt) - 1)) ** 0.5
    # 2.52.4, information only: how many closed trades a record needs before an average as good as the
    # backtest's would sit 2 standard errors above zero (a minimum track record length on the trade scale).
    # It changes no rule; it says how far a small paper record is from proving anything.
    out["trades_to_tell"] = (min(9999, math.ceil((2 * sd / m) ** 2)) if m > 0 else None) if sd > 0 else None
    if len(rets) < DRIFT_MIN_TRADES:
        return out
    z = (out["live_mean"] - m) / (sd / len(rets) ** 0.5) if sd > 0 else 0.0
    out["z"] = round(z, 2)
    prev = journal.get("drift_pause", False)
    pause = z < DRIFT_Z or (prev and z < -1.0)          # hysteresis: stay paused until clearly recovered
    journal["drift_pause"] = pause
    out["pause"] = pause
    out["status"] = "worse" if z < DRIFT_Z else ("better" if z > 2 else "in_line")
    return out

# ---------- the shadow book ----------
# The journal above follows the trades the ACCOUNT could afford: two at a time, so about seven a month, and
# twenty closed trades take roughly three months to collect. That wait is about the money management, not
# about whether the signal works. The shadow book follows EVERY approved signal, with no slot limit and a
# fixed notional, so the signal itself is judged on several times more closed trades in the same weeks.
# It is not what you would have traded - you cannot buy them all - so the two records are never mixed.
SHADOW_CAPITAL = 10000.0


def record_shadow(journal, approved, signal_date, capital=SHADOW_CAPITAL, book_name="shadow", keep=400):
    book = journal.setdefault(book_name, {"positions": []})
    have = {p["id"] for p in book["positions"]}
    held = {p["symbol"] for p in book["positions"] if p["status"] in ("pending", "open")}
    added = []
    for d in approved:
        pid = f"{signal_date}:{d['symbol']}"
        if pid in have or d["symbol"] in held or not d.get("entry"):
            continue
        try:
            e_ = float(d["entry"])
        except (TypeError, ValueError):
            continue
        if not (e_ > 0 and e_ == e_ and e_ != float("inf")) or not d.get("entry_max") or not d.get("risk_pct") or not d.get("gain_pct"):
            continue   # a signal without a usable price can't be followed
        shares = int(capital // e_) or 1
        pos = {"id": pid, "symbol": d["symbol"], "signal_date": signal_date, "entry_ref": d["entry"],
               "entry_max": d["entry_max"], "risk_pct": d["risk_pct"], "gain_pct": d["gain_pct"],
               "shares": shares, "capital": capital, "status": "pending",
               "at_entry": {"conf": d.get("conf"), "exp_ret": d.get("exp_ret"), "beats_pct": d.get("beats_pct"),
                            "committee": (d.get("committee") or {}).get("verdict"), "earnings_soon": earnings_soon(d)}}
        if d.get("max_hold"):
            pos["max_hold"] = int(d["max_hold"])
        if d.get("gated") is not None:
            pos["gated"] = bool(d["gated"])
        if d.get("idea_key"):   # the ideas book: which idea the trade belongs to, so each idea is judged on its own record
            pos["idea_key"], pos["idea"] = d["idea_key"], str(d.get("idea") or "")[:80]
        book["positions"].append(pos)
        added.append(pos)
        held.add(d["symbol"])
    book["positions"] = book["positions"][-keep:]
    return added


def shadow_summary(journal, backtest_avg=None, book_name="shadow"):
    book = journal.get(book_name) or {"positions": []}
    closed = [p for p in book["positions"] if p["status"] in ("win", "loss") and p.get("ret") is not None]
    rets = [p["ret"] for p in closed]
    out = {"closed": len(closed), "open": sum(1 for p in book["positions"] if p["status"] in ("pending", "open")),
           "skipped": sum(1 for p in book["positions"] if p["status"] == "skipped"),
           "win_rate_pct": round(100 * sum(r > 0 for r in rets) / len(rets), 1) if rets else None,
           "avg_ret_pct": round(sum(rets) / len(rets), 2) if rets else None,
           "backtest_avg_ret_pct": backtest_avg, "notional": SHADOW_CAPITAL}
    if closed:
        out["since"] = min(p["signal_date"] for p in closed)
        per_month = {}
        for p in closed:
            per_month[p["signal_date"][:7]] = per_month.get(p["signal_date"][:7], 0) + 1
        out["per_month"] = round(sum(per_month.values()) / max(1, len(per_month)), 1)
    return out


def paper_summary(journal, book_name="signals", bench=None):
    """The all-signals paper book against the backtest's own per-signal average, compared BEFORE costs
    (the costs differ by account size; the signal's quality doesn't). Split by whether the market gate was
    closed that day, so it also shows forward whether staying out was right."""
    P = (journal.get(book_name) or {}).get("positions", [])
    closed = [p for p in P if p["status"] in ("win", "loss") and p.get("ret") is not None]

    def part(rows):
        if not rows:
            return {"closed": 0}
        g = [p["ret"] + p.get("cost_pct", 0) for p in rows]
        return {"closed": len(rows), "win_rate_pct": round(100 * sum(1 for p in rows if p["ret"] > 0) / len(rows), 1),
                "avg_net_pct": round(sum(p["ret"] for p in rows) / len(rows), 2), "avg_gross_pct": round(sum(g) / len(g), 2)}
    out = dict(part(closed), open=sum(1 for p in P if p["status"] in ("pending", "open")),
               skipped=sum(1 for p in P if p["status"] == "skipped"),
               since=min((p["signal_date"] for p in P), default=None),
               gate_open=part([p for p in closed if not p.get("gated")]), gate_closed=part([p for p in closed if p.get("gated")]))
    # a 2-slot account fed by these signals in exit order (each trade half the money): its worst fall
    eq, peak, dd = 1.0, 1.0, 0.0
    for p in sorted(closed, key=lambda p: p.get("exit_date") or ""):
        eq *= 1 + p["ret"] / 100 / 2
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
    out["drawdown_pct"] = round(dd * 100, 2) if closed else None
    out["bench"] = bench
    return out


def seed_from_archive(journal, snaps, book_name="signals", gate_breadth=35.0):
    """Start the all-signals book from the daily snapshots already archived (each written before its outcome
    was known, so they are honest forward records). Runs once, when the book doesn't exist yet."""
    if book_name in journal:
        return 0
    journal[book_name] = {"positions": []}
    n = 0
    for s in snaps:
        m = s.get("market") or {}
        gated = bool(m.get("regime") == "bear" and (m.get("breadth50") if m.get("breadth50") is not None else 100) < gate_breadth)
        cards = [dict(c, gated=gated) for c in s.get("cards", [])
                 if c.get("action") != "رفض" and c.get("entry") and c.get("entry_max") and c.get("risk_pct") and c.get("gain_pct")]
        n += len(record_shadow(journal, cards, s["date"], book_name=book_name, keep=600))
    return n
