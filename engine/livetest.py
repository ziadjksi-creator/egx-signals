"""The live test, written down before its results are known (pre-registered, v0.70, 2026-12-11).

The backtest can't prove the edge any more: its unseen period has been looked at by every change since. The
only clean evidence left is what happens from now on. So the rules for judging it are fixed here, in code,
and the page shows the score against them. Changing a number below after the results come in would make the
test worthless; a new version of the rules has to start a new test (new START and VERSION).

What is judged: the all-signals paper book (every approved signal, 10,000 EGP each, real Thndr costs), only on
days the market gate was open, because those are the trades the system would really take. Trades where the
gate was closed are tracked by the book too, but they answer another question (was staying out right?).
"""
import math

START = "2026-12-09"        # first day of the book; also the start of the new held-out period
VERSION = "0.70.0"          # the rules below are frozen as of this version
TARGET_N = 100              # the verdict is given at 100 closed trades (about a year at the live pace)
EARLY_N = 30                # before this, it's too early to say anything
PASS_MIN_AVG = 0.40         # % net per trade: below this the edge doesn't pay for the time and the risk
PASS_T = 1.65               # one-sided 95%: the average is above zero beyond reasonable luck
FAIL_T = -1.65              # one-sided 95% the other way: the average is below zero -> stop and rethink


def _t(rets):
    n = len(rets)
    if n < 2:
        return None
    m = sum(rets) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in rets) / (n - 1))
    return m / (sd / math.sqrt(n)) if sd > 0 else None


def evaluate(journal, bt_system=None, book="signals"):
    """Score of the live test against the rules above. bt_system: the backtest's system result (for the
    'what the past promised' column)."""
    P = (journal.get(book) or {}).get("positions", [])
    closed = [p for p in P if p.get("status") in ("win", "loss") and p.get("ret") is not None
              and not p.get("gated") and (p.get("signal_date") or "") >= START]
    closed.sort(key=lambda p: p.get("exit_date") or "")
    rets = [float(p["ret"]) for p in closed]
    n = len(rets)
    avg = sum(rets) / n if n else None
    t = _t(rets)
    bt = bt_system or {}
    out = {"start": START, "rules_version": VERSION, "target_n": TARGET_N, "early_n": EARLY_N,
           "pass_min_avg_pct": PASS_MIN_AVG, "pass_t": PASS_T, "fail_t": FAIL_T,
           "n": n, "avg_net_pct": round(avg, 2) if avg is not None else None,
           "win_rate_pct": round(100 * sum(r > 0 for r in rets) / n, 1) if n else None,
           "t": round(t, 2) if t is not None else None,
           "open": sum(1 for p in P if p.get("status") in ("pending", "open") and not p.get("gated")),
           "gated_open": sum(1 for p in P if p.get("status") in ("pending", "open") and p.get("gated")),
           "progress_pct": round(min(100.0, 100.0 * n / TARGET_N), 1),
           "backtest": {"avg_net_pct": bt.get("avg_ret_pct"), "win_rate_pct": bt.get("win_rate_pct"),
                        "trades": bt.get("trades")}}
    if n >= EARLY_N and t is not None and t <= FAIL_T:
        status = "fail"            # clearly losing: no need to wait for 100
    elif n >= TARGET_N:
        status = "pass" if (avg is not None and avg >= PASS_MIN_AVG and t is not None and t >= PASS_T) else "fail"
    elif n < EARLY_N:
        status = "early"
    else:
        status = "on_track" if (avg is not None and avg >= PASS_MIN_AVG) else "behind"
    out["status"] = status
    out["verdict_ar"] = {
        "early": f"لسه بدري: {n} صفقة مقفولة من {TARGET_N}. قبل {EARLY_N} صفقة النتيجة مالهاش معنى.",
        "on_track": f"ماشي في الطريق: متوسط {avg:.2f}% في {n} صفقة، والحد المطلوب {PASS_MIN_AVG}%." if avg is not None else "",
        "behind": f"متأخر: متوسط {avg:.2f}% في {n} صفقة، أقل من الحد المطلوب {PASS_MIN_AVG}%." if avg is not None else "",
        "pass": f"نجح: متوسط {avg:.2f}% في {n} صفقة وقوة إحصائية {t:.2f}، فالميزة غالبًا حقيقية." if avg is not None and t is not None else "",
        "fail": f"فشل حسب الشروط المكتوبة مسبقًا: متوسط {avg:.2f}% في {n} صفقة. النظام محتاج مراجعة قبل أي فلوس حقيقية." if avg is not None else "",
    }[status]
    return out
