"""The analyst desk: a forward-only paper test of an AI picking EGX stocks.

The idea comes from the open-source "AI hedge fund" projects (TradingAgents, virattt/ai-hedge-fund): analysts
that read fundamentals, momentum and news decide what to buy. Their published backtests can't be trusted for
one reason: a language model has read about the past it is asked to "predict" (look-ahead bias). So here the
desk only ever decides about tomorrow, and is judged later:

- Once per trading day, after the close, Gemini gets a fixed pool (the most liquid stocks, each with its
  fundamentals, momentum and latest news) and picks up to 3, with a weight, a probability and a one-line thesis.
- Code checks the answer ("the model proposes, the code disposes"): pool stocks only, at most 3, weights capped.
- The picks are booked at that day's close. After HOLD sessions each day is judged against the average of the
  same pool over the same sessions (the control), and the system's own picks of that day are judged the same way.
  So the desk can't look good just because the market rose.

Nothing here trades or changes the system's rules. Everything is kept in docs/desk.json.
"""
import json
import math
import os
import re

from . import journal, news, safejson

HOLD = 10          # sessions each day's picks are held in the test
POOL = 24          # how many of the most liquid stocks the desk chooses from
MAX_PICKS = 3
MAX_W = 0.5
KEEP = 400         # days of history kept in the file


def pool(snaps, profiles, n=POOL):
    """The n most liquid stocks with a price: the same kind of pool every day, chosen without the system."""
    rows = [(s, v) for s, v in (snaps or {}).items() if v and v.get("c") and v.get("adv")]
    rows.sort(key=lambda x: -float(x[1]["adv"]))
    return [s for s, _ in rows[:n]]


def _row(s, v, prof, nw):
    f = (v or {}).get("fund") or {}
    fs = {k: (x[0] - x[1]) for k, x in f.items() if isinstance(x, list) and len(x) >= 2}
    return {"s": s.replace(".CA", ""), "sector": (prof or {}).get("sector"), "price": v.get("c"),
            "ch5": v.get("ch5"), "ch20": v.get("ch20"), "ch60": v.get("ch60"), "rsi": v.get("rsi"),
            "off_52w_high_pct": round((v["c"] / v["hi52"] - 1) * 100, 1) if v.get("hi52") else None,
            "pb": (prof or {}).get("pb"), "profitable": None if (prof or {}).get("net_income") is None else (prof["net_income"] > 0),
            "div_yield": (prof or {}).get("dividends_yield"), "fund_score": fs or None,
            "news": ((nw or {}).get("summary") or "")[:160] or None, "news_score": (nw or {}).get("score")}


def prompt(rows, day):
    return ("إنت مكتب محللين أسهم في البورصة المصرية (محلل أساسي، محلل فني، محلل أخبار، ومدير مخاطر). "
            f"النهارده {day} بعد الإقفال. قدامك قايمة الأسهم الأعلى سيولة بأرقامها وآخر أخبارها. "
            f"اختار من 1 لـ {MAX_PICKS} أسهم بس تتوقع إنها تكسب أكتر من متوسط القايمة دي خلال {HOLD} جلسات تداول "
            "الجاية. لو مش شايف أي ميزة رجّع قايمة فاضية. ما تستخدمش أي معلومة عن اللي حصل بعد النهارده.\n"
            "الأرقام: ch5/ch20/ch60 تغير السعر % في 5/20/60 جلسة، rsi، off_52w_high_pct بعده عن أعلى سعر في سنة، "
            "pb مضاعف القيمة الدفترية، fund_score فرق نقط الفحص الأساسي (موجب أحسن).\n"
            + json.dumps(rows, ensure_ascii=False) +
            '\nرد JSON بس بالشكل ده: {"picks": [{"s": "الرمز", "w": وزن من 0 لـ 1, "p": احتمال يكسب أكتر من المتوسط من 0 لـ 1, '
            '"why": "السبب في جملة"}], "view": "رأي المكتب في السوق في جملة"}')


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except ValueError:
        return {}


def gate(ans, pool_syms):
    """Code disposes: pool stocks only, no repeats, at most MAX_PICKS, each weight capped, weights sum to 1."""
    ok = {s.replace(".CA", ""): s for s in pool_syms}
    out, seen = [], set()
    for x in (ans or {}).get("picks") or []:
        if not isinstance(x, dict):
            continue
        s = ok.get(str(x.get("s", "")).upper().replace(".CA", "").strip())
        if not s or s in seen:
            continue
        seen.add(s)
        try:
            w = float(x.get("w") or 0)
            p = float(x.get("p")) if x.get("p") is not None else None
        except (TypeError, ValueError):
            w, p = 0.0, None
        out.append({"s": s, "w": max(w, 0.0), "p": None if p is None or not (0 <= p <= 1) else round(p, 2),
                    "why": str(x.get("why") or "")[:200]})
        if len(out) >= MAX_PICKS:
            break
    if not out:
        return []
    tot = sum(x["w"] for x in out)
    for x in out:
        x["w"] = (x["w"] / tot) if tot > 0 else 1 / len(out)
    for _ in range(5):   # cap the weights and hand the excess to the others
        over = [x for x in out if x["w"] > MAX_W + 1e-9]
        if not over or len(out) == 1:
            break
        extra = sum(x["w"] - MAX_W for x in over)
        for x in over:
            x["w"] = MAX_W
        rest = [x for x in out if x["w"] < MAX_W]
        rs = sum(x["w"] for x in rest)
        for x in rest:
            x["w"] += extra * (x["w"] / rs if rs > 0 else 1 / len(rest))
    for x in out:
        x["w"] = round(x["w"], 3)
    return out


def _ret(closes, s, day, hold=HOLD):
    """Close-to-close return of s from day to hold sessions later, or None while it isn't known yet."""
    c = closes.get(s)
    if c is None or not len(c):
        return None
    idx = [str(d)[:10] for d in c.index]
    if day not in idx:
        return None
    i = idx.index(day)
    if i + hold >= len(idx):
        return None
    step = c.iloc[i:i + hold + 1].astype(float).pct_change(fill_method=None).abs()
    if float(step.max()) > journal.DAY_MOST:
        return None      # 2.99.1: no session can move that far: a capital increase the feed has not adjusted, not a result
    a, b = float(c.iloc[i]), float(c.iloc[i + hold])
    return (b / a - 1) if a > 0 else None


def score(st, closes):
    """Judge every day whose holding period is over: desk and system vs the pool's average."""
    for e in st.get("days", []):
        if e.get("done"):
            continue
        pr = [r for r in (_ret(closes, s, e["date"]) for s in e["pool"]) if r is not None]
        if len(pr) < max(5, len(e["pool"]) // 2):
            continue
        ctl = sum(pr) / len(pr)
        e["pool_ret"] = round(ctl * 100, 3)
        for k in ("picks", "system"):
            got = [(x.get("w", 1.0), _ret(closes, x["s"], e["date"])) for x in e.get(k) or []]
            got = [(w, r) for w, r in got if r is not None]
            if got:
                sw = sum(w for w, _ in got) or 1.0
                e[k + "_ret"] = round(sum(w * r for w, r in got) / sw * 100, 3)
                e[k + "_excess"] = round(e[k + "_ret"] - e["pool_ret"], 3)
        e["done"] = True
    return st


def _t(xs):
    n = len(xs)
    if n < 3:
        return None
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    # days overlap (each holds HOLD sessions), so the effective sample is about n / HOLD
    return round(m / (sd / math.sqrt(max(n / HOLD, 1))), 2) if sd > 0 else None


def summary(st):
    out = {}
    for k in ("picks", "system"):
        xs = [e[k + "_excess"] for e in st.get("days", []) if e.get(k + "_excess") is not None]
        out[k] = {"days": len(xs), "avg_excess_pct": round(sum(xs) / len(xs), 2) if xs else None,
                  "beat_pool_pct": round(sum(1 for x in xs if x > 0) / len(xs) * 100) if xs else None, "t": _t(xs)}
    out["empty_days"] = sum(1 for e in st.get("days", []) if e.get("asked") and not e.get("picks"))
    out["pending"] = sum(1 for e in st.get("days", []) if not e.get("done"))
    nx = next_due(st)
    if nx:
        out["next"] = nx
    return out


def due_date(day, hold=HOLD, cal=None):
    """The trading session whose close judges a day booked at `day`'s close: `hold` sessions later (EGX calendar)."""
    from .calendar_egx import Calendar
    cal = cal or Calendar()
    d = day
    for _ in range(hold):
        d = cal.next_trading_day(d)
    return d.isoformat()


def next_due(st, cal=None):
    """2.90.0: when the desk's own picks get their first (or next) verdict. The oldest day that is still waiting and
    has picks, the session that will judge it, and how many picks are waiting in all. Information only: it changes
    no pick and no rule. None when no pick is waiting."""
    waiting = [e for e in st.get("days", []) if not e.get("done") and e.get("picks")]
    if not waiting:
        return None
    e = min(waiting, key=lambda x: x["date"])
    try:
        due = due_date(e["date"], int(st.get("hold") or HOLD), cal)
    except (ValueError, TypeError):
        return None
    return {"date": e["date"], "due": due, "picks": [x.get("s") for x in e["picks"]],
            "waiting_days": len(waiting), "waiting_picks": sum(len(x["picks"]) for x in waiting)}


def run(path, key, day, snaps, profiles, news_map, closes, system_syms, errors=None, ask=None):
    """Book today's desk picks (once per trading day) and judge the days that are due. Returns the state."""
    try:
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {"started": day, "hold": HOLD, "days": []}
    days = st.setdefault("days", [])
    if day and key and not any(e["date"] == day for e in days):
        P = pool(snaps, profiles)
        if len(P) >= 8:
            rows = [_row(s, snaps[s], (profiles or {}).get(s), (news_map or {}).get(s)) for s in P]
            e = {"date": day, "pool": P, "system": [{"s": s} for s in system_syms if s in P or s in snaps], "asked": True}
            try:
                text, model = (ask or (lambda t: news._call(key, t, search=False)))(prompt(rows, day))
                ans = parse(text)
                e.update(picks=gate(ans, P), view=str(ans.get("view") or "")[:240], model=model)
            except Exception as x:  # noqa: BLE001 - a missed day stays missed: it is never filled in later
                e.update(asked=False, error=f"{type(x).__name__}: {str(x)[:80]}")
                if errors is not None:
                    errors.append(f"desk: {e['error']}")
            days.append(e)
    score(st, closes)
    st["days"] = days[-KEEP:]
    st["summary"] = summary(st)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        safejson.dump(st, f, ensure_ascii=False, indent=1)
    return st
