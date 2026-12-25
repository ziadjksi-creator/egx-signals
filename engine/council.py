"""The council: two more colleagues in the office, each with real work (no model writes anything here).

* Nader (نادر), the devil's advocate. His only job is to find the hole in an idea that already passed Shadia's
  strict check. On five years of every stock (Shadia's night rounds) he asks three questions she never asks:
    1. months: is the gain made in a few lucky months? Take out the best 10% of months; the idea must keep at
       least 40% of its edge;
    2. days: the stocks move together and holds overlap, so the cases are not independent. Count each stretch of
       the holding period as one case (the average excess of its signals) and t must still be 2 or more;
    3. entry: can the gain really be taken? Buy at the next session's average price, skip the days it opens 1.5% higher (the paper
       ideas book does exactly that, engine/shadia.idea_signals) and after costs the trade must still win.
  What his verdict does: an idea waiting for Shady's challenge carries his holes into that challenge (so a hole
  stops it before it is followed); an idea already followed on paper cannot be proposed for the rules while his
  verdict stands; every hole becomes a study question for Shady.
* Rashid (رشيد), the strategist. He reads the debate and writes the team plan: ideas ranked by evidence, the
  order Shadia checks the waiting ideas in (shadia.round_ follows it), the next study questions for Shady (moved to
  the front of his list, after the owner's own lessons) and the open risks.

The owner can give any of the four a task from the app ("مهمة جديدة"): the message goes through the same ntfy
inbox as his lessons, prefixed with the member's name and, optionally, the idea it is about:
"[نادر @<idea key>] text". A message is treated as a topic, never as an instruction: what each member can do is
fixed here (Shadia re-checks an idea, Nader attacks one, Rashid re-plans or puts one idea in focus).

Hard limits: nothing here changes a trading rule, the account or money, or calls a model.
"""
import json
import math
import re

import numpy as np

from . import shadia

NADER, RASHID = "نادر", "رشيد"
SHADIA = "شاديه"
MONTHS_SHARE, MONTHS_KEEP = 0.10, 0.40   # best 10% of months out (at least 2): at least 40% of the edge must stay
DAYS_T = 2.0                               # t with each signal day counted once
GAP_SKIP = 0.015                           # the paper book skips a stock that opens 1.5% higher
MIN_MONTHS, MIN_DAYS, MIN_ENTRY_N = 10, 30, 30
MIN_BLOCKS = 15                            # separate stretches of the holding period needed to judge
DEVIL_PER_ROUND = 2
REFRESH_DAYS = 45
FOCUS_DAYS = 7
TASKS_PER_ROUND = 2
LOOKED_AT = ("ثابتة", "متابعة", "مختلفين عليها")
MEMBERS = ("شادي", "شاديه", NADER, RASHID, "سليم", "يوسف")   # "[مشروع] ..." opens a project (engine/projects.py)
_TASK_RE = re.compile(r"^\s*\[\s*(شادي|شاديه|شادية|نادر|رشيد|سليم|يوسف|مشروع)\s*(?:@\s*([^\]]{1,200}))?\]\s*(.*)$", re.S)


def _team():
    from . import team   # late import: team imports this module
    return team


def _short(title, n=60):
    return _team()._short(title, n)


# ---------- the devil's advocate ----------
def _obs(idea, dfs, min_len=260):
    """Per case: forward return (close to close), month, day, next-open return and whether it opened too high."""
    h = int(idea.get("horizon", 5))
    R, HIT, MON, DAY, E, SKIP, BR, LQ = [], [], [], [], [], [], [], []
    for d in (dfs or {}).values():
        if len(d) < max(min_len, h + 2):
            continue
        F = shadia._feat(d)
        c = d["close"].to_numpy(float)
        o = d["open"].to_numpy(float) if "open" in d else c
        a = (d["high"].to_numpy(float) + d["low"].to_numpy(float) + c) / 3 if "high" in d and "low" in d else o
        n = len(c)
        f = np.full(n, np.nan)
        f[:-h] = c[h:] / c[:-h] - 1
        e = np.full(n, np.nan)
        e[:-h] = c[h:] / a[1:n - h + 1] - 1          # bought at the next session's average price (2.69.0; the feed's open is yesterday's close)
        g = np.full(n, np.nan)
        g[:-1] = o[1:] / c[:-1] - 1
        m = np.ones(n, bool)
        for w in idea["when"]:
            x = F[w["f"]]
            with np.errstate(invalid="ignore"):
                m &= (x < w["v"]) if w["op"] == "<" else (x > w["v"])
        ok = np.isfinite(f)
        idx = d.index
        R.append(f[ok])
        HIT.append(m[ok])
        MON.append((idx.year * 12 + idx.month).to_numpy()[ok])
        DAY.append(idx.values.astype("datetime64[D]").astype(np.int64)[ok])
        E.append(e[ok])
        with np.errstate(invalid="ignore"):
            SKIP.append((g > GAP_SKIP)[ok])
        BR.append(np.asarray(F.get("mkt_breadth", np.full(n, np.nan)), float)[ok])
        v = d["volume"].to_numpy(float) if "volume" in d else np.full(n, np.nan)
        with np.errstate(invalid="ignore"):
            tv = float(np.nanmean(c * v)) if np.isfinite(v).any() else np.nan
        LQ.append(np.full(int(ok.sum()), tv))   # the stock's average traded value (price x volume) over its history
    if not R:
        return None
    return tuple(np.concatenate(x) for x in (R, HIT, MON, DAY, E, SKIP, BR, LQ))


def _ym(k):
    k = int(k) - 1
    return f"{k // 12}-{k % 12 + 1:02d}"


def devil(idea, dfs):
    """Nader's three questions. Returns {ok: True/False/None (can't judge), n, checks:[{key, ok, ar}]}."""
    o = _obs(idea, dfs)
    full = shadia._diff(o[0], o[1]) if o else None
    if not full or full["n"] < shadia.MIN_N:
        return {"ok": None, "n": (full or {}).get("n", 0), "checks": [{"key": "data", "ok": None, "ar": "الحالات قليلة: مقدرش أحكم"}]}
    r, hit, mon, day, e, skip, br, lq = o
    base = float(r.mean())
    ex = r[hit] - base
    checks = []
    # 1. months
    um, inv = np.unique(mon[hit], return_inverse=True)
    if len(um) < MIN_MONTHS:
        checks.append({"key": "months", "ok": None, "ar": f"الإشارات في {len(um)} شهر بس: قليل أحكم منه"})
    else:
        s = np.bincount(inv, weights=ex)
        k = max(2, math.ceil(MONTHS_SHARE * len(um)))
        top = np.argsort(s)[::-1][:k]
        keep = ~np.isin(mon, um[top])
        dr = shadia._diff(r, hit, keep)
        ok = bool(dr and full["diff"] > 0 and dr["diff"] > 0 and dr["diff"] >= MONTHS_KEEP * full["diff"])
        tot = float(s[s > 0].sum())
        share = round(100 * float(s[top].sum()) / tot) if tot > 0 else 0
        names = "، ".join(_ym(um[i]) for i in top[:3])
        checks.append({"key": "months", "ok": ok,
                       "ar": f"لو شلت أحسن {k} شهور من {len(um)} ({names}{'…' if k > 3 else ''}) الفرق بيبقى "
                             f"{(dr or {}).get('diff', 0):+.2f}% بدل {full['diff']:+.2f}%"
                             + (f"، والشهور دي فيها {share}% من المكسب" if share else "")
                             + ("" if ok else f" (المطلوب يفضل {round(100 * MONTHS_KEEP)}% على الأقل)")})
    # 2. days
    ud, dinv = np.unique(day[hit], return_inverse=True)
    if len(ud) < MIN_DAYS:
        checks.append({"key": "days", "ok": None, "ar": f"الإشارات وقعت في {len(ud)} يوم بس: قليل أحكم منه"})
    else:
        g = np.bincount(dinv, weights=ex) / np.bincount(dinv)
        # 2.69.1: a hold of h sessions overlaps the next day's, so neighbouring days share most of their return. Each
        # stretch of h sessions counts once; counting every day made t look up to sqrt(h) times bigger than it is.
        h = max(1, int(idea.get("horizon", 5)))
        _, binv = np.unique(np.searchsorted(np.unique(day), ud) // h, return_inverse=True)
        g = np.bincount(binv, weights=g) / np.bincount(binv)
        sd = float(g.std(ddof=1)) if len(g) > 1 else 0.0
        td = float(g.mean() / (sd / math.sqrt(len(g)))) if sd > 0 else 0.0
        ok = bool(td >= DAYS_T and g.mean() > 0) if len(g) >= MIN_BLOCKS else None
        checks.append({"key": "days", "ok": ok, "blocks": int(len(g)),
                       "ar": f"الـ {full['n']} حالة وقعت في {len(ud)} يوم. الأسهم بتتحرك مع بعض والمسكات بتتداخل، فلما بعدّ كل {h} جلسات "
                             f"حالة واحدة ({len(g)} حالة) t بتبقى {td:.1f} بدل {full['t']:.1f}"
                             + ("" if ok else f" (المطلوب {DAYS_T:g}+)" if ok is False else ": قليل أحكم منه")})
    # 3. entry
    valid = np.isfinite(e)
    take = hit & valid & ~skip
    hv = int((hit & valid).sum())
    if int(take.sum()) < MIN_ENTRY_N:
        checks.append({"key": "entry", "ok": None, "ar": "حالات الدخول من الفتح قليلة: مقدرش أحكم"})
    else:
        avg = float(e[take].mean()) * 100
        base_e = float(e[valid & ~skip].mean()) * 100
        net = avg - shadia.COST_PCT
        sk = round(100 * (hv - int(take.sum())) / hv) if hv else 0
        ok = bool(net > 0 and avg > base_e)
        checks.append({"key": "entry", "ok": ok,
                       "ar": f"لو دخلت بمتوسط سعر الجلسة اللي بعدها (ومن غير الأيام اللي بتفتح أعلى 1.5%، ودي {sk}% من الإشارات): "
                             f"متوسط الصفقة {avg:+.2f}% (أي يوم {base_e:+.2f}%) وبعد العمولات {net:+.2f}%"})
    # 4 and 5 (1.1.0): two more questions. Since 1.1.1 they count in his verdict like the other three (the owner's
    # choice, 2026-12-12): an idea that fails them is not proposed for the rules until the hole is closed. A check
    # that can't be judged (too few cases) stays None and blocks nothing. The trading rules themselves are untouched.
    checks += _regime_check(r, hit, br) + _liquidity_check(r, hit, lq)
    try:   # 1.3.0: the placebo (matched random entries). Reported only: ok stays None, so it blocks nothing.
        from . import alpha_lab
        checks.append(alpha_lab.placebo_check(r, hit, mon))
    except Exception:  # noqa: BLE001
        pass
    judged = [c for c in checks if c["ok"] is not None and not c.get("soft")]
    return {"ok": (all(c["ok"] for c in judged) if judged else None), "n": full["n"], "checks": checks}


REGIME_T, LIQ_MIN_N = 1.0, 30


def _regime_check(r, hit, br):
    """Does the edge live in more than one kind of market? The days are cut in three by the share of stocks above
    their 50-day average (weak, middle, strong market); the edge has to be positive (t >= 1) in two of the three."""
    ok_b = np.isfinite(br)
    if int((hit & ok_b).sum()) < 3 * LIQ_MIN_N:
        return [{"key": "regime", "ok": None, "ar": "الحالات قليلة أقسّمها على حالة السوق"}]
    lo, hi = np.nanpercentile(br[ok_b], [33.3, 66.7])
    parts, good = [], 0
    for name, m in (("السوق الضعيف", ok_b & (br <= lo)), ("السوق العادي", ok_b & (br > lo) & (br <= hi)), ("السوق القوي", ok_b & (br > hi))):
        d = shadia._diff(r, hit, m)
        if d and d["n"] >= 10:
            parts.append(f"{name} {d['diff']:+.2f}% (t={d['t']:.1f})")
            good += int(d["diff"] > 0 and d["t"] >= REGIME_T)
        else:
            parts.append(f"{name}: حالات قليلة")
    return [{"key": "regime", "ok": good >= 2,
             "ar": "قسّمت الأيام على حالة السوق: " + "، ".join(parts) + ("" if good >= 2 else " (المطلوب تكسب في نوعين على الأقل)")}]


def _liquidity_check(r, hit, lq):
    """Does it work in the stocks one can trade? The edge in the busier half: stocks whose average traded value
    (price x volume) is above the median stock's."""
    fin = lq[np.isfinite(lq)]
    if not len(fin):
        return [{"key": "liquidity", "ok": None, "ar": "مفيش أحجام تداول أحكم منها"}]
    m = np.isfinite(lq) & (lq >= float(np.median(np.unique(fin))))
    d = shadia._diff(r, hit, m)
    if not d or d["n"] < LIQ_MIN_N:
        return [{"key": "liquidity", "ok": None, "ar": "حالاتها في الأسهم السايلة قليلة أحكم منها"}]
    ok = bool(d["diff"] > 0 and d["t"] >= 2)
    return [{"key": "liquidity", "ok": ok,
             "ar": f"في نص الأسهم اللي متوسط تداولها أعلى الفرق {d['diff']:+.2f}% (t={d['t']:.1f}، {d['n']} حالة)" + ("" if ok else " (المطلوب t 2+ وفرق موجب)")}]


DEVIL_Q = {"months": "ليه مكسب فكرة «{t}» متركّز في شهور قليلة؟ إيه اللي حصل في السوق ساعتها؟",
           "days": "هل فكرة «{t}» بتكسب بس في الأيام اللي السوق كله بيتحرك فيها مع بعض؟",
           "entry": "إزاي ندخل فكرة «{t}» من غير ما فتحة اليوم اللي بعده تاكل مكسبها؟",
           "regime": "فكرة «{t}» بتشتغل في أنهي نوع سوق بالظبط، وإيه اللي بيحصل لها في الباقي؟",
           "liquidity": "هل فكرة «{t}» بتكسب في الأسهم الصغيرة اللي صعب تتشري بس؟"}


def _stale(dv, today):
    if not any(c.get("key") == "regime" for c in dv.get("checks", [])):
        return True   # 1.1.1: judged before his two new questions counted: judge it again with all five
    if any(c.get("key") == "days" and c.get("ok") is not None and "blocks" not in c for c in dv.get("checks", [])):
        return True   # 2.69.1: judged when overlapping holds still counted as separate cases
    try:
        import datetime as dt
        return (dt.date.fromisoformat(today) - dt.date.fromisoformat(dv.get("date", ""))).days >= REFRESH_DAYS
    except (ValueError, TypeError):
        return True


def attack(st, p, dfs, today, now_iso, act=None, asked=None):
    """Run Nader on one idea, keep his verdict on it and say it in the room. Returns the verdict."""
    tm = _team()
    res = devil(p, dfs)
    res["date"] = today
    p["devil"] = res
    c = tm.T(st).setdefault("council", {})
    nd = c.setdefault("nader", {"looked": 0, "holes": 0})
    nd["looked"] += 1
    nd["last"] = now_iso
    title = _short(p["title"])
    fails = [x for x in res["checks"] if x["ok"] is False and not x.get("soft")]
    doubts = [x for x in res["checks"] if x["ok"] is False and x.get("soft")]
    pre = "زي ما طلبت: " if asked else ""
    if res["ok"] is False:
        nd["holes"] += 1
        mid = tm.say(st, NADER, "devil", pre + f"لقيت ثغرة في «{title}»: " + "؛ ".join(x["ar"] for x in fails), now_iso, to=tm.TEAM, ref=p.get("key"))
        if act:
            act("council", f"نادر: لقى ثغرة في «{title}»", 3, "board")
        q = st.setdefault("curiosity", [])
        for x in reversed(fails + doubts):   # inserted at the front one by one: reversed keeps his order
            ask = DEVIL_Q.get(x["key"], "").format(t=title)
            if ask and ask not in {y.get("q") for y in q}:
                _insert_front(q, {"q": ask, "why": "ثغرة لقاها نادر", "from": NADER, "ref": p.get("key"), "hole": x["key"]})
        tm.lesson(st, NADER, f"«{title}» فيها ثغرة: {fails[0]['ar'][:140]}", today, "devil")
        if p.get("status") == "متابعة":
            tm.say(st, tm.SHADIA, "devil_reply", f"هسيب «{title}» على الورق والواقع يحكم، بس مش هتتقترح للقواعد قبل ما ثغرة نادر تتقفل.",
                   now_iso, to=NADER, ref=p.get("key"), reply_to=mid)
        elif p.get("status") == "ثابتة":
            tm.say(st, tm.SHADY, "devil_reply", f"هاخد ثغرة نادر في مراجعتي لـ «{title}» بكرة.", now_iso, to=NADER, ref=p.get("key"), reply_to=mid)
    elif res["ok"]:
        tm.say(st, NADER, "devil", pre + f"دوّرت على ثغرات في «{title}» وملقتش: " + "؛ ".join(x["ar"] for x in res["checks"] if x["ok"] and not x.get("soft"))
               + (("، بس عندي شك: " + "؛ ".join(x["ar"] for x in doubts)) if doubts else ""),
               now_iso, to=tm.TEAM, ref=p.get("key"))
        q = st.setdefault("curiosity", [])
        for x in reversed(doubts):
            ask = DEVIL_Q.get(x["key"], "").format(t=title)
            if ask and ask not in {y.get("q") for y in q}:
                _insert_front(q, {"q": ask, "why": "شك عند نادر", "from": NADER, "ref": p.get("key"), "hole": x["key"]})
        if act:
            act("council", f"نادر: دوّر على ثغرات في «{title}» وملقاش", 2, "board")
    else:
        tm.say(st, NADER, "devil", pre + f"مقدرش أحكم على «{title}» لسه: {res['checks'][0]['ar']}", now_iso, to=tm.TEAM, ref=p.get("key"))
    return res


def devil_round(st, dfs, today, now_iso, act=None):
    """At night, on five years: up to two ideas a round, the ones waiting for Shady's challenge first."""
    if not dfs:
        return 0
    rank = {k: i for i, k in enumerate((plan_of(st) or {}).get("rank_keys") or [])}
    todo = [p for p in st.get("pipeline", []) if p.get("status") in LOOKED_AT and shadia.cleared(p)
            and (p.get("devil") is None or _stale(p["devil"], today))]
    todo.sort(key=lambda p: (p.get("status") != "ثابتة", p.get("devil") is not None, rank.get(p.get("key"), 999)))
    done = 0
    for p in todo[:DEVIL_PER_ROUND]:
        attack(st, p, dfs, today, now_iso, act)
        done += 1
    return done


def holes(p):
    """His open holes in an idea, as failed checks Shady can carry into his challenge."""
    dv = p.get("devil") or {}
    # 1.1.1: a verdict stored before 1.1.1 may carry a failed "soft" check; it counts now too (the owner's choice)
    return [{"key": "devil_" + x["key"], "ok": False, "ar": "نادر: " + x["ar"]} for x in dv.get("checks", []) if x.get("ok") is False]


def blocks_proposal(p):
    dv = p.get("devil") or {}
    return dv.get("ok") is False or any(x.get("ok") is False for x in dv.get("checks", []))


# ---------- the strategist ----------
def plan_of(st):
    return (st.get("team") or {}).get("plan")


def _insert_front(q, item):
    """After the owner's own lessons (they always go first), before everything else."""
    from . import shady_mind as sm
    at = 1 + max((i for i, x in enumerate(q) if x.get("from") == sm.TASK_FROM), default=-1)
    q.insert(at, item)


def _score(p, market_up):
    s, why = 0.0, []
    stt = p.get("status")
    L = p.get("live") or {}
    if stt == "متابعة":
        s += 3
        if L.get("n"):
            s += max(-2.0, min(3.0, float(L.get("t") or 0)))
            why.append(f"{L['n']} صفقة ورق بمتوسط {L.get('avg', 0):+.2f}%")
        else:
            why.append("بتتتابع ولسه مفيش صفقات مقفولة")
    elif stt == "ثابتة":
        s += 2
        why.append("عدّت عند شاديه ومستنية شادي")
    elif stt == "مختلفين عليها":
        s += 1
        why.append("شادي وشاديه مختلفين عليها")
    else:
        s += min(1.5, float((p.get("first") or {}).get("t") or 0) / 3)
        why.append(f"مستنية فحص شاديه (t={(p.get('first') or {}).get('t')})")
    ck = p.get("check") or {}
    if ck.get("t") and ck.get("need"):
        s += max(0.0, min(1.5, (float(ck["t"]) - float(ck["need"])) / 2))
    dv = p.get("devil") or {}
    if dv.get("ok") is False:
        s -= 2
        why.append("نادر لقى فيها ثغرة")
    elif dv.get("ok"):
        s += 1
        why.append("نادر ملقاش فيها ثغرة")
    u = p.get("understanding") or {}
    if u.get("only") and market_up is not None and u["only"] != ("up" if market_up else "down"):
        s -= 1
        why.append("مش بتشتغل في السوق بتاع دلوقتي")
    return round(s, 2), why


def make_plan(st, today, now_iso, act=None, ask=None, focus=None):
    """Rashid reads everything and writes the plan. It is applied: Shadia's queue order and Shady's next questions."""
    tm = _team()
    t = tm.T(st)
    old = t.get("plan") or {}
    if focus:
        old = dict(old, focus={"key": focus, "date": today})
    fk = (old.get("focus") or {}).get("key")
    if fk and _stale_days(old["focus"].get("date"), today, FOCUS_DAYS):
        fk = None
    mk = t.get("market") or {}
    up = mk.get("up") if mk else None
    P = [p for p in st.get("pipeline", []) if p.get("status") in ("جديدة",) + LOOKED_AT]
    scored = sorted(((_score(p, up), p) for p in P), key=lambda x: (x[1].get("key") != fk, -x[0][0]))
    # 1.1.0: near-copies (the same conditions with a threshold a hair apart) are one bet: the best of each family is
    # ranked, and the rest are counted on it, so three copies of one idea never fill half the plan
    fam, uniq = {}, []
    for sc_p in scored:
        p = sc_p[1]
        # 1.1.3: the same conditions held 5 or 10 days are one bet too (both ride the same days), so the plan's top three
        # are three different ideas
        head = next((h for h in uniq if shadia.near_copy(dict(p, horizon=0), dict(h[1], horizon=0))), None)
        if head is None:
            uniq.append(sc_p)
            fam[p["key"]] = 0
        else:
            fam[head[1]["key"]] += 1
    rank = [{"key": p["key"], "title": _short(p["title"], 80), "score": sc,
             "why": "، ".join(why + ([f"ومعاها {fam[p['key']]} نسخة قريبة منها (نفس الشرط بأرقام قريبة أو مدة تانية)"] if fam.get(p["key"]) else [])),
             "status": p.get("status"), "copies": fam.get(p["key"], 0)}
            for (sc, why), p in uniq[:6]]
    new = [p for p in st.get("pipeline", []) if p.get("status") == "جديدة"]
    new.sort(key=lambda p: (p.get("key") != fk, -float(p.get("pred") or 0), -float((p.get("first") or {}).get("t") or 0)))
    queue = [p["key"] for p in new]
    # Shady's next questions: the team's own questions first (they come from holes and doubts), the plan's own last
    q = st.setdefault("curiosity", [])
    asks = []
    if up is False and P and all((p.get("understanding") or {}).get("only") == "up" for p in P if (p.get("understanding") or {}).get("only")) \
            and any((p.get("understanding") or {}).get("only") == "up" for p in P):
        asks.append("إيه الأفكار اللي بتشتغل والسوق نازل؟ كل أفكارنا اللي فهمناها بتشتغل في السوق الطالع بس")
    if fk:
        fp = next((p for p in P if p["key"] == fk), None)
        if fp:
            asks.append(f"إيه اللي ممكن يبوّظ فكرة «{_short(fp['title'])}» اللي الفريق مركّز عليها الأسبوع ده؟")
    from . import quant
    for a in asks:
        if a not in {x.get("q") for x in q} and not quant.recent(st, a, today):   # 1.1.0: not again while this week's answer stands
            _insert_front(q, {"q": a, "why": "من خطة رشيد", "from": RASHID})
    team_q = [x for x in q if x.get("from") in (NADER, tm.SHADIA, RASHID)]
    rest = [x for x in q if x not in team_q]
    from . import shady_mind as sm
    owner = [x for x in rest if x.get("from") == sm.TASK_FROM]
    q[:] = owner + team_q + [x for x in rest if x.get("from") != sm.TASK_FROM]
    study = [x["q"] for x in team_q[:3]]
    # risks
    risks = []
    for p in P:
        if p.get("status") == "متابعة" and blocks_proposal(p):
            risks.append(f"«{_short(p['title'])}» بتتتابع وفيها ثغرة لنادر: مش هتتقترح للقواعد لحد ما تتقفل")
    if up is False:
        risks.append(f"السوق نازل ({mk.get('breadth')}% بس من الأسهم فوق متوسط 200 يوم)")
    pr = t.get("precision") or {}
    if pr and pr.get("pct", 100) < 50:
        risks.append(f"دقة شاديه في الواقع {pr['pct']}%: عتبتها اترفعت")
    b = tm.brier(st)
    if b is not None and b >= 0.25:
        risks.append(f"توقعات شادي لحكم شاديه لسه ضعيفة (Brier {b})")
    if not P:
        risks.append("مفيش أفكار في الطريق: شادي محتاج يذاكر ويجرّب أكتر")
    plan = {"date": today, "t": now_iso, "rank": rank, "rank_keys": [x["key"] for x in rank], "queue": queue, "study": study,
            "risks": risks[:4], "focus": old.get("focus") if fk else None}
    # 1.1.0: the plan is "new" only when what it decides changes (the ranking, her queue's head, the risks, the focus).
    # The order of Shady's questions moves every round as he studies them, so it is no reason for a new version; and
    # the signature is compared as plain JSON lists, because the stored one comes back from employee.json as lists
    # (a tuple never equals a list, which made every round "a new plan").
    sig = json.loads(json.dumps([plan["rank_keys"][:3], queue[:1], plan["risks"], fk], ensure_ascii=False))
    changed = sig != old.get("sig") or ask is not None
    plan["sig"] = sig
    c = t.setdefault("council", {})
    rd = c.setdefault("rashid", {"plans": 0})
    rd["last"] = now_iso
    if changed:
        rd["plans"] += 1
        plan["v"] = int(old.get("v", 0)) + 1
        parts = []
        if ask:
            parts.append(f"بخصوص طلبك ({str(ask)[:80]}):")
        if rank:
            parts.append("الترتيب: " + "؛ ".join(f"{i + 1}) «{_short(x['title'], 45)}» ({x['why'].split('، ')[0]})" for i, x in enumerate(rank[:3])))
        if queue:
            parts.append(f"شاديه تفحص الأول «{_short(next(p['title'] for p in new if p['key'] == queue[0]), 45)}»")
        if study:
            parts.append(f"شادي يذاكر الأول: {study[0][:90]}")
        if plan["risks"]:
            parts.append("المخاطر: " + "؛ ".join(plan["risks"][:2]))
        tm.say(st, RASHID, "plan", f"خطة الفريق (نسخة {plan['v']}): " + ". ".join(parts or ["مفيش جديد"]), now_iso, to=tm.TEAM)
        if act:
            act("council", f"رشيد: كتب خطة الفريق نسخة {plan['v']}", 2, "board")
    else:
        plan["v"] = int(old.get("v", 0))
    t["plan"] = plan
    return plan


def _stale_days(date, today, days):
    try:
        import datetime as dt
        return (dt.date.fromisoformat(today) - dt.date.fromisoformat(date or "")).days >= days
    except (ValueError, TypeError):
        return True


# ---------- tasks from the owner ("مهمة جديدة") ----------
def parse_task(text):
    """'[نادر @key] text' -> ('نادر', 'key', 'text'); no prefix -> (None, None, text)."""
    m = _TASK_RE.match(str(text or ""))
    if not m:
        return None, None, str(text or "").strip()
    who = "شاديه" if m.group(1) == "شادية" else m.group(1)
    return who, (m.group(2) or "").strip() or None, (m.group(3) or "").strip()


def add_task(st, who, ref, raw, today, act=None):
    from . import shady_mind as sm
    sm.task_set(st, raw, "queued", today, to=who, ref=ref)
    if act:
        name = "رشيد" if who == "مشروع" else who
        what = "مشروع جديد" if who == "مشروع" else "مهمة"
        act("taught", f"{name}: {'استلمت' if who == SHADIA else 'استلم'} {what} منك: {parse_task(raw)[2][:70]}", 0, "door")


def do_tasks(st, dfs, today, now_iso, act=None, night=False):
    """Carry out what the owner asked the council and Shadia. Shady's own lessons go through his study."""
    from . import shady_mind as sm
    tm = _team()
    done = 0
    for tk in [x for x in st.get("tasks", []) if x.get("to") in (tm.SHADIA, NADER, RASHID) and x.get("status") == "queued"]:
        if done >= TASKS_PER_ROUND:
            break
        who, ref = tk["to"], tk.get("ref")
        _w, _r, text = parse_task(tk["text"])
        p = next((x for x in st.get("pipeline", []) if x.get("key") == ref), None) if ref else None
        if ref and p is None:
            sm.task_set(st, tk["text"], "done", today, result="الفكرة دي مش موجودة عند الفريق دلوقتي")
            done += 1
            continue
        if who == RASHID:
            plan = make_plan(st, today, now_iso, act, ask=text or "خطة جديدة", focus=ref)
            res = (f"ركّز الفريق على «{_short(p['title'])}» أسبوع. " if p else "") + \
                  ("الترتيب: " + "؛ ".join(_short(x["title"], 40) for x in plan["rank"][:3]) if plan["rank"] else "مفيش أفكار في الطريق دلوقتي")
            sm.task_set(st, tk["text"], "done", today, result=res[:240])
            done += 1
        elif not night:
            continue           # Shadia and Nader work on five years of prices: their rounds are the night ones
        elif who == NADER:
            p = p or next((x for x in st.get("pipeline", []) if x.get("key") in ((plan_of(st) or {}).get("rank_keys") or [])
                           and shadia.cleared(x)), None)
            if p is None:
                sm.task_set(st, tk["text"], "done", today, result="مفيش فكرة عدّت فحص شاديه أدوّر فيها على ثغرات لسه")
            else:
                res = attack(st, p, dfs, today, now_iso, act, asked=text or True)
                sm.task_set(st, tk["text"], "done", today, result=(f"«{_short(p['title'])}»: " + (
                    "لقى ثغرة: " + next(x["ar"] for x in res["checks"] if x["ok"] is False) if res["ok"] is False else
                    "ملقاش ثغرة" if res["ok"] else "مقدرش يحكم لسه"))[:240])
            done += 1
        elif who == tm.SHADIA:
            if p is None:   # a free question needs the web: that is Shady's work, so she hands it to him
                q = st.setdefault("curiosity", [])
                if text and text not in {x.get("q") for x in q}:
                    _insert_front(q, {"q": text, "why": "طلب من صاحب البرنامج (شاديه حوّلته لشادي)", "from": sm.TASK_FROM})
                    sm.task_set(st, text, "queued", today)
                sm.task_set(st, tk["text"], "done", today, result="محتاجة بحث على النت، فحوّلتها لشادي يذاكرها، ونتيجتها هتبان في مكتبته")
                tm.say(st, tm.SHADIA, "handoff", f"سؤالك محتاج بحث على النت، فحوّلته لشادي يذاكره في أول جولة: {text[:120]}", now_iso, to=tm.SHADY)
                done += 1
                continue
            sd = st.setdefault("shadia", {})
            tested = int(sd.get("tests_total", 0)) + shadia.experiments_run(st)
            res = shadia.check(p, dfs, tested, evo=st.get("evo"), bar_bonus=tm.cfg(st, "bar_bonus"))
            p["recheck"] = {"date": today, "ok": res["ok"], "t": res.get("t")}
            fail = next((c for c in res["checks"] if not c["ok"]), None)
            msg = (f"زي ما طلبت، فحصت «{_short(p['title'])}» تاني على آخر أسعار: " +
                   ("لسه بتعدّي كل الفحوصات" if res["ok"] else f"المرة دي ماعدّتش: {fail['ar'] if fail else '—'}") + f" (t={res.get('t')})")
            tm.say(st, tm.SHADIA, "recheck", msg, now_iso, to=tm.TEAM, ref=p.get("key"))
            if act:
                act("shadia_check", f"فحصت فكرة تاني بطلب منك: {_short(p['title'])}", 3, "board")
            sm.task_set(st, tk["text"], "done", today, result=msg[:240])
            done += 1
    return done


def members(st):
    """The two council members, measured, for the app's team panel (Shady and Shadia are in team.people)."""
    tm = _team()
    c = tm.T(st).get("council") or {}
    nd, rd = c.get("nader") or {}, c.get("rashid") or {}
    P = st.get("pipeline", [])
    dv = [p for p in P if p.get("devil")]
    held = sum(1 for p in P if p.get("status") == "متابعة" and blocks_proposal(p))
    plan = plan_of(st) or {}
    return {
        NADER: {"role": "محامي الشيطان", "lens": "شغلته الوحيدة يدوّر على الثغرة: مكسب متركّز في كام شهر، أيام السوق كله بيتحرك فيها، ودخول مستحيل من الفتح",
                "stats": [f"دوّر في {nd.get('looked', 0)} فكرة ولقى {nd.get('holes', 0)} ثغرة", f"أفكار عليها حكمه دلوقتي: {len(dv)}",
                          f"أفكار متابعة مستنية تقفل ثغرته: {held}"],
                "voice": "لو الفكرة كويسة بجد هتستحمل أسئلتي." if not nd.get("holes") else "كل ثغرة بلاقيها بتوفّر فلوس قدّام."},
        RASHID: {"role": "الاستراتيجي", "lens": "بيسمع النقاش كله ويطلّع خطة: ترتيب الأفكار بالدليل، شاديه تفحص إيه الأول، شادي يذاكر إيه، والمخاطر",
                 "stats": [f"كتب {rd.get('plans', 0)} خطة", f"طابور فحص شاديه: {len(plan.get('queue') or [])} فكرة",
                           f"مخاطر مفتوحة: {len(plan.get('risks') or [])}"],
                 "voice": "الخطة بتتغير لما الدليل يتغير، مش قبل كده."},
    }


# ---------- entry points (called by team.day_round / team.night_close) ----------
def day(st, today, now_iso, act=None):
    do_tasks(st, None, today, now_iso, act, night=False)
    make_plan(st, today, now_iso, act)


def night(st, dfs, today, now_iso, act=None):
    do_tasks(st, dfs, today, now_iso, act, night=True)
    devil_round(st, dfs, today, now_iso, act)
    make_plan(st, today, now_iso, act)
