"""معمل الأسعار (1.1.0): the team's data questions are answered by computing on the prices, not by a web search.

Up to 1.0.2 a question Nader wrote about a hole ("is the gain made in a few months?", "does it only win on days the
whole market moves?", "how do we enter without the next open eating the gain?") went to Shady's web study. The web
can't answer a question about OUR idea on OUR prices, so the study came back with a summary of the market (and the
word "السوق كله" made it a tour of today's prices). Now Shady answers them here, on every stock's history:

* months  - which months the gain came from, and what the market looked like then (breadth, the market's last week,
            how many stocks gave the signal that day) against the other months;
* days    - the edge on crowded signal days (many stocks at once: a market move) against lone ones, and when the
            market's last week was up against down; each signal DAY counted once, as Nader does;
* entry   - four ways to buy after the signal: the next open, the next open skipping a 1.5% gap up (the paper book),
            the next close, and a limit at the signal's close; each over the market and net of the round-trip costs;
* regime  - Rashid's "which ideas work in a falling market?": every idea the team follows, cut to the days the
            market is falling, and the documented effects in engine/anomalies.py the same way.

Every answer is numbers from the prices, its "source" is the computation itself, and what it suggests is a
hypothesis in the ideas language, tested by Shady (shady_mind.run_idea) and sent on through the usual gates
(Shadia's strict check, the unseen history, Nader). Nothing here calls a model, changes a rule, or touches money.
"""
import math

import numpy as np

from . import shadia

TEAM_FROM = ("نادر", "رشيد", "شاديه")
GAP_SKIP = 0.015
MIN_CASES = 40
SRC_TITLE = "حساب على أسعار كل الأسهم (معمل الأسعار)"


def _short(t, n=60):
    from . import team
    return team._short(t, n)


def resolve(st, item):
    """The idea a team question is about: its key when the question carries one, otherwise the title in «»."""
    P = st.get("pipeline", [])
    ref = item.get("ref")
    if ref:
        p = next((x for x in P if x.get("key") == ref), None)
        if p:
            return p
    q = str(item.get("q") or "")
    if "«" in q and "»" in q:
        t = q[q.index("«") + 1:q.index("»")].rstrip("…").strip()
        cands = [x for x in P if t and (_short(x.get("title", "")).rstrip("…").strip().startswith(t[:40]) or
                                        str(x.get("title", "")).startswith(t[:40]))]
        cands.sort(key=lambda x: x.get("status") not in ("متابعة", "ثابتة"))
        if cands:
            return cands[0]
    return None


def kind_of(item):
    if item.get("hole") in ("months", "days", "entry"):
        return item["hole"]
    q = str(item.get("q") or "")
    if "شهور" in q:
        return "months"
    if "الأيام اللي السوق" in q or "بيتحرك فيها مع بعض" in q:
        return "days"
    if "ندخل" in q or "الدخول" in q or "فتحة" in q or "الفتح" in q:
        return "entry"
    if "نازل" in q or "السوق الطالع" in q:
        return "regime"
    return None


# ---------- the observations ----------
def obs(idea, dfs, min_len=260):
    """Per day and stock: forward return, hit, month, day, next-open entry, gap-up, next-close entry, limit entry,
    and the market around it (breadth, the market's last 5 days). Closes up to the signal day only for the hit.
    2.70.0: r and e_open are the one referee's edge over the market (engine/referee.py); the other ways to buy have the
    same sessions' market taken out, so the four are compared on the same ground."""
    from . import referee
    referee.use(dfs)
    h = int(idea.get("horizon", 5))
    cols = {k: [] for k in ("r", "hit", "mon", "day", "e_open", "skip", "e_close", "e_limit", "filled", "breadth", "mret5", "cost")}
    for d in (dfs or {}).values():
        if len(d) < max(min_len, h + 3):
            continue
        F = shadia._feat(d)
        c = d["close"].to_numpy(float)
        o = d["open"].to_numpy(float) if "open" in d else c
        lo = d["low"].to_numpy(float) if "low" in d else c
        n = len(c)
        f = referee.ret(d, h)
        mkt = referee.raw(d, h) - f                                   # what the market did over the same sessions
        eo = f
        ec = np.full(n, np.nan)
        ec[:-(h + 1)] = c[h + 1:] / c[1:n - h] - 1                  # bought at the next close, held h sessions
        gap = np.full(n, np.nan)
        gap[:-1] = o[1:] / c[:-1] - 1
        fill = np.zeros(n, bool)
        fill[:-1] = lo[1:] <= c[:-1]                                  # a limit at the signal's close gets filled next day
        px = np.full(n, np.nan)
        px[:-1] = np.minimum(o[1:], c[:-1])
        el = np.full(n, np.nan)
        el[:-h] = c[h:] / px[:-h] - 1
        m = np.ones(n, bool)
        for w in idea["when"]:
            x = F[w["f"]]
            with np.errstate(invalid="ignore"):
                m &= (x < w["v"]) if w["op"] == "<" else (x > w["v"])
        ec, el = ec - mkt, el - mkt
        ok = np.isfinite(f)
        cols["cost"].append(referee.cost(d)[ok])
        idx = d.index
        cols["r"].append(f[ok])
        cols["hit"].append(m[ok])
        cols["mon"].append((idx.year * 12 + idx.month).to_numpy()[ok])
        cols["day"].append(idx.values.astype("datetime64[D]").astype(np.int64)[ok])
        cols["e_open"].append(eo[ok])
        with np.errstate(invalid="ignore"):
            cols["skip"].append((gap > GAP_SKIP)[ok])
        cols["e_close"].append(ec[ok])
        cols["e_limit"].append(el[ok])
        cols["filled"].append(fill[ok])
        cols["breadth"].append(np.asarray(F.get("mkt_breadth", np.full(n, np.nan)), float)[ok])
        cols["mret5"].append(np.asarray(F.get("mkt_ret5", np.full(n, np.nan)), float)[ok])
    if not cols["r"]:
        return None
    return {k: np.concatenate(v) for k, v in cols.items()}


def _t(x):
    x = x[np.isfinite(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return 0.0
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def _day_edges(O, sel):
    """Each signal day counted once: the average excess of that day's signals (over every stock that day)."""
    ex = O["r"]
    ud, inv = np.unique(O["day"][sel], return_inverse=True)
    if not len(ud):
        return np.array([]), np.array([])
    g = np.bincount(inv, weights=ex[sel]) / np.bincount(inv)
    cnt = np.bincount(inv)
    return g, cnt


def _ym(k):
    k = int(k) - 1
    return f"{k // 12}-{k % 12 + 1:02d}"


def _stocks(dfs):
    return sum(1 for d in (dfs or {}).values() if len(d) >= 260)


def _years(dfs):
    L = [len(d) for d in (dfs or {}).values() if len(d) >= 260]
    return round(max(L) / 250) if L else 0


# ---------- the answers ----------
def months(p, dfs):
    O = obs(p, dfs)
    if O is None or int(O["hit"].sum()) < MIN_CASES:
        return None
    hit = O["hit"]
    ex = O["r"][hit]
    um, inv = np.unique(O["mon"][hit], return_inverse=True)
    if len(um) < 6:
        return None
    s = np.bincount(inv, weights=ex)
    k = max(2, math.ceil(0.10 * len(um)))
    top = np.argsort(s)[::-1][:k]
    in_top = np.isin(O["mon"], um[top])
    tot = float(s[s > 0].sum())
    share = round(100 * float(s[top].sum()) / tot) if tot > 0 else 0
    a, b = hit & in_top, hit & ~in_top
    br_a, br_b = float(np.nanmean(O["breadth"][a])), float(np.nanmean(O["breadth"][b]))
    mr_a, mr_b = float(np.nanmean(O["mret5"][a])), float(np.nanmean(O["mret5"][b]))
    ga, ca = _day_edges(O, a)
    gb, cb = _day_edges(O, b)
    crowd_a = float(ca.mean()) if len(ca) else 0.0
    crowd_b = float(cb.mean()) if len(cb) else 0.0
    t = _short(p["title"])
    names = "، ".join(_ym(um[i]) for i in top[:4])
    pts = [f"أحسن {k} شهور من {len(um)} ({names}) فيها {share}% من المكسب كله",
           f"في الشهور دي {br_a:.0f}% من الأسهم كانت فوق متوسط 50 يوم وقت الإشارة، وفي باقي الشهور {br_b:.0f}%",
           f"السوق في الأسبوع اللي قبل الإشارة: {mr_a:+.1f}% في الشهور دي و{mr_b:+.1f}% في الباقي",
           f"عدد الأسهم اللي بتدي الإشارة في نفس اليوم: {crowd_a:.1f} في الشهور دي و{crowd_b:.1f} في الباقي"]
    why = ("المكسب جه في شهور السوق كان فيها " + ("قوي" if br_a > br_b + 8 else "ضعيف" if br_a < br_b - 8 else "زي العادي")
           + (" وأسهم كتير بتتحرك مع بعض" if crowd_a > 1.5 * max(crowd_b, 0.1) else ""))
    ideas = []
    if abs(br_a - br_b) >= 8:
        mid = round((br_a + br_b) / 2, 1)
        op = ">" if br_a > br_b else "<"
        ideas.append({"title": f"{t} بس لما % الأسهم فوق متوسط 50 يوم {'أكبر' if op == '>' else 'أقل'} من {mid:g}",
                      "when": list(p["when"])[:2] + [{"f": "mkt_breadth", "op": op, "v": mid}], "horizon": p["horizon"]})
    return {"summary": f"حسبت «{t}» على {_stocks(dfs)} سهم ({_years(dfs)} سنة): {why}.", "points": pts, "ideas": ideas,
            "numbers": {"share_top": share, "breadth_top": round(br_a, 1), "breadth_rest": round(br_b, 1)}}


def days(p, dfs):
    O = obs(p, dfs)
    if O is None or int(O["hit"].sum()) < MIN_CASES:
        return None
    hit = O["hit"]
    g, cnt = _day_edges(O, hit)
    if len(g) < 20:
        return None
    med = float(np.median(cnt))
    crowd, lone = g[cnt > med], g[cnt <= med]
    up = hit & (O["mret5"] > 0)
    dn = hit & (O["mret5"] <= 0)
    gu, _ = _day_edges(O, up)
    gd, _ = _day_edges(O, dn)
    t = _short(p["title"])
    pts = [f"الإشارات وقعت في {len(g)} يوم، ومتوسط الأسهم في اليوم {cnt.mean():.1f}",
           f"الأيام الزحمة (أكتر من {med:g} سهم): الفرق {100 * crowd.mean() if len(crowd) else 0:+.2f}% (t={_t(crowd):.1f}، {len(crowd)} يوم)",
           f"الأيام الهادية: الفرق {100 * lone.mean() if len(lone) else 0:+.2f}% (t={_t(lone):.1f}، {len(lone)} يوم)",
           f"لما السوق كان طالع الأسبوع اللي قبلها: {100 * gu.mean() if len(gu) else 0:+.2f}% (t={_t(gu):.1f})؛ "
           f"ولما كان نازل: {100 * gd.mean() if len(gd) else 0:+.2f}% (t={_t(gd):.1f})"]
    lone_ok = len(lone) >= 15 and _t(lone) >= 2 and lone.mean() > 0
    crowd_only = len(crowd) >= 15 and _t(crowd) >= 2 and not lone_ok
    why = ("المكسب موجود حتى في الأيام الهادية، يعني فيه ميزة في السهم نفسه" if lone_ok else
           "المكسب جاي من الأيام اللي السوق كله بيتحرك فيها، يعني ده تحرك سوق مش ميزة في السهم" if crowd_only else
           "مفيش فرق واضح بين الأيام الزحمة والهادية: العينة لسه مش كفاية")
    ideas = []
    if len(gu) >= 15 and len(gd) >= 15 and abs(_t(gu) - _t(gd)) >= 1.5:
        op = ">" if _t(gu) > _t(gd) else "<"
        ideas.append({"title": f"{t} بس لما السوق {'طالع' if op == '>' else 'نازل'} في آخر 5 أيام",
                      "when": list(p["when"])[:2] + [{"f": "mkt_ret5", "op": op, "v": 0.0}], "horizon": p["horizon"]})
    return {"summary": f"حسبت «{t}» يوم بيوم على {_stocks(dfs)} سهم: {why}.", "points": pts, "ideas": ideas,
            "numbers": {"t_crowd": round(_t(crowd), 2), "t_lone": round(_t(lone), 2), "days": int(len(g))}}


def entry(p, dfs):
    O = obs(p, dfs)
    if O is None or int(O["hit"].sum()) < MIN_CASES:
        return None
    hit = O["hit"]
    cost = float(O["cost"][hit].mean())
    ways = []
    for name, x, sel in (("من متوسط سعر اليوم اللي بعده", O["e_open"], hit),
                         ("من متوسط السعر ومن غير الأيام اللي بتفتح أعلى 1.5% (زي دفتر الأفكار)", O["e_open"], hit & ~O["skip"]),
                         ("من إغلاق اليوم اللي بعده", O["e_close"], hit),
                         ("بأمر محدد على سعر إغلاق يوم الإشارة", O["e_limit"], hit & O["filled"])):
        v = x[sel]
        v = v[np.isfinite(v)]
        if len(v) >= 20:
            ways.append((name, float(v.mean()) * 100 - cost, len(v), round(100 * len(v) / max(1, int(hit.sum())))))
    if not ways:
        return None
    ways.sort(key=lambda w: -w[1])
    t = _short(p["title"])
    pts = [f"{w[0]}: زيادة عن السوق بعد العمولات {w[1]:+.2f}% للصفقة ({w[2]} حالة، {w[3]}% من الإشارات)" for w in ways]
    best = ways[0]
    why = (f"أحسن دخول {best[0]} ({best[1]:+.2f}% بعد العمولات)" if best[1] > 0 else
           f"ولا طريقة دخول بتكسب بعد العمولات (أحسنها {best[1]:+.2f}%): المكسب على الورق مش بيتاخد في الحقيقة")
    return {"summary": f"جرّبت 4 طرق دخول لـ «{t}» على {_stocks(dfs)} سهم: {why}.", "points": pts, "ideas": [],
            "numbers": {"best": best[0], "best_net": round(best[1], 2)}}


def regime(st, dfs):
    """Rashid's question: what works when the market is falling? Every followed or stable idea and every documented
    effect (engine/anomalies.py), cut to the days fewer than 40% of the stocks are above their 50-day average."""
    from . import anomalies, shady_mind as sm
    cands = [p for p in st.get("pipeline", []) if p.get("status") in ("متابعة", "ثابتة") and p.get("when")]
    cands += [a for a in anomalies.ideas(dfs)]
    seen, rows, ideas = set(), [], []
    for p in cands:
        k = sm.describe_idea(p) + str(p["horizon"])
        if k in seen:
            continue
        seen.add(k)
        when = [w for w in p["when"] if w["f"] != "mkt_breadth"][:2] + [{"f": "mkt_breadth", "op": "<", "v": 40.0}]
        base_t = _short(p["title"].replace(" في سوق نازل", ""), 70)   # 2.22.0: a cut of a cut said «في سوق نازل في سوق نازل»
        v = {"title": f"{base_t} في سوق نازل", "when": when, "horizon": p["horizon"]}
        r = sm.run_idea(v, dfs)
        sd = st.setdefault("shadia", {})
        sd["tests_total"] = int(sd.get("tests_total", 0)) + 1   # every cut tried is one more try behind the bar
        if r and r.get("t") is not None:
            rows.append((r["t"], r.get("diff_pct", 0), r["n"], v))
    if not rows:
        return None
    rows.sort(key=lambda x: -x[0])
    good = [x for x in rows if x[0] >= 2 and x[1] > 0]
    pts = [f"«{_short(x[3]['title'], 70)}»: الفرق {x[1]:+.2f}% (t={x[0]:.1f}، {x[2]} حالة)" for x in rows[:4]]
    ideas = [x[3] for x in good[:2]]
    return {"summary": f"قصّيت {len(rows)} فكرة على الأيام اللي أقل من 40% من الأسهم فيها فوق متوسط 50 يوم: "
                       + (f"{len(good)} بتكسب بفرق واضح في السوق النازل، وهجرّب أحسنها." if good else "ولا واحدة بتكسب بفرق واضح في السوق النازل."),
            "points": pts, "ideas": ideas, "numbers": {"tested": len(rows), "good": len(good)}}


REANSWER_DAYS = 7


def recent(st, q, today, days=REANSWER_DAYS):
    """The lab answered this exact question in the last `days` days (the answer changes only as history grows)."""
    import datetime as dt
    for x in reversed(st.get("library", [])):
        if x.get("topic") == q and x.get("lab"):
            try:
                return (dt.date.fromisoformat(today) - dt.date.fromisoformat(x.get("date", ""))).days < days
            except (ValueError, TypeError):
                return True
    return False


def answer(st, item, dfs):
    """A team question answered on the prices: {summary, points, ideas, numbers, kind, ref} or None when it is not a
    data question we can compute (it then goes to the web study)."""
    if not dfs:
        return None
    k = kind_of(item)
    if k == "regime":
        res = regime(st, dfs)
        p = None
    else:
        p = resolve(st, item)
        if p is None or k is None:
            return None
        res = {"months": months, "days": days, "entry": entry}[k](p, dfs)
    if not res:
        return None
    res.update(kind=k, ref=(p or {}).get("key"))
    return res
