"""Shadia (شاديه): the night shift. She works while Shady sleeps or rests, and he continues from what she leaves.

What she does, with real numbers and no model in the loop (so it costs no quota and cannot make things up):
* checks every idea Shady found with the team's one referee (engine/referee.py): most years, after trading costs, with
  its thresholds nudged +-20% and other holding periods, against the number of ideas tested so far (the more ideas
  tried, the higher the bar), and then once on the sealed history nobody looked at;
* scans candle-shape conditions herself (one feature a round) and queues what survives the same bar;
* writes him a handoff note: what held, what died and why, and what to read next.
An idea that passes becomes "ثابتة". From level 3 it is also followed forward on paper (book "ideas" in the journal).
Nothing here touches the trading rules or the account.
"""
import math

import numpy as np

from . import shady_mind as sm

COST_PCT = 0.7          # round trip on a busy stock (the referee's own cost follows each stock's liquidity)
MIN_N = 60
UNLOCK_CHECK, UNLOCK_FORWARD = 2, 3     # levels: Shadia checks his ideas from 2, a stable idea is followed forward from 3
UNLOCK_GATE, UNLOCK_LOAD = 4, 5         # 4: an idea that only works in one market state is skipped in the other; 5: bigger load
CAPS = [(1, "بيذاكر ويجرّب أفكاره على تاريخ كل الأسهم"),
        (2, "شاديه بتفحص أفكاره فحص صارم (نص التاريخ التاني، السنين، العمولات، تحريك الأرقام، وعدد الأفكار اللي اتجربت)"),
        (3, "الفكرة اللي تثبت بتتحط تحت متابعة حقيقية على الورق في دفتر لوحدها، من غير فلوس، وشاديه بتفهم كل فكرة ثابتة: بتشتغل في أنهي سوق وبأنهي قوة وبعد كام يوم"),
        (4, "الفكرة اللي بتشتغل في سوق طالع بس ماتتسجلش في دفتر الأفكار وهو نازل (والعكس)، عشان الدفتر يختبرها في المكان اللي بتشتغل فيه"),
        (5, "شاديه تقدر تفحص لحد 6 أفكار في الجولة بدل 4 لما الطابور يكبر")]


def caps(level_n):
    return [{"level": n, "text": t, "open": level_n >= n} for n, t in CAPS]


_CACHE = {}


def content_key(d):
    """What a price table IS (not where it lives in memory: an id() is reused once the old table is freed, which
    returned another stock's features from this cache)."""
    c, v = d["close"].to_numpy(float), d["volume"].to_numpy(float)
    return (len(d), str(d.index[0]), str(d.index[-1]), round(float(c.sum()), 6), round(float(v.sum()), 3))


def _feat(d):
    """Features of one stock's history, computed once per run (the same stock is read for every variant)."""
    from . import context   # the market around the stock is part of its features (0.87.0)
    k = (content_key(d), context.ident())
    if k not in _CACHE:
        if len(_CACHE) > 400:
            _CACHE.clear()
        _CACHE[k] = sm._features(d)
    return _CACHE[k]


# ---------- observations ----------
def _obs(idea, dfs, min_len=260):
    """Every tradeable stock-day by the one referee (2.70.0): (edge over the market of the same sessions, hit, year,
    place in time, day, cost %). See engine/referee.py for what each of them means and why."""
    from . import referee
    referee.use(dfs)
    rets, hits, years, days, cost = [], [], [], [], []
    h = int(idea["horizon"])
    for d in dfs.values():
        if len(d) < min_len:
            continue
        F = _feat(d)
        f = referee.ret(d, h)
        m = np.ones(len(f), bool)
        for w in idea["when"]:
            x = F[w["f"]]
            with np.errstate(invalid="ignore"):
                m &= (x < w["v"]) if w["op"] == "<" else (x > w["v"])
        ok = np.isfinite(f)
        rets.append(f[ok])
        hits.append(m[ok])
        years.append(d.index.year.to_numpy()[ok])
        days.append(referee.day(d)[ok])
        cost.append(referee.cost(d)[ok])
    if not rets or not sum(len(x) for x in rets):
        return None
    day = np.concatenate(days)
    order = (day - day.min()) / max(1, day.max() - day.min())
    return np.concatenate(rets), np.concatenate(hits), np.concatenate(years), order, day, np.concatenate(cost)


def _diff(r, hit, mask=None, day=None, h=5):
    """The edge of the hits: average, difference from the rest, t. With `day` every day counts once and only blocks of
    2h sessions are counted (engine/referee.py); without it the rows are taken as separate cases."""
    sel = hit if mask is None else hit & mask
    a = r[sel]
    if len(a) < 2:
        return None
    if day is not None:
        from . import referee
        avg, t, blocks = referee.block_t(a, day[sel], h, grid=day)
        return {"n": int(len(a)), "avg": avg * 100, "diff": avg * 100, "t": float(t), "blocks": int(blocks)}
    base = r if mask is None else r[mask]
    d = float(a.mean() - base.mean())
    t = d / (a.std(ddof=1) / math.sqrt(len(a))) if a.std() > 0 else 0.0
    return {"n": int(len(a)), "avg": float(a.mean()) * 100, "diff": d * 100, "t": float(t)}


def t_required(n_tested):
    """The bar for one idea when `n_tested` ideas were tried: 3, rising with the number of tries."""
    return max(3.0, math.sqrt(2 * math.log(max(n_tested, 2))))


def _variants(idea):
    out = []
    for k in range(len(idea["when"])):
        for scale in (0.8, 1.2):
            w = [dict(x) for x in idea["when"]]
            v = w[k]["v"]
            w[k]["v"] = v * scale if v else (1.0 if scale > 1 else -1.0)
            out.append(dict(idea, when=w))
    for hz in (5, 10):
        if hz != idea["horizon"]:
            out.append(dict(idea, horizon=hz))
    return out


def check(idea, dfs, n_tested, evo=None, bar_bonus=0.0, opened=()):
    """The strict test (2.70.0: by engine/referee.py). Returns {ok, t, n, need, checks:[{key, ok, ar}]}; ok only when
    every check holds. Everything is judged on the history before the seal; the sealed part is opened only for an idea
    that has nothing left to fix, and its bar follows the p of every idea opened before (`opened`).
    bar_bonus: what the team added to her bar after her cleared ideas did poorly forward (engine/team.py)."""
    from . import referee
    base = _obs(idea, dfs)
    if base is None:
        return {"ok": False, "n": 0, "t": None, "ref": 2, "checks": [{"key": "data", "ok": False, "ar": "مفيش بيانات كفاية للفحص"}]}
    r, hit, yr, _order, day, cost = base
    h = int(idea["horizon"])
    seen, sealed = referee.parts(day)
    full = _diff(r, hit, seen, day, h)
    if not full or full["n"] < MIN_N:
        return {"ok": False, "n": (full or {}).get("n", 0), "t": None, "ref": 2,
                "checks": [{"key": "n", "ok": False, "ar": f"عينة صغيرة ({(full or {}).get('n', 0)} حالة، المطلوب {MIN_N}+)"}]}
    checks = []
    need = round(t_required(n_tested) + float(bar_bonus or 0), 2)
    checks.append({"key": "t", "ok": full["t"] >= need and full["diff"] > 0,
                   "ar": f"الفرق عن السوق في نفس الأيام {full['diff']:+.2f}% (t={full['t']:.1f}، المطلوب {need:.1f} عشان جرّبنا {n_tested} فكرة" + (f" وزيادة {bar_bonus:g} من الفريق" if bar_bonus else "") + ")"})
    ys = [(y, _diff(r, hit, seen & (yr == y), day, h)) for y in sorted(set(yr[seen].tolist()))]
    ys = [(y, d) for y, d in ys if d and d["n"] >= 15]
    pos = sum(1 for _, d in ys if d["diff"] > 0)
    yk = len(ys) >= 3 and pos / len(ys) >= 0.6
    checks.append({"key": "years", "ok": yk, "ar": f"سبقت السوق في {pos} من {len(ys)} سنة" + ("" if yk else " (المطلوب 60% من السنين)")})
    c0 = float(cost[hit & seen].mean())
    net = full["avg"] - c0
    checks.append({"key": "costs", "ok": net > 0, "ar": f"زيادة الصفقة عن السوق {full['avg']:+.2f}%، وبعد العمولة وفرق السعر ({c0:.2f}% على حسب سيولة أسهمها) {net:+.2f}%"})
    var = []
    for v in _variants(idea):
        o = _obs(v, dfs)
        d = _diff(o[0], o[1], referee.parts(o[4])[0], o[4], int(v["horizon"])) if o else None
        var.append(bool(d and d["n"] >= 30 and d["diff"] > 0))
    rk = bool(var) and sum(var) / len(var) >= 0.75
    checks.append({"key": "robust", "ok": rk, "ar": f"لما حرّكت أرقامها ±20% وغيّرت مدة الإمساك: {sum(var)} من {len(var)} فضلوا سابقين السوق"})
    out = {"n": full["n"], "t": round(full["t"], 2), "avg_pct": round(full["avg"], 2), "diff_pct": round(full["diff"], 2),
           "net_pct": round(net, 2), "need": need, "ref": 2}
    if all(c["ok"] for c in checks):
        s = _diff(r, hit, sealed, day, h)
        bar = referee.need_t(opened)
        if not s or s["n"] < 30 or s.get("blocks", 0) < referee.MIN_BLOCKS:
            checks.append({"key": "sealed", "ok": False, "ar": f"حالاتها في التاريخ المقفول قليلة ({(s or {}).get('n', 0)}): مينفعش يتحكم عليها"})
        else:
            sn = s["avg"] - float(cost[hit & sealed].mean())
            out["sealed"] = {"n": s["n"], "t": round(s["t"], 2), "diff_pct": round(s["diff"], 2), "net_pct": round(sn, 2),
                             "p": round(referee.p_of(s["t"]), 5), "need": bar}
            checks.append({"key": "sealed", "ok": bool(s["t"] >= bar and sn > 0),
                           "ar": f"فتحت لها التاريخ المقفول (من {np.datetime64(referee.cut(day), 'D')})، ودي مرة واحدة لكل فكرة: "
                                 f"{s['n']} حالة، الفرق {s['diff']:+.2f}% (t={s['t']:.1f}، المطلوب {bar:g})، وبعد العمولة {sn:+.2f}%"})
    out.update(ok=all(c["ok"] for c in checks), checks=checks)
    return out


# ---------- the pipeline ----------
def experiments_run(st):
    """1.1.3: every experiment Shady ever ran. The list keeps only the last 40, so its length undercounted his tests
    once the lab and the effects catalog ran several a round, and the strict bar would have dropped with it. His
    counter of experiment results is kept for good."""
    return max(len(st.get("experiments", [])), int((st.get("counts") or {}).get("experiment", 0)))


def tests_run(st, p=None):
    """How many ideas were tried since the referee changed (`era`: engine/team.new_era). An idea grown by the search was
    picked out of everything the search tried, so all of that counts against it too."""
    e = st.get("era") or {}
    n = int((st.get("shadia") or {}).get("tests_total", 0)) + experiments_run(st) - int(e.get("tests0", 0))
    if p is not None and p.get("origin") == "evolved":
        n += int((st.get("evo") or {}).get("tests", 0))
    return max(0, n)


def opened(st):
    """The p of every idea the sealed history was opened for."""
    return [float(x["p"]) for x in st.get("seal_book") or [] if x.get("p") is not None]


def open_seal(st, p, res, today):
    """Write down that the sealed history was opened for this idea: it is never opened for it again, and it counts in the
    bar of every idea after it."""
    s = res.get("sealed")
    if s and not any(x["key"] == p["key"] for x in st.get("seal_book") or []):
        st["seal_book"] = (st.get("seal_book") or []) + [{"key": p["key"], "title": str(p.get("title"))[:120], "date": today, "p": s["p"], "t": s["t"],
                                                          "net": s["net_pct"], "ok": bool(res["ok"])}]


def family(p):
    """An idea's family: the same conditions (feature and direction) and the same holding period."""
    return tuple(sorted((w["f"], w["op"]) for w in p.get("when") or [])), int(p.get("horizon", 5))


NEAR_TOL = 0.06


def near_copy(a, b, tol=NEAR_TOL):
    """True when b is a's family with every threshold within 6% (1.1.0). Up to 1.0.2 the daily candle scan took the
    20%/80% percentiles of a history that grows by a day, so "body > 1.522", "> 1.524" and "> 1.589" each went into
    the pipeline as a new idea and were tested and followed as three: the same bet counted three times."""
    if family(a) != family(b):
        return False
    wa = sorted(a["when"], key=lambda w: (w["f"], w["op"]))
    wb = sorted(b["when"], key=lambda w: (w["f"], w["op"]))
    return all(abs(float(x["v"]) - float(y["v"])) <= tol * max(abs(float(x["v"])), abs(float(y["v"])), 1.0) for x, y in zip(wa, wb))


def enqueue(st, rec, today, by="شادي", extra=None):
    """Put an idea he tested into the pipeline when it looks promising: enough cases, positive, t >= 2."""
    when = rec.get("when") or []
    if not when or rec.get("n") is None or (rec.get("t") or 0) < 2 or (rec.get("diff_pct") or 0) <= 0 or rec["n"] < MIN_N:
        return None
    if impossible(when):
        return None
    pipe = st.setdefault("pipeline", [])
    key = "|".join(f"{w['f']}{w['op']}{w['v']:g}" for w in when) + f"|{rec.get('horizon', 5)}"
    if any(p["key"] == key for p in pipe):
        return None
    cand = {"when": when, "horizon": rec.get("horizon", 5)}
    if any(near_copy(cand, p) for p in pipe):   # 1.1.0: the same idea with a threshold moved a hair is not a new idea
        st.setdefault("shadia", {})["near_copies"] = int((st.get("shadia") or {}).get("near_copies", 0)) + 1
        return None
    p = {"key": key, "title": str(rec.get("title") or rec.get("rule") or key)[:160], "when": when, "horizon": rec.get("horizon", 5),
         "found_by": by, "date": today, "status": "جديدة", "first": {"n": rec["n"], "t": rec.get("t"), "diff_pct": rec.get("diff_pct")}}
    p.update(extra or {})
    pipe.append(p)
    st["pipeline"] = trim(pipe)
    return p


KEEP_STATUSES = ("متابعة", "ثابتة", "مختلفين عليها", "اتسحبت")


def trim(pipe, n=60, cap=160):
    """2.39.0: keep the pipeline short without forgetting what matters. Before, the newest 60 ideas were kept
    whatever their status, so an idea under forward follow-up fell out before its paper trades closed and the team
    never learned from them (0 of 12 closed idea trades matched an idea). Followed, stable, disputed and retired
    ideas, and any with a forward record, stay; the oldest of the rest go first."""
    keep = [i for i, p in enumerate(pipe) if p.get("status") in KEEP_STATUSES or p.get("live")]
    rest = [i for i in range(len(pipe)) if i not in set(keep)]
    room = max(0, n - len(keep))
    chosen = set(keep[-cap:]) | set(rest[-room:] if room else [])
    return [p for i, p in enumerate(pipe) if i in chosen]


def from_key(key, title=None, horizon=None):
    """Rebuild an idea's rule from its key ('body_pct>1.589|vol_ratio>1.5|5') so a trade whose idea left the
    pipeline can still be judged against it."""
    import re
    parts = str(key or "").split("|")
    if len(parts) < 2:
        return None
    when = []
    for x in parts[:-1]:
        m = re.fullmatch(r"([a-z_0-9]+)([<>])(-?[0-9.]+(?:e-?[0-9]+)?)", x)
        if not m:
            return None
        when.append({"f": m.group(1), "op": m.group(2), "v": float(m.group(3))})
    try:
        h = int(parts[-1])
    except ValueError:
        return None
    return {"key": key, "title": str(title or key)[:160], "when": when, "horizon": horizon or h}


def scan_candles(dfs, st, k):
    """One candle-shape feature a round: the extreme 20% on each side, held 5 and 10 sessions. Every hypothesis
    counts in tests_total, so the bar rises with how many she has tried."""
    from . import referee
    names = [f for f in sm.FEATURES if f in ("body_pct", "upper_wick", "lower_wick", "close_pos", "gap_pct", "range_pct", "prev_body_pct")]
    f = names[k % len(names)]
    vals = []
    for d in dfs.values():
        if len(d) >= 260:
            x = _feat(d)[f]
            vals.append(x[np.isfinite(x)])
    if not vals:
        return f, []
    pooled = np.concatenate(vals)
    lo, hi = float(np.percentile(pooled, 20)), float(np.percentile(pooled, 80))
    found = []
    sh = st.setdefault("shadia", {})
    for op, v in (("<", lo), (">", hi)):
        for hz in (5, 10):
            idea = {"title": f"{sm.FEATURES[f]} {'أقل من' if op == '<' else 'أكبر من'} {v:.2f} ويمسك {hz} يوم", "when": [{"f": f, "op": op, "v": round(v, 3)}], "horizon": hz}
            sh["tests_total"] = int(sh.get("tests_total", 0)) + 1
            o = _obs(idea, dfs)
            d = _diff(o[0], o[1], referee.parts(o[4])[0], o[4], hz) if o else None
            if d and d["n"] >= MIN_N and d["diff"] > 0 and d["t"] >= t_required(sh["tests_total"]):
                found.append(dict(idea, n=d["n"], t=round(d["t"], 2), diff_pct=round(d["diff"], 2)))
    return f, found


# shares of the day's range: a real candle can't go below 0 or above 100 (engine/shady_mind.py _features)
BOUNDED = ("upper_wick", "lower_wick", "close_pos")
BAD_DATA_AR = ("الشرط ده مستحيل في شمعة حقيقية (الافتتاح أو الإغلاق برا أعلى وأقل سعر في اليوم): "
               "اللي ظهر كان غلط في أسعار الافتتاح، مش ميزة في السوق")


def impossible(when):
    """True when a condition asks for a wick or a close position outside 0-100, which only bad price rows met."""
    for w in when or []:
        v = w.get("v")
        if w.get("f") in BOUNDED and isinstance(v, (int, float)) and (
                (w.get("op") == "<" and v <= 0) or (w.get("op") == ">" and v >= 100)):
            return True
    return False


def retire_impossible(st, act=None, today=None):
    """1.1.2: ideas found on candles that can't exist are retired once, with the reason on the idea."""
    out = []
    for p in st.get("pipeline", []):
        if p.get("bad_data") or not impossible(p.get("when")):
            continue
        p.update(status="مش ثابتة", bad_data=True, answered=True, retired_at=today)
        chk = p.setdefault("check", {})
        chk["ok"] = False
        chk["checks"] = [{"key": "data", "ok": False, "ar": BAD_DATA_AR}] + list(chk.get("checks") or [])
        out.append(p["title"])
    if out and act:
        act("shadia_check", f"شاديه شالت {len(out)} فكرة كانت مبنية على شموع مستحيلة (غلط في أسعار الافتتاح)", 0, "board")
    return out


def round_(st, dfs, act, today, level_n, now_iso=None):
    """One night round: check the new ideas (how many: the team's setting), scan one candle feature, leave the
    handoff note. An idea she clears is not followed forward yet: Shady challenges it first (engine/team.py)."""
    from . import team
    sh = st.setdefault("shadia", {})
    pipe = st.setdefault("pipeline", [])
    did, stable, killed = [], [], []
    retire_impossible(st, act, today)
    if level_n >= UNLOCK_CHECK:
        order = {k: i for i, k in enumerate(((st.get("team") or {}).get("plan") or {}).get("queue") or [])}
        new = sorted((p for p in pipe if p["status"] == "جديدة"), key=lambda p: order.get(p["key"], len(order)))   # Rashid's order
        for p in new[:int(team.cfg(st, "checks_per_round"))]:
            tested = tests_run(st, p)
            res = check(p, dfs, tested, evo=st.get("evo"), bar_bonus=team.cfg(st, "bar_bonus"), opened=opened(st))
            open_seal(st, p, res, today)
            try:   # 1.3.0: Deflated Sharpe, reported next to her verdict; it does not change the verdict
                from . import alpha_lab
                res["dsr"] = alpha_lab.dsr_of(p, dfs, tested)
            except Exception:  # noqa: BLE001
                res["dsr"] = None
            p["check"] = res
            p["checked_at"] = today
            if res["ok"]:
                p["status"] = "ثابتة"
                stable.append(p["title"])
                act("shadia_check", f"شاديه فحصت فكرة \"{p['title'][:60]}\" وثبتت: كل الفحوصات عدّت", 8, "board")
            else:
                p["status"] = "مش ثابتة"
                why = next((c["ar"] for c in res["checks"] if not c["ok"]), "")
                killed.append((p["title"], why))
                act("shadia_check", f"شاديه فحصت فكرة \"{p['title'][:50]}\" وماثبتتش: {why[:90]}", 4, "board")
            if p.get("origin") == "evolved":
                from . import evolution
                evolution.learn(st, p, res["ok"])
            team.on_verdict(st, p, res, today, now_iso or today)
            did.append(p["title"])
    found = []
    if sh.get("scan_date") != today:   # 2.70.0: one candle feature a night. Every round (~40 a day) only added tries to the bar
        f, found = scan_candles(dfs, st, int(sh.get("scan_k", 0)))
        sh["scan_k"], sh["scan_date"] = int(sh.get("scan_k", 0)) + 1, today
        act("scan", f"شاديه فحصت شكل الشمعة ({sm.FEATURES[f][:40]}): طلع {len(found)} حاجة تستاهل", 3, "screen")
    for rec in found:
        if enqueue(st, rec, today, by="شاديه"):
            did.append(rec["title"])
    evo_line = None
    try:   # the living search: a model-free population that evolves a little every round
        from . import evolution
        r = evolution.round_(st, dfs, act, today) if (st.get("evo") or {}).get("night") != today else None   # 2.70.0: once a night
        if r:
            st["evo"]["night"] = today
        if r:
            evo_line = (f"الجيل {r['gen']}: جرّبت {r['evals']} فكرة" + (" وبعت فكرة جديدة للفحص" if r["promoted"] else "")
                        + f"، مزاجي: {r['mood']}")
            if r["promoted"]:
                did.append(r["promoted"])
    except Exception as e:  # noqa: BLE001 - the search must never break the checks above
        act("shadia_evolve", f"التطور وقف الجولة دي ({type(e).__name__})", 0, "screen")
    nxt = [{"q": f"ليه فكرة \"{t[:80]}\" ماثبتتش؟ ({w[:60]})", "why": "شاديه: فكرة سقطت", "from": "شاديه"} for t, w in killed[:2]]
    nxt += [{"q": f"إيه الأساس النظري أو الأبحاث وراء فكرة \"{t[:80]}\"؟", "why": "شاديه: فكرة ثبتت", "from": "شاديه"} for t in stable[:1]]
    st["handoff"] = {"from": "شاديه", "at": now_iso, "date": today, "did": did[:6], "stable": stable, "killed": [t for t, _ in killed],
                     "next": nxt, "evo": evo_line, "read_at": None}
    sh.update(rounds=int(sh.get("rounds", 0)) + 1, last_round=now_iso, last_date=today)
    return st["handoff"]


def read_handoff(st, act):
    """Shady reads what Shadia left and continues from it: her questions go to the front of his queue."""
    h = st.get("handoff")
    if not h or h.get("read_at") or not (h.get("did") or h.get("next")):
        return None
    q = st.setdefault("curiosity", [])
    seen = {x["q"] for x in q} | {x["topic"] for x in st.get("library", [])}
    new = [x for x in h.get("next", []) if x["q"] not in seen]
    q[:0] = new
    n_st = len(h.get("stable") or [])
    act("handoff", f"قرا مذكرة شاديه: {len(h.get('did', []))} حاجة اتفحصت، {n_st} ثبتت، {len(h.get('killed') or [])} سقطت. ضاف {len(new)} سؤال للمذاكرة", 10 * n_st, "desk")
    if h.get("evo"):
        act("handoff", f"شاديه سابتله خبر عن التطور: {h['evo']}", 2, "desk")
    h["read_at"] = True
    return h


def cleared(p):
    """Did the idea pass her strict check? (Later steps - his challenge, the forward record - don't undo that.)"""
    return bool(p["check"].get("ok")) if p.get("check") else p.get("status") in ("ثابتة", "متابعة")


# ---------- awareness ----------
def mind(st, forward=None):
    """What he knows about his own track record, from the numbers (never written by a model)."""
    pipe = st.get("pipeline", [])
    checked = [p for p in pipe if p["status"] != "جديدة"]
    ok = [p for p in checked if cleared(p)]   # cleared her check, whatever happened after
    fails = {}
    for p in checked:
        for c in (p.get("check") or {}).get("checks", []):
            if not c["ok"]:
                fails[c["key"]] = fails.get(c["key"], 0) + 1
    name = {"t": "الفرق مش قوي كفاية بعد عدد الأفكار اللي اتجربت", "sealed": "بتقع على التاريخ المقفول اللي محدش بص عليه",
            "years": "كسبانة في سنين قليلة بس", "costs": "الزيادة عن السوق أقل من العمولة وفرق السعر", "robust": "بتتبوّظ لما الأرقام تتحرك شوية",
            "n": "عينة صغيرة", "data": "مفيش بيانات"}
    top = max(fails, key=fails.get) if fails else None
    surv = round(100 * len(ok) / len(checked)) if checked else None
    ex = st.get("experiments", [])
    sig = sum(1 for e in ex if abs(e.get("t") or 0) >= 3)
    m = {"ideas_found": len(pipe), "checked": len(checked), "stable": len(ok), "killed": len(checked) - len(ok),
         "survival_pct": surv, "tests_total": int((st.get("shadia") or {}).get("tests_total", 0)) + experiments_run(st), "era_tests": tests_run(st), "main_weakness": name.get(top),
         "first_pass_pct": round(100 * sig / len(ex)) if ex else None, "forward": forward}
    m["evo"] = (st.get("evo") or {}).get("summary")
    if surv is None:
        m["lesson"] = "لسه مفيش فكرة اتفحصت فحص كامل، فمش عارف أنا بغلط في إيه."
    else:
        m["lesson"] = (f"من {len(checked)} فكرة اتفحصت، {len(ok)} بس ثبتت ({surv}%). " +
                       (f"أكتر حاجة بتوقّع أفكاري: {name.get(top)}. " if top else "") +
                       "قبل ما أقترح فكرة جديدة لازم أتأكد منها دي.")
    return m


# ---------- the forward book ----------
def idea_signals(pipeline, dfs, gated=False, top=4):
    """Today's signals from the ideas under forward follow-up (status 'متابعة'): bought at the next open (skipped if
    it opens 1.5% higher), stop 1.5 ATR, target min(2.5 ATR, 10%), out after the idea's holding period."""
    from .indicators import atr
    live = [p for p in pipeline or [] if p.get("status") == "متابعة"]
    if not live or not dfs:
        return []
    vals = {s: float((d["close"] * d["volume"]).tail(20).mean()) for s, d in dfs.items() if len(d) >= 260}
    if not vals:
        return []
    cut = np.percentile(list(vals.values()), 30)
    from . import understand   # late import: understand reads this module
    mk = understand.market_now(dfs)
    if mk:   # an idea that only ever worked in one market state is not followed in the other (level 4+, set by the team)
        live = [p for p in live if not ((p.get("understanding") or {}).get("gate")
                                        and p["understanding"].get("only") == ("down" if mk["up"] else "up"))]
    rows = []
    for s, v in vals.items():
        if not v >= cut:
            continue
        d = dfs[s]
        F = None
        for p in live:
            if F is None:
                F = _feat(d)
            ok = True
            for w in p["when"]:
                x = F[w["f"]][-1]
                if not np.isfinite(x) or not ((x < w["v"]) if w["op"] == "<" else (x > w["v"])):
                    ok = False
                    break
            if not ok:
                continue
            c = float(d["close"].iloc[-1])
            a = float(atr(d).iloc[-1])
            if not (np.isfinite(a) and a > 0 and c > 0.1):
                continue
            risk, gain = 1.5 * a / c * 100, min(2.5 * a, 0.10 * c) / c * 100
            if risk > 8:
                continue
            rows.append({"symbol": s, "entry": round(c, 4), "entry_max": round(c * 1.015, 4), "risk_pct": round(risk, 2),
                         "gain_pct": round(gain, 2), "max_hold": int(p["horizon"]), "gated": bool(gated), "_v": v,
                         "idea": p["title"][:80], "idea_key": p.get("key")})
            break
    rows.sort(key=lambda x: -x["_v"])
    for r in rows:
        r.pop("_v", None)
    return rows[:top]


# ---------- her own level and character (only from what she actually did) ----------
LEVELS = [(0, "متدربة"), (100, "مساعدة باحثة"), (300, "باحثة"), (700, "باحثة أولى"), (1500, "رئيسة الفحص"), (3000, "خبيرة تحقق")]
XP_ROUND, XP_CHECK, XP_STABLE = 10, 20, 40          # per round / per idea she checked / per idea that survived


def profile(st, forward=None):
    sd = st.get("shadia") or {}
    pipe = st.get("pipeline", [])
    checked = [p for p in pipe if p["status"] != "جديدة"]
    ok = [p for p in checked if cleared(p)]
    rounds, tests = int(sd.get("rounds", 0)), int(sd.get("tests_total", 0))
    xp = rounds * XP_ROUND + len(checked) * XP_CHECK + len(ok) * XP_STABLE
    cur = [x for x in LEVELS if xp >= x[0]][-1]
    nxt = next((x for x in LEVELS if x[0] > xp), None)
    fwd = (forward or {})
    followed = int(fwd.get("closed") or 0) + int(fwd.get("open") or 0)
    killed = len(checked) - len(ok)
    return {"n": LEVELS.index(cur) + 1, "title": cur[1], "xp": xp, "from": cur[0], "to": nxt[0] if nxt else None,
            "next_title": nxt[1] if nxt else None,
            "traits": [
                {"name": "فاحصة", "v": min(100, 20 * len(checked)), "why": f"فحصت {len(checked)} فكرة فحص كامل"},
                {"name": "كشّافة شموع", "v": min(100, tests // 4), "why": f"{tests} اختبار على أشكال الشموع"},
                {"name": "صارمة", "v": round(100 * killed / len(checked)) if checked else 50,
                 "why": (f"أسقطت {killed} من {len(checked)}" if checked else "لسه مفيش فحص كامل")},
                {"name": "منتظمة", "v": min(100, rounds * 4), "why": f"اشتغلت {rounds} جولة"},
                {"name": "متابِعة", "v": min(100, 20 * followed), "why": f"{followed} فكرة تحت المتابعة على الورق" if followed else "مفيش فكرة اتتابعت لسه"},
            ]}
