"""The team: Shady and Shadia as two colleagues who talk, argue with evidence, learn from what really happened and
tune their own research settings.

Roles (each looks at an idea with a different lens, so one can catch what the other misses):
* Shady (شادي, day, 10:00-22:00 Cairo) is the explorer: he studies on the web, turns what he reads into testable
  ideas, and is the second pair of eyes on every idea Shadia clears. His lens is "does it work NOW and where money
  can really move": the last two years only, liquid stocks only, after costs, and not carried by a handful of stocks.
* Shadia (شاديه, his breaks and the night) is the validator and the breeder: she checks every idea on all of
  history (halves, years, costs, nudged numbers, unseen history) and runs the evolutionary search.

What they do together, every round (all of it from numbers in the files; no model writes a message here):
* talk in a shared room (`team.room`): her verdicts, his challenges, appeals, replies, the morning stand-up, his
  evening note to her, the weekly retro. Each message can answer an earlier one (`reply_to`);
* argue: an idea she clears goes to his challenge before it is followed forward. If he fails it she either
  accepts or disputes with her evidence, and a disputed idea is settled by the forward paper record, which also
  keeps score of who was right. When she kills one of his ideas he may appeal ONCE with a revision aimed at the
  exact check that failed (the appeal counts as one more test, so the bar rises);
* learn from real outcomes: every followed idea is scored on its own paper trades. An idea that loses forward is
  retired, its features count against it in her search, and he gets the question "why did it fail live?";
  her precision (how many ideas she cleared turned out good forward) raises her own bar when it is poor;
* learn about themselves: he predicts the chance she will clear each idea he sends; his calibration is scored
  (Brier) and he stops sending the kind of idea that keeps dying (still sending one in five, to keep learning);
* read Claude's reviews of his drafts and keep the lessons in the shared memory.

Hard limits (each has a test in tests/test_team.py):
* nothing here changes a trading rule, the account or any money. The most an idea can earn is a PROPOSAL
  ("مرشحة للقواعد") for a human / Claude review, and the program would still need champion / challenger;
* the settings the team may change are a fixed whitelist with bounds (SETTINGS). A research bar is only ever
  raised on poor evidence and lowered back toward its default only on stronger evidence; every change is logged
  with its evidence and a version number and can be reverted (`revert`).
"""
import datetime as dt
import math
from zoneinfo import ZoneInfo

import numpy as np

from . import council, shadia, understand

SHADY, SHADIA, TEAM, REVIEWER = "شادي", "شاديه", "الفريق", "المراجعة (Claude)"
ROOM_MAX, LESSONS_MAX = 300, 120   # their shared memory (raised in 0.80.0: room 160 -> 300, lessons 50 -> 120)
RECENT_MIN_N = 30            # his challenge needs at least this many cases in his two years, or it can't judge
RECENT_DAYS = 730            # his lens: the last two years (calendar days)
SPREAD_MIN_STOCKS = 8
SPREAD_KEEP = 0.4          # without its 3 best stocks an idea must keep at least 40% of its edge
RETIRE_N, PROPOSE_N = 8, 20  # closed paper trades before an idea can be retired / proposed for the rules
PROPOSE_MIN_AVG, PROPOSE_T = 0.40, 1.65   # the same bar as the pre-registered live test (engine/livetest.py)
CHANGE_COOLDOWN_DAYS = 7
EXPLORE_EVERY = 3            # 2.32.0: one in three (was five): more bold tries. He still sends one in three of the ideas his record says will die, to keep learning

# what the team may change by itself: key -> (default, low, high, step, what it is)
SETTINGS = {
    "bar_bonus": (0.0, 0.0, 1.5, 0.25, "زيادة على عتبة t اللي شاديه بتطلبها في الفحص الصارم"),
    "checks_per_round": (2, 2, 6, 1, "عدد الأفكار اللي شاديه بتفحصها في الجولة"),
    "send_min_t": (2.0, 2.0, 4.0, 1.0, "أقل t لفكرة شادي عشان يبعتها لشاديه"),
}
STATUS_AR = {"جديدة": "مستنية فحص شاديه", "ثابتة": "عدّت عند شاديه ومستنية مراجعة شادي", "مختلفين عليها": "شادي وقّعها وشاديه هترد",
             "متابعة": "بتتتابع على الورق", "مش ثابتة": "سقطت", "اتسحبت": "اتسحبت بعد ما خسرت في الواقع"}
CHECK_AR = {"recent": "آخر سنتين", "net": "بعد العمولات", "liquid": "الأسهم السايلة بس", "spread": "مش معتمدة على كام سهم"}


# ---------- a new way of judging (2.70.0) ----------
ERA = 2
# measured 2026-12-26 on 222 stocks, 2016-2026 (docs/research_log.json): every rule of one or two of the 22 features, held 5, 20 or
# 40 sessions, bought at a price a buyer can get: 3,558 tests, 8 passed before 2024 (luck alone gives about 5), none after it.
# Then two hunts by genetic programming, 106,847 formulas of price and volume on top of the forecast: the first group ranks the whole market a
# little better after 2024 (IC 0.035, t 3.9) and makes the best ten worse (0.88% -> 0.72% a week); the second, aimed at the best twenty, adds +0.04% (t 0.2)
KNOWN = ("مسحنا كل القواعد البسيطة (مؤشر أو اتنين، 3558 اختبار): ولا واحدة كسبت بعد 2024 بسعر حقيقي وبعد العمولة. "
         "وجرّبنا 107 ألف معادلة سعر وحجم فوق التوقع: ولا واحدة حسّنت أحسن أسهمه بعد 2024. فماتقترحش قاعدة مؤشرات؛ "
         "دوّر على اللي بيقلل تكلفة التنفيذ أو الخطر، أو معلومة جديدة مش في السعر والحجم")
ERA_PER_ROUND = 60         # old ideas judged again in one round (about a second each): all of them, before anyone works on one


def new_era(st, dfs, today, now_iso, act=None):
    """Once: every idea judged before the one referee (engine/referee.py) is judged again by it, a few a round, and the
    records that were built on the old numbers start over (his calibration, her search's population and habits). The old
    verdict stays on the idea (`old_check`), so the page can show what changed. Ideas with open paper trades keep them."""
    e = st.get("era") or {}
    if int(e.get("v", 1)) < ERA:
        from . import evolution
        old = st.get("evo") or {}
        st["evo"] = evolution.new_state()
        st["evo"]["old"] = {k: old.get(k) for k in ("gen", "tests", "stable", "killed")}
        t = T(st)
        t["calib"] = {"buckets": {}, "brier": [], "skipped": 0}
        e = st["era"] = {"v": ERA, "date": today, "judged": 0, "kept": 0, "was": sum(1 for p in st.get("pipeline", []) if shadia.cleared(p)),
                         "tests0": int((st.get("shadia") or {}).get("tests_total", 0)) + shadia.experiments_run(st)}
        st["seal_book"] = []
        # the queue was 68 questions about RSI, candles and volume, or about holes in ideas that are now gone. They are set
        # aside (not lost), the owner's stay, and shady_mind.topup fills it with what is still open (shady_mind.ADVANCED)
        q = [x for x in st.get("curiosity") or [] if isinstance(x, dict)]
        keep = [x for x in q if str(x.get("from", "")).startswith("عربي")]
        st["parked_questions"] = [{"q": str(x.get("q"))[:160], "from": x.get("from")} for x in q if x not in keep][:80]
        st["curiosity"] = keep
        e["parked"] = len(st["parked_questions"])
        say(st, SHADIA, "era", "لازم أعترف بحاجة: كنت بعدّي أفكار كتير غلط. كنت بحسب الشرا بسعر إقفال يوم الإشارة نفسه، وده سعر راح، وبقارن بمتوسط كل السنين "
            "بدل السوق في نفس اليوم، وبعدّ كل سهم في كل يوم دليل لوحده. من النهارده كلنا بنحكم بحكم واحد، وهعيد الحكم على كل فكرة قديمة.", now_iso, to=TEAM)
        lesson(st, SHADIA, "أي رقم بيتحسب بسعر ما حدش يقدر يشتري بيه مش ميزة، ده غلط في الحساب", today, "era")
    if not dfs:
        return 0
    todo = [p for p in st.get("pipeline", []) if p.get("when") and p.get("status") != "جديدة" and (p.get("check") or {}).get("ref") != 2
            and not p.get("bad_data")][:ERA_PER_ROUND]
    if not todo:
        return 0
    fell = []
    for p in todo:
        was = shadia.cleared(p)
        res = shadia.check(p, dfs, shadia.tests_run(st, p), evo=st.get("evo"), bar_bonus=cfg(st, "bar_bonus"), opened=shadia.opened(st))
        shadia.open_seal(st, p, res, today)
        if p.get("check"):
            p["old_check"] = {k: p["check"].get(k) for k in ("ok", "t", "diff_pct", "n")}
        p["check"], p["checked_at"] = res, today
        p.pop("understanding", None)
        e["judged"] = int(e.get("judged", 0)) + 1
        if res["ok"]:
            e["kept"] = int(e.get("kept", 0)) + 1
            p.pop("devil", None)
        else:
            if was:
                fell.append(p)
            if p.get("status") in ("ثابتة", "متابعة", "مختلفين عليها"):
                p["status"], p["answered"], p["killed_by"] = "مش ثابتة", True, "الحكم الجديد"
    old_t = sorted(float((p.get("old_check") or {}).get("t") or 0) for p in fell)
    new_t = sorted(float(p["check"].get("t") or 0) for p in fell)
    if fell:
        say(st, SHADIA, "era", f"أعدت الحكم على {len(todo)} فكرة بالحكم الجديد: {len(fell)} كنت معدّياهم وقعوا. قوتهم (t) كانت {old_t[len(old_t) // 2]:.1f} في النص، "
            f"وطلعت {new_t[len(new_t) // 2]:.1f}، و{sum(1 for p in fell if (p['check'].get('net_pct') or 0) <= 0)} منهم زيادتهم عن السوق أقل من العمولة وفرق السعر.", now_iso, to=TEAM)
        if act:
            act("shadia_check", f"شاديه أعادت الحكم على {len(todo)} فكرة بالحكم الجديد: {len(fell)} وقعوا", 8, "board")
    return len(todo)


# ---------- the room and the shared state ----------
def by_shady(p):
    """His own idea: found_by is "شادي" or "شادي (...)". "شاديه" starts with the same letters and is hers."""
    b = str(p.get("found_by", ""))
    return b == SHADY or b.startswith(SHADY + " ")


def T(st):
    t = st.setdefault("team", {})
    t.setdefault("room", [])
    t.setdefault("n", 0)
    t.setdefault("lessons", [])
    t.setdefault("calib", {"buckets": {}, "brier": [], "skipped": 0})
    t.setdefault("disputes", [])
    t.setdefault("score", {SHADY: 0, SHADIA: 0})
    t.setdefault("proposals", [])
    t.setdefault("meet", {})
    t.setdefault("reviews_read", [])
    cfg = t.setdefault("config", {"v": 0, "values": {}, "changes": []})
    for k, (d, *_rest) in SETTINGS.items():
        cfg["values"].setdefault(k, d)
    return t


def say(st, who, kind, text, now_iso, to=None, ref=None, reply_to=None):
    t = T(st)
    t["n"] += 1
    m = {"id": f"m{t['n']}", "t": now_iso, "from": who, "to": to, "kind": kind, "text": str(text)[:420], "ref": ref, "reply_to": reply_to}
    t["room"] = (t["room"] + [m])[-ROOM_MAX:]
    return m["id"]


def last_msg(st, kind=None, ref=None, who=None):
    for m in reversed(T(st)["room"]):
        if (kind is None or m["kind"] == kind) and (ref is None or m.get("ref") == ref) and (who is None or m["from"] == who):
            return m
    return None


def lesson(st, who, text, today, src):
    t = T(st)
    if any(x["text"] == text for x in t["lessons"][-15:]):
        return
    t["lessons"] = (t["lessons"] + [{"date": today, "by": who, "text": str(text)[:260], "src": src}])[-LESSONS_MAX:]


# ---------- the settings they may change ----------
def cfg(st, key):
    return T(st)["config"]["values"].get(key, SETTINGS[key][0])


def _recent_change(st, key, today, days=CHANGE_COOLDOWN_DAYS):
    for c in reversed(T(st)["config"]["changes"]):
        if c["key"] == key:
            try:
                return (dt.date.fromisoformat(today) - dt.date.fromisoformat(c["date"])).days < days
            except (ValueError, TypeError):
                return False
    return False


def set_cfg(st, key, value, who, why, today, now_iso, force=False):
    """Apply one whitelisted change (clamped to its bounds), log it with a version number and say it in the room."""
    if key not in SETTINGS:
        return None
    d, lo, hi, _step, what = SETTINGS[key]
    value = type(d)(min(hi, max(lo, value)))
    c = T(st)["config"]
    old = c["values"].get(key, d)
    if value == old or (not force and _recent_change(st, key, today)):
        return None
    c["v"] += 1
    ch = {"v": c["v"], "date": today, "by": who, "key": key, "what": what, "from": old, "to": value, "why": str(why)[:240]}
    c["changes"] = (c["changes"] + [ch])[-40:]
    c["values"][key] = value
    say(st, who, "setting", f"غيّرت إعداد (نسخة إعدادات الفريق {c['v']}): {what} من {old:g} لـ {value:g}. السبب: {why}", now_iso, to=TEAM, ref=f"cfg:{c['v']}")
    return ch


def revert(st, v, today, now_iso, who=REVIEWER):
    """Undo change number v (the value goes back to what it was before it); logged as a change of its own."""
    ch = next((x for x in T(st)["config"]["changes"] if x["v"] == v), None)
    if not ch:
        return None
    return set_cfg(st, ch["key"], ch["from"], who, f"رجوع عن التغيير رقم {v}", today, now_iso, force=True)


# ---------- Shady's lens: does it work now, where money can move? ----------
def challenge(idea, dfs, min_len=260):
    """His second check on an idea she cleared. Returns {ok: True/False/None (can't judge), checks:[...], n}."""
    from . import referee      # 2.70.0: the one referee; here on the last two years only
    referee.use(dfs)
    rows = []
    h = int(idea.get("horizon", 5))
    end = max((d.index[-1] for d in (dfs or {}).values() if len(d)), default=None)
    since = int(np.datetime64(end.date(), "D").astype(np.int64)) - RECENT_DAYS if end is not None else 0
    for s, d in (dfs or {}).items():
        if len(d) < min_len:
            continue
        F = shadia._feat(d)
        f = referee.ret(d, h)
        m = np.ones(len(f), bool)
        for w in idea["when"]:
            x = F[w["f"]]
            with np.errstate(invalid="ignore"):
                m &= (x < w["v"]) if w["op"] == "<" else (x > w["v"])
        day = referee.day(d)
        ok = np.isfinite(f) & (day >= since)
        if not ok.any():
            continue
        turn = float((d["close"] * d["volume"]).tail(60).mean())
        rows.append((s, f[ok], m[ok], turn if np.isfinite(turn) else 0.0, day[ok], referee.cost(d)[ok]))
    if not rows:
        return {"ok": None, "n": 0, "checks": [{"key": "recent", "ok": None, "ar": "مفيش أسعار كفاية عندي أحكم بيها"}]}
    r = np.concatenate([x[1] for x in rows])
    hit = np.concatenate([x[2] for x in rows])
    alld = np.concatenate([x[4] for x in rows])

    def edge(some):
        return shadia._diff(np.concatenate([x[1] for x in some]), np.concatenate([x[2] for x in some]), None,
                            np.concatenate([x[4] for x in some]), h) if some else None
    full = shadia._diff(r, hit, None, alld, h)
    n = (full or {}).get("n", 0)
    if not full or n < RECENT_MIN_N:
        return {"ok": None, "n": n, "checks": [{"key": "recent", "ok": None,
                                                 "ar": f"في آخر سنتين الشرط اتحقق {n} مرة بس، أقل من {RECENT_MIN_N}: مقدرش أحكم"}]}
    checks = [{"key": "recent", "ok": full["diff"] > 0, "ar": f"في آخر سنتين: الفرق عن السوق في نفس الأيام {full['diff']:+.2f}% على {n} حالة (t={full['t']:.1f})"}]
    net = full["avg"] - float(np.concatenate([x[5] for x in rows])[hit].mean())
    checks.append({"key": "net", "ok": net > 0, "ar": f"زيادة الصفقة عن السوق {full['avg']:+.2f}% وبعد العمولة وفرق السعر {net:+.2f}%"})
    med = float(np.median([x[3] for x in rows]))
    liq = [x for x in rows if x[3] >= med]
    dl = edge(liq)
    if dl and dl["n"] >= 20:
        checks.append({"key": "liquid", "ok": dl["diff"] > 0, "ar": f"في نص الأسهم الأكتر تداول: الفرق {dl['diff']:+.2f}% على {dl['n']} حالة"})
    else:
        checks.append({"key": "liquid", "ok": None, "ar": "الأسهم السايلة فيها حالات قليلة: مش هحكم بيها"})
    contrib = sorted(((float(x[1][x[2]].sum()), x[0], int(x[2].sum())) for x in rows if x[2].any()), reverse=True)
    stocks = len(contrib)
    rest = {s for _c, s, _n in contrib[3:]}
    ds = edge([x for x in rows if x[0] in rest])
    sp_ok = stocks >= SPREAD_MIN_STOCKS and bool(ds and full["diff"] > 0 and ds["diff"] >= SPREAD_KEEP * full["diff"])
    checks.append({"key": "spread", "ok": sp_ok, "ar": f"اتحققت في {stocks} سهم" + (f"، ومن غير أكبر 3 أسهم كسبانة الفرق {ds['diff']:+.2f}%" if ds else "")
                   + ("" if sp_ok else f" (المطلوب {SPREAD_MIN_STOCKS}+ أسهم ومن غير أكبرهم يفضل {round(100 * SPREAD_KEEP)}% من المكسب على الأقل)")})
    judged = [c for c in checks if c["ok"] is not None]
    return {"ok": all(c["ok"] for c in judged), "n": n, "avg_pct": round(full["avg"], 2), "diff_pct": round(full["diff"], 2),
            "t": round(full["t"], 2), "checks": checks}


# ---------- his calibration: how well does he know what will survive her check? ----------
def _bucket(t):
    t = t or 0
    return "<3" if t < 3 else ("3-4.5" if t < 4.5 else "4.5+")


def predict(st, t):
    b = T(st)["calib"]["buckets"].get(_bucket(t), {"sent": 0, "passed": 0})
    return round((1 + b["passed"]) / (2 + b["sent"]), 2)


def brier(st):
    b = T(st)["calib"]["brier"]
    return round(sum(b) / len(b), 3) if b else None


def should_send(st, rec):
    """Before he sends one of his ideas to her: (send?, why). His record and the shared memory may hold it back."""
    t = T(st)
    c = t["calib"]
    tval = rec.get("t") or 0
    reason = None
    if tval < cfg(st, "send_min_t"):
        reason = f"t بتاعها {tval:.1f} أقل من {cfg(st, 'send_min_t'):g}، وأفكاري اللي زيها كانت بتموت عندها"
    else:
        feats = {w["f"] for w in rec.get("when") or []}
        mem = beliefs_by_feat(st)
        dead = [f for f in feats if f in mem and mem[f]["killed"] >= 3 and mem[f]["stable"] == 0 and mem[f]["live_good"] == 0]
        if feats and len(dead) == len(feats):
            reason = "الذاكرة المشتركة بتقول إن أفكار المؤشرات دي سقطت 3 مرات أو أكتر ومثبتتش ولا مرة"
    if not reason:
        return True, None
    c["skipped"] = int(c.get("skipped", 0)) + 1
    if c["skipped"] % EXPLORE_EVERY == 0:
        return True, f"تجربة معايرة: ببعت واحدة من كل {EXPLORE_EVERY} عشان أتأكد إن حكمي لسه صح"
    return False, reason


def on_sent(st, p, today, now_iso):
    """He sends an idea and writes down how likely he thinks she is to clear it."""
    p["pred"] = predict(st, (p.get("first") or {}).get("t"))
    b = T(st)["calib"]["buckets"].get(_bucket((p.get("first") or {}).get("t")), {"sent": 0})
    say(st, SHADY, "send", f"بعتلك فكرة: \"{p['title'][:90]}\" ({(p.get('first') or {}).get('n')} حالة، t={(p.get('first') or {}).get('t')}). "
        f"متوقع تعدّي عندك بنسبة {round(100 * p['pred'])}%" + (f" (من {b['sent']} فكرة زيها قبل كده)" if b.get("sent") else " (لسه بتعلم أقدّر)"),
        now_iso, to=SHADIA, ref=p["key"])


# ---------- her side ----------
def on_verdict(st, p, res, today, now_iso):
    """Shadia judged an idea (called from shadia.round_): she says it in the room; his calibration learns."""
    t = T(st)
    mine = by_shady(p)
    fail = next((c for c in res["checks"] if not c["ok"]), None)
    to = SHADY if mine else TEAM
    if res["ok"]:
        txt = f"فحصت \"{p['title'][:80]}\": عدّت كل الفحوصات (t={res.get('t')} على {res.get('n')} حالة). دورك يا شادي تراجعها بعينك قبل ما تتتابع."
    else:
        txt = f"فحصت \"{p['title'][:80]}\": ماثبتتش. السبب: {fail['ar'] if fail else '—'}"
    reply = last_msg(st, "send", p["key"])
    say(st, SHADIA, "verdict", txt, now_iso, to=to, ref=p["key"], reply_to=reply["id"] if reply else None)
    if mine and p.get("pred") is not None and not p.get("calibrated"):
        b = t["calib"]["buckets"].setdefault(_bucket((p.get("first") or {}).get("t")), {"sent": 0, "passed": 0})
        b["sent"] += 1
        b["passed"] += 1 if res["ok"] else 0
        t["calib"]["brier"] = (t["calib"]["brier"] + [round((p["pred"] - (1.0 if res["ok"] else 0.0)) ** 2, 3)])[-60:]
        p["calibrated"] = True


def revise(p, fail_key):
    """His one appeal: a revision aimed at the check that failed, or None when the failure can't be argued."""
    when = [dict(w) for w in p["when"]]
    if fail_key == "costs" and int(p.get("horizon", 5)) == 5:
        return dict(when=when, horizon=10, why="المكسب اختفى بعد العمولات: نمسكها 10 أيام بدل 5 عشان العمولة تتقسم على حركة أكبر")
    if fail_key in ("halves", "years") and len(when) < 3 and not any(w["f"] == "dist_ma200" for w in when):
        return dict(when=when + [{"f": "dist_ma200", "op": ">", "v": 0.0}], horizon=int(p.get("horizon", 5)),
                    why="بتكسب في فترة وتخسر في فترة: نشتغل بيها بس والسهم فوق متوسط 200 يوم")
    return None


def shadia_replies(st, level_n, today, now_iso):
    """She answers his challenges: accept, or dispute with her evidence and let the forward record decide."""
    from . import evolution
    t = T(st)
    for p in st.get("pipeline", []):
        if p.get("status") != "مختلفين عليها" or p.get("shadia_reply"):
            continue
        fails = [c for c in (p.get("challenge") or {}).get("checks", []) if c["ok"] is False]
        tt = (p.get("check") or {}).get("t") or 0
        need = (p.get("check") or {}).get("need") or 3.0
        ch = last_msg(st, "challenge", p["key"])
        if len(fails) == 1 and fails[0]["key"] in ("spread", "liquid") and tt >= 1.5 * need:
            p["shadia_reply"] = "dispute"
            p["disputed"] = True
            p["status"] = "متابعة" if level_n >= shadia.UNLOCK_FORWARD else "ثابتة"
            p["promoted_at"] = today
            t["disputes"] = (t["disputes"] + [{"key": p["key"], "title": p["title"][:120], "date": today, "shady": fails[0]["ar"],
                                               "shadia": f"t={tt} مقابل المطلوب {need}", "winner": None}])[-30:]
            say(st, SHADIA, "dispute", f"مختلفة معاك في \"{p['title'][:90]}\". اعتراضك ({CHECK_AR.get(fails[0]['key'])}) نقطة واحدة، "
                f"ودليلي قوي: t={tt} والمطلوب {need}. خليها تتتابع على الورق والواقع يحكم بينا بعد {RETIRE_N} صفقات.",
                now_iso, to=SHADY, ref=p["key"], reply_to=ch["id"] if ch else None)
        else:
            p["shadia_reply"] = "accept"
            p["status"] = "مش ثابتة"
            p["killed_by"] = SHADY
            if p.get("origin") == "evolved":
                evolution.learn(st, p, False)
            why = "، ".join(CHECK_AR.get(c["key"], c["key"]) for c in fails) or "—"
            say(st, SHADIA, "accept", f"عندك حق في \"{p['title'][:90]}\": وقعت عندك في ({why}). شلتها، والتطور هيتعلم إن المؤشرات دي ما نفعتش.",
                now_iso, to=SHADY, ref=p["key"], reply_to=ch["id"] if ch else None)
            lesson(st, SHADIA, f"فكرة ثبتت على كل التاريخ ووقعت في عين شادي ({why}): التاريخ الطويل لوحده مش كفاية", today, "challenge")


# ---------- his side ----------
def shady_reviews(st, dfs, level_n, today, now_iso, act):
    """He answers her verdicts on his ideas (accept or appeal once) and challenges every idea she cleared."""
    for p in list(st.get("pipeline", [])):
        if p.get("status") != "مش ثابتة" or p.get("answered") or p.get("killed_by") == SHADY:
            continue
        p["answered"] = True
        v = last_msg(st, "verdict", p["key"])
        if not by_shady(p) or not v:
            continue
        fail = next((c for c in (p.get("check") or {}).get("checks", []) if not c["ok"]), None)
        rev = revise(p, fail["key"]) if fail and p.get("found_by") == SHADY else None
        if rev:
            from . import shady_mind as sm
            title = sm.describe_idea(rev) + f" ويمسك {rev['horizon']} يوم"
            rec = {"title": title, "when": rev["when"], "horizon": rev["horizon"], "n": (p.get("first") or {}).get("n"),
                   "t": (p.get("first") or {}).get("t"), "diff_pct": (p.get("first") or {}).get("diff_pct")}
            q = shadia.enqueue(st, rec, today, by="شادي (طعن)", extra={"appeal_of": p["key"]})
            if q:
                sd = st.setdefault("shadia", {})
                sd["tests_total"] = int(sd.get("tests_total", 0)) + 1    # an appeal is one more try: the bar rises with it
                say(st, SHADY, "appeal", f"طعن على \"{p['title'][:90]}\": {rev['why']}. دي فرصتها الوحيدة، ولو وقعت تاني خلاص.",
                    now_iso, to=SHADIA, ref=q["key"], reply_to=v["id"] if v else None)
                act("team", f"قدّم طعن لشاديه: {rev['why'][:70]}", 4, "desk")
                continue
        say(st, SHADY, "accept", f"معاكي حق في \"{p['title'][:90]}\"." + (f" هاخد بالي إن {fail['ar'][:80]}" if fail else ""),
            now_iso, to=SHADIA, ref=p["key"], reply_to=v["id"] if v else None)
        if fail:
            lesson(st, SHADY, f"فكرة وقعت عند شاديه في: {fail['ar'][:140]}", today, "verdict")
    for p in st.get("pipeline", []):
        legacy = p.get("status") == "متابعة" and "challenge" not in p      # followed before the team existed
        fresh = p.get("status") == "ثابتة" and "challenge" not in p
        waiting = p.get("status") == "ثابتة" and (p.get("challenge") or {}).get("ok") is not False and level_n >= shadia.UNLOCK_FORWARD
        if not (legacy or fresh or waiting):
            continue
        if fresh and p.get("devil") is None and level_n >= shadia.UNLOCK_FORWARD and not council._stale_days(p.get("checked_at"), today, 2):
            continue           # Nader looks at it first (his next night round); after two days he goes on without him
        if "challenge" not in p:
            p["challenge"] = challenge(p, dfs)
            p["challenged_at"] = today
        dh = council.holes(p) if not legacy else []
        if dh and not p["challenge"].get("devil"):   # Nader's holes go into his challenge: a hole stops it here
            p["challenge"] = dict(p["challenge"], ok=False, devil=True, checks=list(p["challenge"]["checks"]) + dh)
        res = p["challenge"]
        v = last_msg(st, "verdict", p["key"])
        brief = "؛ ".join(c["ar"] for c in res["checks"][:4])
        if legacy:
            p["challenge_info"] = True
            say(st, SHADY, "challenge", f"راجعت \"{p['title'][:90]}\" اللي بتتتابع من قبل ما نشتغل سوا: " +
                ("موافق" if res["ok"] else "مش مقتنع، بس الورق هو اللي هيحكم" if res["ok"] is False else "مقدرش أحكم") + f". {brief}",
                now_iso, to=SHADIA, ref=p["key"])
            continue
        if res["ok"] is False:
            p["status"] = "مختلفين عليها"
            fails = [c for c in res["checks"] if c["ok"] is False]
            say(st, SHADY, "challenge", f"مش مقتنع بـ \"{p['title'][:90]}\" يا شاديه: " + "؛ ".join(c["ar"] for c in fails),
                now_iso, to=SHADIA, ref=p["key"], reply_to=v["id"] if v else None)
            act("team", f"اعترض على فكرة عدّت عند شاديه: {fails[0]['ar'][:70]}", 6, "board")
        elif level_n >= shadia.UNLOCK_FORWARD:
            p["status"] = "متابعة"
            p["promoted_at"] = today
            say(st, SHADY, "approve", ("موافق" if res["ok"] else "مقدرش أحكم من سنتين، فخلي الورق يحكم") +
                f" على \"{p['title'][:90]}\". {brief}. هتتتابع على الورق من الجلسة الجاية.", now_iso, to=SHADIA, ref=p["key"],
                reply_to=v["id"] if v else None)
            act("team", f"وافق على فكرة وبدأت تتتابع: {p['title'][:90]}", 6, "board")


def read_reviews(st, reviews, today, now_iso, act):
    """Claude's review of his drafts: the verdict and its reason go to the room and the shared memory."""
    t = T(st)
    R = (reviews or {}).get("reviews") or {}
    drafts = {d["id"]: d for d in st.get("drafts", [])}
    for rid, v in R.items():
        if rid in t["reviews_read"] or not isinstance(v, dict) or not v.get("status"):
            continue
        t["reviews_read"] = (t["reviews_read"] + [rid])[-80:]
        d = drafts.get(rid) or {}
        if d:
            d["status"] = v["status"]
        word = {"rejected": "رفضت", "accepted": "قبلت", "testing": "حطت في التجربة", "noted": "سجّلت"}.get(v["status"], v["status"])
        mid = say(st, REVIEWER, "review", f"{word} فكرة شادي \"{(d.get('idea') or rid)[:70]}\": {str(v.get('note') or '')[:240]}", now_iso, to=SHADY, ref=f"draft:{rid}")
        if v["status"] == "rejected":
            lesson(st, SHADY, f"المراجعة رفضت فكرة: {str(v.get('note') or '')[:200]}", today, "review")
            say(st, SHADY, "ack", "اتعلمت. الفكرة الجاية لازم تبقى مبنية على نتيجة تجربة ليها نفس الموضوع بالظبط، مش رقم من تجربة تانية.",
                now_iso, to=REVIEWER, ref=f"draft:{rid}", reply_to=mid)
        act("team", f"قرا رأي المراجعة في مسودته ({word})", 3, "desk")


def review_lessons(st, k=3):
    return [x["text"] for x in T(st)["lessons"] if x["src"] == "review"][-k:]


# ---------- what really happened (the paper book "ideas") ----------
def _t(rets):
    n = len(rets)
    if n < 2:
        return None
    m = sum(rets) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in rets) / (n - 1))
    return m / (sd / math.sqrt(n)) if sd > 0 else None


def learn_live(st, positions, today, now_iso):
    """Score every followed idea on its own forward trades; retire the losers, propose the proven, settle disputes,
    and let her precision move her own bar."""
    from . import evolution
    t = T(st)
    by = {}
    for q in positions or []:
        if q.get("idea_key") and q.get("status") in ("win", "loss") and q.get("ret") is not None:
            by.setdefault(q["idea_key"], []).append(float(q["ret"]))
    have = {p["key"] for p in st.get("pipeline", [])}
    names = {q["idea_key"]: q.get("idea") for q in positions or [] if q.get("idea_key")}
    for k in by:   # 2.39.0: an idea that left the pipeline before its trades closed comes back to be judged
        if k not in have:
            back = shadia.from_key(k, names.get(k))
            if back:
                back.update({"found_by": "شادي", "date": today, "status": "متابعة", "restored": today})
                st.setdefault("pipeline", []).append(back)
                have.add(k)
                lesson(st, TEAM, f"رجّعنا \"{back['title'][:70]}\" للمتابعة عشان صفقاتها الورقية تتحكم عليها", today, "memory")
    for p in st.get("pipeline", []):
        r = by.get(p["key"])
        if not r:
            continue
        tt = _t(r)
        p["live"] = {"n": len(r), "avg": round(sum(r) / len(r), 2), "win": round(100 * sum(x > 0 for x in r) / len(r), 1),
                     "t": round(tt, 2) if tt is not None else None}
        L = p["live"]
        if p.get("disputed") and L["n"] >= RETIRE_N and not p.get("dispute_winner"):
            w = SHADIA if L["avg"] > 0 else SHADY
            p["dispute_winner"] = w
            t["score"][w] = t["score"].get(w, 0) + 1
            for d in t["disputes"]:
                if d["key"] == p["key"]:
                    d["winner"] = w
            say(st, TEAM, "settled", f"الواقع حكم في خلاف \"{p['title'][:90]}\": {L['n']} صفقة على الورق بمتوسط {L['avg']:+.2f}%، "
                f"يعني {'شاديه' if w == SHADIA else 'شادي'} كان عنده حق. النتيجة: شادي {t['score'].get(SHADY, 0)} • شاديه {t['score'].get(SHADIA, 0)}.",
                now_iso, ref=p["key"])
        if p.get("status") == "متابعة" and L["n"] >= RETIRE_N and L["avg"] <= 0 and (L["t"] is not None and L["t"] <= -1.0):
            p["status"] = "اتسحبت"
            p["retired_at"] = today
            if p.get("origin") == "evolved":
                evolution.learn(st, p, False)
            say(st, SHADIA, "retire", f"سحبت \"{p['title'][:90]}\" من المتابعة: في الواقع {L['n']} صفقة بمتوسط {L['avg']:+.2f}% (t={L['t']}). "
                "كانت ثابتة على التاريخ وخسرت قدّام، فدي أهم درس.", now_iso, to=SHADY, ref=p["key"])
            q = f"ليه فكرة \"{p['title'][:90]}\" ثبتت على التاريخ وخسرت في الواقع ({L['avg']:+.2f}% في {L['n']} صفقة)؟"
            cur = st.setdefault("curiosity", [])
            if q not in {x["q"] for x in cur}:
                cur.insert(0, {"q": q, "why": "فكرة خسرت في الواقع", "from": SHADIA})
            lesson(st, TEAM, f"\"{p['title'][:80]}\" خسرت في الواقع بعد ما ثبتت على التاريخ", today, "live")
        if (p.get("status") == "متابعة" and L["n"] >= PROPOSE_N and L["avg"] >= PROPOSE_MIN_AVG and (L["t"] or 0) >= PROPOSE_T
                and not council.blocks_proposal(p)       # Nader's open hole holds it back (engine/council.py)
                and not any(x["key"] == p["key"] for x in t["proposals"])):
            t["proposals"].append({"key": p["key"], "title": p["title"][:160], "date": today, "status": "مستنية مراجعة",
                                   "evidence": f"{L['n']} صفقة على الورق، متوسط {L['avg']:+.2f}%، t={L['t']}، نسبة كسب {L['win']}%",
                                   "next": "مراجعة بشرية/Claude، وبعدها تدخل كقواعد منافسة في الظل (champion / challenger). مش بتتطبق لوحدها."})
            say(st, TEAM, "proposal", f"اقتراح للبرنامج: \"{p['title'][:90]}\" عدّت كل البوابات وكسبت في الواقع ({L['n']} صفقة، {L['avg']:+.2f}%). "
                "مستنية مراجعة، ومش هتلمس قواعد التداول غير لو عدّت الظل.", now_iso, ref=p["key"])
    # her precision: of the ideas she cleared and that have a forward record, how many turned out good
    judged = [p for p in st.get("pipeline", []) if shadia.cleared(p) and (p.get("live") or {}).get("n", 0) >= RETIRE_N]
    if len(judged) >= 3:
        good = sum(1 for p in judged if p["live"]["avg"] > 0)
        prec = good / len(judged)
        t["precision"] = {"judged": len(judged), "good": good, "pct": round(100 * prec)}
        b = cfg(st, "bar_bonus")
        if prec < 0.5:
            set_cfg(st, "bar_bonus", b + SETTINGS["bar_bonus"][3], SHADIA,
                    f"من {len(judged)} فكرة عدّت عندي واتتابعت، {good} بس كسبت في الواقع: هشدد على نفسي", today, now_iso)
        elif prec >= 0.7 and len(judged) >= 5 and b > 0:
            set_cfg(st, "bar_bonus", b - SETTINGS["bar_bonus"][3], SHADIA,
                    f"{good} من {len(judged)} فكرة عدّت عندي كسبت في الواقع: أرجع خطوة ناحية العتبة الأصلية", today, now_iso)


# ---------- the shared memory ----------
def beliefs_by_feat(st):
    from . import shady_mind as sm
    out = {}
    for p in st.get("pipeline", []):
        if p.get("status") == "جديدة":
            continue
        ok = shadia.cleared(p)
        L = p.get("live") or {}
        for w in p.get("when") or []:
            b = out.setdefault(w["f"], {"f": w["f"], "ar": sm.FEATURES.get(w["f"], w["f"]), "stable": 0, "killed": 0, "live_good": 0, "live_bad": 0})
            b["stable" if ok else "killed"] += 1
            if L.get("n", 0) >= RETIRE_N:
                b["live_good" if L["avg"] > 0 else "live_bad"] += 1
    return out


def beliefs(st):
    rows = []
    for b in beliefs_by_feat(st).values():
        if b["live_good"] + b["live_bad"]:
            txt = f"أفكار {b['ar']}: في الواقع {b['live_good']} كسبت و{b['live_bad']} خسرت"
            conf = "قوية" if b["live_good"] + b["live_bad"] >= 3 else "مبدئية"
        elif b["stable"] and not b["killed"]:
            txt, conf = f"أفكار {b['ar']} بتثبت على التاريخ ({b['stable']} من {b['stable']}) ولسه مستنية الواقع", "مبدئية"
        elif b["killed"] >= 3 and not b["stable"]:
            txt, conf = f"أفكار {b['ar']} سقطت {b['killed']} مرات ومثبتتش ولا مرة: شادي مش هيبعت زيها غير للمعايرة", "قوية"
        else:
            txt, conf = f"أفكار {b['ar']}: ثبتت {b['stable']} وسقطت {b['killed']}", "مبدئية"
        rows.append({"f": b["f"], "text": txt, "conf": conf, "weight": b["stable"] + b["killed"] + 2 * (b["live_good"] + b["live_bad"])})
    rows.sort(key=lambda x: -x["weight"])
    return rows[:10]


# ---------- the daily rhythm ----------
def _live_test(sig):
    """The pre-registered live test of the whole system (engine/livetest.py), as run.py exports it."""
    sig = sig or {}
    return ((sig.get("journal") or {}).get("live_test") or sig.get("live_test") or {})



def standup(st, sig, today, now_iso):
    """His first round of the day: what she left, what he will do, and where the live test stands."""
    t = T(st)
    if t["meet"].get("standup") == today:
        return None
    t["meet"]["standup"] = today
    h = st.get("handoff") or {}
    lt = _live_test(sig)
    q = (st.get("curiosity") or [{}])[0].get("q")
    todo = sum(1 for p in st.get("pipeline", []) if p.get("status") == "ثابتة" and "challenge" not in p)
    bits = []
    if h.get("date"):
        bits.append(f"قريت مذكرتك: {len(h.get('did') or [])} حاجة اتفحصت، {len(h.get('stable') or [])} ثبتت و{len(h.get('killed') or [])} سقطت")
    if todo:
        bits.append(f"عندي {todo} فكرة عدّت عندك هراجعها بعيني")
    if q:
        bits.append(f"أول حاجة هذاكرها: {q[:90]}")
    if lt.get("n") is not None:
        bits.append(f"الاختبار الحي: {lt['n']} صفقة مقفولة من {lt.get('target_n', 100)}")
    bz = brier(st)
    if bz is not None:
        bits.append(f"دقة توقعاتي لحكمك (Brier، الأقل أحسن): {bz}")
    try:
        hr = dt.datetime.fromisoformat(now_iso).astimezone(ZoneInfo("Africa/Cairo")).hour
    except (ValueError, TypeError):
        hr = 10
    hi = "صباح الخير يا شاديه" if hr < 12 else "أهلًا يا شاديه، أول جولة ليا النهارده"
    return say(st, SHADY, "standup", f"{hi}. " + ". ".join(bits) + ".", now_iso, to=SHADIA)


def evening_note(st, today, now_iso):
    """At her first round after his day: his note to her (what he studied, sent, challenged, and what he asks)."""
    t = T(st)
    day = (st.get("shift") or {}).get("date")
    if not day or t["meet"].get("evening") == day:
        return None
    t["meet"]["evening"] = day
    studied = [x["topic"] for x in st.get("library", []) if x.get("date") == day]
    sent = [p for p in st.get("pipeline", []) if p.get("date") == day and by_shady(p)]
    disputed = [p for p in st.get("pipeline", []) if p.get("status") == "مختلفين عليها" and not p.get("shadia_reply")]
    bits = [f"ذاكرت {len(studied)} موضوع" + (f" (آخرهم: {studied[-1][:60]})" if studied else "")]
    if sent:
        bits.append(f"بعتلك {len(sent)} فكرة")
    if disputed:
        bits.append(f"واعترضت على {len(disputed)} من أفكارك، ردي عليا بدليلك")
    weak = (st.get("mind") or {}).get("main_weakness")
    if weak:
        bits.append(f"أكتر حاجة بتوقّع أفكارنا: {weak}، فلو تقدري ركّزي على أفكار تفاداها")
    t0 = (st.get("shift") or {}).get("last_round") or now_iso
    return say(st, SHADY, "evening", "مساء الخير يا شاديه، أنا مروّح. " + "، ".join(bits) + ".", t0, to=SHADIA)


def max_checks(level_n):
    """Her checking load has a ceiling that rises with the team's level (4, then 6 from level 5)."""
    return SETTINGS["checks_per_round"][2] if (level_n or 0) >= shadia.UNLOCK_LOAD else 4


def workload(st, today, now_iso, level_n=0):
    """She sizes her own checking load to the queue (both directions; this is effort, not a research bar)."""
    backlog = sum(1 for p in st.get("pipeline", []) if p.get("status") == "جديدة")
    k = cfg(st, "checks_per_round")
    if k > max_checks(level_n):
        set_cfg(st, "checks_per_round", max_checks(level_n), SHADIA, "الحد الأقصى لمستوى الفريق", today, now_iso, force=True)
    elif backlog >= 5 and k < max_checks(level_n):
        set_cfg(st, "checks_per_round", k + 1, SHADIA, f"الطابور فيه {backlog} فكرة مستنية: هفحص أكتر في الجولة", today, now_iso)
    elif backlog <= 1 and k > SETTINGS["checks_per_round"][0]:
        set_cfg(st, "checks_per_round", k - 1, SHADIA, "الطابور فضي: أرجع للعدد العادي", today, now_iso)


def self_tune(st, today, now_iso):
    """His sending threshold follows his record with her."""
    b = T(st)["calib"]["buckets"].get("<3") or {}
    s = cfg(st, "send_min_t")
    if b.get("sent", 0) >= 6:
        rate = b["passed"] / b["sent"]
        if rate <= 1 / 6 and s < 3.0:
            set_cfg(st, "send_min_t", 3.0, SHADY, f"من {b['sent']} فكرة بعتها وt بتاعها أقل من 3، عدّى {b['passed']} بس: مش هضيّع وقتها في زيهم", today, now_iso)
        elif rate >= 0.4 and s > 2.0:
            set_cfg(st, "send_min_t", 2.0, SHADY, f"أفكاري الضعيفة بقت تعدّي ({b['passed']} من {b['sent']}): أرجع أبعتها", today, now_iso)


def retro(st, today, now_iso):
    """Once a week: the team's numbers, said plainly."""
    t = T(st)
    last = t["meet"].get("retro")
    try:
        if last and (dt.date.fromisoformat(today) - dt.date.fromisoformat(last)).days < 7:
            return None
    except (ValueError, TypeError):
        pass
    t["meet"]["retro"] = today
    since = (dt.date.fromisoformat(today) - dt.timedelta(days=7)).isoformat()
    P = st.get("pipeline", [])
    wk = [p for p in P if (p.get("date") or "") >= since]
    ch = [c for c in t["config"]["changes"] if c["date"] >= since]
    g = goal(st)
    return say(st, TEAM, "retro", f"مراجعة الأسبوع: {len(wk)} فكرة جديدة، {sum(1 for p in wk if (p.get('check') or {}).get('ok'))} عدّت عند شاديه، "
               f"{sum(1 for p in wk if p.get('status') == 'متابعة')} بتتتابع، {len(ch)} تغيير في إعداداتنا. "
               f"الخلافات: شادي {t['score'].get(SHADY, 0)} • شاديه {t['score'].get(SHADIA, 0)}. تقدّمنا ناحية الهدف: {g['pct']}%.", now_iso)


def goal(st, sig=None):
    """The team's goal: an edge proven on what really happened. Progress = evidence gathered, never a guess."""
    t = T(st)
    P = st.get("pipeline", [])
    followed = [p for p in P if p.get("status") in ("متابعة", "اتسحبت")]
    live_n = sum((p.get("live") or {}).get("n", 0) for p in followed)
    lt = _live_test(sig) or t.get("live_test") or {}
    if _live_test(sig):
        t["live_test"] = {k: lt.get(k) for k in ("n", "target_n", "status", "avg_net_pct", "t")}
    # 2.70.0: the old first three steps read 100%, 100% and 95% on ideas that a fair price then killed. What is measured now
    # is what the forecast really rests on, and an idea counts only after the sealed history (engine/referee.py)
    L = st.get("labs") or {}
    F, lv = L.get("faults") or {}, L.get("live") or {}
    steps = [
        ("التوقع بيسبق السوق في كل أنواع الأسهم", (F["good"] / F["of"]) if F.get("of") else 0.0),
        ("سعر الاختبار اتقارن بسعر الجلسة الحقيقي (20 جلسة)", min(1.0, (lv.get("days") or 0) / (lv.get("need") or 20))),
        ("فكرة عدّت التاريخ المقفول وكل الفحوصات", 1.0 if any(shadia.cleared(p) and (p.get("check") or {}).get("ref") == 2 for p in P) else 0.0),
        (f"صفقات ورقية مقفولة لأفكار عدّت ({PROPOSE_N} للحكم)", min(1.0, live_n / PROPOSE_N) if followed else 0.0),
        ("الاختبار الحي للنظام كله (100 صفقة)", min(1.0, (lt.get("n") or 0) / (lt.get("target_n") or 100))),
        ("اقتراح مثبت في الواقع جاهز للمراجعة", 1.0 if t["proposals"] else 0.0),
    ]
    pct = round(100 * sum(v for _k, v in steps) / len(steps))
    return {"pct": pct, "steps": [{"ar": k, "pct": round(100 * v)} for k, v in steps]}


def people(st):
    """Who each of them is, measured: role, what they're good at, where they're weak, said in their own voice."""
    t = T(st)
    P = st.get("pipeline", [])
    mine = [p for p in P if by_shady(p) and p.get("status") != "جديدة"]
    passed = sum(1 for p in mine if shadia.cleared(p))
    chal = [p for p in P if p.get("challenge") and not p.get("challenge_info")]
    caught = sum(1 for p in chal if p["challenge"].get("ok") is False)
    hers = [p for p in P if (p.get("check") or {}).get("checks")]
    hkill = sum(1 for p in hers if not p["check"]["ok"])
    bz = brier(st)
    pr = t.get("precision") or {}
    return {
        SHADY: {"role": "المستكشف", "lens": "بيدوّر على أفكار جديدة في الأبحاث والنت، وبيراجع أفكار شاديه بعين السوق الحالي: آخر سنتين والأسهم السايلة والعمولات",
                "stats": [f"بعت {len(mine)} فكرة واتحكم عليها، عدّى منهم {passed}", f"راجع {len(chal)} فكرة لشاديه ووقّع {caught}",
                          f"دقة توقعه لحكمها (Brier): {bz if bz is not None else 'لسه'}", f"قدّم {sum(1 for p in P if p.get('appeal_of'))} طعن"],
                "voice": ("لسه بتعلم أقدّر أفكاري قبل ما أبعتها." if bz is None else
                          "بقيت بعرف قبل ما أبعت إيه اللي هيعدّي." if bz < 0.2 else "لسه بتفائل زيادة بأفكاري، وشاديه بتعلّمني.")},
        SHADIA: {"role": "المدققة", "lens": "بتفحص كل فكرة على التاريخ كله وعلى تاريخ ما شافتوش، وبتولّد أفكار بنفسها بالتطور",
                 "stats": [f"فحصت {len(hers)} فكرة وأسقطت {hkill}", f"دقتها في الواقع: {pr.get('good', 0)} من {pr.get('judged', 0)} كسبت" if pr else "دقتها في الواقع: لسه مفيش صفقات كفاية",
                           f"عتبتها الحالية: +{cfg(st, 'bar_bonus'):g} فوق الأصلية", f"بتفحص {cfg(st, 'checks_per_round')} فكرة في الجولة"],
                 "voice": ("مش بثق في أي فكرة قبل ما الواقع يقول كلمته." if not pr else
                           "الواقع بيأكد أحكامي." if pr.get("pct", 0) >= 70 else "الواقع خالفني، فشددت على نفسي.")},
    }


def refresh(st, sig=None):
    t = T(st)
    t["beliefs"] = beliefs(st)
    t["goal"] = goal(st, sig)
    from . import designer      # late import: designer reads this module
    from . import inventor
    from . import company
    t["people"] = dict(people(st), **council.members(st), **(designer.members(st) if st.get("design") else {}),
                       **(inventor.members(st) if st.get("inventor") else {}))
    t["status_ar"] = STATUS_AR
    t["brier"] = brier(st)
    from . import minds
    t["minds"] = minds.view(st)
    try:   # 0.90.0: the company view (job cards, KPIs, weekly review) never costs the round
        t["company"] = company.view(st)
    except Exception:  # noqa: BLE001
        t.pop("company", None)
    return t


# ---------- understanding: when and why an idea works (engine/understand.py) ----------
UNDERSTAND_PER_ROUND = 4   # 2.32.0: was 2
UNDERSTOOD = ("ثابتة", "متابعة", "مختلفين عليها")


def _stale(u, today):
    try:
        return (dt.date.fromisoformat(today) - dt.date.fromisoformat(u.get("date", ""))).days >= understand.REFRESH_DAYS
    except (ValueError, TypeError):
        return True


def _short(title, n=70):
    """A title cut at a word, never ending on a dangling "و"."""
    t = str(title)
    if len(t) <= n:
        return t
    t = t[:n].rsplit(" ", 1)[0]
    while t.endswith((" و", "و")) and len(t) > 1 and t.split()[-1] == "و":
        t = t[:-1].rstrip()
    return t + "…"


def understand_ideas(st, dfs, level_n, today, now_iso, act=None, compute=True):
    """At night, on the whole history of every stock (level 3+), Shadia works out for each idea that survived her check which
    market it works in, whether a stronger signal does more, and how fast it acts, and tells him in the room;
    anything odd goes to his study queue. In his day round only today's market and the gate
    his level opens are updated (`compute=False`)."""
    t = T(st)
    mk = understand.market_now(dfs)
    if mk:
        t["market"] = dict(mk, date=today)
    if (level_n or 0) < shadia.UNLOCK_FORWARD or not dfs:
        return 0
    gate = (level_n or 0) >= shadia.UNLOCK_GATE
    done = 0
    for p in st.get("pipeline", []):
        u = p.get("understanding")
        if u is not None and u.get("only") and bool(u.get("gate")) != gate:   # his level opened (or not) the gate
            u["gate"] = gate
            if gate:
                say(st, SHADY, "understand", f"مستوى الفريق فتح قفل جديد: فكرة «{_short(p['title'])}» مش هتتسجل في دفتر الأفكار والسوق "
                    f"{'نازل' if u['only'] == 'up' else 'طالع'}، لأنها عمرها ما اشتغلت فيه", now_iso, to=SHADIA, ref=p.get("key"))
        if not compute or done >= UNDERSTAND_PER_ROUND or p.get("status") not in UNDERSTOOD or not shadia.cleared(p):
            continue
        if u is not None and not _stale(u, today):
            continue
        new = understand.understand(p, dfs)
        if not new:
            continue
        done += 1
        new.update(date=today, gate=gate and bool(new["only"]))
        p["understanding"] = new
        mid = say(st, SHADIA, "understand", f"فهمت فكرة «{_short(p['title'])}» على تاريخ كل الأسهم: " + "، و".join(new["ar"]),
                  now_iso, to=SHADY, ref=p.get("key"))
        if act:
            act("team", f"شاديه: فهمت إمتى وليه فكرة «{_short(p['title'])}» بتشتغل", 4, "board")
        if new["only"]:
            side = "الطالع" if new["only"] == "up" else "النازل"
            lesson(st, SHADIA, f"«{_short(p['title'])}» بتشتغل في السوق {side} بس", today, "understanding")
        d = new.get("dose")
        if d and d.get("odd"):   # a weaker signal doing clearly better is a warning sign: he gets it to study
            say(st, SHADIA, "question", f"حاجة مش مريحاني: الإشارات اللي أبعد من الحد بـ {d['cut']:g} أو أكتر كسبت أقل من الأقرب ليه. "
                "يبقى ممكن الأثر مش جاي من الشرط نفسه. حطيتها في أسئلتك تذاكرها", now_iso, to=SHADY, ref=p.get("key"), reply_to=mid)
            q = st.setdefault("curiosity", [])
            ask = f"ليه في فكرة «{_short(p['title'])}» الإشارة الأضعف بتكسب أكتر من الأقوى؟"
            if ask not in {x.get("q") for x in q}:
                q.insert(0, {"q": ask, "why": "سؤال من شاديه بعد ما فهمت الفكرة", "from": SHADIA})
        elif u is None and new.get("first_h") and new["first_h"] > p.get("horizon", 5):
            say(st, SHADIA, "question", f"بمدة إمساك {p.get('horizon', 5)} يوم إحنا بنخرج قبل ما أثرها يبان ({new['first_h']} يوم). "
                "كتبتها للمراجعة، ومش هغيّر مدة الإمساك من غير فحص جديد", now_iso, to=SHADY, ref=p.get("key"), reply_to=mid)
    return done


def brain_note(st, limit=700):
    """What the team learned, in a few lines, for his study prompt: so a new study builds on their memory."""
    t = T(st)
    parts = []
    for b in (t.get("beliefs") or beliefs(st))[:3]:
        parts.append(b["text"])
    for x in t["lessons"][-3:]:
        parts.append(x["text"])
    for p in st.get("pipeline", []):
        u = p.get("understanding")
        if u and u.get("ar"):
            parts.append(f"«{p['title'][:50]}»: {u['ar'][0]}")
        if len(parts) >= 9:
            break
    if (st.get("era") or {}).get("v") == ERA:      # what a full scan already answered: no study is spent on it again
        parts.insert(0, KNOWN)
    mk = t.get("market")
    if mk:
        parts.append(f"السوق دلوقتي {mk['ar']} ({mk['breadth']:g}% من الأسهم فوق متوسط 200 يوم)")
    out, n = [], 0
    for x in parts:
        if n + len(x) > limit:
            break
        out.append("- " + x)
        n += len(x)
    return "\n".join(out)


# ---------- entry points (called by employee_life) ----------
def day_round(st, dfs, sig, act, today, now_iso, level_n, reviews=None, ideas=None):
    standup(st, sig, today, now_iso)
    read_reviews(st, reviews, today, now_iso, act)
    learn_live(st, ideas, today, now_iso)
    shady_reviews(st, dfs, level_n, today, now_iso, act)
    understand_ideas(st, dfs, level_n, today, now_iso, act, compute=False)
    council.day(st, today, now_iso, act)
    newcomers(st, dfs, today, now_iso, act, night=False)
    self_tune(st, today, now_iso)
    refresh(st, sig)


def night_open(st, level_n, today, now_iso):
    evening_note(st, today, now_iso)
    shadia_replies(st, level_n, today, now_iso)
    workload(st, today, now_iso, level_n)


def night_close(st, sig, today, now_iso, ideas=None, dfs=None, level_n=0, act=None):
    new_era(st, dfs, today, now_iso, act)
    learn_live(st, ideas, today, now_iso)
    try:   # 2.39.0: each member grades last week's guess, learns from it and makes the next one (engine/minds.py)
        from . import minds
        minds.think(st, today, now_iso, positions=ideas, act=act)
    except Exception:  # noqa: BLE001 - thinking never costs the round
        pass
    understand_ideas(st, dfs, level_n, today, now_iso, act)
    council.night(st, dfs, today, now_iso, act)
    newcomers(st, dfs, today, now_iso, act, night=True)
    retro(st, today, now_iso)
    refresh(st, sig)


def newcomers(st, dfs, today, now_iso, act=None, night=False):
    """0.87.0: Youssef invents where nobody looked (nights, engine/inventor.py), and the owner's projects move one
    step (engine/projects.py). Neither may cost the round."""
    from . import company, inventor, projects   # late import: all read this module
    for name, run in (("يوسف", lambda: inventor.night(st, dfs, today, now_iso, act) if night else inventor.do_tasks(st, today, now_iso, act)),
                      ("المشاريع", lambda: projects.round_(st, dfs, today, now_iso, act, night=night)),
                      ("الشركة", lambda: company.round_(st, today, now_iso, act, night=night))):
        try:
            run()
        except Exception as e:  # noqa: BLE001
            if act:
                act("search_fail", f"{name}: الجولة وقفت ({type(e).__name__})", 0, "desk")
