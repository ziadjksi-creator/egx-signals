"""يوسف (Youssef), the inventor (0.87.0): he invents on purpose where nobody has looked. No model writes anything here.

Shadia's evolution searches by chance: random new blood, small mutations of what already works. Shady brings ideas
from what others have written. Nobody looked at the map of what was tried and asked "where has nobody been?".
Youssef does exactly that, on Shadia's night rounds, with the same pooled table and the same rules as her search:

1. The map: every pair of features the team has ever put in one idea (her population, her graveyard, the ideas in
   the pipeline and his own inventions). He reports how much of the map was explored and which pairs never were,
   with a preference for the new tools (the market around the stock, its rank, its rhythm: engine/context.py).
2. Two kinds of invention a night, at most PER_NIGHT hypotheses in all:
   - "in context": an idea that already works (followed, stable, or the best of her population) asked one new
     question: does it work better when the whole market is up, down, or when the stock leads the market?
   - "untried pair": two features nobody combined, at the edges of their ranges (bottom or top fifth).
3. Each one is scored on the TRAINING history only (evolution._evaluate) and counted in the team's test total, so
   the bar every later idea must clear rises with what he tried (no free lottery tickets). The best two with a
   positive score join her population as founders (evolution.seed, origin "invent"): from there her search refines
   and mates them, and nothing reaches the paper book without her strict check, the unseen history and Nader.
4. A ledger of every invention, with his reason in plain words and its fate later (alive in the search, buried,
   sent to Shadia, stable, followed, dropped). When one of his inventions survives everything, the team learns it.

Hard limits: nothing here changes a trading rule, the account or money, or calls a model.
"""
import itertools
import re
import zlib

import numpy as np

from . import evolution
from . import shady_mind as sm

NAME, ROLE = "يوسف", "المخترع"
PER_NIGHT, SEED_MAX, LEDGER_MAX = 12, 2, 240
SESSIONS_PER_NIGHT = 12   # 2.32.0: was 8   # 1.1.0: up to 4 night rounds of PER_NIGHT each (1.0.2: one a night, so 12 ideas a day at most)
EDGE = (0.2, 0.8)                     # the bottom and top fifth of a feature's range (training rows)
CONTEXT = ("mkt_breadth", "mkt_ret5", "rel5", "rank_ret20")
NEW_TOOLS = ("mkt_breadth", "mkt_ret5", "rel5", "rank_ret20", "rank_vol", "vol20", "streak")
GOOD = ("ثابتة", "متابعة")
_SIG_F = re.compile(r"([a-z0-9_]+)[<>]")


def _pl(n, one, few):
    """Arabic counting: 3 to 10 take the plural, 1 and 11+ the singular."""
    return few if 2 < n <= 10 else one


def state(st):
    inv = st.setdefault("inventor", {})
    for k, v in (("nights", 0), ("tried", 0), ("seeded", 0), ("ledger", []), ("last", None), ("coverage", None), ("wins", 0)):
        inv.setdefault(k, v)
    return inv


# ---------- the map ----------
def _feats_of(x):
    if isinstance(x, dict):
        return {w.get("f") for w in (x.get("when") or []) if isinstance(w, dict)}
    return set(_SIG_F.findall(str(x)))


def explored(st):
    """Every pair (and single feature) the team ever put in one idea."""
    evo = st.get("evo") or {}
    seen = [_feats_of(g) for g in evo.get("pop", [])] + [_feats_of(s) for s in evo.get("graveyard", [])]
    seen += [_feats_of(p) for p in st.get("pipeline", [])] + [_feats_of(e) for e in st.get("experiments", []) if e.get("when")]
    seen += [_feats_of(x) for x in state(st)["ledger"]]
    pairs, singles = set(), set()
    for fs in seen:
        fs = {f for f in fs if f in sm.FEATURES}
        singles |= fs
        pairs |= {frozenset(p) for p in itertools.combinations(sorted(fs), 2)}
    return pairs, singles


def coverage(st, feats):
    pairs, singles = explored(st)
    allp = [frozenset(p) for p in itertools.combinations(sorted(feats), 2)]
    done = [p for p in allp if p in pairs]
    untried = [p for p in allp if p not in pairs]
    never = [f for f in feats if f not in singles]
    return {"feats": len(feats), "pairs": len(allp), "tried": len(done), "pct": round(100 * len(done) / len(allp)) if allp else 0,
            "untried_new": sum(1 for p in untried if p & set(NEW_TOOLS)), "never": never[:8],
            "never_ar": [sm.FEATURES[f] for f in never[:4]]}


# ---------- inventing ----------
def _cond(pool, f, side):
    return {"f": f, "op": "<" if side == 0 else ">", "v": pool.at(f, EDGE[side])}


def _side_ar(f, op):
    words = {"mkt_breadth": ("السوق كله ضعيف", "السوق كله قوي"), "mkt_ret5": ("السوق نازل الأسبوع ده", "السوق طالع الأسبوع ده"),
             "rel5": ("السهم أضعف من السوق", "السهم أقوى من السوق"), "rank_ret20": ("السهم من أضعف الأسهم شهر", "السهم من أقوى الأسهم شهر")}
    if f in words:
        return words[f][0 if op == "<" else 1]
    return f"{sm.FEATURES[f]} {'واطي' if op == '<' else 'عالي'}"


def candidates(st, pool, rng):
    """In-context variants of what works, then untried pairs (the new tools first). Each with his reason."""
    evo = st.get("evo") or {}
    out, pairs_out = [], []
    base = [p for p in st.get("pipeline", []) if p.get("status") in GOOD and p.get("when")]
    base += sorted((g for g in evo.get("pop", []) if g.get("when") and g.get("fit", -9) > 0), key=lambda g: -g["fit"])[:3]
    for b in base[:4]:
        have = {w["f"] for w in b["when"]}
        if len(b["when"]) >= evolution.MAX_COND or not all(w["f"] in pool.q for w in b["when"]):
            continue
        for f in CONTEXT:
            if f in have or f not in pool.q:
                continue
            side = int(rng.integers(2))
            c = _cond(pool, f, side)
            name = b.get("title") or sm.describe_idea(b)
            out.append({"when": [dict(w) for w in b["when"]] + [c], "horizon": b.get("horizon", 5), "kind": "سياق",
                        "why": f"«{str(name)[:60]}» شغالة. سألت: يا ترى أحسن لما {_side_ar(f, c['op'])}؟"})
    pairs, _ = explored(st)
    feats = list(pool.feats)
    allp = [tuple(sorted(p)) for p in itertools.combinations(feats, 2) if frozenset(p) not in pairs]
    focus = set(state(st).get("focus") or [])
    allp.sort(key=lambda p: (-len(set(p) & focus), -(len(set(p) & set(NEW_TOOLS))), zlib.crc32("|".join(p).encode()) % 997))
    head = allp[:24]
    order = rng.permutation(len(head)) if head else []
    for i in order:
        a, b = head[int(i)]
        sa, sb = int(rng.integers(2)), int(rng.integers(2))
        ca, cb = _cond(pool, a, sa), _cond(pool, b, sb)
        pairs_out.append({"when": [ca, cb], "horizon": int(rng.choice([5, 10])), "kind": "زوج جديد",
                    "why": f"محدش في الفريق جرّب يجمع «{sm.FEATURES[a]}» مع «{sm.FEATURES[b]}» قبل كده: {_side_ar(a, ca['op'])} و{_side_ar(b, cb['op'])}"})
    # 1.1.0, a third kind: his own best inventions (a positive training score, two conditions) asked a third question,
    # with a feature that is neither in them nor a market-context one (those are the first kind's)
    deep = []
    mine = sorted((x for x in state(st)["ledger"] if (x.get("fit") or 0) > 0 and len(x.get("when") or []) == 2
                   and all(w["f"] in pool.q for w in x["when"])), key=lambda x: -x["fit"])[:3]
    for x in mine:
        have = {w["f"] for w in x["when"]}
        rest = [f for f in feats if f not in have and f not in CONTEXT]
        if not rest:
            continue
        f = rest[int(rng.integers(len(rest)))]
        c = _cond(pool, f, int(rng.integers(2)))
        deep.append({"when": [dict(w) for w in x["when"]] + [c], "horizon": x.get("horizon", 5), "kind": "شرط تالت",
                     "why": f"اختراعي «{str(x.get('title'))[:60]}» طلع كويس على التدريب. سألت: يا ترى أحسن لما {_side_ar(f, c['op'])}؟"})
    half = PER_NIGHT // 2      # half the night for what works in a new context, half for the empty places
    return out[:half] + deep[:2] + pairs_out + out[half:] + deep[2:]


def night(st, dfs, today, now_iso, act=None):
    """One night of inventing (once a day). Returns a summary dict, or None when there is no table yet."""
    inv = state(st)
    do_tasks(st, today, now_iso, act)
    if inv.get("last") == today and int(inv.get("sessions_today", 0)) >= SESSIONS_PER_NIGHT:
        return None
    evo = st.get("evo")
    if not evo:
        return None
    pool = evolution.pool_for(dfs or {}, evo)
    if pool is None:
        return None
    from . import shadia, team   # late import: team reads this module
    first = inv.get("last") != today
    inv["sessions_today"] = 1 if first else int(inv.get("sessions_today", 0)) + 1
    inv["last"] = today
    inv["nights"] += int(first)
    cov = coverage(st, pool.feats)
    rng = np.random.default_rng(zlib.crc32(f"y|{today}|{inv['nights']}|{inv['sessions_today']}".encode()))
    dead = set(evo.get("graveyard", [])) | {x["sig"] for x in inv["ledger"]}
    dead |= {evolution.sig(g, pool) for g in evo.get("pop", []) if g.get("when") and all(w["f"] in pool.q for w in g["when"])}
    tried = []
    for c in candidates(st, pool, rng):
        if len(tried) >= PER_NIGHT:
            break
        s = evolution.sig(c, pool)
        if s in dead:
            continue
        dead.add(s)
        g = evolution._evaluate(dict(c, sig=s), pool)
        tried.append(g)
    evo["tests"] = int(evo.get("tests", 0)) + len(tried)
    inv["tried"] += len(tried)
    tried.sort(key=lambda g: -g["fit"])
    seeded = []
    for g in tried:
        if len(seeded) >= SEED_MAX or g["fit"] <= 0 or g["n"] < evolution.MIN_TRAIN_N:
            continue
        if evolution.seed(st, {"title": sm.describe_idea(g), "when": g["when"], "horizon": g["horizon"]}, origin="invent"):
            seeded.append(g)
    inv["seeded"] += len(seeded)
    n0 = len(inv["ledger"])
    for i, g in enumerate(tried):
        inv["ledger"].append({"id": f"y{inv['tried'] - len(tried) + i + 1}", "date": today, "kind": g["kind"], "why": g["why"][:220],
                              "title": f"{sm.describe_idea(g)} ويمسك {g['horizon']} يوم"[:200], "when": g["when"], "horizon": g["horizon"],
                              "sig": g["sig"], "fit": g["fit"], "n": g["n"], "t": g["t"], "diff": g["diff"], "seeded": g in seeded,
                              "fate": "في البحث" if g in seeded else ("ماتبعتتش: النتيجة على التدريب ضعيفة" if g["fit"] <= 0 else "ماتبعتتش: في أحسن منها")})
    inv["ledger"] = inv["ledger"][-LEDGER_MAX:]
    update_fates(st, today, now_iso, pool)
    inv["coverage"] = coverage(st, pool.feats)
    bar = shadia.t_required(int(evo["tests"]) + int((st.get("shadia") or {}).get("tests_total", 0)))
    best = tried[0] if tried else None
    msg = (f"رسمت خريطة اللي الفريق جرّبه: {cov['tried']} من {cov['pairs']} زوج مؤشرات ({cov['pct']}%)، "
           f"و{cov['untried_new']} زوج فاضي فيهم الأدوات الجديدة. اخترعت {len(tried)} {_pl(len(tried), 'فكرة', 'أفكار')} الليلة")
    if best:
        msg += f"، أحسنها «{sm.describe_idea(best)[:90]}» t={best['t']:.1f} على التدريب (عتبة شاديه {bar:.1f})"
    msg += (f"، وبعت {len(seeded)} لشاديه يدخلوا التطور كبذرة." if seeded else "، ومفيش واحدة تستاهل تدخل التطور.")
    team.say(st, NAME, "invent", msg, now_iso, to=team.TEAM)
    if act:
        act("invent", f"يوسف: اخترع {len(tried)} {_pl(len(tried), 'فكرة', 'أفكار')} في المناطق اللي محدش جرّبها، وبعت {len(seeded)} للتطور", 2 + 2 * len(seeded), "board")
    return {"tried": len(tried), "seeded": len(seeded), "coverage": inv["coverage"], "new": len(inv["ledger"]) - n0}


def update_fates(st, today, now_iso, pool=None):
    """Follow each invention: the pipeline (by its search name), her population, the graveyard."""
    from . import team
    inv = state(st)
    evo = st.get("evo") or {}
    pipe = {p.get("sig"): p for p in st.get("pipeline", []) if p.get("sig")}
    grave = set(evo.get("graveyard", []))
    alive = {evolution.sig(g, pool) for g in evo.get("pop", []) if pool is not None and g.get("when")
             and all(w["f"] in pool.q for w in g["when"])}
    for x in inv["ledger"]:
        p = pipe.get(x["sig"])
        old = x.get("fate")
        if p:
            x["fate"] = f"عند شاديه: {p.get('status')}"
            if p.get("status") in GOOD and not x.get("won"):
                x["won"] = today
                inv["wins"] += 1
                team.lesson(st, NAME, f"اختراع ليوسف عدّى كل الفحوصات: {x['title'][:120]}. المناطق اللي محدش جرّبها فيها حاجات بجد", today, "invent")
                team.say(st, NAME, "invent", f"اختراعي «{x['title'][:90]}» بقى {p.get('status')} عند شاديه. ده من خريطة اللي محدش جرّبه", now_iso, to=team.TEAM)
        elif x["sig"] in alive:
            x["fate"] = "عايشة في البحث"
        elif x["seeded"] and x["sig"] in grave:
            x["fate"] = "اتدفنت في البحث"
        if old != x["fate"]:
            x["fate_date"] = today
    kids = sum(1 for g in evo.get("pop", []) if "invent" in (g.get("anc") or []))
    inv["descendants"] = kids
    return inv


def do_tasks(st, today, now_iso, act=None):
    """A task from the owner ("[يوسف] ...") points his next nights at the features it talks about."""
    from . import council, projects
    n = 0
    for t in [x for x in st.get("tasks", []) if x.get("to") == NAME and x.get("status") == "queued"]:
        _w, _r, text = council.parse_task(t["text"])
        fs = projects.feats_for(text)
        inv = state(st)
        if fs:
            inv["focus"] = fs[:4]
            res = "هيركّز الليالي الجاية على: " + "، ".join(sm.FEATURES[f] for f in fs[:4])
        else:
            res = "ملقتش في كلامك مؤشر أعرفه، فهكمّل على الخريطة. جرّب تذكر السوق أو السيولة أو التذبذب أو الشموع"
        sm.task_set(st, t["text"], "done", today, result=res)
        n += 1
    return n


def members(st):
    inv = state(st)
    cov = inv.get("coverage") or {}
    sent = sum(1 for x in inv["ledger"] if str(x.get("fate", "")).startswith("عند شاديه"))
    return {NAME: {"role": ROLE, "lens": "بيرسم خريطة كل اللي الفريق جرّبه، ويخترع عن قصد في المناطق الفاضية: أفكار شغالة في سياق جديد، ومؤشرات محدش جمعها",
                   "stats": [f"الخريطة: {cov.get('tried', 0)} من {cov.get('pairs', 0)} زوج اتجرّب ({cov.get('pct', 0)}%)" if cov else "الخريطة: لسه أول ليلة",
                             f"اخترع {inv['tried']} فكرة، وبعت {inv['seeded']} للتطور", f"وصل لشاديه منهم {sent}، وعدّى كل الفحوصات {inv['wins']}",
                             f"نسل اختراعاته في البحث دلوقتي: {inv.get('descendants', 0)}"],
                   "voice": "الأفكار الجديدة بجد بتستخبى في الأماكن اللي محدش بص فيها." if not inv["wins"] else "اللي محدش جرّبه مش معناه إنه مش شغال."}}
