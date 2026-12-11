"""The living search: a population of market ideas that is born, competes, mates, mutates, dies and is remembered.

Shady asks a model for ideas; Shadia (the night shift) also grows ideas of her own, with no model and no quota:
a population of 20 "genomes" (up to three conditions on the same safe features Shady uses, plus a holding period)
evolves round after round. Offspring come from mutation and from mating two parents; the weak die; the dead are
remembered (a graveyard she will not walk into twice); a stalled population gets bored and asks for new blood; and
she learns which kinds of change and which features have paid off, from the verdicts the data gave her.

Four rules keep it honest. Tests enforce every one:
1. The search only ever sees history BEFORE a frozen cutoff date (70% through the history) minus an embargo. History
   after the cutoff, which grows with every real day, is used for one thing: the verdict on an idea that already
   won on the training side. Evolution never optimises against it.
2. Every genome evaluated is a test. The bar (shadia.t_required) rises with the number of tests, so the harder she
   searches the stricter the judge gets. Evolution changes where she looks, never how strict the judge is.
3. Fitness is conservative: overlapping holding windows and many hits on the same day count once (effective n),
   costs come off, and each extra condition is charged.
4. What she learns about herself comes from verdicts on unseen data, never from training fitness alone, forgets a
   little every round, and never drops below an exploration floor, so one lucky habit cannot take over.
Nothing here touches the trading rules or the account: an idea that survives is only followed on paper.
"""
import math
import zlib

import numpy as np

from . import shady_mind as sm
from . import shadia

POP, ELITE, GENS = 20, 4, 5
MAX_COND = 3
HOLDOUT, EMBARGO_DAYS = 0.30, 16
MIN_TRAIN_N, MIN_TEST_ROWS = 60, 4000
GRAVE_MAX, NICHE_CAP = 600, 3
QPOS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)
OPS = ("nudge", "swap", "flip", "add", "drop", "horizon", "cross", "immigrant")
OP_AR = {"nudge": "تعديل صغير في الرقم", "swap": "تبديل مؤشر بمؤشر", "flip": "عكس الشرط", "add": "إضافة شرط",
         "drop": "حذف شرط", "horizon": "تغيير مدة الإمساك", "cross": "تزاوج فكرتين", "immigrant": "دم جديد",
         "web": "فكرة من مذاكرة شادي", "invent": "اختراع يوسف"}
HOLD_T, HOLD_N, HOLD_NEFF = 2.0, 30, 15      # the verdict on unseen history: t, hits, effective hits
FORGET = 0.97                                  # what she learned about herself fades a little every round


def new_state():
    return {"gen": 0, "rounds": 0, "tests": 0, "pop": [], "graveyard": [], "ops": {}, "feats": {}, "seeds": [],
            "stagnant": 0, "best_hist": [], "promoted": 0, "stable": 0, "killed": 0, "hall": [], "cutoff": None,
            "promoted_sigs": []}


# ---------- the data: one pooled table, split once and for good ----------
class Pool:
    """Every stock's rows pooled: features, 5 and 10 day forward returns, the day. `train` rows end an embargo
    before the frozen cutoff; `test` rows start at it. Thresholds are quantiles of the TRAIN rows only."""

    def __init__(self, dfs, cutoff_iso=None, min_len=260):
        cols, r5, r10, days = {f: [] for f in sm.FEATURES}, [], [], []
        for d in dfs.values():
            if len(d) < min_len:
                continue
            F = shadia._feat(d)
            c = d["close"].to_numpy(float)
            f5, f10 = np.full(len(c), np.nan), np.full(len(c), np.nan)
            f5[:-5] = c[5:] / c[:-5] - 1
            f10[:-10] = c[10:] / c[:-10] - 1
            keep = ~np.isnan(f5)
            for f in cols:
                cols[f].append(np.asarray(F[f], float)[keep])
            r5.append(f5[keep])
            r10.append(f10[keep])
            days.append(d.index.values.astype("datetime64[D]").astype(np.int64)[keep])
        self.n = int(sum(len(x) for x in days))
        self.cutoff_iso, self.feats = cutoff_iso, []
        if not self.n:
            self.n_test = 0
            return
        self.X = {f: np.concatenate(v) for f, v in cols.items()}
        self.r = {5: np.concatenate(r5), 10: np.concatenate(r10)}
        self.day = np.concatenate(days)
        if cutoff_iso:
            cut = int(np.datetime64(cutoff_iso, "D").astype(np.int64))
        else:
            cut = int(np.quantile(self.day, 1 - HOLDOUT))
            self.cutoff_iso = str(np.datetime64(cut, "D"))
        self.cutoff = cut
        self.train = self.day < cut - EMBARGO_DAYS
        self.test = self.day >= cut
        self.n_test = int(self.test.sum())
        grid = np.linspace(0, 1, 101)
        self.q = {}
        for f, x in self.X.items():
            v = x[self.train & np.isfinite(x)]
            if len(v) >= 1000 and float(v.max()) > float(v.min()):
                self.q[f] = np.quantile(v, grid)
        self.feats = [f for f in sm.FEATURES if f in self.q]
        self._grid = grid

    def at(self, f, qpos):
        return round(float(np.interp(qpos, self._grid, self.q[f])), 3)

    def qpos(self, f, v):
        return float(np.interp(v, self.q[f], self._grid))

    def stats(self, idea, part):
        """Hits of the idea inside `part` against every day of `part`: effective n, t, average, difference."""
        m = part.copy()
        for w in idea["when"]:
            x = self.X[w["f"]]
            with np.errstate(invalid="ignore"):
                m &= (x < w["v"]) if w["op"] == "<" else (x > w["v"])
        r = self.r[idea["horizon"]]
        ok = part & ~np.isnan(r)
        hit = m & ok
        n = int(hit.sum())
        if n < 2:
            return {"n": n, "days": 0, "n_eff": 0.0, "avg": 0.0, "diff": 0.0, "t": 0.0, "win": 0.0}
        a, base = r[hit], r[ok]
        diff = float(a.mean() - base.mean())
        sd = float(a.std(ddof=1))
        days = int(np.unique(self.day[hit]).size)
        n_eff = max(1.0, min(n / idea["horizon"], float(days)))
        t = diff / (sd / math.sqrt(n_eff)) if sd > 0 else 0.0
        return {"n": n, "days": days, "n_eff": round(n_eff, 1), "avg": float(a.mean()) * 100, "diff": diff * 100,
                "t": float(t), "win": float((a > 0).mean()) * 100}


_POOLS = {}


def pool_for(dfs, evo):
    """The pooled table for these prices, with the cutoff frozen in `evo` the first time it exists."""
    from . import context
    key = (evo.get("cutoff"), context.ident(), tuple(sorted((s, shadia.content_key(d)) for s, d in dfs.items() if len(d) >= 260)))
    if key not in _POOLS:
        _POOLS.clear()
        _POOLS[key] = Pool(dfs, evo.get("cutoff"))
    p = _POOLS[key]
    if not p.n or p.n_test < MIN_TEST_ROWS or len(p.feats) < 4:
        return None
    if not evo.get("cutoff"):
        evo["cutoff"] = p.cutoff_iso
    return p


# ---------- genomes ----------
def sig(g, pool):
    """A name for the idea that survives small changes in the numbers: feature, direction, tenth of the range."""
    parts = sorted(f"{w['f']}{w['op']}{round(pool.qpos(w['f'], w['v']), 1):.1f}" for w in g["when"])
    return "|".join(parts) + f"|h{g['horizon']}"


def _title(g):
    return f"{sm.describe_idea(g)} ويمسك {g['horizon']} يوم"


def fitness(s, g):
    """Train-side score: effective t, charged 0.4 per extra condition and 3 more if it does not beat costs."""
    if s["n"] < MIN_TRAIN_N:
        return -5.0 + s["n"] / MIN_TRAIN_N
    f = s["t"] - 0.4 * (len(g["when"]) - 1)
    if s["diff"] <= 0 or s["avg"] - shadia.COST_PCT <= 0:
        f -= 3.0
    return float(f)


def _evaluate(g, pool):
    s = pool.stats(g, pool.train)
    g.update(fit=round(fitness(s, g), 3), n=s["n"], t=round(s["t"], 2), avg=round(s["avg"], 2), diff=round(s["diff"], 2),
             n_eff=s["n_eff"])
    return g


def _pick(rng, names, probs):
    p = np.array([probs[n] for n in names], float)
    return names[int(rng.choice(len(names), p=p / p.sum()))]


def op_probs(evo):
    """How likely each kind of change is: its improvement rate, scaled by how its children fared in the verdicts."""
    w = {}
    for op in OPS:
        s = evo["ops"].get(op, {})
        w[op] = (s.get("better", 0) + 1) / (s.get("made", 0) + 5) * (0.5 + (s.get("stable", 0) + 1) / (s.get("stable", 0) + s.get("killed", 0) + 2))
    tot = sum(w.values())
    floor = 0.4 / len(OPS)
    p = {k: max(v / tot, floor) for k, v in w.items()}
    tot = sum(p.values())
    return {k: v / tot for k, v in p.items()}


def feat_probs(evo, feats):
    w = {}
    for f in feats:
        s = evo["feats"].get(f, {})
        w[f] = 0.5 + (s.get("stable", 0) + 1) / (s.get("stable", 0) + s.get("killed", 0) + 2)
    tot = sum(w.values())
    floor = 0.5 / len(feats)
    p = {k: max(v / tot, floor) for k, v in w.items()}
    tot = sum(p.values())
    return {k: v / tot for k, v in p.items()}


def _cond(pool, evo, rng, taken=()):
    feats = [f for f in pool.feats if f not in taken]
    if not feats:
        return None
    f = _pick(rng, feats, feat_probs(evo, feats))
    return {"f": f, "op": "<" if rng.random() < 0.5 else ">", "v": pool.at(f, float(rng.choice(QPOS)))}


def _random(pool, evo, rng):
    k = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
    when = []
    for _ in range(k):
        c = _cond(pool, evo, rng, {w["f"] for w in when})
        if c:
            when.append(c)
    return {"when": when, "horizon": int(rng.choice([5, 10])), "origin": "evolved", "anc": ["immigrant"]}


def _mutate(g, op, pool, evo, rng, other=None):
    """One child of `g` by `op`, or None when the change does not apply."""
    c = {"when": [dict(w) for w in g["when"]], "horizon": g["horizon"], "origin": "evolved", "anc": (g.get("anc") or [])[-5:] + [op]}
    k = len(c["when"])
    if op == "nudge":
        w = c["when"][int(rng.integers(k))]
        w["v"] = pool.at(w["f"], float(np.clip(pool.qpos(w["f"], w["v"]) + rng.normal(0, 0.08), 0.03, 0.97)))
    elif op == "swap":
        i = int(rng.integers(k))
        cc = _cond(pool, evo, rng, {w["f"] for w in c["when"]})
        if not cc:
            return None
        cc["op"] = c["when"][i]["op"]
        cc["v"] = pool.at(cc["f"], float(np.clip(pool.qpos(c["when"][i]["f"], c["when"][i]["v"]), 0.03, 0.97)))
        c["when"][i] = cc
    elif op == "flip":
        w = c["when"][int(rng.integers(k))]
        w["op"] = ">" if w["op"] == "<" else "<"
    elif op == "add":
        if k >= MAX_COND:
            return None
        cc = _cond(pool, evo, rng, {w["f"] for w in c["when"]})
        if not cc:
            return None
        c["when"].append(cc)
    elif op == "drop":
        if k <= 1:
            return None
        del c["when"][int(rng.integers(k))]
    elif op == "horizon":
        c["horizon"] = 15 - c["horizon"]            # 5 <-> 10
    elif op == "cross":
        if not other:
            return None
        pool_c = {}
        for w in g["when"] + other["when"]:
            pool_c.setdefault(w["f"], dict(w))
        keys = list(pool_c)
        rng.shuffle(keys)
        c["when"] = [pool_c[f] for f in keys[:int(rng.integers(1, min(MAX_COND, len(keys)) + 1))]]
        c["horizon"] = int(rng.choice([g["horizon"], other["horizon"]]))
        c["anc"] = ((g.get("anc") or [])[-3:] + (other.get("anc") or [])[-2:] + ["cross"])[-6:]
    else:
        return None
    return c if c["when"] else None


def _niche(g):
    return tuple(sorted(w["f"] for w in g["when"]))


def _survivors(cands, size=POP):
    """Best first, one of each name, at most NICHE_CAP sharing the same set of features (keeps variety alive)."""
    out, seen, niches = [], set(), {}
    for g in sorted(cands, key=lambda x: -x["fit"]):
        if g["sig"] in seen or niches.get(_niche(g), 0) >= NICHE_CAP:
            continue
        seen.add(g["sig"])
        niches[_niche(g)] = niches.get(_niche(g), 0) + 1
        out.append(g)
        if len(out) >= size:
            break
    return out


def seed(st, idea, origin="web"):
    """An idea Shady found on the web (or Youssef invented, origin "invent") joins the population as a founder:
    evolution can refine it and mate it."""
    evo = st.setdefault("evo", new_state())
    ok = sm.valid_idea(idea)
    if ok:
        evo["seeds"] = (evo["seeds"] + [{"when": ok["when"], "horizon": ok["horizon"], "origin": origin}])[-10:]
    return bool(ok)


# ---------- one round of life ----------
def round_(st, dfs, act, today):
    """Breed GENS generations, remember the dead, consolidate what was learned, and send at most one winner to
    Shadia's strict check. Returns a one-line summary dict, or None when there is not enough history."""
    evo = st.setdefault("evo", new_state())
    for k, v in new_state().items():
        evo.setdefault(k, v)
    pool = pool_for(dfs, evo)
    if pool is None:
        act("shadia_evolve", "مفيش تاريخ كفاية أطوّر عليه (محتاجة سنتين على الأقل)", 0, "screen")
        return None
    shd = st.setdefault("shadia", {})
    rng = np.random.default_rng(zlib.crc32(f"{today}|{evo['rounds']}|{evo['gen']}".encode()))
    grave = list(evo["graveyard"])
    dead = set(grave)
    cache, new_evals = {}, 0

    def make(c, parents, op, gen):
        """Evaluate a candidate (counted once as a test when it is new) or None if it is a repeat or a known grave."""
        nonlocal new_evals
        c["sig"] = sig(c, pool)
        if c["sig"] in dead or c["sig"] in cache:
            return None
        new_evals += 1
        g = _evaluate(dict(c, parents=parents, op=op, gen=gen, born=today, id=f"g{gen}-{len(cache)}"), pool)
        cache[g["sig"]] = g
        return g

    pop = []
    for g in evo["pop"]:       # the same hypotheses as before: re-read on today's table, not counted as new tests
        if g.get("when") and all(w["f"] in pool.q for w in g["when"]):
            g = dict(g)
            g["sig"] = sig(g, pool)
            if g["sig"] not in cache:
                cache[g["sig"]] = _evaluate(g, pool)
                pop.append(cache[g["sig"]])
    gen0 = evo["gen"]
    for s in evo["seeds"]:     # founders from the web
        if all(w["f"] in pool.q for w in s["when"]):
            o = s.get("origin") or "web"
            g = make({"when": s["when"], "horizon": s["horizon"], "origin": o, "anc": [o]}, [], o, gen0)
            if g:
                pop.append(g)
    evo["seeds"] = []
    tries = 0
    while len(pop) < POP and tries < POP * 6:
        tries += 1
        g = make(_random(pool, evo, rng), [], "immigrant", gen0)
        if g:
            pop.append(g)
    best_before = max((g["fit"] for g in pop), default=-9.0)
    probs = op_probs(evo)
    stats_ops = evo["ops"]
    for _ in range(GENS):
        gen = evo["gen"] = evo["gen"] + 1
        pop = _survivors(pop)
        n_new = POP - ELITE
        n_imm = 2 + min(4, evo["stagnant"])        # bored: more new blood
        kids, tries = [], 0
        med = float(np.median([g["fit"] for g in pop])) if pop else 0.0
        while len(kids) < n_new and tries < n_new * 8:
            tries += 1
            if len(kids) >= n_new - n_imm:
                op = "immigrant"
            else:
                op = _pick(rng, [o for o in OPS if o != "immigrant"], probs)
            if op == "immigrant" or not pop:
                c, parents, base = _random(pool, evo, rng), [], med
            else:
                a = max((pop[int(rng.integers(len(pop)))] for _ in range(3)), key=lambda x: x["fit"])   # tournament of 3
                b = max((pop[int(rng.integers(len(pop)))] for _ in range(3)), key=lambda x: x["fit"])
                c = _mutate(a, op, pool, evo, rng, other=b)
                parents, base = [a["id"]] + ([b["id"]] if op == "cross" else []), a["fit"]
            if not c:
                continue
            g = make(c, parents, op, gen)
            if not g:
                continue
            s = stats_ops.setdefault(op, {"made": 0, "better": 0, "stable": 0, "killed": 0})
            s["made"] += 1
            s["better"] += 1 if g["fit"] > base + 0.05 else 0
            kids.append(g)
        pop = pop + kids
    pop = _survivors(pop)
    dropped = [g for g in cache.values() if g["sig"] not in {p["sig"] for p in pop} and g["fit"] < 1.0]
    dead.update(g["sig"] for g in dropped)
    evo["graveyard"] = (grave + [g["sig"] for g in dropped if g["sig"] not in set(grave)])[-GRAVE_MAX:]
    evo["pop"] = [{k: g[k] for k in ("id", "gen", "op", "parents", "when", "horizon", "origin", "anc", "born", "fit", "n", "t", "avg", "diff", "n_eff")}
                  for g in pop]
    evo["tests"] += new_evals
    best = pop[0] if pop else None
    improved = bool(best and best["fit"] > best_before + 0.05)
    evo["stagnant"] = 0 if improved else evo["stagnant"] + 1
    evo["best_hist"] = (evo["best_hist"] + [round(best["fit"], 2) if best else 0.0])[-60:]
    evo["rounds"] += 1
    # consolidation: forget a little, so old habits never outweigh what the data says now
    for table in (evo["ops"], evo["feats"]):
        for s in table.values():
            for k in list(s):
                s[k] = round(s[k] * FORGET, 3)
    promoted = _promote(st, evo, pool, pop, shd, today)
    mood = "متحمسة" if improved else ("زهقانة وعايزة تجرّب حاجة جديدة" if evo["stagnant"] >= 3 else "ثابتة")
    act("shadia_evolve", f"الجيل {evo['gen']}: جرّبت {new_evals} فكرة جديدة، وأحسن واحدة طلعت {best['fit']:+.1f} على التاريخ اللي بتتدرب عليه "
        f"(مزاجها: {mood})" if best else "الجيل بدأ", 3, "screen")
    if promoted:
        act("shadia_evolve", f"فكرة اتولدت من تزاوج وتطوّر ({OP_AR.get(promoted['lineage'][-1]['op'], '')}) عدّت عتبة التدريب: "
            f"\"{promoted['title'][:60]}\" بتروح للفحص الصارم على تاريخ ما اتشافش", 6, "board")
    evo["summary"] = summary(evo, mood)
    return {"gen": evo["gen"], "evals": new_evals, "best": best["fit"] if best else None, "promoted": (promoted or {}).get("title"), "mood": mood}


def _promote(st, evo, pool, pop, shd, today):
    """At most one winner a round goes to the pipeline, only if it clears the training bar for the number of
    tests spent so far and is not a repeat of something already sent, killed or buried."""
    bar = shadia.t_required(int(evo["tests"]) + int(shd.get("tests_total", 0)))
    live = [frozenset((w["f"], w["op"]) for w in p["when"]) for p in st.get("pipeline", [])
            if p.get("origin") == "evolved" and p.get("status") in ("جديدة", "ثابتة", "متابعة")]
    for g in pop[:3]:
        if g["fit"] < bar or g["n"] < shadia.MIN_N or g["sig"] in evo["promoted_sigs"] or g["sig"] in set(evo["graveyard"]):
            continue
        mine = frozenset((w["f"], w["op"]) for w in g["when"])
        if any(mine <= o or o <= mine for o in live):    # a near-copy of an idea already under test or followed
            continue
        rec = {"title": _title(g), "when": g["when"], "horizon": g["horizon"], "n": g["n"], "t": g["t"], "diff_pct": g["diff"]}
        lineage = [{"op": o} for o in (g.get("anc") or [])][-6:] or [{"op": "immigrant"}]
        extra = {"origin": "evolved", "sig": g["sig"], "gid": g["id"], "gen": g["gen"], "lineage": lineage, "train_fit": g["fit"]}
        p = shadia.enqueue(st, rec, today, by="شاديه (تطوّر)", extra=extra)
        if p:
            evo["promoted"] += 1
            evo["promoted_sigs"] = (evo["promoted_sigs"] + [g["sig"]])[-200:]
            return dict(p, lineage=lineage)
    return None


def holdout_check(idea, dfs, evo):
    """The verdict on history the search never saw (everything after the frozen cutoff)."""
    pool = pool_for(dfs, evo)
    if pool is None:
        return {"key": "holdout", "ok": False, "ar": "مفيش تاريخ جديد كفاية للحكم"}
    s = pool.stats(idea, pool.test)
    ok = (s["n"] >= HOLD_N and s["n_eff"] >= HOLD_NEFF and s["diff"] > 0 and s["t"] >= HOLD_T and s["avg"] - shadia.COST_PCT > 0)
    return {"key": "holdout", "ok": bool(ok), "n": s["n"],
            "ar": (f"على التاريخ اللي بعد {pool.cutoff_iso} (ما اتدربتش عليه): {s['n']} حالة، الفرق {s['diff']:+.2f}%، t={s['t']:.1f}، "
                   f"وبعد العمولات {s['avg'] - shadia.COST_PCT:+.2f}%" + ("" if ok else f" (المطلوب {HOLD_N}+ حالة وt≥{HOLD_T:g} وربح بعد العمولات)"))}


def learn(st, p, stable):
    """Shadia's verdict on an evolved idea teaches the population: which changes and which features led to it."""
    evo = st.setdefault("evo", new_state())
    for step in p.get("lineage") or []:
        s = evo["ops"].setdefault(step["op"], {"made": 0, "better": 0, "stable": 0, "killed": 0})
        s["stable" if stable else "killed"] += 1
    for w in p.get("when") or []:
        s = evo["feats"].setdefault(w["f"], {"stable": 0, "killed": 0})
        s["stable" if stable else "killed"] += 1
    if stable:
        evo["stable"] += 1
        evo["hall"] = (evo["hall"] + [{"title": p["title"][:120], "gen": p.get("gen"), "date": p.get("checked_at"),
                                       "lineage": [x["op"] for x in p.get("lineage") or []]}])[-8:]
    else:
        evo["killed"] += 1
        if p.get("sig") and p["sig"] not in evo["graveyard"]:
            evo["graveyard"] = (evo["graveyard"] + [p["sig"]])[-GRAVE_MAX:]
    evo["summary"] = summary(evo, (evo.get("summary") or {}).get("mood"))


def summary(evo, mood=None):
    """What the page shows, and what she can say about herself, straight from the counters."""
    probs = op_probs(evo)
    ops = sorted(({"op": o, "ar": OP_AR[o], "p": round(100 * probs[o]), "made": round(evo["ops"].get(o, {}).get("made", 0)),
                   "better": round(evo["ops"].get(o, {}).get("better", 0))} for o in OPS), key=lambda x: -x["p"])
    fl = [{"f": f, "ar": sm.FEATURES.get(f, f), "stable": round(s.get("stable", 0), 1), "killed": round(s.get("killed", 0), 1)}
          for f, s in evo["feats"].items() if s.get("stable", 0) + s.get("killed", 0) >= 1]
    fl.sort(key=lambda x: -(x["stable"] - x["killed"]))
    best = (evo["pop"] or [None])[0]
    verdicts = evo["stable"] + evo["killed"]
    top = next((o for o in ops if o["made"] >= 15), None)
    lesson = ("لسه بتتعلم تتطور: محتاجة أحكام أكتر من التاريخ اللي ما اتشافش." if not verdicts else
              f"من {verdicts} فكرة اتحكم عليها، ثبتت {evo['stable']}." +
              (f" أكتر تغيير بيطلّع أفكار أحسن: {top['ar']}." if top else "") +
              (f" مؤشر بيظهر في الأفكار الثابتة: {fl[0]['ar']}." if fl and fl[0]["stable"] > fl[0]["killed"] else ""))
    return {"gen": evo["gen"], "rounds": evo["rounds"], "pop": len(evo["pop"]), "tests": evo["tests"], "mood": mood,
            "stagnant": evo["stagnant"], "graveyard": len(evo["graveyard"]), "promoted": evo["promoted"], "stable": evo["stable"],
            "killed": evo["killed"], "cutoff": evo.get("cutoff"), "hist": evo["best_hist"][-30:], "ops": ops[:5], "feats": fl[:4],
            "hall": evo["hall"][-3:], "lesson": lesson,
            "best": ({"title": _title(best), "fit": best["fit"], "n": best["n"], "avg": best["avg"], "gen": best["gen"],
                      "anc": best.get("anc")} if best else None)}
