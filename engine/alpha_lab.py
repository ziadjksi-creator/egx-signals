"""معمل العوامل (1.3.0): أفكار من مشاريع GitHub مفتوحة، مبنية بإيدنا ومتختبرة بنفس الصرامة.

What each member got, and from where (the idea is taken, not the code):
* شادي: a catalog of formulaic alphas from "101 Formulaic Alphas" (Kakushadze 2016, arXiv 1601.00991; the
  open implementations of it on GitHub), the ones computable from daily OHLCV, judged the alphalens way
  (quantopian/alphalens): the daily cross-sectional rank correlation (Spearman IC) between the factor and the next
  h-day return, its mean, its stability (IR), the share of days it is right, and the top-fifth minus bottom-fifth
  spread. Judged on the first 60% of the dates; a factor that works there is then judged once on the last 40% it
  never saw. Days are taken every h sessions so the forward returns don't overlap (the t is not inflated).
* يوسف: a small genetic-programming formula miner (the idea of gplearn / alphagen / AutoAlpha): expression trees
  over price features, scored on the first 60% only, the night's best judged once on the last 40%. Every formula
  tried is counted, and the bar on the unseen part rises with the number of nights judged there (as Shadia's
  does), because the team's GitHub survey warned that mining thousands of factors finds lucky ones.
* نادر: the placebo test (permutation / matched random entries, as in White's reality check): the same number of
  entries, in the same months, picked at random, many times; how often luck alone beats the idea. Reported only.
* شاديه: the Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014; engine/overfit.py) of each idea she checks,
  on its month-by-month edge, with the number of ideas tried. Reported only: her pass/fail rules are unchanged.
* رشيد: which of today's stocks the team's confirmed factors and cleared ideas point at. Information for the team,
  not a buy list: the trading rules and the money engine are untouched.
"""
import math

import numpy as np
import pandas as pd

SRC_101 = "101 Formulaic Alphas (Kakushadze 2016)"
SRC_AL = "alphalens (quantopian)"
SRC_GP = "gplearn / alphagen (البرمجة الجينية)"
H = 5
TRAIN = 0.6
MIN_STOCKS = 10
TRAIN_T, HOLD_T = 2.5, 1.5
PER_ROUND = 5   # 2.32.0: was 3
NIGHT_FACTORS = 6      # a night round judges this many (the catalog is done in three rounds, then a month later again)
RETEST_DAYS = 30
LAB_V = 3               # a record judged before the split fix (v1) or before the one referee (v2, 2.70.0) is judged again


# ---------- the price panel ----------
_PANEL = {}


def panel(dfs, min_len=260):
    """dates x stocks frames of open/high/low/close/volume (stocks with a year of history; the index is left out)."""
    ok = {k: d for k, d in (dfs or {}).items() if len(d) >= min_len and not str(k).startswith("^") and "close" in d}
    key = (id(dfs), len(ok), sum(len(d) for d in ok.values()))
    if key in _PANEL:
        return _PANEL[key]
    if len(_PANEL) > 4:
        _PANEL.clear()
    out = {}
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.DataFrame({k: (d[col] if col in d else d["close"]).astype(float) for k, d in ok.items()}).sort_index()
    c = out["close"]
    out["open"] = out["open"].where(out["open"] > 0, c)
    out["high"] = np.fmax(out["high"], np.fmax(out["open"], c))
    out["low"] = np.fmin(out["low"], np.fmin(out["open"], c))
    _PANEL[key] = out
    return out


def fwd(P, h=H):
    """2.70.0: bought at the next session's average price and sold at the average h sessions later, and only where the
    stock trades enough (engine/referee.py). From close to close, the bounce between two quotes looked like a factor."""
    from . import referee
    a = (P["high"] + P["low"] + P["close"]) / 3
    val = (P["close"] * P["volume"]).rolling(20, min_periods=20).median()
    line = np.minimum(referee.MIN_VALUE, val.median(axis=1))
    return (a.shift(-1 - h) / a.shift(-1) - 1).clip(*referee.CLIP).where(val.ge(line, axis=0) & (P["volume"].shift(-1) > 0))


# ---------- the factor catalog (WorldQuant 101, the ones that need only daily OHLCV) ----------
def _corr(a, b, n):
    return a.rolling(n, min_periods=n).corr(b)


def _std(x, n):
    return x.rolling(n, min_periods=n).std()


def _mean(x, n):
    return x.rolling(n, min_periods=n).mean()


def _tsrank(x, n):
    return x.rolling(n, min_periods=n).rank(pct=True)


def _cs(x):
    return x.rank(axis=1, pct=True)


def _ret(P):
    return P["close"].pct_change(fill_method=None)


CATALOG = [
    {"id": "a101", "ar": "Alpha#101: قفل قريب من أعلى اليوم مقارنة بالمدى", "src": SRC_101,
     "fn": lambda P: (P["close"] - P["open"]) / (P["high"] - P["low"] + 0.001 * P["close"])},
    {"id": "a12", "ar": "Alpha#12: عكس حركة امبارح لو الحجم زاد", "src": SRC_101,
     "fn": lambda P: np.sign(P["volume"].diff()) * -P["close"].diff() / P["close"]},
    {"id": "a33", "ar": "Alpha#33: الفتح أعلى من القفل (عكس جسم الشمعة)", "src": SRC_101,
     "fn": lambda P: _cs(-(1 - P["open"] / P["close"]))},
    {"id": "a6", "ar": "Alpha#6: عكس الارتباط بين الفتح والحجم 10 أيام", "src": SRC_101,
     "fn": lambda P: -_corr(P["open"], P["volume"], 10)},
    {"id": "a54", "ar": "Alpha#54: مكان القفل بين أعلى وأقل اليوم مع الفتح", "src": SRC_101,
     "fn": lambda P: -((P["low"] - P["close"]) * P["open"] ** 5) / ((P["low"] - P["high"] - 0.001 * P["close"]) * P["close"] ** 5)},
    {"id": "a41", "ar": "Alpha#41: متوسط أعلى وأقل اليوم ناقص متوسط السعر", "src": SRC_101,
     "fn": lambda P: (np.sqrt(P["high"] * P["low"]) - (P["high"] + P["low"] + P["close"]) / 3) / P["close"]},
    {"id": "a53", "ar": "Alpha#53: تغيّر مكان القفل في المدى على 9 أيام (معكوس)", "src": SRC_101,
     "fn": lambda P: -(((P["close"] - P["low"]) - (P["high"] - P["close"])) / (P["close"] - P["low"] + 0.001 * P["close"])).diff(9)},
    {"id": "a18", "ar": "Alpha#18: تذبذب الجسم والارتباط بين الفتح والقفل (معكوس)", "src": SRC_101,
     "fn": lambda P: -_cs(_std((P["close"] - P["open"]).abs() / P["close"], 5) + (P["close"] - P["open"]) / P["close"]
                          + _corr(P["close"], P["open"], 10))},
    {"id": "a23", "ar": "Alpha#23: لو أعلى اليوم فوق متوسط 20 يوم، عكس تغيّره في يومين", "src": SRC_101,
     "fn": lambda P: (-(P["high"].diff(2)) / P["close"]).where(_mean(P["high"], 20) < P["high"], 0.0)},
    {"id": "a9", "ar": "Alpha#9: يكمّل الاتجاه لو ثابت 5 أيام، ويعكسه لو مش ثابت", "src": SRC_101,
     "fn": lambda P: _a9(P)},
    {"id": "a4", "ar": "Alpha#4: عكس ترتيب أقل سعر في 9 أيام", "src": SRC_101,
     "fn": lambda P: -_tsrank(_cs(P["low"]), 9)},
    {"id": "a40", "ar": "Alpha#40: تذبذب أعلى سعر في 10 أيام مع ارتباطه بالحجم (معكوس)", "src": SRC_101,
     "fn": lambda P: -_cs(_std(P["high"] / P["close"], 10)) * _corr(P["high"], P["volume"], 10)},
    {"id": "rev5", "ar": "ارتداد قصير: عكس كسب آخر 5 أيام (المبالغة بترجع)", "src": "Jegadeesh 1990 / Lehmann 1990",
     "fn": lambda P: -(P["close"] / P["close"].shift(5) - 1)},
    {"id": "mom250", "ar": "زخم سنة من غير آخر شهر (12-1)", "src": "Jegadeesh & Titman 1993",
     "fn": lambda P: P["close"].shift(21) / P["close"].shift(250) - 1},
    {"id": "lowvol", "ar": "التذبذب الواطي: الأسهم الهادية (معكوس تذبذب 60 يوم)", "src": "Ang et al. 2006 / Blitz 2007",
     "fn": lambda P: -_std(_ret(P), 60)},
    {"id": "amihud", "ar": "قلة السيولة (Amihud): التحرك لكل جنيه متداول", "src": "Amihud 2002",
     "fn": lambda P: _mean(_ret(P).abs() / (P["close"] * P["volume"]).replace(0, np.nan), 20)},
]


def _a9(P):
    d = P["close"].diff()
    lo, hi = d.rolling(5, min_periods=5).min(), d.rolling(5, min_periods=5).max()
    return (d.where(lo > 0, d.where(hi < 0, -d))) / P["close"]


def factor(P, fid):
    f = next((x for x in CATALOG if x["id"] == fid), None)
    if not f:
        return None
    with np.errstate(all="ignore"):
        s = f["fn"](P)
    return s.replace([np.inf, -np.inf], np.nan)


# ---------- the alphalens-style judgment ----------
def _rank_rows(x):
    return x.rank(axis=1)


def ic_series(sig, ret, h=H):
    """Spearman IC per sampled day (every h sessions, so the forward returns don't overlap)."""
    idx = sig.index.intersection(ret.index)
    s, r = sig.loc[idx].iloc[::h], ret.loc[idx].iloc[::h]
    m = s.notna() & r.notna()
    s, r = s.where(m), r.where(m)
    n = m.sum(axis=1)
    keep = n >= MIN_STOCKS
    s, r, n = s[keep], r[keep], n[keep]
    if not len(s):
        return pd.Series(dtype=float), pd.Series(dtype=float)
    a, b = _rank_rows(s), _rank_rows(r)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    ic = (a * b).sum(axis=1) / den.replace(0, np.nan)
    q = s.rank(axis=1, pct=True)
    spread = r.where(q > 0.8).mean(axis=1) - r.where(q <= 0.2).mean(axis=1)
    return ic.dropna(), spread.dropna()


def stats(ic, spread):
    if len(ic) < 20:
        return None
    sd = float(ic.std(ddof=1))
    mu = float(ic.mean())
    return {"ic": round(mu, 4), "ir": round(mu / sd, 3) if sd > 0 else 0.0, "t": round(mu / (sd / math.sqrt(len(ic))), 2) if sd > 0 else 0.0,
            "hit_pct": round(100 * float((ic > 0).mean()), 1), "spread_pct": round(100 * float(spread.mean()), 2) if len(spread) else None,
            "days": int(len(ic))}


def split_at(index, train=TRAIN):
    """Where the unseen part starts: the team's one seal when the dates reach far enough on both sides of it (2.70.0),
    the last 40% otherwise."""
    if not len(index):
        return None
    from . import referee
    days = np.asarray(index.values.astype("datetime64[D]").astype(np.int64))
    s = int(np.datetime64(referee.SEAL, "D").astype(np.int64))
    if days[0] <= s - 500 and days[-1] >= s + 240:
        return pd.Timestamp(referee.SEAL)
    return index[int(len(index) * train)]


def usable(P):
    """The dates with at least MIN_STOCKS stocks priced: the 60/40 split is taken on these, not on every date any
    stock ever traded (the first live night split on all dates, and the early sparse years made the "first 60%"
    only a third of the usable days)."""
    c = P["close"]
    return c.index[c.notna().sum(axis=1) >= MIN_STOCKS]


def judge(sig, ret, h=H, hold=True):
    """{train, hold, sign, verdict}: the factor on the first 60% of the dates, and (when it works there) once on the rest."""
    ic, sp = ic_series(sig, ret, h)
    if not len(ic):
        return {"train": None, "hold": None, "sign": 0, "verdict": "مفيش بيانات كفاية"}
    cut = split_at(ic.index)
    tr = stats(ic[ic.index < cut], sp[sp.index < cut])
    if not tr:
        return {"train": None, "hold": None, "sign": 0, "verdict": "مفيش بيانات كفاية"}
    sign = 1 if tr["ic"] >= 0 else -1
    out = {"train": tr, "hold": None, "sign": sign}
    if abs(tr["t"]) < TRAIN_T:
        out["verdict"] = "مفيش أثر واضح"
        return out
    if hold:
        ho = stats(ic[ic.index >= cut], sp[sp.index >= cut])
        out["hold"] = ho
        if ho and ho["t"] * sign >= HOLD_T:
            out["verdict"] = "ثابت على تاريخ ماشافهوش"
        elif ho:
            out["verdict"] = "اشتغل على أول التاريخ واتكسر على الباقي"
        else:
            out["verdict"] = "الجزء الأخير قصير أحكم منه"
    else:
        out["verdict"] = "اشتغل على أول التاريخ"
    return out


def confirmed(rec):
    return bool(rec) and str(rec.get("verdict", "")).startswith("ثابت")


def line(rec):
    tr, ho = rec.get("train") or {}, rec.get("hold") or {}
    s = f"IC {tr.get('ic', 0):+.3f} (t={tr.get('t', 0):.1f}، صح في {tr.get('hit_pct', 0):g}% من الأيام)"
    if ho:
        s += f"، وعلى الجزء اللي ماشافهوش IC {ho.get('ic', 0):+.3f} (t={ho.get('t', 0):.1f})"
    if tr.get("spread_pct") is not None:
        s += f"، أعلى خُمس ناقص أقل خُمس {tr['spread_pct'] * (rec.get('sign') or 1):+.2f}% في {H} أيام"
    return s


# ---------- شادي: the factor round ----------
def _due(rec, today):
    if not rec or int(rec.get("v", 1)) < LAB_V:
        return True
    try:
        return (pd.Timestamp(today) - pd.Timestamp(rec.get("date"))).days >= RETEST_DAYS
    except Exception:  # noqa: BLE001
        return True


def factor_round(st, dfs, act, today, k=PER_ROUND):
    """Shady judges up to k factors of the catalog (the untested first, then any older than RETEST_DAYS).
    Each judgment counts as an experiment, so Shadia's bar rises with them."""
    led = st.setdefault("factors", {})
    todo = [f for f in CATALOG if _due(led.get(f["id"]), today)][:k]
    if not todo:
        return []
    P = panel(dfs)
    if not P or P["close"].shape[1] < MIN_STOCKS:
        return []
    R = fwd(P)
    done = []
    for f in todo:
        s = factor(P, f["id"])
        res = judge(s, R)
        prev = led.get(f["id"]) or {}
        rec = {"id": f["id"], "ar": f["ar"], "src": f["src"], "by": "شادي", "date": today, "h": H,
               "stocks": int(P["close"].shape[1]), "tests": int(prev.get("tests", 0)) + 1, "v": LAB_V, **res}
        led[f["id"]] = rec
        cnt = st.setdefault("counts", {})
        cnt["experiment"] = int(cnt.get("experiment", 0)) + 1
        act("factor", f"معمل شادي (بالليل على التاريخ كله) اختبر عامل من {f['src']}: {f['ar'][:60]}: {rec['verdict']}", 6, "screen")
        done.append(rec)
    return done


# ---------- يوسف: the formula miner ----------
TERMS = {"ret1": "تغير يوم", "ret5": "تغير 5 أيام", "ret20": "تغير 20 يوم", "volr": "الحجم على متوسطه",
         "ma50": "البعد عن متوسط 50", "hi250": "البعد عن أعلى سنة", "cpos": "مكان القفل في اليوم",
         "rng": "مدى اليوم", "vol20": "تذبذب 20 يوم", "body": "جسم الشمعة"}
UNARY = ("neg", "cs", "d5", "m5")
BINARY = ("add", "sub", "mul", "div")
OPS_AR = {"neg": "سالب", "cs": "ترتيب", "d5": "تغير5", "m5": "متوسط5", "add": "+", "sub": "-", "mul": "×", "div": "÷"}
GP_POP, GP_GENS, GP_DEPTH = 24, 4, 3
PARSIMONY = 0.08


def terminals(P):
    c, v = P["close"], P["volume"]
    with np.errstate(all="ignore"):
        rng = (P["high"] - P["low"]).replace(0, np.nan)
        T = {"ret1": c.pct_change(fill_method=None), "ret5": c.pct_change(5, fill_method=None), "ret20": c.pct_change(20, fill_method=None),
             "volr": v / _mean(v, 20).replace(0, np.nan), "ma50": c / _mean(c, 50) - 1,
             "hi250": c / c.rolling(250, min_periods=60).max() - 1, "cpos": (c - P["low"]) / rng,
             "rng": (P["high"] - P["low"]) / c, "vol20": _std(c.pct_change(fill_method=None), 20), "body": c / P["open"] - 1}
    return {k: x.replace([np.inf, -np.inf], np.nan) for k, x in T.items()}


def ev(tree, T):
    op = tree[0]
    if op == "t":
        return T[tree[1]]
    if op in UNARY:
        x = ev(tree[1], T)
        return -x if op == "neg" else _cs(x) if op == "cs" else x.diff(5) if op == "d5" else _mean(x, 5)
    a, b = ev(tree[1], T), ev(tree[2], T)
    with np.errstate(all="ignore"):
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        return (a / b.where(b.abs() > 1e-9)).replace([np.inf, -np.inf], np.nan)


def size(tree):
    return 1 if tree[0] == "t" else 1 + sum(size(x) for x in tree[1:])


def show(tree):
    op = tree[0]
    if op == "t":
        return tree[1]
    if op in UNARY:
        return f"{op}({show(tree[1])})"
    return f"({show(tree[1])} {OPS_AR[op]} {show(tree[2])})"


def show_ar(tree):
    op = tree[0]
    if op == "t":
        return TERMS[tree[1]]
    if op in UNARY:
        return f"{OPS_AR[op]}({show_ar(tree[1])})"
    return f"({show_ar(tree[1])} {OPS_AR[op]} {show_ar(tree[2])})"


def rand_tree(rng, depth):
    if depth <= 0 or rng.random() < 0.3:
        return ("t", rng.choice(list(TERMS)))
    if rng.random() < 0.4:
        return (rng.choice(UNARY), rand_tree(rng, depth - 1))
    return (rng.choice(BINARY), rand_tree(rng, depth - 1), rand_tree(rng, depth - 1))


def _paths(tree, p=()):
    yield p
    if tree[0] != "t":
        for i, ch in enumerate(tree[1:], 1):
            yield from _paths(ch, p + (i,))


def _get(tree, p):
    for i in p:
        tree = tree[i]
    return tree


def _put(tree, p, sub):
    if not p:
        return sub
    i = p[0]
    return tuple(_put(ch, p[1:], sub) if j == i else ch for j, ch in enumerate(tree))


def _depth(tree):
    return 0 if tree[0] == "t" else 1 + max(_depth(x) for x in tree[1:])


def crossover(a, b, rng):
    pa, pb = rng.choice(list(_paths(a))), rng.choice(list(_paths(b)))
    c = _put(a, pa, _get(b, pb))
    return c if _depth(c) <= GP_DEPTH + 1 else a


def mutate(a, rng):
    p = rng.choice(list(_paths(a)))
    c = _put(a, p, rand_tree(rng, 2))
    return c if _depth(c) <= GP_DEPTH + 1 else a


def mine(dfs, seed=0, pop=GP_POP, gens=GP_GENS, seeds=()):
    """Evolve formulas on the first 60% of the dates. Returns (best tree, its train stats, formulas tried)."""
    import random
    rng = random.Random(seed)
    P = panel(dfs)
    if not P or P["close"].shape[1] < MIN_STOCKS:
        return None, None, 0
    T = terminals(P)
    R = fwd(P)
    cut = split_at(usable(P))
    Rt = R[R.index < cut]
    seen, tried = {}, [0]

    def fit(tree):
        k = show(tree)
        if k not in seen:
            tried[0] += 1
            ic, sp = ic_series(ev(tree, T)[lambda x: x.index < cut], Rt)
            s = stats(ic, sp)
            seen[k] = (abs(s["t"]) - PARSIMONY * size(tree), s) if s else (-9.0, None)
        return seen[k]

    P0 = [x for x in seeds if x][:pop // 3] + [rand_tree(rng, GP_DEPTH) for _ in range(pop)]
    popn = P0[:pop]
    for _ in range(gens):
        scored = sorted(popn, key=lambda t: fit(t)[0], reverse=True)
        elite = scored[:max(2, pop // 6)]
        kids = list(elite)
        while len(kids) < pop:
            a = max(rng.sample(scored, 3), key=lambda t: fit(t)[0])
            b = max(rng.sample(scored, 3), key=lambda t: fit(t)[0])
            kid = crossover(a, b, rng) if rng.random() < 0.7 else mutate(a, rng)
            kids.append(kid)
        popn = kids
    best = max(popn, key=lambda t: fit(t)[0])
    return best, fit(best)[1], tried[0]


def _parse(s, i=0):
    """Back from show(): 'ret5', 'neg(x)', '(a + b)'."""
    s = s.strip()
    for op in UNARY:
        if s.startswith(op + "(") and s.endswith(")"):
            return (op, _parse(s[len(op) + 1:-1]))
    if s in TERMS:
        return ("t", s)
    if s.startswith("(") and s.endswith(")"):
        body, depth = s[1:-1], 0
        for j, ch in enumerate(body):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and ch == " " and body[j + 1:j + 2] in [OPS_AR[o] for o in BINARY]:
                sym = body[j + 1]
                op = next(o for o in BINARY if OPS_AR[o] == sym)
                return (op, _parse(body[:j]), _parse(body[j + 3:]))
    raise ValueError(s)


def hold_bar(n):
    """The bar on the unseen part for the n-th formula judged there: as Shadia's bar, it rises with the count."""
    from . import shadia
    return round(max(HOLD_T, shadia.t_required(n) - 1.0), 2)


def miner_night(st, dfs, act, today):
    """Yusuf mines once a night: the night's best formula is judged once on the last 40% of the dates."""
    gp = st.setdefault("gp", {"nights": 0, "tried": 0, "held_tests": 0, "found": []})
    if gp.get("last") == today:
        return None
    seeds = []
    for f in gp.get("found", [])[-4:]:
        try:
            seeds.append(_parse(f["formula"]))
        except Exception:  # noqa: BLE001
            pass
    nights = int(gp.get("nights", 0))
    best, tr, tried = mine(dfs, seed=int(str(today).replace('-', '') or 0) + nights, seeds=seeds)
    gp.update(nights=nights + 1, last=today, tried=int(gp.get("tried", 0)) + tried)
    if not best or not tr:
        return None
    P = panel(dfs)
    sig = ev(best, terminals(P))
    res = judge(sig, fwd(P))
    rec = {"date": today, "formula": show(best), "ar": show_ar(best), "by": "يوسف", "tried": tried, "v": LAB_V, **res}
    if res.get("hold"):
        gp["held_tests"] = int(gp.get("held_tests", 0)) + 1
        need = hold_bar(gp["held_tests"])
        rec["need"] = need
        ok = res["hold"]["t"] * res["sign"] >= need
        rec["verdict"] = ("ثابت على تاريخ ماشافهوش" if ok else f"اتكسر على الجزء اللي ماشافهوش (المطلوب t {need:g}+)")
    gp["found"] = (gp.get("found", []) + [rec])[-12:]
    act("gp", f"يوسف جرّب {tried} معادلة وأحسنها {show_ar(best)[:70]}: {rec['verdict']}", 8, "screen")
    if confirmed(rec):
        st.setdefault("factors", {})["gp:" + show(best)[:60]] = dict(rec, id="gp:" + show(best)[:60], src=SRC_GP, h=H, tests=1)
    return rec


# ---------- نادر: the placebo ----------
PLACEBO_DRAWS = 200


def placebo(r, hit, mon, draws=PLACEBO_DRAWS, seed=7):
    """Random entries matched to the idea's months (the same count in each month). Returns {p, beat_pct, edge}."""
    hm = mon[hit]
    if hit.sum() < 30:
        return None
    rng = np.random.default_rng(seed)
    um, cnt = np.unique(hm, return_counts=True)
    order = np.argsort(mon, kind="stable")
    ms = mon[order]
    lo, hi = np.searchsorted(ms, um, "left"), np.searchsorted(ms, um, "right")
    actual = float(r[hit].mean())
    sims = np.empty(draws)
    for i in range(draws):
        picks = [order[a + rng.choice(b - a, size=min(k, b - a), replace=False)] for a, b, k in zip(lo, hi, cnt) if b > a]
        sims[i] = float(r[np.concatenate(picks)].mean())
    p = (1 + int((sims >= actual).sum())) / (draws + 1)
    return {"p": round(p, 3), "edge_pct": round(100 * (actual - float(sims.mean())), 2), "draws": draws}


def placebo_check(r, hit, mon):
    pl = placebo(r, hit, mon)
    if not pl:
        return {"key": "placebo", "ok": None, "info": True, "ar": "الحالات قليلة على اختبار الدخول العشوائي"}
    return {"key": "placebo", "ok": None, "info": True, "p": pl["p"], "edge_pct": pl["edge_pct"],
            "ar": f"دخلت {pl['draws']} مرة عشوائي بنفس العدد في نفس الشهور: الفكرة زادت عنهم {pl['edge_pct']:+.2f}%، "
                  f"والحظ لوحده جاب زيها أو أحسن في {'أقل من 1' if pl['p'] < 0.01 else round(100 * pl['p'])}% من المرات (للعلم، مش بيوقف الفكرة)"}


# ---------- شاديه: Deflated Sharpe ----------
def dsr_of(idea, dfs, n_tested):
    """Deflated Sharpe of the idea's month-by-month edge (its cases minus every case in that month)."""
    from . import council, overfit
    o = council._obs(idea, dfs)
    if not o:
        return None
    r, hit, mon = o[0], o[1], o[2]
    df = pd.DataFrame({"r": r, "hit": hit, "m": mon})
    g = df.groupby("m")
    base = g["r"].mean()
    hm = df[df["hit"]].groupby("m")["r"].mean()
    ex = (hm - base.reindex(hm.index)).dropna()
    T = len(ex)
    if T < 12:
        return None
    d = overfit.deflated_sharpe(ex.to_numpy(), max(int(n_tested), 2), 1.0 / T)
    if not d:
        return None
    d["months"] = T
    d["ar"] = (f"شارب المخصوم (Deflated Sharpe) على {T} شهر بعد {int(n_tested)} تجربة: احتمال إن الميزة حقيقية مش حظ "
               f"{round(100 * d['dsr'])}% (للعلم، الفحص نفسه ما اتغيرش)")
    return d


# ---------- رشيد: today's stocks ----------
def _names():
    import json
    import os
    try:
        with open(os.path.join(os.path.dirname(__file__), "ar_names.json"), encoding="utf-8") as f:
            raw = json.load(f)
        return {k: (v[0] if isinstance(v, list) and v else v if isinstance(v, str) else k) for k, v in raw.items()}
    except Exception:  # noqa: BLE001
        return {}


def today_stocks(st, dfs, today, top=5):
    """For each confirmed factor, today's top stocks by it; for each cleared idea, the stocks that meet it on the
    last day. Information for the team only."""
    P = panel(dfs)
    if not P:
        return None
    names = _names()
    last = P["close"].index[-1]
    out = {"date": today, "day": str(last.date()), "factors": [], "ideas": [], "note": "معلومة للفريق، مش ترشيح شراء ومش داخلة في قواعد التداول"}
    T = None
    for fid, rec in (st.get("factors") or {}).items():
        if not confirmed(rec):
            continue
        if fid.startswith("gp:"):
            try:
                T = T or terminals(P)
                s = ev(_parse(rec["formula"]), T)
            except Exception:  # noqa: BLE001
                continue
        else:
            s = factor(P, fid)
        if s is None:
            continue
        row = (s.iloc[-1] * (rec.get("sign") or 1)).dropna().sort_values(ascending=False)
        out["factors"].append({"id": fid, "ar": rec.get("ar"), "by": rec.get("by"),
                               "top": [{"sym": k, "name": names.get(k, k)} for k in row.index[:top]]})
    from . import shadia
    for p in (st.get("pipeline") or []):
        if p.get("status") not in ("ثابتة", "متابعة") or not p.get("when"):
            continue
        hits = []
        for k, d in (dfs or {}).items():
            if len(d) < 260 or str(k).startswith("^") or d.index[-1] != last:
                continue
            F = shadia._feat(d)
            okk = True
            for w in p["when"]:
                x = F.get(w["f"])
                if x is None or not np.isfinite(x[-1]) or not ((x[-1] < w["v"]) if w["op"] == "<" else (x[-1] > w["v"])):
                    okk = False
                    break
            if okk:
                hits.append({"sym": k, "name": names.get(k, k)})
        out["ideas"].append({"title": p.get("title"), "status": p.get("status"), "stocks": hits[:8], "n": len(hits)})
    st["today_stocks"] = out
    return out


def summary(st):
    led = st.get("factors") or {}
    ok = [r for r in led.values() if confirmed(r)]
    return {"tested": len(led), "confirmed": len(ok), "names": [r.get("ar") for r in ok][:5]}
