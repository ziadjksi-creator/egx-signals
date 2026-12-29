"""2.92.0 المسار التاني للفريق: when does a pick of فيلدي and مقارناتي come right, and when does it not?

The owner chooses the team's track from the app («أنا اللي بختار المسار», 29 Dec 2026). On the first the team does its usual work. On the second its
rounds go through the questions below, a few each round, on every past night's first two since 2019 (the page's own bookkeeping and exit,
duo.walk and think.kept, with a ranking whose model had not seen the night). The table is made once a week by the research run (`pack`).

The rules were written before the first question was asked:
  - what is compared is the trade's result after costs over the market's in the same sessions, the group against all the other picks;
  - the cut points come from the nights before the seal only, and t is counted by months, because trades of one month live through one market;
  - all questions share one 5% chance of a false alarm: before the seal t must pass the bar for that many questions (about 3.3);
  - only a question that passes is opened on the sealed nights, once: the same direction, t of 1.64 or more, 40 trades or more.
A question is asked once. A finding is a note for the owner and for Claude's morning review. It changes no pick: only a shadow test may follow."""
import gzip
import json
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import duo, forecast, referee, think

# the feature, and what the owner reads for its lowest and its highest third. All but the market's own are places among the stocks of that night
Q = {"liq": ("تداوله أقل من غيره", "تداوله أكبر من غيره"), "std20": ("أهدى من غيره", "حركته أعنف من غيره"), "r1": ("أضعف من غيره يوم الاختيار", "أقوى من غيره يوم الاختيار"),
     "roc5": ("أضعف من غيره في أسبوع", "أقوى من غيره في أسبوع"), "roc20": ("أضعف من غيره في شهر", "أقوى من غيره في شهر"),
     "roc120": ("أضعف من غيره في 6 شهور", "أقوى من غيره في 6 شهور"), "d_hi250": ("بعيد عن أعلى سعر في سنة", "قريب من أعلى سعر في سنة"),
     "d_lo250": ("قريب من أقل سعر في سنة", "بعيد عن أقل سعر في سنة"), "gap": ("فتح ضعيف يوم الاختيار", "فتح قوي يوم الاختيار"),
     "max20": ("من غير قفزات في الشهر", "عمل قفزة كبيرة في الشهر"), "min20": ("وقع وقعة كبيرة في الشهر", "من غير وقعات في الشهر"),
     "zero20": ("بيتداول كل يوم", "فيه أيام من غير تداول"), "vma5": ("تداوله زاد عن أسبوعه", "تداوله قل عن أسبوعه"),
     "beta60": ("ما بيتحركش مع السوق", "بيتحرك مع السوق بقوة"), "lprice": ("سعره أصغر من غيره", "سعره أكبر من غيره"),
     "upshare60": ("تداوله في أيام النزول أكتر", "تداوله في أيام الطلوع أكتر"), "mkt_r5": ("السوق كان ضعيف في أسبوعه", "السوق كان قوي في أسبوعه"),
     "breadth": ("أسهم قليلة طلعت يومها", "أسهم كتير طلعت يومها"), "mkt_trend": ("السوق كان تحت متوسطه أو قريب منه", "السوق كان فوق متوسطه بكتير"),
     "lead": ("فارقه في التوقع صغير", "فارقه في التوقع كبير")}
ONE = {"again": "كان في أول اتنين الليلة اللي قبلها كمان", "second": "التاني في الترتيب مش الأول", "d6": "اختيار ليلة الأحد", "d0": "اختيار ليلة الاتنين",
       "d1": "اختيار ليلة التلات", "d2": "اختيار ليلة الأربع", "d3": "اختيار ليلة الخميس"}
ASK = [f"{k}:{z}" for k in Q for z in ("lo", "hi")] + list(ONE)
BAR = round(NormalDist().inv_cdf(1 - 0.05 / len(ASK) / 2), 2)
OPEN_T, LEAST, PER_ROUND = 1.64, 40, 3


def words(q):
    k, _, z = q.partition(":")
    return Q[k][z == "hi"] if k in Q else ONE[k]


# ---------- once a week, in the research run ----------
def pack(frames, score, X, start="2019-01-01"):
    """Every past pick of the pair, by the page's own bookkeeping: what was known on its night, and what it made."""
    P = think.panels(frames, score.unstack().index)
    pct = think._pct(score, P)
    idx, pc, T = P["close"].index, pct.to_numpy(float), len(P["close"])
    C, A = P["close"].ffill().to_numpy(float), ((P["high"] + P["low"] + P["close"]) / 3).to_numpy(float)
    v = think.value(P)
    cost = np.where(v > 0, referee.cost_pct(v.to_numpy(float)), np.nan)
    r = (P["high"] + P["low"] + P["close"]) / 3
    r = (r / r.ffill().shift(1) - 1).where((P["volume"] > 0) & (v.shift(1) >= referee.MIN_VALUE))
    mkt = (1 + r.where(r.abs() < 0.3).mean(axis=1).fillna(0)).cumprod().to_numpy(float)
    net, _, sale = think.kept(P, pct)
    lock = C / np.vstack([C[:1], C[:-1]]) - 1 >= duo.LOCK
    free = np.isfinite(pc) & ~lock & (cost > 0)
    order = [[int(s) for s in np.argsort(-np.where(free[t], pc[t], -9), kind="stable")[:int(free[t].sum())][:40]] for t in range(T)]
    nights = np.where(np.asarray(idx >= pd.Timestamp(start)) & (np.arange(T) < T - think.LONG - think.EMBARGO - 1))[0]
    raw = score.unstack().reindex(index=idx, columns=P["close"].columns).to_numpy(float)
    feats, rows = [k for k in Q if k != "lead"], []
    F = forecast.add_targets(X, frames)[feats]
    for t, s in duo.walk(order, C, A, cost, net, sale, nights, gifts=False)[0]:
        sym = P["close"].columns[s]
        if not np.isfinite(net[t, s]) or (idx[t], sym) not in F.index:
            continue
        z, top = np.sort(raw[t][free[t]])[::-1], order[t]
        rows.append([str(idx[t].date()), round(float(net[t, s]), 2), round(float(net[t, s] - (mkt[sale[t, s]] / mkt[t + 1] - 1) * 100), 2)]
                    + [None if not np.isfinite(x) else float(f"{x:.4g}") for x in F.loc[(idx[t], sym)].to_numpy(float)]
                    + [float(f"{raw[t, s] - z[2]:.4g}") if len(z) > 2 else None, int(t > 0 and s in order[t - 1][:2]), int(len(top) > 1 and s == top[1])])
    days = idx.values.astype("datetime64[D]").astype(np.int64)
    return {"cols": ["d", "net", "x", *feats, "lead", "again", "second"], "rows": rows, "seal": str(np.datetime64(referee.cut(days), "D")), "made": str(idx[-1].date())}


def save(path, tab):
    with open(path, "wb") as f:
        f.write(gzip.compress(json.dumps(tab, separators=(",", ":")).encode(), 9, mtime=0))


def load(path):
    try:
        with gzip.open(path) as f:
            t = json.loads(f.read())
        return t if t.get("rows") and t.get("cols") else None
    except (OSError, ValueError, AttributeError):
        return None


def stale(path, day, keep=7):
    t = load(path)
    return not t or (pd.Timestamp(day) - pd.Timestamp(t["made"])).days >= keep


# ---------- one question ----------
def _side(D, g):
    """The group against the rest: the difference, its t by months, and what a person reads."""
    x, m = D["x"].to_numpy(float), D["d"].str[:7]
    n1, n0 = int(g.sum()), int((~g).sum())
    if min(n1, n0) < LEAST:
        return None
    a, b, p = x[g].mean(), x[~g].mean(), g.mean()
    infl = np.where(g, (x - a) / p, -(x - b) / (1 - p))
    s = math.sqrt(float((pd.Series(infl).groupby(m.to_numpy()).sum() ** 2).sum())) / len(x)
    net = D["net"].to_numpy(float)
    return {"n": n1, "diff": round(float(a - b), 2), "t": round(float((a - b) / s), 2) if s > 0 else 0.0, "net": round(float(net[g].mean()), 1),
            "up": round(100 * float((net[g] > 0).mean())), "net0": round(float(net[~g].mean()), 1), "up0": round(100 * float((net[~g] > 0).mean()))}


def ask(tab, q):
    """res: no (nothing before the seal), gone (it was there and did not last), yes (it lasted)."""
    D = pd.DataFrame(tab["rows"], columns=tab["cols"])
    k, _, z = q.partition(":")
    if k.startswith("d") and k[1:].isdigit() and k in ONE:
        D["v"] = (pd.to_datetime(D["d"]).dt.weekday == int(k[1:])).astype(float)
    else:
        D["v"] = D[k].astype(float)
    D = D[D["v"].notna()]
    a = (D["d"] < tab["seal"]).to_numpy()
    if a.sum() < 2 * LEAST:
        return {"q": q, "res": "no", "seen": None}
    if z:
        lim = float(np.quantile(D["v"][a], 1 / 3 if z == "lo" else 2 / 3))
        g = ((D["v"] <= lim) if z == "lo" else (D["v"] >= lim)).to_numpy()
    else:
        g = (D["v"] > 0.5).to_numpy()
    seen = _side(D[a], g[a])
    out = {"q": q, "res": "no", "seen": seen}
    if not seen or abs(seen["t"]) < BAR:
        return out
    out["sealed"] = s = _side(D[~a], g[~a])
    out["res"] = "yes" if s and s["diff"] * seen["diff"] > 0 and abs(s["t"]) >= OPEN_T else "gone"
    return out


def left(st):
    done = {r["q"] for r in (st or {}).get("rows") or []}
    return [q for q in ASK if q not in done]


def step(st, tab, now, k=PER_ROUND):
    """The next few questions. Returns (state, the answers of this round)."""
    st = st if st and st.get("rows") is not None else {"rows": []}
    new = [dict(ask(tab, q), w=words(q), at=now) for q in left(st)[:k]] if tab else []
    st["rows"] += new
    D = pd.DataFrame(tab["rows"], columns=tab["cols"]) if tab else None
    st.update(of=len(ASK), bar=BAR, at=now, **({"n": len(D), "from": D["d"].iloc[0], "seal": tab["seal"], "net": round(float(D["net"].mean()), 1),
                                              "up": round(100 * float((D["net"] > 0).mean()))} if D is not None else {}))
    return st, new


def say(r):
    """One line for the team's log."""
    s = r.get("seen")
    if r["res"] == "no" or not s:
        return f"نادر: «{words(r['q'])}» ما بيفرقش في نتيجة الاختيار"
    if r["res"] == "gone":
        return f"شاديه: «{words(r['q'])}» كان بيفرق في السنين الأولى وما ثبتش بعدها، فمش هنعتمد عليه"
    z = r["sealed"]
    return f"نادر وشاديه: الاختيار اللي «{words(r['q'])}» بيطلع {'أحسن' if z['diff'] > 0 else 'أضعف'}: كسب {z['up']} من 100 مقابل {z['up0']} للباقي، وثبت على سنين ما شافوهاش"
