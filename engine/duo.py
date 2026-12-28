"""2.83.0 مقارناتي: the night's two most important stocks side by side, each followed to its end, and the next stock when one of them fails.

What the page may say, and where it comes from (tools/lab_duo.py, 28 Dec 2026; chosen on 2019-2023, checked once on 2024-2026):
* which two: the first two of the 5-session forecast that did not close at their upper limit. Thirteen other ways were tried (the thousand
  cases, a committee of four rulers, a second model, another sector for the second, only calm or cheap names, only names that stayed at the
  top for 2 to 10 nights): twelve were no better on 2019-2023, and the best one fell behind after 2024. A stock that is still among the first
  two stays on the page and is not booked twice;
* confidence: the chance that the trade ends in profit after its costs, a small logistic on the place, the thousand like cases, the market
  and the cost. On the years it never saw it said 53/59/63 and 59/60/59 of 100 made money: right on average, and no good at telling one of the
  two from the other, so the page says both;
* sessions: how long the thousand like cases were kept by the same rule (think.leave, 40 at most), the average and the middle half;
* تعويض: when one of the two closes 5% or more under its cost, or is sold at a loss, the first stock after the two that is not held yet.
  It is an ordinary pick. It covered the loss it followed in 28 of 100 cases, and after a losing trade it lost too in 49, so the page never
  calls it a way to win the money back. One a night, for the worst of that night's losers; a gift that fails brings no other gift.

2.85.0, the way out and the size (tools/lab_duo.py, round S):
* no stop helped. 7, 10, 15 and 20% under the cost and 10 and 15% under the best close all added falls of 10% and cut the average, because these
  names are picked to come back. So the exit is the ranking, and the protection is the size. A line 15% under the cost cost 0.1-0.25% a trade
  and shortened the very worst one: it is offered as an emergency line, and called that;
* bought while the market is under its average the same picks made 0.0 / +1.8% a trade, over it +2.7 / +4.7%. "For watching only" stays;
* about a dozen are open at once (`open` in the study), so the money for one is the whole divided by that, or the fees eat it;
* `health`: the last 30 finished trades under the market by more than luck explains stop the gift and say so on the page;
* `flags`: a headline that a person must read before buying (a meeting on whether the company goes on, delisting, a halt). It changes no pick.

2.88.0 the two the forecast is surest of (زياد asked for «the two the forecast is right about»; tools/lab_longview.py):
* a stock the forecast was right about before is not one it will be right about: the fifteen best records of the first half went from 68 to 51 of
  100 in the second, and the two halves have nothing to do with each other (0.02 and 0.07). So a past record chooses nobody;
* the highest confidence among the first ten can be named. It is no better than the first two (57 against 59 of 100 since 2024), so it stands
  beside them as a second opinion with a book of its own (`sure`), and brings no gift.

Nothing here buys, sells or changes another rule. docs/duo.json is written before the session and judged after it."""
import numpy as np
import pandas as pd

from . import faults, myfield, referee, think

LOCK = 0.09          # closed this far up: no seller at that price
FAIL = -5.0          # % after costs, at a close
KEEP = 400
XN = 6
BRAKE = {"last": 30, "least": 20, "expect": 0.8, "sd": 10.0, "overlap": 1.5, "z": -2.0}
DEEP = -15.0         # the emergency line, % under the cost at a close


# ---------- the confidence number ----------
def row(place, up10, avg10, bad5, on, cost):
    """What the number is made of. Shares are 0-1, avg10 and cost in %."""
    u = np.clip(np.asarray(up10, float), .02, .98)
    return np.stack([np.asarray(place, float) * 10 - 9.5, np.log(u / (1 - u)), np.asarray(avg10, float) / 5, np.asarray(bad5, float) * 5,
                     np.asarray(on, float), np.asarray(cost, float)], -1)


def fit(X, y, l2=1.0):
    """Plain logistic regression, a small pull to zero on everything but the constant."""
    Z = np.c_[X, np.ones(len(X))]
    w, pull = np.zeros(Z.shape[1]), np.r_[np.full(X.shape[1], l2), 0.0]
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ w))
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pull + 1e-9), Z.T @ (y - p) - pull * w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def chance(w, X):
    return 1 / (1 + np.exp(-(np.asarray(X) @ np.asarray(w[:-1]) + w[-1])))


# ---------- the study, every night with the research run ----------
def _said(p, y):
    q = np.argsort(np.argsort(p, kind="stable"), kind="stable") * 3 // len(p)
    return {"n": len(p), "said": [round(float(p[q == k].mean()), 1) for k in range(3)], "was": [round(float(y[q == k].mean()), 1) for k in range(3)]}


def walk(order, C, A, cost, net, sale, nights, gifts=True, k=2):
    """The page's own bookkeeping over past nights. order[t]: that night's stocks from the first place down, without the locked ones.
    Returns (pairs, gifts): [(night, stock)], [(night, stock, what the failed trade ended with)]."""
    held, due, pair, gift = {}, {}, [], []
    for t in nights:
        held = {s: e for s, e in held.items() if e > t}
        names = order[t]
        for s in names[:k]:
            if s in held:
                continue
            pair.append((t, s))
            e = int(sale[t, s])
            held[s] = e if e > 0 else t + think.LONG + 1
            if e > 0:
                bad = next((d for d in range(t + 1, e) if (C[d, s] / A[t + 1, s] - 1) * 100 - cost[t, s] <= FAIL), e if net[t, s] < 0 else None)
                if bad is not None:
                    due.setdefault(bad, []).append((net[t, s], s))
        lost = due.pop(t, [])
        g = next((s for s in names[2:] if s not in held), None)
        if gifts and lost and g is not None:
            gift.append((t, g, min(lost)[0]))
            held[g] = int(sale[t, g]) if sale[t, g] > 0 else t + think.LONG + 1
    return pair, gift


def study(frames, score, start="2019-01-01", top=10):
    P = think.panels(frames, score.unstack().index)
    pct = think._pct(score, P)
    idx, pc = P["close"].index, pct.to_numpy(float)
    T = len(idx)
    days, years = idx.values.astype("datetime64[D]").astype(np.int64), idx.year.to_numpy()
    seen, sealed = referee.parts(days)
    use = np.asarray(idx >= pd.Timestamp(start)) & (np.arange(T) < T - think.LONG - think.EMBARGO - 1)     # only trades that are over
    parts = {"seen": seen & use, "sealed": sealed & use}
    C, A = P["close"].ffill().to_numpy(float), ((P["high"] + P["low"] + P["close"]) / 3).to_numpy(float)
    v = think.value(P)
    cost = np.where(v > 0, referee.cost_pct(v.to_numpy(float)), np.nan)
    r = (P["high"] + P["low"] + P["close"]) / 3
    r = (r / r.ffill().shift(1) - 1).where((P["volume"] > 0) & (v.shift(1) >= referee.MIN_VALUE))
    mkt = (1 + r.where(r.abs() < 0.3).mean(axis=1).fillna(0)).cumprod().to_numpy(float)
    net, held, sale = think.kept(P, pct)
    on = think.market(P)[1].to_numpy(bool)
    F, Y5, Y10 = think.feats(P, pct), think.outcomes(P, 5).to_numpy(float), think.outcomes(P, 10).to_numpy(float)
    lock = C / np.vstack([C[:1], C[:-1]]) - 1 >= LOCK
    free = np.isfinite(pc) & ~lock & (cost > 0) & np.isfinite(F).all(2)
    order = [[int(s) for s in np.argsort(-np.where(free[t], pc[t], -9), kind="stable")[:int(free[t].sum())][:40]] for t in range(T)]
    out = {"from": str(idx[use][0].date()) if use.any() else None, "to": str(idx[-1].date()), "sealed_from": str(np.datetime64(referee.cut(days), "D")),
           "limit": think.LONG, "fail": FAIL}

    def say(rows):
        o = np.array([(t, net[t, s], net[t, s] - (mkt[sale[t, s]] / mkt[t + 1] - 1) * 100, held[t, s]) for t, s, *_ in rows if np.isfinite(net[t, s])])
        return think._say(o.reshape(-1, 4), days, years)

    def busy(rows, nights):
        """How many are open on a night: the usual and the crowded one (95 of 100 nights are under it)."""
        z = np.zeros(T)
        for t, s, *_ in rows:
            z[t + 1:sale[t, s] if sale[t, s] > 0 else t + think.LONG] += 1
        z = z[nights[min(30, len(nights) - 1):]]
        return [round(float(z.mean())), int(np.percentile(z, 95))]
    out["pair"], out["gift"], out["any"], out["market"], out["deep"], out["open"] = {}, {}, {}, {}, {}, {}
    for p, m in parts.items():
        a, b = walk(order, C, A, cost, net, sale, np.where(m)[0])
        out["pair"][p], g = say(a), say(b)
        v = np.array([(net[t, s], on[t], (C[t + 1:sale[t, s], s].min() / A[t + 1, s] - 1) * 100 - cost[t, s]) for t, s in a if np.isfinite(net[t, s])])
        if out["pair"][p]:
            out["pair"][p].update(p5=round(float(np.percentile(v[:, 0], 5)), 1), worst=round(float(v[:, 0].min()), 1))
            out["market"][p] = {k: {"n": len(z), "net": round(float(z.mean()), 1), "up": round(100 * float((z > 0).mean()))}
                                for k, z in (("on", v[v[:, 1] > 0, 0]), ("off", v[v[:, 1] == 0, 0])) if len(z) >= 30}
            z = v[v[:, 2] <= DEEP, 0]
            out["deep"][p] = {"share": round(100 * len(z) / len(v)), "back": round(100 * float((z > 0).mean())), "end": round(float(z.mean()), 1)} if len(z) >= 10 else None
            out["open"][p] = {"two": busy(a, np.where(m)[0]), "one": busy(walk(order, C, A, cost, net, sale, np.where(m)[0], False, 1)[0], np.where(m)[0])}
        x = np.array([(net[t, s], lost) for t, s, lost in b if np.isfinite(net[t, s]) and lost < 0])
        if g and len(x):
            g.update(covers=round(100 * float((x[:, 0] >= -x[:, 1]).mean())), both=round(100 * float((x[:, 0] < 0).mean())))
        out["gift"][p] = g
        z = net[m][free[m]]
        z = z[np.isfinite(z)]
        out["any"][p] = {"up": round(100 * float((z > 0).mean())), "net": round(float(z.mean()), 1)} if len(z) else None
    # the numbers beside each name, on the first ten of every night, each against the cases that were over by then
    good = (pc >= think.MIN_PCT) & np.isfinite(F).all(2) & np.isfinite(net) & np.isfinite(Y5) & np.isfinite(Y10)
    i, j = np.where(good)
    X, L = F[i, j].astype(np.float32), np.stack([Y5[i, j], Y10[i, j], held[i, j]], 1).astype(np.float32)
    rows = []
    for t in np.where(use)[0]:
        e = int(np.searchsorted(i, t - think.LONG - think.EMBARGO - 1))
        if e < 3 * think.N:
            continue
        for k, s in enumerate(order[t][:top]):
            if np.isfinite(net[t, s]):
                y = L[think.near(X[:e], F[t, s])]
                rows.append((t, k, s, *row(pc[t, s], (y[:, 1] > 0).mean(), y[:, 1].mean(), (y[:, 0] <= -5).mean(), on[t], cost[t, s]), y[:, 2].mean(),
                             net[t, s] > 0, held[t, s]))
    if len(rows) < 600:
        return out
    o = np.array(rows, float)
    who, o = o[:, 2].astype(int), np.delete(o, 2, 1)
    Z, win, t_, two = o[:, 2:2 + XN], o[:, 3 + XN], o[:, 0].astype(int), o[:, 1] < 2
    a = parts["seen"][t_]
    if a.sum() < 300 or not (~a).any():
        return out
    p = 100 * chance(fit(Z[a], win[a]), Z)          # judged with what the first years alone teach ...
    out["w"] = [round(float(x), 5) for x in fit(Z, win)]     # ... and shown with every year there is
    best = [[] for _ in range(T)]
    for n in np.lexsort((o[:, 1], -p)):                       # the surest of each night's first ten, the better place first when equal
        best[t_[n]].append(int(who[n]))
    out["sure"] = {k: say(walk(best, C, A, cost, net, sale, np.where(m)[0], False)[0]) for k, m in parts.items()}
    out["conf"] = {k: _said(p[m & two], 100 * win[m & two]) for k, m in (("seen", a), ("sealed", ~a)) if (m & two).sum() >= 60}
    out["days"] = {k: _said(o[m & two, 2 + XN], o[m & two, 4 + XN]) for k, m in (("seen", a), ("sealed", ~a)) if (m & two).sum() >= 60}
    return out


def runs(old, new, at, keep=12):
    """2.86.0: the study is done again every night and its answer moves with the data (three runs of 28 Dec said +4.2, +3.4 and +3.0% a trade).
    The last different answers are kept beside the newest, so the page tells a range and not one number as if it were fixed."""
    p = ((new or {}).get("pair") or {}).get("sealed")
    out = list((old or {}).get("runs") or [])
    if p:
        r = {"at": at, "net": p["net"], "x": p["x"], "up": p["up"]}
        if not out or any(out[-1][k] != r[k] for k in ("net", "x", "up")):
            out.append(r)
    return out[-keep:]


# ---------- every evening ----------
def ranks_of(d):
    return {s: v[5] for s, v in (d.get("p") or {}).items() if isinstance(v, list) and len(v) > 5 and v[5]}


def _locked(frames, syms):
    out = set()
    for s in syms:
        c = frames[s]["close"].dropna() if s in frames else []
        if len(c) > 1 and float(c.iloc[-1]) / float(c.iloc[-2]) - 1 >= LOCK:
            out.add(s)
    return out


def _cost(f):
    return round(float(referee.cost_pct(float((f["close"] * f["volume"]).fillna(0).iloc[-20:].median()))), 2)


def cards(names, ranks, frames, lib, cuts, w, on, fp=None, beat=None):
    seen, kinds = think.tonight(lib, frames, ranks, names, cuts), faults.tag(frames, names)
    n, by, out = len(ranks), {x["s"]: x for x in fp or []}, []
    for s in names:
        t, f, x = seen.get(s), frames[s], by.get(s) or {}
        c = {"s": s, "px": round(float(f["close"].dropna().iloc[-1]), 4), "rank": ranks[s], "of": n, "cost": _cost(f), "kinds": kinds.get(s, [])}
        if x.get("h5"):
            c["h5"] = {k: myfield._num(x["h5"].get(k)) for k in ("avg", "lo", "hi", "up")}
        if (beat or {}).get(s) is not None:
            c["beat"] = round(beat[s])
        if t:
            h, k = t["h"], t.get("rule")
            c.update(risk=t["risk"], bad=h["5"]["bad"], n=t["n"])
            if w and len(w) == XN + 1:
                c["conf"] = round(100 * float(chance(w, row(1 - (ranks[s] - 1) / n, h["10"]["up"] / 100, h["10"]["avg"], h["5"]["bad"] / 100, on, c["cost"]))))
            if k:
                c.update(days=round(k["held"]), d25=k["h25"], d75=k["h75"], exp=k["avg"])
        out.append(c)
    return out


def _open(st, book="book"):
    return {b["s"]: b for b in st.get(book) or [] if (b.get("f") or {}).get("act") not in ("done", "none")}


def _failed(b, frames, day):
    """The first evening a held trade of ours closed 5% or more under its cost, or the evening it was sold at a loss."""
    f = b.get("f") or {}
    if b["role"] != "two" or b.get("fail") or not f.get("in"):
        return None
    end = f.get("dout") or "9"
    c = frames[b["s"]]["close"].dropna() if b["s"] in frames else pd.Series(dtype=float)
    for d, v in c.items():
        d = str(d.date())
        if f["din"] <= d < end and d <= day and (float(v) / f["in"] - 1) * 100 - f["cost"] <= FAIL:
            return {"d": d, "net": round((float(v) / f["in"] - 1) * 100 - f["cost"], 1), "why": "down"}
    if f["act"] == "done" and f["net"] < 0:
        return {"d": f["dout"], "net": f["net"], "why": "sold"}
    return None


def night(st, day, ranks, frames, fdays, lib, lab, on, fp=None, beat=None, late=False):
    """One evening: look at the open trades again, then the two, then the gift. Safe to call again on the same evening."""
    st["book"] = [b for b in st["book"] if b["d"] != day]                       # nothing of tonight was traded yet
    for b in st["book"]:
        if (b.get("fail") or {}).get("on") == day:
            b.pop("fail")
    myfield.trace([(b["d"], b, think.LONG) for b in st["book"]], [d for d in fdays or [] if d["date"] <= day], frames)
    lost = []
    for b in st["book"]:
        x = _failed(b, frames, day)
        if x:
            b["fail"] = dict(x, on=day)
            lost.append(b)
    names = [s for s in sorted(ranks, key=ranks.get) if s in frames]
    lock = _locked(frames, names[:60]) | {x["s"] for x in fp or [] if x.get("lock") == "up"}
    names = [s for s in names if s not in lock]
    if len(names) < 3:
        return st
    held, two = _open(st), names[:2]
    lost = [b for b in lost if b["fail"]["d"] == day]                           # an old failure found late brings no gift
    if health(st)["k"] == "brake":
        lost = []
    gift = next((s for s in names[2:] if s not in held), None) if lost else None
    C = cards(two + ([gift] if gift else []), ranks, frames, lib, (lab or {}).get("cuts"), (lab or {}).get("w"), on, fp, beat)
    worst = min(lost, key=lambda b: b["fail"]["net"]) if lost else None
    for k, c in enumerate(C):
        if c["s"] in held:
            h = held[c["s"]]
            c["since"], c["f"] = h["d"], h.get("f")
            continue
        b = {"d": day, "s": c["s"], "role": "gift" if k == 2 else "two", "px": c["px"], "conf": c.get("conf"), "days": c.get("days"), "pc": {}, "f": {"act": "wait"}}
        if k == 2:
            b["for"] = c["for"] = worst["s"]
            c["lost"], c["why"] = worst["fail"]["net"], worst["fail"]["why"]
        if late:
            b["late"] = True
        st["book"].append(b)
    st["today"] = {"date": day, "on": bool(on), "two": C[:2], "gift": C[2] if gift else None}
    st["book"] = st["book"][-KEEP:]
    return st


def health(st):
    """Is the method still what the test said it is? Only finished trades count, against the market of the same sessions."""
    F = sorted((b["f"] for b in st["book"] if b["role"] == "two" and (b.get("f") or {}).get("act") == "done"), key=lambda f: f["dout"])
    x = [f["net"] - f["mk"] for f in F[-BRAKE["last"]:]]
    if len(x) < BRAKE["least"]:
        return {"k": "young", "n": len(F), "need": BRAKE["least"]}
    z = (np.mean(x) - BRAKE["expect"]) / (BRAKE["sd"] * (BRAKE["overlap"] / len(x)) ** 0.5)
    return {"k": "brake" if np.mean(x) < 0 and z < BRAKE["z"] else "ok", "n": len(F), "last": len(x), "x": round(float(np.mean(x)), 1)}


def sure(st, day, ranks, frames, lib, lab, on, fp=None, beat=None, late=False):
    """The two of the first ten with the highest confidence, in a book of their own that touches nothing else."""
    book = st["sure"] = [b for b in st.get("sure") or [] if b["d"] != day]
    names = [s for s in sorted(ranks, key=ranks.get) if s in frames]
    lock = _locked(frames, names[:30]) | {x["s"] for x in fp or [] if x.get("lock") == "up"}
    C = [c for c in cards([s for s in names if s not in lock][:10], ranks, frames, lib, (lab or {}).get("cuts"), (lab or {}).get("w"), on, fp, beat) if c.get("conf") is not None]
    C = sorted(C, key=lambda c: (-c["conf"], c["rank"]))[:2]
    held = _open(st, "sure")
    for c in C:
        if c["s"] in held:
            c["since"] = held[c["s"]]["d"]
        else:
            book.append({"d": day, "s": c["s"], "role": "sure", "px": c["px"], "conf": c["conf"], "days": c.get("days"), "pc": {}, "f": {"act": "wait"}, **({"late": True} if late else {})})
    st["sure"] = book[-KEEP:]
    if not late:
        st["today"]["sure"] = C
    return st


def record(st):
    out = {}
    for role in ("two", "gift", "sure"):
        F = [b["f"] for b in (st.get("sure") or [] if role == "sure" else st["book"]) if b["role"] == role and b.get("f")]
        z = {}
        for k, acts in (("done", ("done",)), ("open", ("hold", "sell"))):
            G = [f for f in F if f["act"] in acts]
            z[k] = len(G)
            if G:
                z[k + "_up"] = sum(f["net"] > 0 for f in G)
                z[k + "_net"], z[k + "_mk"] = (round(float(np.mean([f[q] for f in G])), 2) for q in ("net", "mk"))
        out[role] = z
    return out


def seed(st, days, first):
    """The nights before the whole ranking was kept: فيلدي's page still has the first and the second place the forecast booked then (`from_log`)."""
    for d in sorted((d for d in days or [] if d.get("from_log") and d["date"] < first), key=lambda d: d["date"]):
        for r in ("main", "backup"):
            p = d.get(r) or {}
            f = [b for b in st["book"] if b["s"] == p.get("s") and (b.get("_out") or "9") > d["date"]]
            if p.get("s") and not f:
                st["book"].append({"d": d["date"], "s": p["s"], "role": "two", "px": p.get("px"), "conf": None, "days": None, "pc": dict(p.get("pc") or {}),
                                   "f": {"act": "wait"}, "late": True, "_out": (p.get("f") or {}).get("dout")})
    for b in st["book"]:
        b.pop("_out", None)


def update(st, day, frames, fdays, lib, lab, fp=None, preds=None, ready=True, old=None):
    """fdays: the forecast's own log, whose whole ranking is written every evening before the next session. Nights in it that this page does
    not know yet (before it existed, or a night the run missed) are worked out from that log alone, with prices up to that night, and marked."""
    st = st if st and st.get("book") is not None else {"book": []}
    nights = [d for d in fdays or [] if len(ranks_of(d)) >= 20 and str(d["date"]) <= str(day)]
    if not st["book"] and nights:
        seed(st, old, str(nights[0]["date"]))
    last, new = (st.get("today") or {}).get("date") or "", "sure" not in st
    for d in nights:
        n = str(d["date"])
        known = n < last or (n == last and n != day)
        if (known and not new) or (n == day and not ready):
            continue
        F = frames if n == day else {s: f.loc[:n] for s, f in frames.items()}
        F = {s: f for s, f in F.items() if len(f) >= 30}
        beat = {x["s"]: x.get("beat") for x in preds or []} if n == day else None
        on, q = not myfield.falling(F), fp if n == day else None
        if not known:
            night(st, n, ranks_of(d), F, nights, lib, lab, on, q, beat, late=n != day)
        if st.get("today") and (lab or {}).get("w"):
            myfield.trace([(b["d"], b, think.LONG) for b in st.get("sure") or [] if b["d"] < n], [x for x in nights if x["date"] <= n], F)
            sure(st, n, ranks_of(d), F, lib, lab, on, q, beat, late=n != day)
    myfield.trace([(b["d"], b, think.LONG) for b in st["book"] + (st.get("sure") or [])], nights, frames)
    for k in ((st.get("today") or {}).get("two") or []) + [((st.get("today") or {}).get("gift") or {})]:
        if k.get("since"):
            k["f"] = next((b["f"] for b in st["book"] if b["d"] == k["since"] and b["s"] == k["s"]), k.get("f"))
    st["record"], st["health"] = record(st), health(st)
    if lab:
        st["lab"] = {k: v for k, v in lab.items() if k not in ("w", "cuts")}
    return st


# a headline to read before buying. (words, what the page calls it); a halt of a few minutes for a price limit is not one
RED = (("استمرار الشركة", "العمومية هتناقش استمرار الشركة"), ("الاستمرارية", "العمومية هتناقش استمرار الشركة"), ("تناقش استمرارها", "العمومية هتناقش استمرار الشركة"),
       ("تصفية الشركة", "كلام عن تصفية الشركة"), ("شطب", "كلام عن شطب من البورصة"), ("إيقاف التعامل", "إيقاف التعامل على السهم"),
       ("وقف التعامل", "إيقاف التعامل على السهم"), ("إيقاف التداول", "إيقاف التداول على السهم"), ("تخفيض رأس المال", "تخفيض رأس المال"), ("إفلاس", "كلام عن إفلاس"),
       ("خسائر مرحلة", "خسائر مرحلة"), ("الخسائر المرحلة", "خسائر مرحلة"), ("صافي خسائر", "نتايج بخسارة"), ("صافي خسارة", "نتايج بخسارة"), ("يتحول للخسارة", "نتايج بخسارة"),
       ("تتحول للخسارة", "نتايج بخسارة"), ("مخالفات", "كلام عن مخالفات"))
FLAG_DAYS = 45


def red(title):
    from .agency import _norm
    t = _norm(title)
    if any(_norm(w) in t for w in ("دقائق", "دقيقة")):
        return None
    return next((say for w, say in RED if _norm(w) in t), None)


def flag(st, items, now):
    """Keeps the newest such headline of tonight's names and of every name still held. items: the news desk's own list, each {t, s, at, src, u, k}."""
    t = st.get("today") or {}
    want = {c["s"] for c in [*(t.get("two") or []), *(t.get("sure") or []), t.get("gift")] if c} | set(_open(st)) | set(_open(st, "sure"))
    cut = (pd.Timestamp(now) - pd.Timedelta(days=FLAG_DAYS)).strftime("%Y-%m-%d")
    old = {s: f for s, f in (st.get("flags") or {}).items() if s in want and f["at"][:10] >= cut}
    for x in sorted((x for x in items or [] if x.get("s") in want and x.get("t")), key=lambda x: x.get("at") or ""):
        w = red(x["t"])
        if w and (x["s"] not in old or old[x["s"]]["w"] != w and (x.get("at") or "") > old[x["s"]]["at"]) and (x.get("at") or "") >= cut:
            old[x["s"]] = {"w": w, "t": x["t"][:160], "src": x.get("src"), "u": x.get("u"), "at": x["at"], "k": x.get("k")}
    st["flags"] = old
    return st


def alerts(st, bar_date, session, hour, live=True, told=()):
    """In the evening and again in the last hour before the session: what of ours is to be sold, and the gift. A headline to read rings once.
    told: names فيلدي's own ring of this evening already says to sell."""
    t = (st or {}).get("today") or {}
    g, tk = t.get("gift"), lambda s: str(s).replace(".CA", "")
    if t.get("date") != bar_date or not live:
        return []
    out, am = [], 8 <= hour < 10
    if 8 <= hour < 23:
        out += [{"id": f"duo-news:{s}:{f.get('k') or f['at']}", "type": "decision", "symbol": s, "at": 0, "title": f"⚠️ اقرا ده قبل {tk(s)}",
                 "body": f"{f['w']}: {f['t'][:120]} ({f.get('src') or ''}). معلومة مش أمر بيع."[:300]}
                for s, f in (st.get("flags") or {}).items() if f["at"][:10] >= str(bar_date)]
    if session == "open" or (not am and not 15 <= hour < 23):
        return out
    sell = list({b["s"]: b for b in (st.get("sure") or []) + (st.get("book") or []) if (b.get("f") or {}).get("act") == "sell" and (am or b["s"] not in told)}.values())
    if sell:
        n = "، ".join(f"{tk(b['s'])} ({b['f']['net']:+.1f}%)" for b in sell[:4])
        out.append({"id": f"duo-sell:{bar_date}{':am' if am else ''}", "type": "decision", "symbol": sell[0]["s"], "at": 0,
                    "title": "🔔 مقارناتي: بيع الجلسة دي" if am else "🔔 مقارناتي: بيع الجلسة الجاية",
                    "body": f"{n}. خرج من النص الأحسن في التوقع، فوقته خلص لو كنت شاريه. لو مش معاك، تجاهل."[:300]})
    if not g:
        return out
    c = f"، ثقة {g['conf']}%" if g.get("conf") is not None else ""
    body = (f"{tk(g['for'])} {'اتباع على' if g.get('why') == 'sold' else 'نزل'} {g['lost']:+.1f}%. السهم اللي بعده في الترتيب: {tk(g['s'])} بسعر {g['px']:g}{c}. "
            + ("" if t.get("on") else "السوق تحت متوسطه، فده للمتابعة بس. ") + "بنفس المبلغ مش أكتر، ومش مضمون يغطي الخسارة.")
    return out + [{"id": f"duo:{bar_date}{':am' if am else ''}", "type": "decision", "symbol": g["s"], "at": 0,
             "title": "🎁 تعويض: قبل ما الجلسة تفتح" if am else "🎁 تعويض للجلسة الجاية", "body": body[:300]}]
