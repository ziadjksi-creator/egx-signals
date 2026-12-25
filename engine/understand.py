"""Understanding an idea: when it works, how strongly, and how fast, measured on every stock's history.

Three questions a good analyst asks after an idea survives the tests, answered with numbers only (no model):
  1. Market: does it work when the market is rising, falling, or both?  The market is "rising" on a day when at
     least half the stocks close above their 200-day average (the same breadth the app shows).
  2. Strength: is a stronger signal followed by a bigger move (a real effect usually is), or the opposite?
  3. Timing: how many days until the effect shows, and where is it strongest per day held?

Used by the team: Shadia explains the idea in the room, the paper ideas book can skip an idea on days the
market is in the state where it never worked (only once his level unlocks it), and anything odd becomes a
question for Shady to study. It never touches the trading rules, the account or money.
"""
import numpy as np
import pandas as pd

from . import shadia

HORIZONS = (1, 3, 5, 10)
MIN_N = 60          # cases needed in a market state before it counts
ONLY_T = 2.0        # "works only when rising": t >= 2 there, and no gain (<= 0) in the other state
REFRESH_DAYS = 45   # an understanding older than this is redone (new history)
DOSE_MIN_GAP, DOSE_REL_GAP = 0.10, 0.30   # strong vs weak half must differ by 0.10 points and 30% of the edge to count


def breadth(dfs, min_len=260):
    """Share of stocks above their 200-day average, per date (NaN where no stock has 200 days)."""
    cols = {}
    for s, d in (dfs or {}).items():
        if len(d) < min_len:
            continue
        x = shadia._feat(d)["dist_ma200"]
        cols[s] = pd.Series(np.where(np.isfinite(x), (x > 0).astype(float), np.nan), index=d.index)
    if not cols:
        return None
    return pd.DataFrame(cols).mean(axis=1)


def market_now(dfs, min_len=260):
    """Today's market state from the latest bar of each stock: {'breadth': %, 'up': bool} or None."""
    v = []
    for d in (dfs or {}).values():
        if len(d) < min_len:
            continue
        x = shadia._feat(d)["dist_ma200"][-1]
        if np.isfinite(x):
            v.append(x > 0)
    if len(v) < 5:
        return None
    b = float(np.mean(v))
    return {"breadth": round(100 * b, 1), "up": b >= 0.5, "ar": "طالع" if b >= 0.5 else "نازل"}


def _strength(F, w):
    """How far beyond the threshold the first condition is, in its own units (bigger = stronger signal)."""
    x = F[w["f"]]
    return (x - w["v"]) if w["op"] == ">" else (w["v"] - x)


def understand(idea, dfs, min_len=260):
    """Profile of an idea over every stock. None when there is too little history to say anything."""
    B = breadth(dfs, min_len)
    if B is None:
        return None
    from . import referee      # 2.70.0: the edge over the market at a price a buyer can get, each day once
    referee.use(dfs)
    h = int(idea.get("horizon", 5))
    R = {k: [] for k in HORIZONS + ((h,) if h not in HORIZONS else ())}
    hit_all, up_all, str_all, r_h, day_all = [], [], [], [], []
    for _s, d in dfs.items():
        if len(d) < min_len:
            continue
        F = shadia._feat(d)
        c = d["close"].to_numpy(float)
        m = np.ones(len(c), bool)
        for w in idea["when"]:
            x = F[w["f"]]
            with np.errstate(invalid="ignore"):
                m &= (x < w["v"]) if w["op"] == "<" else (x > w["v"])
        for k in R:
            f = referee.ret(d, k)
            ok = np.isfinite(f)
            R[k].append((f[ok], m[ok], referee.day(d)[ok]))
        f = referee.ret(d, h)
        ok = np.isfinite(f)
        day_all.append(referee.day(d)[ok])
        b = B.reindex(d.index).to_numpy(float)
        r_h.append(f[ok])
        hit_all.append(m[ok])
        up_all.append(np.where(np.isfinite(b[ok]), b[ok] >= 0.5, False))
        str_all.append(_strength(F, idea["when"][0])[ok])
    if not r_h:
        return None
    r, hit, up, sg, day = (np.concatenate(x) for x in (r_h, hit_all, up_all, str_all, day_all))
    full = shadia._diff(r, hit, None, day, h)
    if not full or full["n"] < MIN_N:
        return None
    out = {"n": full["n"], "horizon": h}
    # 1. market state
    du, dd = shadia._diff(r, hit, up, day, h), shadia._diff(r, hit, ~up, day, h)
    out["market"] = {"up": _num(du), "down": _num(dd)}
    only = None
    if du and dd and du["n"] >= MIN_N and dd["n"] >= MIN_N:
        if du["t"] >= ONLY_T and dd["diff"] <= 0:
            only = "up"
        elif dd["t"] >= ONLY_T and du["diff"] <= 0:
            only = "down"
    out["only"] = only
    # 2. strength: the stronger half of the signal days vs the weaker half
    s_hit = sg[hit]
    dose = None
    if np.isfinite(s_hit).sum() >= MIN_N:
        med = float(np.nanmedian(s_hit))
        strong = hit & (sg > med)
        weak = hit & (sg <= med)
        ds, dw = shadia._diff(r, strong, None, day, h), shadia._diff(r, weak, None, day, h)
        if ds and dw and ds["n"] >= 20 and dw["n"] >= 20:
            gap = ds["diff"] - dw["diff"]
            clear = abs(gap) >= max(DOSE_MIN_GAP, DOSE_REL_GAP * abs(full["diff"]))   # a small gap is noise, not a finding
            dose = {"strong": _num(ds), "weak": _num(dw), "cut": round(med, 2), "f": idea["when"][0]["f"],
                    "rises": bool(clear and gap > 0 and ds["diff"] > 0), "odd": bool(clear and gap < 0 and dw["diff"] > 0),
                    "clear": bool(clear)}
    out["dose"] = dose
    # 3. timing: the effect per horizon, and where it is strongest per day held
    tm = []
    for k in sorted(R):
        a = shadia._diff(*(np.concatenate([x[i] for x in R[k]]) for i in (0, 1)), None, np.concatenate([x[2] for x in R[k]]), k)
        if a:
            tm.append({"h": k, "diff": round(a["diff"], 2), "t": round(a["t"], 2), "per_day": round(a["diff"] / k, 3)})
    out["timing"] = tm
    pos = [x for x in tm if x["diff"] > 0 and x["t"] >= 2]
    out["best_h"] = max(pos, key=lambda x: x["per_day"])["h"] if pos else None
    out["first_h"] = min(x["h"] for x in pos) if pos else None
    out["ar"] = sentences(out)
    return out


def _num(d):
    return {"n": d["n"], "diff": round(d["diff"], 2), "t": round(d["t"], 2)} if d else None


def sentences(u):
    """The profile in plain Egyptian Arabic, one sentence per question, every number from the profile."""
    s = []
    up, dn = (u.get("market") or {}).get("up"), (u.get("market") or {}).get("down")
    up, dn = (x if x and x["n"] >= MIN_N else None for x in (up, dn))   # a state with few cases says nothing
    if up and dn:
        if u.get("only") == "up":
            s.append(f"بتشتغل لما السوق طالع بس ({up['diff']:+.2f}% على {up['n']} حالة)، ولما نازل مفيش فايدة ({dn['diff']:+.2f}%)")
        elif u.get("only") == "down":
            s.append(f"بتشتغل لما السوق نازل بس ({dn['diff']:+.2f}% على {dn['n']} حالة)، ولما طالع مفيش فايدة ({up['diff']:+.2f}%)")
        else:
            s.append(f"في السوق الطالع {up['diff']:+.2f}% ({up['n']} حالة) وفي النازل {dn['diff']:+.2f}% ({dn['n']} حالة)")
    elif up or dn:
        x = up or dn
        s.append(f"أغلب حالاتها كانت والسوق {'طالع' if up else 'نازل'} ({x['n']} حالة)، فمش عارفين نحكم على النوع التاني")
    d = u.get("dose")
    if d and d.get("rises"):
        s.append(f"كل ما الإشارة أقوى الأثر أكبر ({d['strong']['diff']:+.2f}% مقابل {d['weak']['diff']:+.2f}%)، وده علامة إن الأثر حقيقي")
    elif d and d.get("odd"):
        s.append(f"الغريب إن الإشارة الأضعف أحسن ({d['weak']['diff']:+.2f}% مقابل {d['strong']['diff']:+.2f}% للأقوى): ممكن الرقم مش في مكانه")
    elif d and not d.get("clear"):
        s.append(f"قوة الإشارة مش فارقة كتير ({d['strong']['diff']:+.2f}% للأقوى و{d['weak']['diff']:+.2f}% للأضعف)")
    if u.get("first_h"):
        s.append(f"أثرها بيبان من بعد {u['first_h']} يوم، وأقوى أثر لكل يوم مسك عند {u['best_h']} يوم")
    elif u.get("timing"):
        s.append("مفيش مدة إمساك أثرها واضح إحصائيًا لوحدها")
    return s
