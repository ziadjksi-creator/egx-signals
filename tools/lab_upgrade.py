"""2.67.0 study (25 Dec 2026): can the forecast book be made better with the data it has? Nine ideas, one change each. None passed.

Bar, written first: over 60 paired draws (a quarter of the names unavailable, the ranking slightly blurred, 0.2% a side) a challenger must
earn more than the base in 45, fall no more than 2 points deeper, and lead in 5 of 8 years. Median yearly return, 2019-2026, 5,000 EGP:
  base 26.8 | 9 seeds 26.0 | + the 10-session model 27.3 | a +-1% band on the market rule 24.2 | two sectors 27.1
  + ridge 16.6 | the 18 strongest measures 19.5 | both 19.5            (the last three from the talk with Gemini)
  limit order at last night's close 34.5, 1% under it 37.0 when filled at the session's average: that is not how a limit fills.
  At the limit itself, traded through by 0.3%: 20.7 and 22.4. The ones that came down earned 0.3% in the next 5 sessions, the missed 3.6%.
So the model stays as it is and the live paper test decides. This script repeats the parts that need no second model: band, sectors, limits."""
import json
import os

import numpy as np
import pandas as pd

import lab_real as lr
from lab_common import ROOT, frames, save
from engine import book, corp, nextday

DRAWS = 60


def play(D, R, on=None, lim=None, sec=None, slip=0.002, k=book.K, cap=5000.0):
    """engine/book.py's rules in plain Python; lim: a resting buy limit against last night's close; sec: one stock per sector."""
    P, C, V, PC, T, L = (D[x] for x in ("P", "C", "V", "PC", "T", "L"))
    on = D["ON"] if on is None else on
    cash, pos, eq = cap, [], np.full(len(C), cap)
    for d in range(1, len(C)):
        for p in list(pos):
            s, held, r = p["s"], d - p["d"], R[d - 1, p["s"]]
            if (held >= book.HMAX or (held >= book.HMIN and r == r and r < book.OUT) or not on[d - 1]) and V[d, s] > 0 and P[d, s] > 0 \
                    and not P[d, s] <= PC[d, s] * (1 - 0.95 * T[d, s]):
                v = P[d, s] * (1 - slip) * p["n"]
                cash += v - lr._cost_py(v)
                pos.remove(p)
        val = cash + sum(p["px"] * p["n"] for p in pos)
        if on[d - 1] and len(pos) < k:
            for s in np.argsort(-np.where(np.isnan(R[d - 1]), -1.0, R[d - 1])):
                if len(pos) >= k or not R[d - 1, s] >= book.TOP:
                    break
                if any(p["s"] == s or (sec is not None and sec[p["s"]] == sec[s]) for p in pos) or not (V[d, s] > 0 and P[d, s] > 0 and PC[d, s] > 0) \
                        or not C[d, s] == C[d, s] or P[d, s] / PC[d, s] - 1 >= min(book.GAP, 0.9 * T[d, s]):
                    continue
                px = P[d, s] * (1 + slip)
                if lim is not None:
                    if not L[d, s] < PC[d, s] * (1 + lim) * 0.997:
                        continue
                    px = PC[d, s] * (1 + lim) * (1 + slip / 2)
                n = min(val / k, cash) // px
                while n > 0 and n * px + lr._cost_py(n * px) > cash:
                    n -= 1
                if n <= 0 or n * px < book.MIN_ORDER:
                    continue
                cash -= n * px + lr._cost_py(n * px)
                pos.append({"s": s, "n": n, "d": d, "px": px})
        for p in pos:
            if V[d, p["s"]] > 0 and C[d, p["s"]] > 0:
                p["px"] = C[d, p["s"]]
        eq[d] = cash + sum(p["px"] * p["n"] for p in pos)
    return eq


def main():
    fr, notes = frames(fresh=False)
    fr = {s: corp.adjust(f[~f.index.duplicated()])[0] for s, f in fr.items()}
    D = lr.panels(fr, lr.scores(fr))
    C = nextday._panel(fr, "close")
    raw = C.reindex(D["ix"]).to_numpy()
    D["L"] = nextday._panel(fr, "low").reindex(D["ix"]).to_numpy() * (D["C"] / raw)          # the same split scaling as the closes
    prof = json.load(open(os.path.join(ROOT, "docs", "universe.json"), encoding="utf-8"))["profiles"]
    sec = [(prof.get(c) or {}).get("sector") or c for c in C.columns]
    band, s = np.zeros(len(D["ix"]), bool), False
    for i, x in enumerate(D["REL"]):
        s = (x > -.01 if s else x > .01) if x == x else s
        band[i] = s
    ways = {"base": {}, "band": {"on": band}, "sector": {"sec": sec}, "limit": {"lim": 0.0}, "limit-1%": {"lim": -0.01}}
    rng, yrs, got = np.random.default_rng(3), (D["ix"][-1] - D["ix"][0]).days / 365.25, {k: [] for k in ways}
    for i in range(DRAWS):
        Q = pd.DataFrame(D["R"] + rng.normal(0, .05, D["R"].shape)).rank(axis=1, pct=True).to_numpy(copy=True)
        Q[:, rng.random(Q.shape[1]) < .25] = np.nan
        for k, kw in ways.items():
            e = pd.Series(play(D, Q, **kw), index=D["ix"])
            y = e.groupby(e.index.year).last()
            got[k].append([((e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1) * 100, float((e / e.cummax() - 1).min() * 100)] + ((y / y.shift(1).fillna(e.iloc[0]) - 1) * 100).loc[2019:].tolist())
        print(i, {k: round(v[-1][0], 1) for k, v in got.items()}, flush=True)
    B, out = np.array(got["base"]), {"notes": notes}
    for k, v in got.items():
        v = np.array(v)
        m = np.median(v, axis=0)
        out[k] = {"median": round(m[0], 1), "fall": round(m[1], 1), "better_pairs": int((v[:, 0] > B[:, 0]).sum()), "years_ahead": int((m[2:] > np.median(B, axis=0)[2:]).sum())}
        print(k, out[k])
    save("upgrade.json", out)


if __name__ == "__main__":
    main()
