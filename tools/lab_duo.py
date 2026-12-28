"""2.83.0 lab: «مقارناتي», which two, how sure, how long, and is «تعويض» worth its name? Each round was written down before its result, 28 Dec 2026.

Price as in tools/lab_think.py. Chosen on 2019-2023; what was chosen was then opened once on 2024 to 14 Dec 2026. The judge u = the mean over the
market less half the mean loss. "booked" = the way a page trades: a name that is still held is not bought again.

Which two (seen part, u, every night counted): the forecast's first two -0.61, with the thousand's average -1.02, that without high risk -1.09, only
cheap to trade -2.01, only when every ruler agrees -1.87, four rulers together -0.76, the second name from another sector -0.59 against -0.42 on the
same years, a second model learning the exit rule's own outcome -0.43 against -0.42. Always two new names -1.38. Names that stayed at the top 2, 3,
5, 8 or 10 nights, booked: -1.20, -1.19, -0.89, -0.70, -0.38 against -1.29, so the ten-night one was opened: +0.35% over the market after 2024
against +1.18% for the plain first two. Rejected. Thirteen ways tried, the plain one stays.
When to leave (booked, 14 pairs of limit and place): the longer the limit, the better, 10 to 40 sessions, and leaving under the half beat leaving
under the top 30%. 40 opened beside 15, whole trades only: +4.1% against +2.9% a trade after costs, +1.9 against +1.3 over the market, 59 against
55 of 100 won, about the same share lost 5% (20 and 19), more lost 10% (7 and 5), 14 sessions against 10. A name kept on after its 15th session made
2.5% more over the market in both parts (t 3.6 and 2.7), in 8 of 8 years. Taken: think.LONG.
How sure: a logistic on six numbers. Right on average on the sealed part, no use for telling the two apart (engine/duo.py). The raw share of the
thousand said 7 too few. How long: the thousand's average, thirds in the right order in both parts.
«تعويض»: an ordinary pick. It covered the loss before it in 28 of 100 and lost as well in 49, so the page says that and never "win it back".

Round S (2.85.0), the way out, 40 sessions, seen part: no stop +2.0% a trade, 9.9 of 100 lost 10%+, worst -39%. A stop seen at a close and sold in the
next session, 7 / 10 / 15 / 20% under the cost: +1.3 / +1.4 / +1.8 / +1.9%, 11.5 / 14.3 / 12.0 / 10.6 of 100, worst -30 to -34%. 10 / 15% under the best
close: +1.6 / +1.8%, 12.7 / 11.5. Sold when the market falls under its average: +0.9%, nothing over the market. None ships. After 2024 none +4.1%,
10%: +3.6%, 15%: +4.0%. Bought only while the market is over its average: +2.9 against +2.0 before, +4.4 against +4.1 after. Kept, as it was.

duo.study repeats the numbers of the page every night; this script repeats the choices.
Run: python tools/lab_duo.py frames.pkl scores.pkl
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import duo, referee, think  # noqa: E402


def main(frames_path, scores_path):
    with open(frames_path, "rb") as f:
        frames = pickle.load(f)
    sc = pd.read_pickle(scores_path)
    h5 = sc["s_h5" if "s_h5" in sc else "h5"].dropna()
    P = think.panels(frames, h5.unstack().index)
    idx, pct = P["close"].index, think._pct(h5, P)
    T, days, years = len(idx), idx.values.astype("datetime64[D]").astype(np.int64), idx.year.to_numpy()
    seen, sealed = referee.parts(days)
    use = np.asarray(idx >= pd.Timestamp("2019-01-01")) & (np.arange(T) < T - 46)
    C, A = P["close"].ffill().to_numpy(float), ((P["high"] + P["low"] + P["close"]) / 3).to_numpy(float)
    v = think.value(P)
    cost = np.where(v > 0, referee.cost_pct(v.to_numpy(float)), np.nan)
    a = (P["high"] + P["low"] + P["close"]) / 3
    r = (a / a.ffill().shift(1) - 1).where((P["volume"] > 0) & (v.shift(1) >= referee.MIN_VALUE))
    mkt = (1 + r.where(r.abs() < 0.3).mean(axis=1).fillna(0)).cumprod().to_numpy(float)
    pc = pct.to_numpy(float)
    free = np.isfinite(pc) & (C / np.vstack([C[:1], C[:-1]]) - 1 < duo.LOCK) & (cost > 0)

    def order(z):
        z = np.where(free & np.isfinite(z), z, -9)
        return [[int(s) for s in np.argsort(-z[t], kind="stable")[:20] if z[t, s] > -9] for t in range(T)]

    def show(name, names, most, stop=None):
        net, held, sale = think.kept(P, pct, most)
        for t in range(T if stop else 0):      # a stop: the first close that far under the cost, sold at the next session's average
            for s in names[t][:2]:
                e = sale[t, s]
                d = next((d for d in range(t + 2, e - 1) if (C[d, s] / A[t + 1, s] - 1) * 100 - cost[t, s] <= -stop), None) if e > 0 else None
                x = next((x for x in range(d + 1, e) if A[x, s] > 0), None) if d else None
                if x:
                    net[t, s], held[t, s], sale[t, s] = (A[x, s] / A[t + 1, s] - 1) * 100 - cost[t, s], x - t - 1, x
        for p, m in (("2019-2023", seen & use), ("2024-2026", sealed & use)):
            rows, _ = duo.walk(names, C, A, cost, net, sale, np.where(m)[0], gifts=False)
            o = np.array([(t, net[t, s], net[t, s] - (mkt[sale[t, s]] / mkt[t + 1] - 1) * 100, held[t, s]) for t, s in rows if np.isfinite(net[t, s])])
            u = o[:, 2].mean() - 0.5 * np.maximum(-o[:, 1], 0).mean()
            print(f"{name:34s} {p}  u {u:+.2f}  {think._say(o, days, years)}")

    plain = order(pc)
    for k in (1, 2, 3, 5, 8, 10):
        show(f"mean place of {k} nights, 15 at most", order(pct.rolling(k, min_periods=k).mean().to_numpy(float)) if k > 1 else plain, 15)
    for most in (10, 12, 15, 20, 25, 30, 40):
        show(f"first two, {most} at most", plain, most)
    for stop in (7, 10, 15, 20):
        show(f"first two, 40 at most, stop {stop}%", plain, 40, stop)


if __name__ == "__main__":
    main(*sys.argv[1:3])
