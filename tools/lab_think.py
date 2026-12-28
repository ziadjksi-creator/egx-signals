"""2.74.0 lab: can فيلدي choose better by thinking longer? Written down before it was run, 28 Dec 2026.

Price: bought at the average (H+L+C)/3 of the session after the pick, sold at the average h sessions later, Thndr's fee on 5,000 EGP and the
spread by liquidity (engine/referee.py). "x" = over the tradeable market of the same sessions. Scores are walk-forward: a year's model saw only
the years before it. Chosen on 2019-2023, then 2024 to 14 Dec 2026 opened once.

Round 1, nine ways to choose, 5 sessions, x on 2019-2023: today's rule -0.03, first among tradeable -0.01, the fair-price model's first -0.28,
a committee of three -0.49, without stocks that ran -0.77, the best of its thousand most alike cases -0.43, a second model trained on the best
names -0.54, and the last two allowed to say "nobody tonight": one pick in five years, and -0.09. Nothing beat today's rule.
Round 2, about 60 tables on 2019-2023 found one strong pattern: names within 10% of their year high (+1.42% in 10 sessions, 5 of 5 years).
Opened once: -0.12% after 2024, against +1.14% for today's rule. Rejected.
Round 3, when to leave: kept in engine/think.py (`leave`, `study`), run again every night by research_run.py.
Round 4, the lowest risk of the first 2, 3 or 5, or skipping a pick whose risk is high: 0.81-0.95 and 0.56-0.65 against 1.00. Rejected.
Not buying above +3%: 0.26 against 0.85 before 2024, 0.80 against 1.10 after. Rejected.

Round 5 (2.75.0), one word on the card (taken off again in 2.76.0, the owner asked for the old card back): go = market over its 50-session average, risk not high, the like cases made money on average;
care = market up but one of the two missing; wait = market down. Written down, then 2024-2026 opened once. Net a trade / lost 5%+ of 100, main and
backup together: before 2024 go 2.8 / 16, care 2.1 / 22, wait 1.1 / 24; after go 3.6 / 16, care 1.8 / 20 (122 trades only), wait 1.8 / 25.
So `go` earned its place; care and wait differ only in the big losses. It chose nothing.

Rounds 9 and 10 (2.77.0), any stock instead of the two picks; rules written down on the seen part, 2024-2026 opened once. 15,000 random (night, stock) a
part: words low / mid / high said 17 / 24 / 30 lost 5%+ in a week; was 16 / 23 / 27 before 2024 and 15 / 20 / 31 after. A stock in the last 30% of the
forecast is never called low (said 19, was 25). Ranking stocks within a night, strong third minus weak third, net over 10 sessions: the forecast's place
1.22 (t 3.6) before and 1.46 (t 4.9) after, the thousand's average 0.61 (t 2.4) and 1.59 (t 6.7). So the place names the third and the thousand the risk.
The strong third itself made only about +0.5% after costs. think.study_ask repeats it every night.

The numbers above are from the first run, on stocks that traded every day of the month; this script counts the thin ones too, so its own
differ a little and say the same.
Run: python tools/lab_think.py frames.pkl scores.pkl   (frames: {sym: ohlcv}; scores: a column a model, index date, sym; h5 needed)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import referee, think  # noqa: E402


def main(frames_path, scores_path):
    with open(frames_path, "rb") as f:
        frames = pickle.load(f)
    sc = pd.read_pickle(scores_path)
    h5 = sc["s_h5" if "s_h5" in sc else "h5"].dropna()
    P = think.panels(frames, h5.unstack().index)
    idx, pct = P["close"].index, think._pct(h5, P)
    days, years = idx.values.astype("datetime64[D]").astype(np.int64), idx.year.to_numpy()
    seen, sealed = referee.parts(days)
    late = np.asarray(idx >= pd.Timestamp("2019-01-01"))
    a = (P["high"] + P["low"] + P["close"]) / 3
    val = think.value(P)
    r = (a / a.ffill().shift(1) - 1).where((P["volume"] > 0) & (val.shift(1) >= referee.MIN_VALUE))
    mkt = (1 + r.where(r.abs() < 0.3).mean(axis=1).fillna(0)).cumprod().to_numpy(float)
    C = P["close"]
    trade = (val >= referee.MIN_VALUE) & (C / C.ffill().shift(1) - 1 < 0.09)
    high = C / P["high"].rolling(250, min_periods=100).max()
    ran = C / C.shift(5) - 1

    def first(mask):
        z = pct.where(mask).to_numpy(float)
        z = np.where(np.isnan(z), -1, z)
        return np.where(z.max(1) >= 0, z.argmax(1), -1)
    ways = {"today's rule": think.picks(P, h5)[0], "first among tradeable": first(trade), "without the ones that ran": first(trade & ~(ran > 0.10)),
            "near the year high": first(trade & (high >= 0.90) & (pct >= 0.80))}
    for name, J in ways.items():
        for mode in (5, 10, 15, "review"):
            row = {p: think._say(think._walk(P, J, pct, mode, np.where(m & late)[0], mkt), days, years) for p, m in (("seen", seen), ("sealed", sealed))}
            print(f"{name:28s} {mode!s:7s}", {p: (x and {k: x[k] for k in ("n", "x", "t", "bad", "yrs", "of")}) for p, x in row.items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
