"""Trade guardian: what happened, in the backtest, to trades that were in the same state as yours.

For every system trade (from the research backtest) and every session it was still open, record the state at
that close (session number, unrealised return, best return so far) and how the trade finally ended. The page
looks up your open trade's state and shows the outcome of similar trades, so "sell now?" is answered with
data. What it compares (2.69.1) is each trade with itself: how much further it moved from that close to its own exit,
one number per trade, with its t. Before, the page set the group's final result, after fees, against YOUR return today,
before them: a trade at the bad edge of its group looked worth holding, and one far above it looked worth selling, with
nothing behind either. Only states the backtest saw at least MIN_N times are shown.
"""
import numpy as np

MIN_N = 25
DAY_B = [(1, 2, "يوم 1-2"), (3, 5, "يوم 3-5"), (6, 10, "يوم 6-10")]
RET_B = [(-99, -4, "خسران أكتر من 4%"), (-4, -2, "خسران 2-4%"), (-2, 0, "خسران لحد 2%"),
         (0, 2, "كسبان لحد 2%"), (2, 4, "كسبان 2-4%"), (4, 99, "كسبان أكتر من 4%")]


def _bucket(v, B):
    for i, (a, b, _) in enumerate(B):
        if a <= v < b or (i == len(B) - 1 and v >= a):
            return i
    return None


def path_table(stocks, trade_list):
    """stocks: list of prepared stock dicts (knowledge.prepare). trade_list: system trade_list rows with
    s (symbol), d (signal date), x (exit date), r (net %), g (gross %), k (stop %), t (target %)."""
    by = {st["sym"]: st for st in stocks}
    cells = {}
    giveback = []
    for n_tr, tr in enumerate(trade_list):
        st = by.get(tr.get("s"))
        if st is None or not tr.get("x"):
            continue
        dates = st["dates"]
        try:
            i = int(dates.get_loc(np.datetime64(tr["d"])))
            j = int(dates.get_loc(np.datetime64(tr["x"])))
        except KeyError:
            continue
        if i + 1 >= len(dates) or j <= i:
            continue
        entry = st["open"][i + 1]
        if not entry > 0:
            continue
        stop_hit = tr["g"] < 0 and abs(tr["g"]) >= 0.9 * tr["k"]
        tgt_hit = tr["g"] > 0 and tr["g"] >= 0.9 * tr["t"]
        peak = -99.0
        for k in range(i + 1, j):           # closes while the trade was still open (exit day excluded)
            now = (st["close"][k] / entry - 1) * 100
            peak = max(peak, (st["high"][k] / entry - 1) * 100)
            day = k - i
            db, rb = _bucket(day, DAY_B), _bucket(now, RET_B)
            if db is None or rb is None:
                continue
            cells.setdefault((db, rb), []).append((tr["r"], stop_hit, tgt_hit, now, tr["g"] - now, n_tr))
            if peak >= 3 and now <= peak / 2:
                giveback.append((tr["r"], stop_hit, tgt_hit, now))
    rows = []
    for (db, rb), v in sorted(cells.items()):
        if len(v) < MIN_N:
            continue
        r = np.array([x[0] for x in v])
        own = {}
        for x in v:
            own.setdefault(x[5], []).append(x[4])
        m = np.array([np.mean(a) for a in own.values()])            # a trade seen on three closes is one trade
        sd = float(m.std(ddof=1)) if len(m) > 1 else 0.0
        rows.append({"day": DAY_B[db][2], "d0": DAY_B[db][0], "d1": DAY_B[db][1], "state": RET_B[rb][2],
                     "r0": RET_B[rb][0], "r1": RET_B[rb][1], "n": len(v),
                     "final_avg_pct": round(float(r.mean()), 2), "final_win_pct": round(float((r > 0).mean() * 100), 1),
                     "stop_pct": round(float(np.mean([x[1] for x in v]) * 100), 1),
                     "target_pct": round(float(np.mean([x[2] for x in v]) * 100), 1),
                     "now_avg_pct": round(float(np.mean([x[3] for x in v])), 2),
                     "trades": len(m), "more_pct": round(float(m.mean()), 2),
                     "more_t": round(float(m.mean() / (sd / len(m) ** 0.5)), 2) if sd > 0 else None})
    gb = None
    if len(giveback) >= MIN_N:
        r = np.array([x[0] for x in giveback])
        gb = {"n": len(giveback), "final_avg_pct": round(float(r.mean()), 2), "final_win_pct": round(float((r > 0).mean() * 100), 1),
              "stop_pct": round(float(np.mean([x[1] for x in giveback]) * 100), 1),
              "now_avg_pct": round(float(np.mean([x[3] for x in giveback])), 2)}
    return {"rows": rows, "giveback": gb, "min_n": MIN_N, "trades": len(trade_list)}
