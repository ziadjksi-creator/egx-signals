"""Champion vs challenger: does the 2.0 forecast (5 sessions) help the swing system's entries? Walk-forward from
2019, capital 5000, 2 slots, the same yearly pattern books as the live system. Every forecast number used is out of
sample (the forecast's own walk-forward by year). Variants: drop candidates in the bottom 30% / 50% of that
night's forecast ranking, and rank candidates by the forecast. Nothing is adopted unless it beats the current
system year by year; the result goes to the page as information."""
import time
from collections import defaultdict

import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, knowledge, nextday
import research_run as rr

t0 = time.time()
fr, notes = frames(fresh=False)
stocks = []
for s, df in fr.items():
    try:
        stocks.append(knowledge.prepare(s, df))
    except Exception:  # noqa: BLE001
        pass
bad = {st["sym"] for st in stocks if int(knowledge.jump_mask(st["open"], st["close"]).sum()) >= knowledge.BAD_JUMPS}
stocks = [st for st in stocks if st["sym"] not in bad]
mkt = knowledge.market(stocks)
kb = knowledge.build_kb(stocks, mkt)
ykbs = rr.year_kbs(stocks, mkt, kb)
print("prep", len(stocks), round(time.time() - t0), flush=True)

fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
keep = {}
X = nextday.features({s: f for s, f in fr.items() if len(f) >= 120})
forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep)
P = keep[(5, "gbm")]["pct"]
pmap = {(dt, s): p for (dt, s), p in zip(P.index, P.values)}
print("oos forecast", len(P), round(time.time() - t0), flush=True)


def filt(C, mode):
    out = defaultdict(list)
    for dt, L in C["cands"].items():
        for sc, si, i in L:
            p = pmap.get((pd.Timestamp(dt), stocks[si]["sym"]))
            if mode.startswith("drop"):
                if p is not None and p < int(mode[4:]) / 100:
                    continue
                out[dt].append((sc, si, i))
            elif mode == "rank":
                out[dt].append(((p if p is not None else 0.5) * 100 + sc * 1e-3, si, i))
    C2 = dict(C)
    C2["cands"] = out
    return C2


def wf(mode, cap=5000, slots=2):
    rows = []
    for y, kby, end in ykbs:
        if y < 2019:
            continue
        C = knowledge._candidates(stocks, kby, True, end=end)
        if mode != "base":
            C = filt(C, mode)
        r = rr._real(stocks, mkt, kby, C, cap, slots, n_random=20)
        rows.append({"year": y, "trades": r.get("trades", 0), "avg": r.get("avg_ret_pct"), "acct": r.get("total_return_pct"),
                     "dd": r.get("max_drawdown_pct"), "idx": r.get("index_buy_hold_pct"), "partial": bool(end > mkt["ew"].index[-1])})
    return rows


res = {"notes": notes, "fee_rt_pct": fee, "modes": {}}
for mode in ("base", "drop30", "drop50", "rank"):
    rows = wf(mode)
    summ = rr.wf_summary([{"account_pct": r["acct"], "partial": r["partial"], "trades": r["trades"]} for r in rows])
    res["modes"][mode] = {"years": rows, "summary": summ}
    print(mode, summ, flush=True)
    for r in rows:
        print("  ", r, flush=True)
res["secs"] = round(time.time() - t0)
save("forecast_filter_test.json", res)
print("done", res["secs"])
