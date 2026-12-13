"""One-off walk-forward test (2019 on, capital 5000, 2 slots): does the next-day model help the swing system's entries?
Variants: drop candidates in the bottom 30% of the day's next-day ranking; rank candidates by it; and the same drop
with a 5-day target (H=5). Usage: H=1|5 MODES=base,drop30,rank,liq50,liq70 python tools/nextday_filter_study.py prices.csv.gz
Result on 2026-12-13 (prices to 2026-12-10): none beat the current system, so nothing was adopted
(docs/nextday_filter_test.json)."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from collections import defaultdict
from engine import knowledge, nextday
import research_run as rr

t0 = time.time()
d = pd.read_csv(sys.argv[1], index_col=0, parse_dates=True)
frames = {s: g.drop(columns="sym") for s, g in d.groupby("sym")}
stocks = []
for s, df in frames.items():
    try: stocks.append(knowledge.prepare(s, df))
    except Exception: pass
bad = {st["sym"] for st in stocks if int(knowledge.jump_mask(st["open"], st["close"]).sum()) >= knowledge.BAD_JUMPS}
stocks = [st for st in stocks if st["sym"] not in bad]
mkt = knowledge.market(stocks); kb = knowledge.build_kb(stocks, mkt)
ykbs = rr.year_kbs(stocks, mkt, kb)
print("prep", len(stocks), round(time.time()-t0), flush=True)

# out-of-sample next-day P(beat) for every (date, sym): same yearly walk-forward as nextday.study
X = nextday.features({s: f for s, f in frames.items() if len(f) >= 120})
import os
H = int(os.environ.get("H", "1"))
if H > 1:
    fr = {s: f for s, f in frames.items() if len(f) >= 120}
    fw = pd.concat({s: f["close"].shift(-H) / f["close"] - 1 for s, f in fr.items()}, names=["sym", "date"]).swaplevel().sort_index()
    X["nxt"] = fw.reindex(X.index).values
    X["mkt_nxt"] = X.groupby(level="date")["nxt"].transform("median")
dates = X.index.get_level_values("date")
cols = nextday._cols("beat")
parts, prev = [], None
for yr in range(2018, 2027):
    start = pd.Timestamp(f"{yr}-01-01")
    w = nextday._fit_on(X[X["nxt"].notna()], "beat", start)
    te = X[dates.year == yr]
    raw = nextday.predict_raw(w, te[cols].to_numpy())
    if prev is not None:
        parts.append(pd.Series(nextday.calibrate(raw, prev), index=te.index))
    lab = te["nxt"].notna().to_numpy()
    prev = nextday.fit_isotonic(raw[lab], nextday._labels(te[lab], "beat").to_numpy())
P = pd.concat(parts)
R = P.groupby(level="date").rank(pct=True)
print("oos preds", len(P), round(time.time()-t0), flush=True)
pmap = {(dt, s): (p, r) for (dt, s), p, r in zip(P.index, P.values, R.values)}

def filt(C, mode):
    out = defaultdict(list)
    for dt, L in C["cands"].items():
        for sc, si, i in L:
            sym = stocks[si]["sym"]
            pr = pmap.get((pd.Timestamp(dt), sym))
            if mode == "drop30":
                if pr is not None and pr[1] < float(os.environ.get("CUT", "0.30")): continue
                out[dt].append((sc, si, i))
            elif mode.startswith("liq"):  # liq50 / liq70: keep only the day's most traded 50% / 30%
                lv = mkt["liq"][sym].get(pd.Timestamp(dt)) if sym in mkt["liq"] else None
                if lv is not None and lv < int(mode[3:]) / 100: continue
                out[dt].append((sc, si, i))
            elif mode == "rank":
                out[dt].append(((pr[1] if pr else 0.5) * 100 + sc * 1e-3, si, i))
    C2 = dict(C); C2["cands"] = out
    return C2

def wf(cap, slots, mode):
    rows = []
    for y, kby, end in ykbs:
        if y < 2019: continue
        C = knowledge._candidates(stocks, kby, True, end=end)
        if mode != "base": C = filt(C, mode)
        r = rr._real(stocks, mkt, kby, C, cap, slots, n_random=20)
        rows.append({"year": y, "trades": r.get("trades", 0), "avg": r.get("avg_ret_pct"), "acct": r.get("total_return_pct"),
                     "dd": r.get("max_drawdown_pct"), "idx": r.get("index_buy_hold_pct"), "partial": bool(end > mkt["ew"].index[-1])})
    return rows

res = {}
for cap, slots in ((5000, 2),):
    for mode in os.environ.get("MODES", "base,drop30,rank").split(","):
        rows = wf(cap, slots, mode)
        res[mode] = rows
        print(mode, rr.wf_summary([{"account_pct": r["acct"], "partial": r["partial"], "trades": r["trades"]} for r in rows]), flush=True)
        for r in rows: print("  ", r, flush=True)
json.dump(res, open(f"nextday_filter_H{H}.json", "w"), default=str)
print("done", round(time.time()-t0))
