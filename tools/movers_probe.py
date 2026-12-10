"""Could the day's big risers (the ones Thndr's "top gainers" list shows) have been seen coming, and does buying
them after they rise pay?

Measured on the same honest window the research uses: the last 30% of history (out-of-sample), real EGX prices,
the same liquidity filter and the same per-side fee. Nothing here changes a trading rule; it only answers the
question with numbers and commits them to docs/movers.json.

1. How many liquid stocks rise 5%+ / 9%+ on a normal day.
2. Foresight: the day before, did our analyst's candidate list (or a simple rule) contain tomorrow's big risers
   more often than chance? (precision, lift over the base rate, and recall = share of big risers it had)
3. Chasing: you see a 5%+ riser on Thndr after the close. Buy at that close, or at the next open (realistic),
   hold 1 / 5 / 10 days, after fees, versus the average stock over the same days.
4. The latest session: today's top risers, and what the system saw on each of them the day before.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import data, knowledge, universe          # noqa: E402
from engine.features import NAMES                      # noqa: E402
from engine.strategy import FEE_PCT_PER_SIDE           # noqa: E402

OUT = os.path.join(ROOT, "docs", "movers.json")
BIG, HUGE = 0.05, 0.09
HOLDS = (1, 5, 10)
COST = 2 * FEE_PCT_PER_SIDE / 100      # round trip, as a fraction


def _r(x, k=2):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def _summ(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "avg_pct": _r(v.mean() * 100), "median_pct": _r(np.median(v) * 100),
            "win_pct": _r((v > 0).mean() * 100, 1)}


def load(period, provider="yahoo"):
    if provider != "yahoo":   # offline self-test on the synthetic market
        dfs, _, _, errors = data.fetch_universe(provider, period, [f"S{i}.CA" for i in range(30)], with_index=False)
        return [knowledge.prepare(s, df) for s, df in dfs.items()], errors
    syms = list(universe.ALL)
    try:
        syms = list(dict.fromkeys(syms + json.load(open(os.path.join(ROOT, ".cache", "prices", "_symbols.json")))))
    except Exception:  # noqa: BLE001 - the fixed list is enough
        pass
    dfs, _, _, errors = data.fetch_universe("yahoo", period, syms, with_index=False,
                                            cache_dir=os.path.join(ROOT, ".cache", "prices"), stable_source=True)
    stocks = []
    for s, df in dfs.items():
        try:
            stocks.append(knowledge.prepare(s, df))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{s}: {e!r}"[:100])
    bad = {st["sym"] for st in stocks if int(knowledge.jump_mask(st["open"], st["close"]).sum()) >= knowledge.BAD_JUMPS}
    return [st for st in stocks if st["sym"] not in bad], errors


def main(period="10y", provider="yahoo"):
    stocks, errors = load(period, provider)
    mkt = knowledge.market(stocks)
    kb = knowledge.build_kb(stocks, mkt)
    split = kb["_split"]
    # the analyst's list for every day, without the next-open gap filter (that one looks one bar ahead)
    C = knowledge._candidates(stocks, kb, gap_rule=False)
    cand_of = {}                  # (si, i) -> on the list that day
    top2 = set()
    for d, lst in C["cands"].items():
        for rank, (_, si, i) in enumerate(sorted(lst, reverse=True)):
            cand_of[(si, i)] = True
            if rank < 2:
                top2.add((si, i))
    regime = mkt["regime"]

    rows = []             # one per liquid OOS stock-day t: return on t and the facts known at t-1
    fwd = {h: defaultdict(list) for h in HOLDS}   # date -> forward close-to-close returns of every liquid stock
    chase = []
    for si, st in enumerate(stocks):
        o, c = st["open"], st["close"]
        n = len(c)
        dates = st["dates"]
        liq = mkt["liq"][st["sym"]].reindex(dates).to_numpy(float)
        bad = knowledge.jump_mask(o, c)
        badc = np.r_[0, np.cumsum(bad)]           # bad days in [a, b] = badc[b+1] - badc[a]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.r_[np.nan, c[1:] / c[:-1] - 1]
        oos = np.asarray(dates >= split)
        for t in range(2, n):
            if not oos[t] or not (liq[t - 1] >= knowledge.LIQ_PCT) or c[t - 1] < knowledge.MIN_PRICE:
                continue
            if badc[t + 1] - badc[t - 1] > 0 or not np.isfinite(r[t]):
                continue
            prev = t - 1
            rows.append({"d": dates[t], "si": si, "t": t, "r": r[t],
                         "cand": bool(cand_of.get((si, prev))), "top2": (si, prev) in top2,
                         "big_prev": bool(r[prev] >= BIG) if np.isfinite(r[prev]) else False,
                         "vol2": bool(st["vol_ratio"][prev] >= 2) if np.isfinite(st["vol_ratio"][prev]) else False,
                         "reg": str(regime.get(dates[t], "unknown"))})
            for h in HOLDS:
                if t + h < n and badc[t + h + 1] - badc[t + 1] == 0:
                    fwd[h][dates[t]].append(c[t + h] / c[t] - 1)
            if r[t] >= BIG:
                rec = {"d": dates[t], "r": r[t], "reg": rows[-1]["reg"], "sym": st["sym"]}
                for h in HOLDS:
                    if t + h < n and badc[t + h + 1] - badc[t + 1] == 0:
                        rec[f"close_{h}"] = c[t + h] / c[t] - 1 - COST
                        rec[f"open_{h}"] = c[t + h] / o[t + 1] - 1 - COST if o[t + 1] > 0 else np.nan
                        rec["next_gap"] = o[t + 1] / c[t] - 1 if o[t + 1] > 0 else np.nan
                chase.append(rec)
    df = pd.DataFrame(rows)
    base_fwd = {h: {d: float(np.mean(v)) for d, v in fwd[h].items() if v} for h in HOLDS}

    # 1. how common
    per_day = df.groupby("d").agg(big=("r", lambda x: int((x >= BIG).sum())), huge=("r", lambda x: int((x >= HUGE).sum())),
                                  liquid=("r", "size"))
    base5 = float((df["r"] >= BIG).mean())
    base9 = float((df["r"] >= HUGE).mean())

    # 2. foresight: P(big tomorrow | flag today) vs base rate; recall = share of big days the flag had
    def foresight(mask, name):
        sub = df[mask]
        bigs = df["r"] >= BIG
        p = float((sub["r"] >= BIG).mean()) if len(sub) else float("nan")
        p9 = float((sub["r"] >= HUGE).mean()) if len(sub) else float("nan")
        return {"name": name, "stock_days": int(len(sub)), "hit5_pct": _r(p * 100, 1), "lift5": _r(p / base5, 2) if base5 else None,
                "hit9_pct": _r(p9 * 100, 1), "recall5_pct": _r(float((mask & bigs).sum()) / max(int(bigs.sum()), 1) * 100, 1)}

    fs = [foresight(df["cand"], "قايمة المحلل (كل الإشارات)"),
          foresight(df["top2"], "أعلى سهمين في قايمة المحلل"),
          foresight(df["big_prev"], "طلع 5%+ امبارح (مطاردة الصاعد)"),
          foresight(df["vol2"], "حجم تداول ضعف المتوسط امبارح"),
          foresight(df["r"].notna(), "أي سهم عشوائي (المعدل الطبيعي)")]

    # 3. chasing
    ch = pd.DataFrame(chase)
    chasing = {}
    if len(ch):
        for label, sub in (("all", ch), ("bull", ch[ch["reg"] == "bull"]), ("neutral", ch[ch["reg"] == "neutral"]),
                           ("bear", ch[ch["reg"] == "bear"]), ("huge_9", ch[ch["r"] >= HUGE])):
            row = {"risers": int(len(sub)), "next_open_gap": _summ(sub.get("next_gap", pd.Series(dtype=float)))}
            for h in HOLDS:
                for how in ("close", "open"):
                    k = f"{how}_{h}"
                    if k in sub:
                        v = sub[k].to_numpy(float)
                        b = np.array([base_fwd[h].get(d, np.nan) for d in sub["d"]])
                        s = _summ(v)
                        s["vs_market_pct"] = _r(np.nanmean(v + COST - b) * 100) if len(v) else None
                        row[k] = s
            chasing[label] = row
    # hindsight: the single best riser of every day, known only after the close
    best = df.loc[df.groupby("d")["r"].idxmax()]
    top_next = []
    for _, rw in best.iterrows():
        st = stocks[int(rw["si"])]
        t = int(rw["t"])
        if t + 5 < len(st["close"]) and st["open"][t + 1] > 0:
            top_next.append(st["close"][t + 5] / st["open"][t + 1] - 1 - COST)

    # 4. the latest session
    last = df["d"].max()
    today = df[df["d"] == last].sort_values("r", ascending=False).head(10)
    latest = []
    for _, rw in today.iterrows():
        st = stocks[int(rw["si"])]
        p = int(rw["t"]) - 1
        fired = [NAMES[k][0] for k, f in st["flags"].items() if k in NAMES and NAMES[k][2] > 0 and bool(f[p])]
        latest.append({"sym": st["sym"], "change_pct": _r(rw["r"] * 100), "on_list_day_before": bool(rw["cand"]),
                       "top2_day_before": bool(rw["top2"]), "rose_5_day_before": bool(rw["big_prev"]),
                       "bullish_patterns_day_before": fired[:6]})

    out = {"generated": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%MZ"), "period": kb["period"], "oos_from": kb["split_date"],
           "stocks": len(stocks), "liquid_stock_days": int(len(df)), "fee_round_trip_pct": _r(COST * 100, 2),
           "per_day": {"avg_big5": _r(per_day["big"].mean(), 1), "median_big5": _r(per_day["big"].median(), 1),
                       "avg_huge9": _r(per_day["huge"].mean(), 1), "avg_liquid": _r(per_day["liquid"].mean(), 0),
                       "days_with_huge9_pct": _r((per_day["huge"] > 0).mean() * 100, 1), "days": int(len(per_day))},
           "base_rate": {"big5_pct": _r(base5 * 100, 2), "huge9_pct": _r(base9 * 100, 2)},
           "foresight": fs, "chasing": chasing,
           "hindsight_top1": {"note": "لو اشتريت أعلى سهم طالع كل يوم الصبح اللي بعده وبعته بعد 5 أيام",
                              **_summ(np.array(top_next))},
           "latest_session": {"date": str(pd.Timestamp(last).date()), "regime": str(regime.get(last, "unknown")),
                              "top": latest},
           "errors": errors[:10]}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("per_day", "base_rate", "foresight", "chasing", "hindsight_top1")},
                     ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main(*(a for a in sys.argv[1:3] if a))
