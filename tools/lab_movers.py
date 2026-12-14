"""What rose most in the last sessions, and what the app said about those stocks the evening before.

For each of the last N sessions: every stock's return that day, the top risers, and for each riser
- was it inside the next-day model's universe (liquid enough, price >= 1 EGP)?
- its rank by the next-day model, using a model trained ONLY on data that ended before this window (honest);
- what it looked like the evening before (limit-up close, volume spike, 5-day run, liquidity rank).
Then the same for the whole window (week): the biggest risers over the 5 sessions vs the rank on day 0."""
import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import nextday

N_DAYS = 10
TOPN = 15

fr, notes = frames(fresh=True)
C = pd.DataFrame({s: f["close"] for s, f in fr.items()}).sort_index()
V = pd.DataFrame({s: f["volume"] for s, f in fr.items()}).reindex(C.index)
last = C.index.max()
days = list(C.index[-(N_DAYS + 1):])
X = nextday.features(fr)
dates = X.index.get_level_values("date")
win_start = days[1]
w_beat = nextday._fit_on(X, "beat", win_start)   # honest: ends EMBARGO sessions before the window
w_up = nextday._fit_on(X, "up", win_start)
r1 = C / C.shift(1) - 1
val20 = (C * V).rolling(20, min_periods=10).mean()
liqr = val20.rank(axis=1, pct=True)
vspike = V / V.rolling(20, min_periods=10).mean().shift(1)
out = {"generated": str(pd.Timestamp.now()), "last_bar": str(last.date()), "price_notes": notes,
       "stocks": len(fr), "days": []}
agg = {"risers": 0, "in_universe": 0, "price_lt1": 0, "illiquid": 0, "top10": 0, "top_half": 0,
       "prev_lim_up": 0, "vol_spike2": 0, "pct_rank_sum": 0.0, "pct_rank_n": 0, "ret5_pos": 0}
for i in range(1, len(days)):
    d0, d1 = days[i - 1], days[i]
    rr = r1.loc[d1].dropna()
    if rr.empty:
        continue
    risers = rr.sort_values(ascending=False).head(TOPN)
    try:
        T = X.xs(d0, level="date")
    except KeyError:
        T = pd.DataFrame()
    rank = {}
    if len(T) and w_beat is not None:
        p = nextday.predict_raw(w_beat, T[nextday._cols("beat")].to_numpy())
        s_ = pd.Series(p, index=T.index).rank(ascending=False)
        rank = {s: (int(s_[s]), len(s_)) for s in s_.index}
        # how the model's own top 10 did that day
        top10 = list(s_.sort_values().index[:10])
        t_ret = float(rr.reindex(top10).mean()) * 100
    else:
        top10, t_ret = [], None
    day = {"date": str(d1.date()), "eve": str(d0.date()), "market_median_pct": round(float(rr.median()) * 100, 2),
           "advancers": int((rr > 0).sum()), "decliners": int((rr < 0).sum()),
           "model_top10": [s.replace(".CA", "") for s in top10],
           "model_top10_avg_pct": round(t_ret, 2) if t_ret is not None else None,
           "model_top10_in_risers": sum(1 for s in top10 if s in risers.index), "risers": []}
    for s, r in risers.items():
        px0 = float(C.at[d0, s]) if pd.notna(C.at[d0, s]) else None
        lq = float(liqr.at[d0, s]) if pd.notna(liqr.at[d0, s]) else None
        rk = rank.get(s)
        prev = float(r1.at[d0, s]) if pd.notna(r1.at[d0, s]) else None
        vs = float(vspike.at[d1, s]) if pd.notna(vspike.at[d1, s]) else None
        vs0 = float(vspike.at[d0, s]) if pd.notna(vspike.at[d0, s]) else None
        r5 = float(C.at[d0, s] / C[s].loc[:d0].iloc[-6] - 1) if len(C[s].loc[:d0].dropna()) > 6 else None
        why = []
        if px0 is not None and px0 < nextday.MIN_PRICE:
            why.append("price<1")
        if lq is not None and lq < nextday.LIQ_MIN:
            why.append("illiquid")
        if prev is not None and prev >= 0.045:
            why.append("rose_big_day_before")
        if vs is not None and vs >= 2.5:
            why.append("volume_spike_same_day")
        if vs0 is not None and vs0 >= 2:
            why.append("volume_spike_day_before")
        row = {"s": s.replace(".CA", ""), "ret_pct": round(float(r) * 100, 2), "px": px0,
               "liq_rank": round(lq, 2) if lq is not None else None,
               "model_rank": rk[0] if rk else None, "of": rk[1] if rk else None,
               "prev_day_pct": round(prev * 100, 2) if prev is not None else None,
               "ret5_before_pct": round(r5 * 100, 2) if r5 is not None else None,
               "vol_x_same_day": round(vs, 1) if vs is not None else None,
               "vol_x_day_before": round(vs0, 1) if vs0 is not None else None, "flags": why}
        day["risers"].append(row)
        agg["risers"] += 1
        agg["in_universe"] += rk is not None
        agg["price_lt1"] += "price<1" in why
        agg["illiquid"] += "illiquid" in why
        agg["prev_lim_up"] += "rose_big_day_before" in why
        agg["vol_spike2"] += "volume_spike_same_day" in why
        agg["ret5_pos"] += bool(r5 and r5 > 0)
        if rk:
            agg["top10"] += rk[0] <= 10
            agg["top_half"] += rk[0] <= rk[1] / 2
            agg["pct_rank_sum"] += 1 - (rk[0] - 1) / max(rk[1] - 1, 1)
            agg["pct_rank_n"] += 1
    out["days"].append(day)
agg["avg_model_percentile_of_risers"] = round(agg["pct_rank_sum"] / agg["pct_rank_n"] * 100, 1) if agg["pct_rank_n"] else None
out["agg"] = agg

# the week: last 5 sessions as one move
w0 = days[-6]
wk = (C.loc[last] / C.loc[w0] - 1).dropna().sort_values(ascending=False)
try:
    T = X.xs(w0, level="date")
    p = nextday.predict_raw(w_beat, T[nextday._cols("beat")].to_numpy())
    s_ = pd.Series(p, index=T.index).rank(ascending=False)
except KeyError:
    s_ = pd.Series(dtype=float)
out["week"] = {"from": str(w0.date()), "to": str(last.date()), "median_pct": round(float(wk.median()) * 100, 2),
               "top": [{"s": s.replace(".CA", ""), "ret_pct": round(float(r) * 100, 1),
                        "model_rank_day0": int(s_[s]) if s in s_ else None, "of": len(s_),
                        "px": round(float(C.at[w0, s]), 3), "liq_rank": round(float(liqr.at[w0, s]), 2) if pd.notna(liqr.at[w0, s]) else None}
                       for s, r in wk.head(25).items()]}
# daily rank IC over the window (does the model order stocks right at all?)
ics = []
for i in range(1, len(days)):
    d0, d1 = days[i - 1], days[i]
    try:
        T = X.xs(d0, level="date")
    except KeyError:
        continue
    p = pd.Series(nextday.predict_raw(w_beat, T[nextday._cols("beat")].to_numpy()), index=T.index)
    rr = r1.loc[d1].reindex(p.index)
    m = rr.notna()
    if m.sum() > 20:
        ics.append(float(p[m].rank().corr(rr[m].rank())))
out["ic_days"] = [round(x, 3) for x in ics]
out["ic_mean"] = round(float(np.mean(ics)), 3) if ics else None
save("movers_study.json", out)
print(out["agg"], out["ic_mean"], out["last_bar"], notes)
