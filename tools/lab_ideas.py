"""Prediction ideas study (15 Dec 2026, round "expert"): each new idea is added alone to tonight's forecast setup and
judged walk-forward on years the model never saw (same harness as the live model). An idea is worth shipping only if
it beats the base on both horizons AND on most judged years; everything else is reported as tried and dropped.

Ideas tested here (the ones the price history can answer):
  volvol   - how unstable the stock's own volatility is (vol of |returns|)
  seas12   - the stock's return in the same stretch one year ago (Heston & Sadka seasonality)
  peer     - momentum of the 5 stocks that move most like it (a data-made "sector"), and its gap to the stock (catch-up)
  vshock   - today's volume against its 60-day normal
  cal      - calendar: weekday, turn of month, Ramadan, month of year (market-wide, raw)
  regime   - market regime: cross-section dispersion and the market's drawdown from its 60-day high (raw)
  flow     - the 2.0 order-flow set switched back on
  bag5     - 5 bags of trees instead of 3
  blend    - ridge and trees averaged (rank of each)
"""
import time

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

t0 = time.time()
fr, notes = frames(fresh=False)
X = nextday.features(fr)
idx = X.index
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
print("rows", len(X), "stocks", len(fr), flush=True)

C = nextday._panel(fr, "close")
V = nextday._panel(fr, "volume").reindex(C.index)
r1 = C / C.shift(1) - 1
mkt = r1.clip(-0.2, 0.2).mean(axis=1)


def ranked(panel):
    v = panel.replace([np.inf, -np.inf], np.nan).stack(future_stack=True).reindex(idx)
    s = pd.Series(v.to_numpy(float), index=idx)
    return (s.groupby(level="date").rank(pct=True) - 0.5).fillna(0.0).to_numpy()


def raw_by_date(series):
    d = idx.get_level_values("date")
    return pd.Series(series).reindex(d).fillna(0.0).to_numpy(float)


# peers: for each year, the 5 stocks with the highest 250-session return correlation measured BEFORE that year
peer20 = pd.DataFrame(np.nan, index=C.index, columns=C.columns)
roc20 = C / C.shift(20) - 1
for yr in sorted(set(C.index.year)):
    past = r1[r1.index.year < yr].tail(250)
    if len(past) < 120:
        continue
    cm = past.corr(min_periods=100)
    rows = C.index.year == yr
    for s in C.columns:
        if s not in cm:
            continue
        p = cm[s].drop(s).dropna().nlargest(5).index
        if len(p) >= 3:
            peer20.loc[rows, s] = roc20.loc[rows, list(p)].mean(axis=1)
absr = r1.abs()
RAMADAN = {2015: "06-18", 2016: "06-06", 2017: "05-27", 2018: "05-16", 2019: "05-06", 2020: "04-24", 2021: "04-13",
           2022: "04-02", 2023: "03-23", 2024: "03-11", 2025: "03-01", 2026: "02-18"}
dts = C.index
ram = pd.Series(0.0, index=dts)
for y, md in RAMADAN.items():
    s = pd.Timestamp(f"{y}-{md}")
    ram[(dts >= s) & (dts < s + pd.Timedelta(days=30))] = 1.0
pos_in_month = pd.Series(dts.day, index=dts)
mon = pd.Series(dts.month, index=dts)
last = pd.Series(dts, index=dts).groupby([dts.year, dts.month]).transform("max")
first = pd.Series(dts, index=dts).groupby([dts.year, dts.month]).transform("min")
rank_in_m = pd.Series(1, index=dts).groupby([dts.year, dts.month]).cumsum()
left_in_m = pd.Series(1, index=dts)[::-1].groupby([dts[::-1].year, dts[::-1].month]).cumsum()[::-1]
tom = ((rank_in_m <= 3) | (left_in_m <= 2)).astype(float)
midx = (1 + mkt.fillna(0)).cumprod()

IDEAS = {
    "volvol": {"volvol60": ranked(absr.rolling(60, min_periods=30).std() / absr.rolling(60, min_periods=30).mean())},
    "seas12": {"seas12": ranked(C.shift(230) / C.shift(251) - 1)},
    "peer": {"peer20": ranked(peer20), "peer_gap": ranked(peer20 - roc20)},
    "vshock": {"vshock": ranked(np.log((V / V.rolling(60, min_periods=20).mean().shift(1)).replace(0, np.nan)))},
    "cal": {"dow": raw_by_date(pd.Series(dts.dayofweek, index=dts) / 6.0), "tom": raw_by_date(tom),
            "ramadan": raw_by_date(ram), "month": raw_by_date(mon / 12.0)},
    "regime": {"disp20": raw_by_date(r1.std(axis=1).rolling(20, min_periods=10).mean()),
               "mkt_dd60": raw_by_date(midx / midx.rolling(60, min_periods=20).max() - 1)},
}
print("features built", round(time.time() - t0), flush=True)
BASE_EF, BASE_EXTRA = forecast.extra_features, list(forecast.EXTRA)


def run(tag, add=None, flow=False, cfg=None, kinds=("gbm",)):
    forecast.extra_features, forecast.EXTRA = BASE_EF, list(BASE_EXTRA)
    if add:
        def ef(frames_, index, _add=add):
            F = BASE_EF(frames_, index)
            for k, v in _add.items():
                F[k] = pd.Series(v, index=idx).reindex(index).fillna(0).to_numpy()
            return F
        forecast.extra_features = ef
        forecast.EXTRA = list(BASE_EXTRA) + list(add)
    t = time.time()
    keep = {}
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=kinds, keep=keep, flow=flow, cfg=cfg)
    out = {"secs": round(time.time() - t), "h": {}}
    for h, r in rep["horizons"].items():
        g = r.get("gbm", r)
        out["h"][str(h)] = {k: g.get(k) for k in ("ic_mean", "ic_t", "top_excess_pct", "top_net_pct", "cover80_pct")}
        out["h"][str(h)]["years"] = {str(y): {"ic": v.get("ic"), "top": v.get("top_pct"), "mkt": v.get("mkt_pct")}
                                      for y, v in (g.get("years") or {}).items()}
        print(tag, h, out["h"][str(h)], flush=True)
    forecast.extra_features, forecast.EXTRA = BASE_EF, list(BASE_EXTRA)
    return out, keep


def verdict(base, new):
    v = {}
    for h in ("1", "5"):
        b, n = base["h"][h], new["h"][h]
        ys = [y for y in n["years"] if y >= "2023" and y in b["years"] and b["years"][y]["ic"] is not None]
        better = sum(1 for y in ys if (n["years"][y]["ic"] or 0) > (b["years"][y]["ic"] or 0))
        v[h] = {"d_ic": round((n["ic_mean"] or 0) - (b["ic_mean"] or 0), 4),
                "d_top": round((n["top_excess_pct"] or 0) - (b["top_excess_pct"] or 0), 3),
                "years_better": f"{better}/{len(ys)}"}
    # the bar the 2.1 setup cleared: better IC on EVERY judged year (2023 on), on both horizons, and no worse top-10
    ok = all(v[h]["d_ic"] > 0 and v[h]["d_top"] >= 0 and v[h]["years_better"].split("/")[0] == v[h]["years_better"].split("/")[1]
             for h in v)
    return {"by_h": v, "pass": ok}


res = {"notes": notes, "runs": {}, "verdicts": {}}
base, keep_lin = run("base", kinds=("lin", "gbm"))
res["runs"]["base"] = base
for tag, add in IDEAS.items():
    out, _ = run(tag, add=add)
    res["runs"][tag] = out
    res["verdicts"][tag] = verdict(base, out)
    print("VERDICT", tag, res["verdicts"][tag], flush=True)
    save("ideas_study.json", res)
out, _ = run("flow", flow=True)
res["runs"]["flow"] = out
res["verdicts"]["flow"] = verdict(base, out)
print("VERDICT flow", res["verdicts"]["flow"], flush=True)
cfg5 = dict(forecast.CFG, bag=5)
out, _ = run("bag5", cfg=cfg5)
res["runs"]["bag5"] = out
res["verdicts"]["bag5"] = verdict(base, out)
print("VERDICT bag5", res["verdicts"]["bag5"], flush=True)
winners = [t for t in IDEAS if res["verdicts"][t]["pass"]]
if len(winners) > 1:
    out, _ = run("combo", add={k: v for t in winners for k, v in IDEAS[t].items()})
    res["runs"]["combo"] = out
    res["verdicts"]["combo"] = verdict(base, out)
    print("VERDICT combo", winners, res["verdicts"]["combo"], flush=True)
save("ideas_study.json", res)

# blend: average of the ridge and the tree day-ranks, judged the same way on the same out-of-sample rows
Xt = forecast.add_targets(X, fr)
blend = {"h": {}}
for h in (1, 5):
    if (h, "lin") not in keep_lin or (h, "gbm") not in keep_lin:
        continue
    k = Xt[f"k{h}"]
    rc = Xt["nxt" if h == 1 else f"n{h}"] if ("nxt" if h == 1 else f"n{h}") in Xt else None
    rows = {}
    for kind in ("lin", "gbm", "blend"):
        if kind == "blend":
            a = keep_lin[(h, "lin")]["pct"].groupby(level="date").rank(pct=True)
            b = keep_lin[(h, "gbm")]["pct"].groupby(level="date").rank(pct=True)
            sc = ((a + b) / 2).dropna()
        else:
            sc = keep_lin[(h, kind)]["pct"].dropna()
        df = pd.DataFrame({"s": sc}).join(k.rename("k"), how="inner").dropna()
        if rc is not None:
            df = df.join(rc.rename("r"), how="left")
        yrs = {}
        for y, g in df.groupby(df.index.get_level_values("date").year):
            ic = g.groupby(level="date").apply(lambda d: d["s"].corr(d["k"], method="spearman")).mean()
            top = g.groupby(level="date").apply(lambda d: d.nlargest(10, "s")["r"].mean() - d["r"].mean()).mean() if "r" in g else None
            yrs[str(y)] = {"ic": round(float(ic), 4), "top_ex": None if top is None else round(float(top) * 100, 3)}
        rows[kind] = yrs
        print("blend", h, kind, yrs, flush=True)
    blend["h"][str(h)] = rows
res["blend"] = blend
res["secs"] = round(time.time() - t0)
save("ideas_study.json", res)
print("done", res["secs"], flush=True)
