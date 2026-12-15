"""Second news study (15 Dec 2026): the same question on cleaner data, with direction.

The first study (lab_news.py) found no out-of-sample gain from "this company was in the news". Its headlines were
noisy (TV channel frequencies for Nilesat, football for Cleopatra and Eastern Company) and Google's archive gives
most old headlines a date without a time. Here, from the saved backfill (data/news_backfill.jsonl.gz):
- only headlines with a market word (share, results, dividend, capital, acquisition, deal, contract...) count;
- each headline goes to its Cairo calendar day (the decision for d -> d+1 is made that evening);
- a simple word list gives each headline a direction (+1 good, -1 bad, 0 unclear);
- tests: event study by direction, after the forecast's own out-of-sample ranking, and the walk-forward with and
  without the measures (same setup, both horizons).
"""
import collections
import gzip
import json
import os
import time

import numpy as np
import pandas as pd

from lab_common import ROOT, frames, save
from engine import agency, costs, forecast, nextday

t0 = time.time()
FIN = agency.MARKET_WORDS
POS = ("ارتفاع", "يرتفع", "ترتفع", "قفز", "يقفز", "تقفز", "صعود", "يصعد", "تصعد", "نمو", "تنمو", "زيادة أرباح", "توزيع", "كوبون",
       "أسهم مجانية", "تعاقد", "عقد", "تفوز", "يفوز", "استحواذ", "موافقة", "توسع", "قياسي", "يتضاعف", "تتضاعف", "الرابحة")
NEG = ("تراجع", "يتراجع", "تتراجع", "انخفاض", "ينخفض", "تنخفض", "هبوط", "يهبط", "تهبط", "خسائر", "خسارة", "تخسر", "يخسر",
       "إيقاف", "غرامة", "قضية", "دعوى", "تأجيل", "الخاسرة", "تجاوز الخسائر", "انهيار")


def has(t, words):
    n = agency._norm(t)
    return any(agency._norm(w) in n for w in words)


def tone(t):
    return int(has(t, POS)) - int(has(t, NEG))


rows = []
with gzip.open(os.path.join(ROOT, "data", "news_backfill.jsonl.gz"), "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if agency.not_about_company(r["t"]) or not has(r["t"], FIN):
            continue
        rows.append(r)
print("headlines kept", len(rows), flush=True)
fr, notes = frames(fresh=False)
X = nextday.features(fr)
idx = X.index
sessions = pd.DatetimeIndex(np.sort(idx.get_level_values("date").unique()))
# Cairo calendar day (UTC+2/+3); a headline on a non-session day goes to the next session
cnt, ton = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
for r in rows:
    day = (pd.Timestamp(r["at"]) + pd.Timedelta(hours=2)).normalize()
    p = sessions.searchsorted(day)
    if p >= len(sessions):
        continue
    cnt[r["s"]][p] += 1
    ton[r["s"]][p] += tone(r["t"])
syms = idx.get_level_values(1)
dpos = sessions.searchsorted(idx.get_level_values("date"))
n1 = np.array([cnt[s].get(p, 0) if s in cnt else 0 for s, p in zip(syms, dpos)], float)
t1 = np.array([ton[s].get(p, 0) if s in ton else 0 for s, p in zip(syms, dpos)], float)
N = pd.Series(n1, index=idx)
n5 = N.groupby(level=1).transform(lambda v: v.rolling(5, min_periods=1).sum()).to_numpy()
T5 = pd.Series(t1, index=idx).groupby(level=1).transform(lambda v: v.rolling(5, min_periods=1).sum()).to_numpy()
NEWS = {"nf1": np.log1p(n1), "nt1": np.sign(t1), "nf5": np.log1p(n5), "nt5": np.sign(T5)}
covered = pd.Series(n1 > 0, index=idx).groupby(level="date").mean()
share = covered.groupby(covered.index.year).mean().round(4).to_dict()
print("share of stock-days with a market headline", share, flush=True)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
res = {"notes": notes, "kept": len(rows), "stock_day_share": share, "runs": {}}
keep_base = {}
for tag in ("base", "news"):
    t = time.time()
    if tag == "news":
        old = forecast.extra_features

        def ef(frames_, index, _old=old):
            F = _old(frames_, index)
            for k, v in NEWS.items():
                F[k] = pd.Series(v, index=idx).reindex(index).fillna(0).to_numpy()
            return F
        forecast.extra_features = ef
        forecast.EXTRA = list(forecast.EXTRA) + list(NEWS)
    keep = {}
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep)
    if tag == "base":
        keep_base = keep
    res["runs"][tag] = {"secs": round(time.time() - t), "horizons": rep["horizons"]}
    for h, r in rep["horizons"].items():
        g = r.get("gbm", {})
        print(tag, h, {k: g.get(k) for k in ("ic_mean", "ic_t", "top_excess_pct", "top_net_pct", "cover80_pct")}, flush=True)
        for y, v in (g.get("years") or {}).items():
            print("   ", y, v, flush=True)
Xt = forecast.add_targets(X, fr)
ev = {}
for h in (1, 5):
    k = Xt[f"k{h}"]
    k = k - k.groupby(level="date").transform("mean")
    P = keep_base[(h, "gbm")]
    df = pd.DataFrame({"k": k, "n": n1 > 0, "pos": t1 > 0, "neg": t1 < 0}).join(P["pct"].rename("pct"), how="inner").dropna()
    df["exp"] = df.groupby((df["pct"] * 10).clip(0, 9.999).floordiv(1))["k"].transform("mean")
    df["res"] = df["k"] - df["exp"]
    out = []
    for y, g in df.groupby(df.index.get_level_values("date").year):
        if y < 2021:
            continue
        r = {"year": int(y)}
        for col in ("n", "pos", "neg"):
            gg = g[g[col]]
            r[col + "_days"] = int(len(gg))
            if len(gg):
                dm = gg["res"].groupby(level="date").mean()
                r[col + "_after_fc"] = round(float(gg["res"].mean()) * 100, 2)
                r[col + "_t"] = round(float(dm.mean() / (dm.std(ddof=1) / np.sqrt(max(len(dm) / h, 1)))), 2) if len(dm) > 10 else None
        out.append(r)
        print("event", h, r, flush=True)
    ev[str(h)] = out
res["event_study"] = ev
res["secs"] = round(time.time() - t0)
save("news_study2.json", res)
print("done", res["secs"], flush=True)
