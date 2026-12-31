"""2.99 check (31 Dec 2026, زياد: «التنبؤ بكرة كان صح وبعدين بقي يدي اي توقعات شيك»). Written down before it was run.

تنبؤ's live record: 14-24 Dec 6 of 80 picks jumped 5%+ (the pool 2.7%), 27-30 Dec 0 of 32 (the pool 2.2%).
1. Replay: the model on main (data/jumpcast_model.pkl), fed the whole market as in research, ranks each night 10-30 Dec; how many
   of the logged 8 it picks again (a low overlap after 25 Dec would mean the live inputs differ from the tested ones).
2. The walk-forward record by month from 2025: the top 8's hit rate, the pool's, and the lift; is Dec 2026 out of line?
3. P(0 of 32) at the tested lift on those very days. Information only; nothing changes unless a real fault shows."""
import json
import os
import pickle

import pandas as pd

from lab_common import ROOT, frames, save
from engine import jumpcast as J

fr, notes = frames(fresh=True)
out = {"notes": notes}
X = J.features(fr)
log = json.load(open(os.path.join(ROOT, "docs", "jumpcast.json"), encoding="utf-8"))
m = pickle.load(open(os.path.join(ROOT, "data", "jumpcast_model.pkl"), "rb"))
m = m.get("model", m) if isinstance(m, dict) else m
page = set(json.load(open(os.path.join(ROOT, "docs", "hist.json"), encoding="utf-8"))["stocks"])
rows = []
for d in log["days"]:
    if d.get("void") or not d.get("picks"):
        continue
    t = pd.Timestamp(d["date"])
    if t not in X.index.get_level_values("date"):
        rows.append({"date": d["date"], "missing": True})
        continue
    T = X.xs(t, level="date").dropna(subset=["r1"])
    T = T[T.index.isin(page)]
    T = T.assign(p=m.predict_proba(T[J.FEATS])[:, 1]).sort_values("p", ascending=False)
    mine = list(T.head(8).index)
    logged = [p["s"] for p in d["picks"]]
    hit = T["nxt"] >= J.JUMP
    rows.append({"date": d["date"], "n_pool": int(T["nxt"].notna().sum()), "overlap": len(set(mine) & set(logged)),
                 "replay_hits": int(hit.loc[mine].sum()), "logged_hits": d.get("hits"),
                 "pool_pct": round(float(hit[T["nxt"].notna()].mean() * 100), 2) if T["nxt"].notna().any() else None,
                 "replay": mine, "logged": logged})
out["replay"] = rows

# walk-forward record by month
X2 = X[X["nxt"].notna()]
dates = X2.index.get_level_values("date")
y = (X2["nxt"] >= J.JUMP).astype(int)
parts = []
for a, b in J._periods(dates, pd.Timestamp("2025-01-01")):
    tm, sm = dates < a - pd.Timedelta(days=J.EMBARGO_DAYS), (dates >= a) & (dates < b)
    if sm.any():
        mk = J._model().fit(X2.loc[tm, J.FEATS], y[tm])
        parts.append(X2[sm].assign(p=mk.predict_proba(X2.loc[sm, J.FEATS])[:, 1]))
te = pd.concat(parts).assign(hit=lambda z: z["nxt"] >= J.JUMP)
top = te.groupby(level="date", group_keys=False).apply(lambda g: g.nlargest(8, "p"))
mo = lambda z: z.index.get_level_values("date").to_period("M").astype(str)  # noqa: E731
a, b = top.groupby(mo(top))["hit"].mean() * 100, te.groupby(mo(te))["hit"].mean() * 100
out["by_month"] = [{"m": k, "top_pct": round(float(a[k]), 1), "pool_pct": round(float(b[k]), 1),
                    "lift": round(float(a[k] / b[k]), 2) if b[k] else None, "n": int((mo(top) == k).sum())} for k in a.index]
lift = float(top["hit"].mean() / te["hit"].mean())
out["lift_all"] = round(lift, 2)
p27 = [r["pool_pct"] for r in rows if r.get("pool_pct") is not None and r["date"] >= "2026-12-27"]
if p27:
    q = min(sum(p27) / len(p27) / 100 * lift, 0.99)
    out["p_zero_of_32_pct"] = round((1 - q) ** 32 * 100, 1)
    out["q_used_pct"] = round(q * 100, 2)
save("lab_jumpcheck.json", out)
print(json.dumps({k: v for k, v in out.items() if k != "replay"}, ensure_ascii=False)[:3000])
for r in rows:
    print(r.get("date"), r.get("overlap"), r.get("replay_hits"), r.get("logged_hits"), r.get("pool_pct"))
