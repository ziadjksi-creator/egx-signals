"""2.36 study: the 5%+ jump model (engine/jumpcast.py) is trained once, on data up to the research split (Nov 2022).
Live it hit 2 of 56 picks when its own table expected about 6. Does retraining every year on all the years before
help? Judged year by year on 2023-2026, each year only by a model that never saw it: the static model (train before
the split, as today), an expanding model (train on everything before the year), and the expanding model with recent
years weighing more (half-life 2 years, like the price forecast). Measures: AUC, the top-8 picks' real hit rate per
night, and how far the calibration table (fitted on the year before) was from what the year really did."""
import json

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import jumpcast as J

fr, notes = frames(fresh=False)
X = J.features(fr)
X = X[X["nxt"].notna()]
d = X.index.get_level_values("date")
y = (X["nxt"] >= J.JUMP).astype(int)
SPLIT = pd.Timestamp("2022-11-23")
EMB = pd.Timedelta(days=10)
out = {"notes": notes, "rows": int(len(X)), "years": {}}


def fit(mask, w=None):
    m = J._model()
    m.fit(X.loc[mask, J.FEATS], y[mask], sample_weight=None if w is None else w[mask])
    return m


def judge(p, te):
    t = te.assign(p=p, hit=(te["nxt"] >= J.JUMP).to_numpy())
    top = t.groupby(level="date", group_keys=False).apply(lambda g: g.nlargest(J.TOP, "p"))
    return {"auc": round(J._auc(t["hit"], t["p"]) or 0, 4), "top_hit_pct": round(float(top["hit"].mean() * 100), 2),
            "top_oc_pct": round(float(top["oc_nxt"].mean() * 100), 3), "base_pct": round(float(t["hit"].mean() * 100), 2),
            "top_mean_p_pct": round(float(top["p"].mean() * 100), 2)}


static = fit(d < SPLIT)
for Y in (2023, 2024, 2025, 2026):
    te_m = d.year == Y
    te = X[te_m]
    tr_m = d < pd.Timestamp(f"{Y}-01-01") - EMB
    w = pd.Series(0.5 ** (((pd.Timestamp(f"{Y}-01-01") - d).days / 365.25) / 2.0), index=X.index).to_numpy()
    r = {"static": judge(static.predict_proba(te[J.FEATS])[:, 1], te),
         "expand": judge(fit(tr_m).predict_proba(te[J.FEATS])[:, 1], te),
         "expand_hl2": judge(fit(tr_m, w).predict_proba(te[J.FEATS])[:, 1], te)}
    out["years"][str(Y)] = r
    print(Y, json.dumps(r), flush=True)
for k in ("static", "expand", "expand_hl2"):
    ys = out["years"].values()
    out[k] = {"auc": round(float(np.mean([v[k]["auc"] for v in ys])), 4),
              "top_hit_pct": round(float(np.mean([v[k]["top_hit_pct"] for v in ys])), 2),
              "better_auc_years": sum(v[k]["auc"] > v["static"]["auc"] for v in ys),
              "better_hit_years": sum(v[k]["top_hit_pct"] > v["static"]["top_hit_pct"] for v in ys)}
    print(k, out[k], flush=True)
save("jump_wf.json", out)
