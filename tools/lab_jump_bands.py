"""2.37 study: the jump page shows the same chance (8.4%) for most picks because its table has 7 wide score bands.
Does a finer table (12 bands, made non-decreasing by pooling neighbours that go down) give truer chances? The bands
are fitted on the walk-forward record up to 2024 and judged on 2025-2026 (Brier score and calibration gap), and the
number of different chances among each night's top 8 is counted."""
import json

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import forecast
from engine import jumpcast as J

fr, notes = frames(fresh=False)
X = J.features(fr)
X = X[X["nxt"].notna()]
d = X.index.get_level_values("date")
y = (X["nxt"] >= J.JUMP).astype(int)
parts = []
for a, b in J._periods(d, pd.Timestamp("2022-11-24")):
    tm, sm = d < a - pd.Timedelta(days=J.EMBARGO_DAYS), (d >= a) & (d < b)
    m = J._model().fit(X.loc[tm, J.FEATS], y[tm])
    parts.append(pd.DataFrame({"p": m.predict_proba(X.loc[sm, J.FEATS])[:, 1], "hit": y[sm].to_numpy()}, index=X[sm].index))
T = pd.concat(parts)
td = T.index.get_level_values("date")
fit, test = T[td < pd.Timestamp("2025-01-01")], T[td >= pd.Timestamp("2025-01-01")]


def table(df, q, pav):
    qs = np.unique(np.quantile(df["p"], q))
    band = np.clip(np.searchsorted(qs, df["p"], side="right") - 1, 0, len(qs) - 2)
    g = df.assign(band=band).groupby("band")["hit"].agg(["mean", "size"])
    rate = forecast._pav(g["mean"].tolist(), g["size"].tolist()) if pav else g["mean"].tolist()
    return qs, np.array(rate)


def score(df, qs, rate):
    band = np.clip(np.searchsorted(qs, df["p"], side="right") - 1, 0, len(qs) - 2)
    c = rate[band]
    top = df.assign(c=c).groupby(level="date", group_keys=False).apply(lambda g: g.nlargest(J.TOP, "p"))
    distinct = top.groupby(level="date")["c"].nunique().mean()
    gap = top.groupby(pd.cut(top["c"], [0, .06, .09, .12, .16, .2, 1]), observed=True).agg(said=("c", "mean"), real=("hit", "mean"), n=("hit", "size"))
    return {"brier": round(float(np.mean((c - df["hit"]) ** 2)), 5), "top_said_pct": round(float(top["c"].mean() * 100), 2),
            "top_real_pct": round(float(top["hit"].mean() * 100), 2), "distinct_in_top8": round(float(distinct), 2),
            "bands": [[round(float(r.said * 100), 1), round(float(r.real * 100), 1), int(r.n)] for r in gap.itertuples()]}


COARSE = [0, .5, .8, .9, .95, .98, .99, 1]
FINE = [0, .5, .7, .8, .85, .9, .93, .95, .97, .98, .99, .995, 1]
out = {"notes": notes, "fit_rows": int(len(fit)), "test_rows": int(len(test)), "v": {}}
for name, q, pav in (("coarse", COARSE, False), ("fine_pav", FINE, True)):
    qs, rate = table(fit, q, pav)
    out["v"][name] = score(test, qs, rate)
    print(name, json.dumps(out["v"][name]), flush=True)
save("jump_bands.json", out)
