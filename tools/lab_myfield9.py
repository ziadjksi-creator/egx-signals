"""2.83 study, round 3 (lab_myfield9). Written down before it was run, 28 Dec 2026.

Rounds 1-2 (lab_myfield7/8): the model trained on the tradeable move (t5) ranks every stock better (IC) and its first place falls
5%+ less often, but today's ranking (base) keeps the best first place on 2019-2023 (+1.28 over the market in 5 sessions after the
referee's cost, against +0.70 for t5 and +0.42 / +0.59 for the two blends). Round 3 keeps base's ranking and lets t5 object:
  veto50 = the first of base's top 5 that t5 also puts in its better half (else base's first),
  veto30 = base's first unless t5 puts it in its worst 30%, then the next of base's top 5 that t5 does not,
  agree10 = of base's top 10, the one with the best lower of its two places.
The falling-market switch (2.54.1) is applied on each order the same way. Chosen on 2019-2023 only if it beats base there on
the main pick's 5-session margin without more 5% falls; 2024 onward reported apart. Scores: lab_out/scores8.pkl of lab_myfield8."""
import io
import json
import subprocess

import numpy as np
import pandas as pd

from lab_common import frames, save  # noqa: E402
from engine import referee  # noqa: E402

subprocess.run(["git", "fetch", "-q", "origin", "lab-lab_myfield8"], check=True)
raw = subprocess.run(["git", "show", "FETCH_HEAD:lab_out/scores8.pkl"], check=True, capture_output=True).stdout
S = pd.read_pickle(io.BytesIO(raw))
fr, notes = frames(fresh=False)
T = {h: pd.DataFrame({s: pd.Series(referee.raw(f, h), index=f.index) for s, f in fr.items()}).sort_index() for h in (5, 10)}
K = pd.DataFrame({s: pd.Series(referee.cost(f), index=f.index) for s, f in fr.items()}).sort_index() / 100
C = pd.DataFrame({s: f["close"] for s, f in fr.items()}).sort_index()
mk = (1 + C.pct_change(fill_method=None).clip(-0.25, 0.25).mean(axis=1).fillna(0)).cumprod()
bull = mk > mk.rolling(50).mean()
D = S.dropna().copy()
g = D.groupby(level="date")
D["rb"], D["rt"] = g["base"].rank(pct=True), g["t5"].rank(pct=True)
kc = K.stack(future_stack=True).reindex(D.index)
for h in (5, 10):
    D[f"t{h}"] = T[h].stack(future_stack=True).reindex(D.index) - kc
    D[f"m{h}"] = D.groupby(level="date")[f"t{h}"].transform("mean")


def orders(x):
    base = x["rb"].sort_values(ascending=False).index.tolist()
    top5 = base[:5]
    v50 = [s for s in top5 if x.at[s, "rt"] >= 0.5]
    v50 = (v50[:1] or base[:1]) + [s for s in base if s not in v50[:1]]
    v30 = base if x.at[base[0], "rt"] >= 0.3 else ([s for s in top5 if x.at[s, "rt"] >= 0.3][:1] or base[:1]) + base
    v30 = list(dict.fromkeys(v30))
    ag = sorted(base[:10], key=lambda s: -min(x.at[s, "rb"], x.at[s, "rt"])) + base[10:]
    return {"base": base, "veto50": v50, "veto30": v30, "agree10": ag}


rows = {k: [] for k in ("base", "veto50", "veto30", "agree10")}
prev = None
for d, x in D.groupby(level="date"):
    x = x.droplevel(0)
    if len(x) < 20:
        continue
    if prev is not None:
        up = bool(bull.get(d, False))
        for k, o in orders(x).items():
            if not up:
                ok = [s for s in o if prev.get(s, 0) >= 0.9]
                o = ok if len(ok) >= 2 else o
            for j, s in enumerate(o[:2]):
                r = x.loc[s]
                rows[k].append((d, j, r["t5"], r["m5"], r["t10"], r["m10"]))
    prev = x["rb"].to_dict()

out = {"notes": notes}
for k, rr in rows.items():
    P = pd.DataFrame(rr, columns=["d", "k", "t5", "m5", "t10", "m10"]).dropna()
    res = {}
    for part, sel in (("seen", P.d < "2024-01-01"), ("sealed", P.d >= "2024-01-01")):
        o = {}
        for who, j in (("main", 0), ("backup", 1)):
            z = P[sel & (P.k == j)]
            for h in (5, 10):
                xx = z[f"t{h}"] - z[f"m{h}"]
                yrs = xx.groupby(pd.DatetimeIndex(z.d).year).mean()
                o[f"{who}{h}"] = {"n": int(len(z)), "x": round(float(xx.mean() * 100), 2), "net": round(float(z[f"t{h}"].mean() * 100), 2),
                                  "bad": round(float((z[f"t{h}"] < -0.05).mean() * 100), 1), "yrs": int((yrs > 0).sum()), "of": int(len(yrs)),
                                  "t": round(float(xx.iloc[::5].mean() / (xx.iloc[::5].std() / np.sqrt(len(xx.iloc[::5])))), 2) if len(xx) > 20 else None}
        res[part] = o
    out[k] = res
    print(k, json.dumps(res), flush=True)
save("myfield9.json", out)
