"""2.83 study, round 2 (lab_myfield8). Round 1 (lab_myfield7): the model trained on the tradeable move ranked every stock
better (IC 0.088 vs 0.078 before 2024, 0.105 vs 0.096 after) and its picks fell 5%+ less often, but its single first place
earned less over the market (0.70 vs 1.28 before 2024, 0.89 vs 1.15 after, 5 sessions). Round 2 blends the two rankings
(average of the two places, 50/50 and 70/30 toward today's), and also judges the top 5 and top 10 of each ranking. Same
rule: chosen on 2019-2023, 2024 onward reported apart. The scores are saved for later rounds.

Round 1 text: (فيلدي, 28 Dec: «فيلدي محتاج يتحدث من حيث التوقع والتنبؤ»). Written down before it was run.

Idea never tried in the research log: the 5-session model learns the close-to-close move from the pick night, but nobody can
buy at that close. The program's own referee prices a trade at the average (H+L+C)/3 of the session after the pick and sells at
the average h sessions later (engine/referee.raw). Does a model trained on that tradeable move rank better for what a person
really gets? Three models, same features, same walk-forward (a year's model saw only the years before it):
  base = today's target (rank of close -> close 5 sessions later), t5 = rank of the tradeable 5-session move, t10 = rank of the
  tradeable 10-session move (the hold rule of 2.74.0 lands near 10 sessions).
Each judged on the tradeable 5- and 10-session move after the referee's cost, against the average stock of the same nights:
the rank correlation by night (IC), and فيلدي's main pick (the 2.54.1 switch rule on that model's ranking). Chosen on
2019-2023; 2024 onward is reported apart and decides only if it agrees."""
import json
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lab_common import frames, save  # noqa: E402
from engine import costs, forecast, nextday, referee  # noqa: E402

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
T, K = {}, {}
for h in (5, 10):
    T[h] = pd.DataFrame({s: pd.Series(referee.raw(f, h), index=f.index) for s, f in fr.items()}).sort_index()
K = pd.DataFrame({s: pd.Series(referee.cost(f), index=f.index) for s, f in fr.items()}).sort_index() / 100
X0 = nextday.features(fr)
orig = forecast.add_targets


def with_target(h):
    def add(X, frames):
        X = orig(X, frames)
        t = T[h].stack(future_stack=True).reindex(X.index)
        X["n5"] = t
        X["z5"] = (t / (X["sig"] * np.sqrt(5))).clip(-forecast.ZCLIP, forecast.ZCLIP)
        X["k5"] = t.groupby(level="date").rank(pct=True) - 0.5
        return X
    return add


scores = {}
for name, h in (("base", None), ("t5", 5)):
    forecast.add_targets = orig if h is None else with_target(h)
    keep = {}
    forecast.study(fr, fee_rt_pct=fee, X=X0, keep=keep)
    k = next(k for k in keep if k[0] == 5 and k[1] == "lgbm")
    scores[name] = keep[k]["score"]
    print("trained", name, len(scores[name]), flush=True)
forecast.add_targets = orig
import os  # noqa: E402
os.makedirs("lab_out", exist_ok=True)
pd.DataFrame(scores).to_pickle("lab_out/scores8.pkl")
rk = {k: v.groupby(level="date").rank(pct=True) for k, v in scores.items()}
scores["mix50"] = (rk["base"] + rk["t5"]) / 2
scores["mix70"] = 0.7 * rk["base"] + 0.3 * rk["t5"]

C = pd.DataFrame({s: f["close"] for s, f in fr.items()}).sort_index()
mk = (1 + C.pct_change(fill_method=None).clip(-0.25, 0.25).mean(axis=1).fillna(0)).cumprod()
bull = mk > mk.rolling(50).mean()
out = {"notes": notes}
for name, sc in scores.items():
    D = pd.DataFrame({"s": sc})
    D["r"] = D.groupby(level="date")["s"].rank(pct=True)
    res = {}
    for h in (5, 10):
        tr = T[h].stack(future_stack=True).reindex(D.index)
        kc = K.stack(future_stack=True).reindex(D.index)
        D[f"t{h}"] = tr - kc
        D[f"m{h}"] = D.groupby(level="date")[f"t{h}"].transform("mean")
    ic = {h: D.groupby(level="date").apply(lambda d, h=h: d["s"].rank().corr(d[f"t{h}"].rank()) if d[f"t{h}"].notna().sum() >= 20 else np.nan).dropna()
          for h in (5, 10)}
    picks, prev = [], None
    for d, x in D.groupby(level="date"):
        x = x.droplevel(0)
        if len(x) < 20:
            continue
        order = x["r"].sort_values(ascending=False).index.tolist()
        if prev is not None:
            o = order
            if not bool(bull.get(d, False)):
                ok = [s for s in order if prev.get(s, 0) >= 0.9]
                o = ok if len(ok) >= 2 else order
            for k_, s in enumerate(o[:2]):
                r = x.loc[s]
                picks.append((d, k_, r["t5"], r["m5"], r["t10"], r["m10"]))
        prev = x["r"].to_dict()
    P = pd.DataFrame(picks, columns=["d", "k", "t5", "m5", "t10", "m10"]).dropna()
    top = {}
    for n in (5, 10):
        L = D.dropna(subset=["t5"]).groupby(level="date", group_keys=False).apply(lambda x, n=n: x.nlargest(n, "s"))
        g = L.groupby(level="date")
        top[n] = pd.DataFrame({"x5": g["t5"].mean() - g["m5"].mean(), "x10": g["t10"].mean() - g["m10"].mean()})
    for part, sel in (("seen", P.d < "2024-01-01"), ("sealed", P.d >= "2024-01-01")):
        q = P[sel]
        o = {}
        for who, kk in (("main", 0), ("backup", 1)):
            z = q[q.k == kk]
            for h in (5, 10):
                x = z[f"t{h}"] - z[f"m{h}"]
                yrs = x.groupby(pd.DatetimeIndex(z.d).year).mean()
                o[f"{who}{h}"] = {"n": int(len(z)), "net": round(float(z[f"t{h}"].mean() * 100), 2), "x": round(float(x.mean() * 100), 2),
                                  "beat": round(float((x > 0).mean() * 100), 1), "bad": round(float((z[f"t{h}"] < -0.05).mean() * 100), 1),
                                  "yrs": int((yrs > 0).sum()), "of": int(len(yrs))}
        for h in (5, 10):
            i = ic[h][(ic[h].index < "2024-01-01") if part == "seen" else (ic[h].index >= "2024-01-01")]
            o[f"ic{h}"] = round(float(i.mean()), 4)
            o[f"ic{h}_t"] = round(float(i.iloc[::h].mean() / (i.iloc[::h].std() / np.sqrt(len(i.iloc[::h])))), 2) if len(i) > 10 else None
        for n in (5, 10):
            tt = top[n][(top[n].index < "2024-01-01") if part == "seen" else (top[n].index >= "2024-01-01")]
            o[f"top{n}"] = {"x5": round(float(tt.x5.mean() * 100), 2), "x10": round(float(tt.x10.mean() * 100), 2),
                            "yrs5": int((tt.x5.groupby(tt.index.year).mean() > 0).sum())}
        res[part] = o
    out[name] = res
    print(name, json.dumps(res), flush=True)
save("myfield8.json", out)
