"""2.56 study (فيلدي, 24 Dec night: «ركز اكتر وحدث»): can the daily main pick get smarter than the 2.54.1 switch rule
(plain first place in a rising market, the steady pick in a falling one)? Variants, each kept inside the same switch rule:
agree = rank by the average of the LightGBM rank and the old scikit-learn rank (two models agreeing),
calm = among the top 3, the one with the calmest last 20 sessions, and calm_bear = calm only in a falling market.
Judged on the next 5 sessions against the average stock, 2019-2026, out of sample."""
import copy
import json
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lab_common import frames, save  # noqa: E402
from engine import costs, forecast, nextday  # noqa: E402

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = nextday.features(fr)
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X0, keep=keep)                      # 2.53.1 setup: 5 sessions on LightGBM
old = copy.deepcopy(forecast.CFG)
for h in old["by_h"].values():
    h.pop("kinds", None)
    h.pop("lgbm", None)
old["by_h"][5]["gbm"] = forecast.CFG_250_GBM
keep_old = {}
forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), keep=keep_old, cfg=old)
X = forecast.add_targets(X0, fr)
k5 = next(k for k in keep if k[0] == 5 and k[1] == "lgbm")
D = (pd.DataFrame({"s5": keep[k5]["score"]}).join(pd.DataFrame({"so": keep_old[(5, "gbm")]["score"]}), how="inner")
     .join(X[["n5"]], how="inner").dropna())
g = D.groupby(level="date")
D["r5"], D["ro"], D["m5"] = g["s5"].rank(pct=True), g["so"].rank(pct=True), g["n5"].transform("mean")
# market trend: equal-weight market of all stocks above or below its 50-session average (as in the breakout study)
C = pd.DataFrame({s: f["close"] for s, f in fr.items()}).sort_index()
mk = (1 + C.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
bull = (mk > mk.rolling(50).mean())
vol = C.pct_change(fill_method=None).rolling(20).std()
dates = sorted(set(D.index.get_level_values("date")))
prev_r5 = None
rows = {k: [] for k in ("switch", "agree", "calm", "calm_bear")}
for d in dates:
    x = D.xs(d, level="date")
    if len(x) < 20:
        continue
    up = bool(bull.get(d, False))

    def add(rule, picks, x=x, d=d, up=up):
        for k, s in enumerate(picks[:2]):
            r = x.loc[s]
            rows[rule].append((d, k, s, r["n5"] - r["m5"], r["n5"], up))
    order = x["r5"].sort_values(ascending=False).index.tolist()
    both = ((x["r5"] + x["ro"]) / 2).sort_values(ascending=False).index.tolist()
    v = vol.loc[d] if d in vol.index else pd.Series(dtype=float)
    calm = sorted(order[:3], key=lambda s: float(v.get(s, np.nan)) if pd.notna(v.get(s, np.nan)) else 9.0)
    calm = calm + [s for s in order if s not in calm]
    if prev_r5 is not None:
        def steady(o, prev=prev_r5):
            ok = [s for s in o if prev.get(s, 0) >= 0.9]
            return ok if len(ok) >= 2 else o
        add("switch", order if up else steady(order))
        add("agree", both if up else steady(both))
        add("calm", calm if up else steady(calm))
        add("calm_bear", order if up else steady(calm))
    prev_r5 = x["r5"].to_dict()


def summ(R):
    yrs = R.groupby(pd.DatetimeIndex(R.d).year)["x5"].mean() * 100
    return {"n": int(len(R)), "x5": round(float(R.x5.mean() * 100), 3), "beat5": round(float((R.x5 > 0).mean() * 100), 1),
            "bad5": round(float((R.n5 < -0.05).mean() * 100), 1), "pos_years": int((yrs > 0).sum()),
            "years": {str(y): round(float(v), 2) for y, v in yrs.items()}}


out = {"notes": notes, "rows": int(len(D)), "bull_share": round(float(np.mean([bull.get(d, False) for d in dates]) * 100), 1)}
for rule, rr in rows.items():
    R = pd.DataFrame(rr, columns=["d", "k", "s", "x5", "n5", "up"])
    o = {}
    for k, lab in ((0, "main"), (1, "backup")):
        q = R[R.k == k]
        o[lab] = summ(q)
        o[lab]["bull"] = summ(q[q.up])
        o[lab]["bear"] = summ(q[~q.up])
        if k == 0:
            o[lab]["switch_pct"] = round(float((q.s != q.s.shift()).mean() * 100), 1)
    out[rule] = o
    print(rule, json.dumps(o), flush=True)
save("myfield4.json", out)
