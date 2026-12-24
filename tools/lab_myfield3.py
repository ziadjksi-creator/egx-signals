"""2.54 check (adds the per-year falling-market numbers and the switch rule: plain first place in a rising market,
the steady pick in a falling one).
2.54 study (فيلدي, 24 Dec: «طور ذكاء وخيار فيلدي»): with the 5-session forecast now on LightGBM, which daily rule
picks the best main stock and backup out of sample, and how does the pick do when the market is falling? Rules:
the plain first place (in use), a sticky main (keep yesterday's main while it stays in the top 5, so the pick jumps
less), a steady pick (only stocks that were already in the top 10% the night before), and the plain rule on the
scikit-learn trees for comparison. Judged on the next 5 sessions against the average stock, 2019-2026."""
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
dates = sorted(set(D.index.get_level_values("date")))
prev_r5 = None
rows = {k: [] for k in ("top", "sticky", "steady", "switch", "old")}
last_main = None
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
    add("top", order)
    add("old", x["ro"].sort_values(ascending=False).index.tolist())
    if last_main in x.index and last_main in order[:5]:
        st = [last_main] + [s for s in order if s != last_main]
    else:
        st = order
    last_main = st[0]
    add("sticky", st)
    if prev_r5 is not None:
        ok = [s for s in order if prev_r5.get(s, 0) >= 0.9]
        add("steady", ok if len(ok) >= 2 else order)
        add("switch", order if up else (ok if len(ok) >= 2 else order))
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
save("myfield3.json", out)
