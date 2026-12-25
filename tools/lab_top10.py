"""2.65.0 study (25 Dec 2026) behind «الرئيسية»: which ten, in what order, and at what price in five sessions.

A buyer reads the list in the evening, buys at the next session's average price and looks at the close of the fifth session;
Thndr's fees on 2,500 EGP a side and 0.1% a side are taken off. Everything is judged on 2019-2026 with models that never saw the year.
What was tried, all of it counted (written down before each step was run):
  1. which ten: 6 rankings x 2 universes. The app's own 5-session ranking on the liquid list gave the best margin over the ordinary
     stock: +0.61% per 5 sessions, 8 of 8 years; +0.63% in nights when the market was under its 50-session average, 7 of 8 years.
     After fees that is +0.19% on average, and -0.26% in falling nights when the ordinary stock lost 0.81%.
  2. the price: 7 versions. A spread learned from how each stock moves (LightGBM on 24 raw volatility measures) beat the plain
     20-session volatility in 7 of 7 years (pinball loss 1.711 -> 1.674 on the ten, t 3.2). A full set of quantile models did as well,
     not better. No version's middle price beat "it stays where it is" (off by 5.3% either way).
  3. confidence: 4 versions of "wins after fees" and 2 orders by it: nothing separates the ten (43-44 in 100 for every place). "Beats the
     ordinary stock of its day" does separate them (said 50/53/55/58/61, real 51/55/57/57/60) and puts the big falls last. That order
     was seen in the data, not planned; it held with 5 different seeds. The differences in average money between places are not proven.
  4. an entry rule for a high next-day price: none needed (the ones that ran up the next day did better, not worse).
This script repeats what the app uses: the served rankings, the study in engine/top10.py, the old range beside the new, and the seeds."""
import json
import math
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
import numpy as np  # noqa: E402

from lab_common import frames, save  # noqa: E402
from engine import corp, forecast, nextday, top10  # noqa: E402

fr, notes = frames(fresh=False)
fr = {s: corp.adjust(f[~f.index.duplicated()])[0] for s, f in fr.items()}
X = nextday.features(fr)
keep = {}
model, rep = forecast.study(fr, X=X, keep=keep)
kinds = tuple(model["horizons"][h]["kind"] for h in ("1", "5"))
X = forecast.add_targets(X, fr)
out = {"notes": notes, "kinds": kinds}
m, out["study"] = top10.train(fr, X, keep, kinds)
print(json.dumps(out["study"], ensure_ascii=False), flush=True)
old = rep["horizons"]["5"][kinds[1]]
out["old_range"] = {k: old.get(k) for k in ("cover80_pct", "cover50_pct", "width80_pct", "big_brier")}
out["seeds"] = []
for s in range(3):   # the same study with other random seeds
    a, b = dict(top10.P_CONF), dict(top10.P_SPREAD)
    top10.P_CONF.update(bagging_seed=100 + s, feature_fraction_seed=200 + s)
    top10.P_SPREAD.update(bagging_seed=300 + s, feature_fraction_seed=400 + s)
    st = top10.train(fr, X, keep, kinds)[1]
    top10.P_CONF, top10.P_SPREAD = a, b
    out["seeds"].append({k: [[g["net_pct"], g["beat_pct"], g["bad_pct"]] for g in st[k]["groups"]] for k in ("all", "down")})
    print(s, out["seeds"][-1], flush=True)
o = top10.outcomes(fr, X.index)
sig = (X["sig"] * math.sqrt(5)).to_numpy()
out["fee_pct"], out["rows"], out["wild_pct"] = round(top10.FEE, 3), int(o["r5"].notna().sum()), round(float(np.nanmedian(sig)) * 100, 2)
save("top10.json", out)
