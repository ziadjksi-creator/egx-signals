"""2.93 study (29 Dec 2026, «محدث باحدث احدث ال انظمه والطرق»). Written down before it was run.

Newer ways from the 2026 cross-sectional papers that the research log has never tried here:
  * learning to rank: LightGBM's LambdaRank and XE-NDCG objectives, trained night by night (each night is one group, the label
    is the stock's tenth of the night by its 5-session move), so the trees learn the order at the top instead of every number;
  * a diversified ensemble (Diversified Expert Ensemble, arXiv 2611.12389, Nov 2026): different kinds of learner averaged by
    their place in the night: today's trees + ridge + a small neural net (MLP), equal weight.
Baseline = the 5-session model exactly as it trains live (forecast._train, lgbm, 3 seeds), without the next-day blend, which is
left out of every arm alike. The rankers and the net use 1 seed; the baseline with 1 seed is reported too, for a fair look.
Walk-forward by year (a year's model saw only nights before it, minus the horizon and the embargo), 2019-2026.
Judged on the referee's tradeable 5-session move after cost (bought at the next session's average), against the average stock
of the same night: rank correlation by night (IC), the first 10 and the first 1. Adopted only if it beats the live baseline on
2019-2023 on both IC and the first-10 margin; 2024 onward reported apart and must not reverse it."""
import json
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lab_common import frames, save  # noqa: E402
from engine import forecast, nextday  # noqa: E402

fr, notes = frames(fresh=False)
H = 5
X = forecast.add_targets(nextday.features(fr), fr)
forecast._CFG = {**forecast.CFG, **forecast.CFG["by_h"][H]}
C = forecast.cols()
t5 = forecast.tradeable(fr, H)
dates = X.index.get_level_values("date")
ud = np.sort(dates.unique())
years = list(range(2019, int(dates.year.max()) + 1))


def train_rows(start):
    cut_i = np.searchsorted(ud, np.datetime64(start)) - forecast.EMBARGO - H
    tr = X[(dates < ud[cut_i]) & X["z5"].notna() & X["k5"].notna()]
    return tr.iloc[-forecast.MAX_TRAIN:] if len(tr) > forecast.MAX_TRAIN else tr


def ranker(tr, obj, seed=0):
    import lightgbm as lgb
    tr = tr.sort_index(level="date")
    lab = np.clip(((tr["k5"].to_numpy() + 0.5) * 10).astype(int), 0, 9)
    grp = tr.groupby(level="date").size().to_numpy()
    p = forecast.lgbm_params(forecast._CFG["gbm"], {**(forecast._CFG.get("lgbm") or {}), "random_state": seed})
    p.update({"objective": obj, "label_gain": list(range(10)), "lambdarank_truncation_level": 20} if obj == "lambdarank" else {"objective": obj})
    m = lgb.LGBMRanker(**p).fit(tr[C].to_numpy(), lab, group=grp)
    return m


def mlp(tr, seed=0):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    A = np.nan_to_num(tr[C].to_numpy(float))
    sc = StandardScaler().fit(A)
    m = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=4096, learning_rate_init=1e-3, max_iter=15,
                     early_stopping=False, random_state=seed).fit(sc.transform(A), tr["k5"].to_numpy())
    return sc, m


S = {k: [] for k in ("base3", "base1", "lin", "lambdarank", "xendcg", "mlp")}
for yr in years:
    start = pd.Timestamp(f"{yr}-01-01")
    te = X[(dates.year == yr) & X["z5"].notna()]
    if te.empty:
        continue
    A = te[C].to_numpy()
    tr = train_rows(start)
    out = {}
    m = forecast._train(X, H, start, "lgbm")
    out["base3"] = forecast.predict(m, A)
    bag, forecast._CFG["bag"] = forecast._CFG.get("bag"), 1
    out["base1"] = forecast.predict(forecast._train(X, H, start, "lgbm"), A)
    forecast._CFG["bag"] = bag
    out["lin"] = forecast.predict(forecast._train(X, H, start, "lin"), A)
    for obj in ("lambdarank", "rank_xendcg"):
        out["lambdarank" if obj == "lambdarank" else "xendcg"] = ranker(tr, obj).predict(A)
    sc, nn = mlp(tr)
    out["mlp"] = nn.predict(sc.transform(np.nan_to_num(A.astype(float))))
    for k, v in out.items():
        S[k].append(pd.Series(v, index=te.index))
    print("year", yr, len(te), flush=True)

S = {k: pd.concat(v) for k, v in S.items()}
rk = {k: v.groupby(level="date").rank(pct=True) for k, v in S.items()}
S["dee"] = (rk["base3"] + rk["lin"] + rk["mlp"]) / 3
S["dee_rank"] = (rk["base3"] + rk["lambdarank"] + rk["xendcg"] + rk["mlp"]) / 4
S["base_lr"] = (rk["base3"] + rk["lambdarank"]) / 2
__import__("os").makedirs("lab_out", exist_ok=True)
pd.DataFrame(S).to_pickle("lab_out/modern_scores.pkl")

res = {"notes": notes}
for k, s in S.items():
    D = pd.DataFrame({"s": s})
    D["t"] = t5.reindex(D.index).to_numpy()
    D = D.dropna()
    D["m"] = D.groupby(level="date")["t"].transform("mean")
    g = D.groupby(level="date")
    ic = g.apply(lambda d: d["s"].rank().corr(d["t"].rank()) if len(d) >= 20 else np.nan).dropna()
    top = g.apply(lambda d: d.nlargest(10, "s")).droplevel(0)
    one = g.apply(lambda d: d.nlargest(1, "s")).droplevel(0)
    o = {}
    for part, lo, hi in (("seen", "2019-01-01", "2024-01-01"), ("sealed", "2024-01-01", "2100-01-01")):
        def cut(x, lo=lo, hi=hi):
            dd = x.index.get_level_values("date") if isinstance(x.index, pd.MultiIndex) else x.index
            return x[(dd >= lo) & (dd < hi)]
        i5 = cut(ic)
        tp, on = cut(top), cut(one)
        x10 = (tp["t"] - tp["m"]).groupby(level="date").mean()
        x1 = on["t"] - on["m"]
        yrs = x10.groupby(x10.index.year).mean()
        o[part] = {"ic": round(float(i5.mean()), 4), "ic_t": round(float(i5.iloc[::5].mean() / i5.iloc[::5].std() * np.sqrt(len(i5.iloc[::5]))), 2),
                   "x10": round(float(x10.mean() * 100), 3), "x1": round(float(x1.mean() * 100), 3),
                   "bad10": round(float((tp["t"] < -0.05).mean() * 100), 1), "yrs10": int((yrs > 0).sum()), "of": int(len(yrs)),
                   "ic_years": {str(y): round(float(v), 3) for y, v in i5.groupby(i5.index.year).mean().items()}}
    res[k] = o
    print(k, json.dumps(o), flush=True)
save("modern.json", res)
