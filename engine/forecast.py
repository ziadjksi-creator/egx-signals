"""التوقع بالأرقام (2.0): for every liquid EGX stock, the move expected tomorrow and over the next 5 sessions, in %,
with a range and the chance it closes higher; every number shown next to the error it really had on years the
model never saw.

Why this shape (and not a single "target price"):
- a daily stock move is mostly noise; a point forecast alone looks precise and is usually wrong. What a model can
  honestly give is a centre, a range that holds a known share of the time, and a probability. So each stock gets
  a 10-90% range (meant to hold 8 times in 10) and a 25-75% range (meant to hold 5 times in 10), and the share of
  out-of-sample days on which each range really held is printed next to it ("coverage", the conformal idea);
- moves are scaled by the stock's own recent volatility (z = return / (20-day stdev x sqrt(horizon))), so one
  model serves calm banks and wild small caps, and the range widens by itself for a jumpy stock;
- two learners compete on the same walk-forward record: a ridge regression (linear, the strong simple baseline)
  and shallow gradient-boosted trees (non-linear mixes, Gu, Kelly & Xiu 2020). The one with the better
  out-of-sample rank correlation (IC) serves tonight; both scores are kept (champion / challenger);
- walk-forward by calendar year with a purge + embargo (horizon + 5 sessions). The map from a model score to a
  real range / chance is fitted on the PREVIOUS unseen year (like nextday's isotonic calibration), so every number
  in the record was produced the way tonight's is.

Nothing here places a trade, and no range is a promise: an 80% range misses about 1 day in 5 by design.
"""
import datetime as dt
import json
import math
import os

import numpy as np
import pandas as pd

from . import costs, nextday
from .confidence import _export_trees, _tree_predict

# 2.46.0: a third horizon, the next 20 sessions (about a month). Judged walk-forward 2019-2026 on years never trained on
# (tools/lab_fc_h20.py, 22 Dec): ranking strength (IC) 0.121 (t 8.1), the top 10 beat the average stock in all 8 years by
# 1.3% to 2.7% per 20 sessions; on non-overlapping months +1.4%, 7 of 8 years. The simple yardstick (last month's move)
# had no skill (IC -0.04). Same learner and setup as the 5-session model. Shown beside the others; no rule uses it.
HORIZONS = (1, 5, 20)
EMBARGO = nextday.EMBARGO
FIRST_YEAR = nextday.FIRST_YEAR
ZCLIP = 5.0
SIG_FLOOR = 0.004            # 0.4%/day: a stock with almost no recent moves still gets a real range
EDGES = [0, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98, 100]   # score percentiles of the calibration bins
QS = tuple(round(0.05 * i, 2) for i in range(1, 20))   # 5%..95%: the whole shape, so any threshold can be read off
QI = {0.10: 1, 0.25: 4, 0.50: 9, 0.75: 14, 0.90: 17}  # where the shown quantiles sit in QS
FLOW = ["obv20", "upvol10", "clv5", "run", "r1_vol", "r5_vol", "dd20", "hi20"]   # 2.0: order-flow / run features
BIG = 5.0                    # the "big move" line in %, over 5 sessions
MAX_TRAIN = 400_000           # rows per fit (most recent first); keeps a research run inside its time box
TOP = 10
_FLOW = False
# 2.1: longer momentum, market-relative (residual) momentum, lottery/volatility shape, beta, turnover trend, price level
EXTRA = ["roc120", "roc250", "mom12_1", "max20", "min20", "skew60", "beta60", "ivol60", "rmom20", "rmom60", "vratio",
         "turn_tr", "d_lo250", "upshare60", "lprice", "corr60", "hl20",
         # 2.1.1: qlib Alpha158 measures the set lacked (price-volume correlation, days since the 20-day high/low, trend fit)
         "corr_cv20", "cord20", "imax20", "imin20", "rsqr20", "rsqr60", "wvma20"]
# 2.1 training setup, each part kept only because it beat 2.0.2 on every judged year 2023-2026 (lab study, 15 Dec):
# - the target is the stock's place in the day's ranking (cross-sectional percentile), not its scaled return: the
#   model learns "who beats whom", which is what the list is used for, and one wild stock no longer drags the fit;
# - recent years weigh more (half-life 2 years): the market changed after 2022 and the old pull-backs faded;
# - 17 extra measures (EXTRA) and slightly deeper trees.
# 2.6.0: for the next-day forecast, trees grown leaf by leaf (up to 31 leaves, the LightGBM way, inside scikit-learn so
# no new package) with a slower learning rate and more rounds, one model instead of a team of three. Judged walk-forward
# 2019-2026 on years the model never saw, on the server's data: the next-day ranking (IC) rose from 0.122 to 0.134,
# better in all 8 years, and the top-10 margin over the market from 0.76% to 0.81% a day.
# The 5-day forecast keeps the 2.5 setup (by_h): the same change there was a wash (IC 0.120 -> 0.122 but the top-10
# margin 1.12% -> 1.09%, better in 3 years and worse in 4), and a change has to hold up to be taken.
CFG_250_GBM = {"max_iter": 200, "learning_rate": 0.05, "max_depth": 4, "min_samples_leaf": 1500, "l2_regularization": 2.0,
               "max_features": 0.6}
# 2.11.0: the next-day trees get room for more detail (up to 63 leaves, 400 rows a leaf instead of 31 and 800). Picked out
# of 12 setups tried on the same unseen years 2019-2026 (disclosed in the research log): the ranking (IC) 0.131 -> 0.134,
# better in 7 of 8 years; the top-10 margin 0.74% -> 0.77% a day, better in 6 years and worse in 1; the daily list at
# 5,000 EGP after Thndr's real fees better in 5 of 8 years and in all of 2023-2026, worst fall -74% -> -75%.
# 2.16.0: the next-day model is a team of 3 (different random seeds, averaged), like the 5-day one. Checked on the
# server's own history (2.17.0): the research run's ranking (IC) 0.134 -> 0.138 against the 2.10 setup, better in all
# 8 unseen years, the top-10 margin 0.81% -> 0.86% a day; the daily list at 5,000 EGP after Thndr's real fees +0.79% ->
# +0.81% a day, better in 5 of 8 years, worst fall -65% -> -72%. The like-for-like lab (tools/lab_day_ab.py) gives IC
# 0.131 (2.10) / 0.133 (2.11) / 0.136 (2.16). The research run takes about 2 minutes longer.
# 2.33.0: the 5-session ranking also listens to the next-day model: night by night, the stock's place in the 5-session
# ranking plus half its place in the next-day ranking (BLEND1). Judged walk-forward 2019-2026 on years neither model
# trained on (tools/lab_fc_blend.py, 21 Dec): the 5-session ranking (IC) 0.118 -> 0.125, better in all 8 years, and the
# top 10's margin over the average stock 0.90% -> 1.13% per 5 sessions, better in all 8 years. The ranges and the
# chances are then fitted on the blended ranking, the same way as before.
BLEND1 = 0.5
# 2.53.0 (LightGBM, approved by the user on 24 Dec): the 5-session forecast is learned by LightGBM with extremely
# randomised splits (extra_trees) and the next-day model's tree sizes (63 leaves, 400 rows a leaf, 400 rounds), a team of 3.
# Judged walk-forward 2019-2026 on years never trained on, against the 2.52 setup in the same run on the same data
# (tools/lab_lgbm_live.py, 24 Dec): ranking (IC) 0.124 -> 0.132, better in 6 of 8 years; the top 10's margin over the
# average stock 1.07% -> 1.19% per 5 sessions, better in 7 years and level in 1. The same scikit-learn trees at that
# size gave 0.125 / 1.09%, so the gain is LightGBM's. Not taken (no clear gain): LightGBM at the old 5-session size
# (0.125 / 1.07%), plain LightGBM, row bagging (worse); for the month (IC 0.123 -> 0.122, worse in 5 years, though the
# top 10's margin rose 2.08% -> 2.32%); and for the next day (tied ranking, the daily list after fees good in 5 of 8
# years instead of 6). Five setups were tried in all, so part of the gain may be luck; the record on real nights judges.
LGBM_H = {"kinds": ("lin", "lgbm"), "lgbm": {"extra_trees": True}}
CFG_DAY_GBM = {"max_iter": 400, "learning_rate": 0.03, "max_depth": None, "max_leaf_nodes": 63, "min_samples_leaf": 400,
               "l2_regularization": 2.0, "max_features": 0.6}
CFG = {"target": "rank", "half_life": 2.0, "extra": True, "bag": 3, "blend1": BLEND1,
       "gbm": dict(CFG_DAY_GBM),
       "by_h": {5: {"bag": 3, "gbm": dict(CFG_DAY_GBM), **LGBM_H}, 20: {"bag": 3, "gbm": CFG_250_GBM}}}
CFG_250 = {"target": "rank", "half_life": 2.0, "extra": True, "bag": 3, "gbm": CFG_250_GBM}
_CFG = CFG


def cols(flow=False, extra=None):
    extra = _CFG.get("extra") if extra is None else extra
    return list(nextday.FEATS) + list(nextday.MKT_FEATS) + (list(FLOW) if flow else []) + (list(EXTRA) if extra else [])


def _since(C, n, arg):
    """Sessions since the highest (argmax) or lowest (argmin) close of the last n (NaN until n closes exist)."""
    from numpy.lib.stride_tricks import sliding_window_view
    a = C.to_numpy(float)
    out = np.full(a.shape, np.nan)
    if len(a) >= n:
        w = sliding_window_view(np.where(np.isnan(a), -np.inf if arg is np.argmax else np.inf, a), n, axis=0)
        out[n - 1:] = n - 1 - arg(w, axis=-1)
        bad = sliding_window_view(np.isnan(a), n, axis=0).sum(axis=-1) > n // 2
        out[n - 1:][bad] = np.nan
    return pd.DataFrame(out, index=C.index, columns=C.columns)


def _rsqr(C, n):
    """How straight the last n closes ran (R² of log price on time), signed by the direction."""
    t = pd.Series(np.arange(len(C), dtype=float), index=C.index)
    c = np.log(C.where(C > 0)).rolling(n, min_periods=n // 2).corr(t)
    return c ** 2 * np.sign(c)


def extra_features(frames, index):
    """2.1 measures, each a cross-sectional rank among the day's liquid stocks (the rows of `index`), centred on 0."""
    C = nextday._panel(frames, "close")
    L, V = (nextday._panel(frames, k).reindex(C.index) for k in ("low", "volume"))
    H = nextday._panel(frames, "high").reindex(C.index)
    r1 = C / C.shift(1) - 1
    mkt = r1.clip(-0.2, 0.2).mean(axis=1)
    val = C * V
    b60 = r1.rolling(60, min_periods=30).cov(mkt).div(mkt.rolling(60, min_periods=30).var(), axis=0)
    res = r1 - b60.mul(mkt, axis=0)
    raw = {"roc120": C / C.shift(120) - 1, "roc250": C / C.shift(250) - 1, "mom12_1": C.shift(20) / C.shift(250) - 1,
           "max20": r1.rolling(20, min_periods=10).max(), "min20": r1.rolling(20, min_periods=10).min(),
           "skew60": r1.rolling(60, min_periods=30).skew(), "beta60": b60, "ivol60": res.rolling(60, min_periods=30).std(),
           "rmom20": res.rolling(20, min_periods=10).sum(), "rmom60": res.rolling(60, min_periods=30).sum(),
           "vratio": r1.rolling(5, min_periods=3).std() / r1.rolling(60, min_periods=30).std(),
           "turn_tr": val.rolling(5, min_periods=3).mean() / val.rolling(60, min_periods=30).mean(),
           "d_lo250": C / L.rolling(250, min_periods=60).min() - 1,
           "upshare60": (r1 > 0).astype(float).where(r1.notna()).rolling(60, min_periods=30).mean(),
           "lprice": np.log(C.where(C > 0)), "corr60": r1.rolling(60, min_periods=30).corr(mkt),
           "hl20": ((H - L) / C).rolling(20, min_periods=10).mean(),
           "corr_cv20": C.rolling(20, min_periods=10).corr(np.log1p(V)),
           "cord20": r1.rolling(20, min_periods=10).corr(np.log((V / V.shift(1)).replace(0, np.nan))),
           "imax20": _since(C, 20, np.argmax), "imin20": _since(C, 20, np.argmin),
           "rsqr20": _rsqr(C, 20), "rsqr60": _rsqr(C, 60),
           "wvma20": (r1.abs() * V).rolling(20, min_periods=10).std() / (r1.abs() * V).rolling(20, min_periods=10).mean()}
    cols_ = {}
    for k, v in raw.items():
        v = v.replace([np.inf, -np.inf], np.nan).stack(future_stack=True).reindex(index)
        cols_[k] = v.to_numpy(float)
    F = pd.DataFrame(cols_, index=index)
    return (F.groupby(level="date").rank(pct=True) - 0.5).fillna(0.0)


def flow_features(frames, index):
    """Money-flow and run measures the next-day model lacks (2.0, from the study of last week's big risers: they
    came on volume, in runs of several days, often while the market fell). Cross-sectional ranks like nextday's."""
    C = nextday._panel(frames, "close")
    H, L, V = (nextday._panel(frames, k).reindex(C.index) for k in ("high", "low", "volume"))
    r1 = C / C.shift(1) - 1
    sgn = np.sign(r1)
    v20 = V.rolling(20, min_periods=10).sum().replace(0, np.nan)
    rng = (H - L).replace(0, np.nan)
    up = (r1 > 0).astype(float).where(r1.notna())
    run = _run_len(up)
    vrel = V / V.rolling(20, min_periods=10).mean().shift(1).replace(0, np.nan)
    raw = {"obv20": (sgn * V).rolling(20, min_periods=10).sum() / v20,
           "upvol10": (V * (r1 > 0)).rolling(10, min_periods=5).sum() / V.rolling(10, min_periods=5).sum().replace(0, np.nan),
           "clv5": (((C - L) - (H - C)) / rng).rolling(5, min_periods=3).mean(),
           "run": run,
           "r1_vol": r1 * np.log1p(vrel.clip(lower=0)),
           "r5_vol": (C / C.shift(5) - 1) * np.log1p((V.rolling(5).mean() / V.rolling(60, min_periods=20).mean().replace(0, np.nan)).clip(lower=0)),
           "dd20": C / C.rolling(20, min_periods=10).max() - 1,
           "hi20": (C >= H.rolling(20, min_periods=10).max().shift(1)).astype(float).where(C.notna())}
    out = {}
    for k, v in raw.items():
        out[k] = (v.rank(axis=1, pct=True) - 0.5).stack(future_stack=True).reindex(index).fillna(0.0).to_numpy()
    return pd.DataFrame(out, index=index)


def _run_len(up):
    """Consecutive up closes up to today (0 after a down day)."""
    a = up.fillna(0).to_numpy()
    out = np.zeros_like(a)
    for i in range(len(a)):
        out[i] = (out[i - 1] + 1) * a[i] if i else a[i]
    return pd.DataFrame(out, index=up.index, columns=up.columns).where(up.notna())


def add_targets(X, frames):
    """Adds sig (20-day stdev of daily returns, raw), n5 (close -> close 5 sessions later) and the scaled z1, z5."""
    C = nextday._panel(frames, "close")
    r1 = C / C.shift(1) - 1
    sig = r1.rolling(20, min_periods=10).std().clip(lower=SIG_FLOOR)
    n5 = C.shift(-5) / C - 1
    n20 = C.shift(-20) / C - 1
    X = X.copy()
    fl = flow_features(frames, X.index)
    for k in FLOW:
        X[k] = fl[k].to_numpy()
    ex = extra_features(frames, X.index)
    for k in EXTRA:
        X[k] = ex[k].to_numpy()
    X["sig"] = sig.stack(future_stack=True).reindex(X.index)
    X["n5"] = n5.stack(future_stack=True).reindex(X.index)
    X["n20"] = n20.stack(future_stack=True).reindex(X.index)
    X["sig"] = X["sig"].fillna(X["sig"].median() if X["sig"].notna().any() else 0.02)
    for h, col in ((1, "nxt"), (5, "n5"), (20, "n20")):
        X[f"z{h}"] = (X[col] / (X["sig"] * math.sqrt(h))).clip(-ZCLIP, ZCLIP)
        X[f"k{h}"] = X[col].groupby(level="date").rank(pct=True) - 0.5   # 2.1: the day's ranking, the model's target
    return X


def _ret_col(h):
    return {1: "nxt", 20: "n20"}.get(h, "n5")


# ---------- learners
def fit_lin(A, y, w=None, lam=200.0):
    Z1 = np.column_stack([np.ones(len(A)), A])
    wv = np.ones(len(A)) if w is None else np.asarray(w, float)
    R = lam * float(wv.mean()) * np.eye(Z1.shape[1])
    R[0, 0] = 0
    Zw = Z1 * wv[:, None]
    b = np.linalg.solve(Z1.T @ Zw + R, Zw.T @ y)
    return {"kind": "lin", "w": [round(float(x), 6) for x in b]}


def fit_gbm(A, y, w=None):
    """A team of `bag` boosted-tree models, each seeing a random 60% of the measures at every split, averaged.
    The average is stored as one model: the trees of all members with their leaf values divided by the team size."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    n = int(_CFG.get("bag", 1))
    base, trees = 0.0, []
    for seed in range(n):
        m = HistGradientBoostingRegressor(random_state=seed + int(_CFG.get("seed0", 0)), **_CFG["gbm"]).fit(A, y, sample_weight=w)
        b = _export_trees(m)
        base += b["base"] / n
        for t in b["trees"]:
            t["value"] = [v / n for v in t["value"]]
            trees.append(t)
    return {"kind": "gbm", "boost": _compact({"base": base, "trees": trees})}


def _compact(b):
    """Smaller model file: leaf values rounded (far below any effect on a ranking). Split points stay exact:
    rounding them sent about 1 row in 100 down the wrong branch."""
    for t in b["trees"]:
        t["value"] = [round(float(v), 7) for v in t["value"]]
    return b


def predict(m, A):
    A = np.asarray(A, float)
    if m["kind"] == "lin":
        w = np.asarray(m["w"])
        return w[0] + A @ w[1:]
    return _tree_predict(m["boost"], A)


# 2.53 (lab, 24 Dec): LightGBM as a second tree learner, approved by the user on 24 Dec. Its trees are copied into the
# same plain JSON node lists as the scikit-learn ones, so the page, the model file and predict() are unchanged and a
# model file never holds code. Only used where it beats the scikit-learn trees on unseen years (see LGBM_USE).
LGBM_MAP = {"max_iter": "n_estimators", "learning_rate": "learning_rate", "max_leaf_nodes": "num_leaves",
            "min_samples_leaf": "min_child_samples", "l2_regularization": "reg_lambda", "max_features": "feature_fraction_bynode"}


def lgbm_params(g, extra=None):
    """The scikit-learn setup translated to LightGBM's names, plus LightGBM-only options (extra)."""
    p = {LGBM_MAP[k]: v for k, v in g.items() if k in LGBM_MAP and v is not None}
    if g.get("max_depth"):
        p["max_depth"] = int(g["max_depth"])
        p.setdefault("num_leaves", 2 ** int(g["max_depth"]))
    p.setdefault("num_leaves", 31)
    p.update({"verbose": -1, "n_jobs": -1, "deterministic": True, "force_row_wise": True, "use_missing": True,
              "zero_as_missing": False})
    p.update(extra or {})
    return p


def _lgbm_tree(ts):
    """One LightGBM tree (dump_model's nested dict) as flat node lists in the scikit-learn layout, root first."""
    T = {k: [] for k in ("value", "feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf")}

    def add(n):
        i = len(T["value"])
        for k in T:
            T[k].append(0)
        if "leaf_index" in n or "split_feature" not in n:
            T["value"][i], T["is_leaf"][i] = float(n.get("leaf_value", 0.0)), 1
            return i
        if n.get("decision_type", "<=") != "<=":
            raise ValueError("categorical split")
        T["feature_idx"][i], T["num_threshold"][i] = int(n["split_feature"]), float(n["threshold"])
        # NaN goes the default way only when the split learned a missing direction; otherwise LightGBM treats it as 0
        T["missing_go_to_left"][i] = int(bool(n.get("default_left", True))) if n.get("missing_type") == "NaN" \
            else int(0.0 <= float(n["threshold"]))
        T["left"][i] = add(n["left_child"])
        T["right"][i] = add(n["right_child"])
        return i
    add(ts)
    return T


def export_lgbm(booster):
    d = booster.dump_model()
    return {"base": 0.0, "trees": [_lgbm_tree(t["tree_structure"]) for t in d["tree_info"]]}


def fit_lgbm(A, y, w=None):
    """A team of `bag` LightGBM models (different seeds), averaged and stored like fit_gbm's team."""
    import lightgbm as lgb
    n = int(_CFG.get("bag", 1))
    base, trees = 0.0, []
    for seed in range(n):
        p = lgbm_params(_CFG["gbm"], {**(_CFG.get("lgbm") or {}), "random_state": seed + int(_CFG.get("seed0", 0))})
        m = lgb.LGBMRegressor(**p).fit(A, y, sample_weight=w)
        b = export_lgbm(m.booster_)
        base += b["base"] / n
        for t in b["trees"]:
            t["value"] = [v / n for v in t["value"]]
            trees.append(t)
    return {"kind": "gbm", "boost": _compact({"base": base, "trees": trees}), "lib": "lightgbm"}


LEARNERS = {"lin": fit_lin, "gbm": fit_gbm, "lgbm": fit_lgbm}


def _train(X, h, end, kind):
    dates = X.index.get_level_values("date")
    ud = np.sort(dates.unique())
    cut_i = np.searchsorted(ud, np.datetime64(end)) - EMBARGO - h
    if cut_i <= 250:
        return None
    tgt = f"k{h}" if _CFG.get("target") == "rank" else f"z{h}"
    tr = X[(dates < ud[cut_i]) & X[f"z{h}"].notna() & X[tgt].notna()]
    if len(tr) > MAX_TRAIN:
        tr = tr.iloc[-MAX_TRAIN:]
    w = None
    if _CFG.get("half_life"):
        age = (ud[cut_i] - tr.index.get_level_values("date").values).astype("timedelta64[D]").astype(float) / 365.0
        w = 0.5 ** (age / _CFG["half_life"])
    return LEARNERS[kind](tr[cols(_FLOW)].to_numpy(), tr[tgt].to_numpy(), w)


# ---------- calibration: score -> real quantiles of z and the real chance of a rise
def fit_map(s, z, r):
    """s: model scores, z: what really happened (scaled), r: raw return. Bins by score percentile; per bin the real
    quantiles of z, the real share of rises and the bin's mean score (for interpolation)."""
    s, z, r = (np.asarray(v, float) for v in (s, z, r))
    ok = np.isfinite(s) & np.isfinite(z) & np.isfinite(r)
    s, z, r = s[ok], z[ok], r[ok]
    if len(s) < 500:
        return None
    cuts = np.percentile(s, EDGES)
    rows = []
    for i in range(len(EDGES) - 1):
        m = (s >= cuts[i]) & ((s <= cuts[i + 1]) if i == len(EDGES) - 2 else (s < cuts[i + 1]))
        if m.sum() < 50:
            continue
        q = np.quantile(z[m], QS)
        rm = np.clip(r[m], *np.percentile(r, [1, 99]))
        lo_, hi_ = -np.inf, np.inf
        rows.append([float(s[m].mean())] + [[round(float(v), 4) for v in q]] + [round(float((rm > 0).mean()), 4),
                                                                              round(float(z[m].mean()), 4),
                                                                              round(float(np.clip(rm, lo_, hi_).mean()), 5)])
    if len(rows) < 3:
        return None
    rows.sort(key=lambda x: x[0])
    allm = float(np.clip(r, *np.percentile(r, [1, 99])).mean())
    return {"s": [round(x[0], 5) for x in rows], "q": [x[1] for x in rows], "up": [x[2] for x in rows],
            "m": [x[3] for x in rows], "mr": [x[4] for x in rows], "mx": [round(x[4] - allm, 5) for x in rows],
            "qs": list(QS)}


PCT_EDGES = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0001]
# 2.5.2: the 5-session expected move uses extra bands at both ends (2.5% and 5%), so fewer stocks at the very top
# and bottom share one clamped number. Judged on 2019-2026 (tools/lab_edge.py, variant C): squared error,
# calibration and the chance to rise all a little better for 5 sessions; for 1 session it was a little worse, so
# tomorrow's number keeps the usual bands.
PCT_EDGES_FINE = [0, .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .975, 1.0001]
EDGE_YEARS = 3


def _pav(y, w):
    """Weighted pool-adjacent-violators: the closest non-decreasing sequence."""
    blocks = [[float(a), float(b), 1] for a, b in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            ww = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / ww, ww, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, _, n in blocks:
        out += [v] * n
    return out


def fit_edge(rows, rc):
    """2.0: what a place in the night's ranking was really worth: per percentile band of the score (ranked inside
    each day), the average move over that day's average (1-99% clipped), made non-decreasing. Fitted on the
    judged years before the one it is used on (the last 3), so it carries today's weaker edge, not 2019's."""
    if rows is None or len(rows) < 2000:
        return None
    r = rows[rc].to_numpy(float)
    ok = np.isfinite(r)
    rows, r = rows[ok], r[ok]
    r = np.clip(r, *np.percentile(r, [1, 99]))
    ex = r - pd.Series(r, index=rows.index).groupby(level="date").transform("mean").to_numpy()
    pc = rows["pct"].to_numpy(float)
    ps, es, ws, us = [], [], [], []
    edges = PCT_EDGES_FINE if rc == _ret_col(5) else PCT_EDGES
    for a, b in zip(edges[:-1], edges[1:]):
        m = (pc > a) & (pc <= b)
        if m.sum() < 100:
            continue
        ps.append(float(pc[m].mean()))
        es.append(float(ex[m].mean()))
        ws.append(float(m.sum()))
        us.append(float((r[m] > 0).mean()))   # the real share that rose (an unchanged close is not a rise)
    if len(ps) < 4:
        return None
    e = _pav(es, ws)
    # 2.5.0: bands pooled into one value become one point at their weighted centre, so the map is a line between
    # pools instead of a flat step: on the live list ~14 stocks in a row showed the same +0.84%. Judged on 2019-2026
    # (tools/lab_edge.py): the squared error and the calibration error are a little lower on both horizons, the
    # chance to rise is unchanged (it keeps its own band centres in "pu").
    P, E, i = [], [], 0
    while i < len(e):
        j = i
        while j + 1 < len(e) and abs(e[j + 1] - e[i]) < 1e-12:
            j += 1
        P.append(float(np.average(ps[i:j + 1], weights=ws[i:j + 1])))
        E.append(e[i])
        i = j + 1
    return {"p": [round(v, 4) for v in P], "e": [round(v, 5) for v in E], "pu": [round(v, 4) for v in ps],
            "u": [round(v, 4) for v in us]}


def edge_up(ed, pct):
    return np.interp(np.asarray(pct, float), np.asarray(ed.get("pu", ed["p"])), np.asarray(ed["u"]))


def apply_edge(ed, pct, dr):
    return np.interp(np.asarray(pct, float), np.asarray(ed["p"]), np.asarray(ed["e"])) + (dr or 0.0)


def fit_res(rows, rc, h):
    """2.0: the spread around the expected move. Per percentile band of the night's ranking, the real quantiles of
    (move - expected move) / the stock's own scale, over the judged years before (the last 3). Centring the range
    on the calibrated expected move keeps the number, the range and the chances telling one story."""
    if rows is None or len(rows) < 2000:
        return None
    k = rows["sig"].to_numpy(float) * math.sqrt(h)
    zr = (rows[rc].to_numpy(float) - rows["avg_r"].to_numpy(float)) / k
    pc = rows["pct"].to_numpy(float)
    ok = np.isfinite(zr) & np.isfinite(pc)
    zr, pc = np.clip(zr[ok], -3 * ZCLIP, 3 * ZCLIP), pc[ok]
    ps, qq = [], []
    for a, b in zip(PCT_EDGES[:-1], PCT_EDGES[1:]):
        m = (pc > a) & (pc <= b)
        if m.sum() < 200:
            continue
        ps.append(round(float(pc[m].mean()), 4))
        qq.append([round(float(v), 4) for v in np.quantile(zr[m], QS)])
    if len(ps) < 4:
        return None
    return {"p": ps, "q": qq}


def apply_res(rm, pct, centre_z):
    """The 19 quantiles of the scaled move for each stock: its band's spread, shifted to its expected move."""
    pct = np.asarray(pct, float)
    Q = np.asarray(rm["q"])
    qs = np.column_stack([np.interp(pct, np.asarray(rm["p"]), Q[:, j]) for j in range(Q.shape[1])])
    return np.sort(qs, axis=1) + np.asarray(centre_z, float)[:, None]


# ---------- 2.87.0: the range and the chances for the move a person can really trade
# tools/lab_calib.py (28 Dec 2026, chosen on 2019-2023, 2024 onward apart): the range and «يطلع X من 10» above are honest for
# the close-to-close move, but nobody buys at the pick night's close. Judged on the referee's trade (bought at the next
# session's average, sold at the average h sessions later, after Thndr's fee and the price gap), the night's first 10 for 5
# sessions said «يطلع» 52 in 100 where 42 made money before 2024 (55 vs 43 after), and their 8-in-10 range held 76% (75%),
# missing mostly below. The same bands fitted on that tradeable move: 37 vs 42 (42 vs 43), the range 79% (80%), and a better
# Brier score on both parts; the same for tomorrow (said 50, made money 28; now 25 vs 28). For 20 sessions the new numbers were
# no better before 2024, so the month keeps its own. `trade` is per place in the night's ranking (the PCT_EDGES bands) over the
# last 3 judged years: the 10/50/90% of (tradeable move after cost) / the stock's own swing, the share that made money and the
# share that made 5% or more.
TRADE_H = (1, 5)
_TRADE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "forecast_trade.json")
_TRADE_SEED = None


def tradeable(frames, h):
    """The referee's trade for every stock and night, after its cost (a fraction, not %), stacked by (date, stock)."""
    from . import referee
    T = pd.DataFrame({s: pd.Series(referee.raw(f, h), index=f.index) - pd.Series(referee.cost(f), index=f.index) / 100
                      for s, f in frames.items()}).sort_index()
    return T.stack(future_stack=True)


def fit_trade(rows, t, h):
    if rows is None or t is None or len(rows) < 2000:
        return None
    k = rows["sig"].to_numpy(float) * math.sqrt(h)
    tr = t.reindex(rows.index).to_numpy(float)
    pc = rows["pct"].to_numpy(float)
    ok = np.isfinite(tr) & np.isfinite(k) & (k > 0) & np.isfinite(pc)
    z, tr, pc = tr[ok] / k[ok], tr[ok], pc[ok]
    out = {"a": [], "b": [], "z": [], "win": [], "big": []}
    for a, b in zip(PCT_EDGES[:-1], PCT_EDGES[1:]):
        m = (pc > a) & (pc <= b)
        if m.sum() < 300:
            continue
        out["a"].append(a)
        out["b"].append(b)
        out["z"].append([round(float(v), 4) for v in np.quantile(z[m], [0.1, 0.5, 0.9])])
        out["win"].append(round(float((tr[m] > 0).mean()), 4))
        out["big"].append(round(float((tr[m] >= BIG / 100).mean()), 4))
    return out if len(out["a"]) >= 4 else None


def trade_seed(hk):
    """The bands the study saved last (data/forecast_trade.json), for a model trained before 2.87.0."""
    global _TRADE_SEED
    if _TRADE_SEED is None:
        try:
            _TRADE_SEED = json.load(open(_TRADE_FILE, encoding="utf-8")).get("h") or {}
        except (OSError, ValueError):
            _TRADE_SEED = {}
    return _TRADE_SEED.get(str(hk))


def apply_trade(tb, pct, k):
    """Per stock: (lo, mid, hi) in %, the chance to make money and to make 5% or more, after cost. None outside the bands."""
    a, b, Z = np.asarray(tb["a"]), np.asarray(tb["b"]), np.asarray(tb["z"])
    out = []
    for p, kk in zip(np.asarray(pct, float), np.asarray(k, float)):
        j = np.nonzero((p > a) & (p <= b))[0]
        if not len(j) or not np.isfinite(kk):
            out.append(None)
            continue
        j = int(j[0])
        out.append((round(float(Z[j][0] * kk * 100), 2), round(float(Z[j][1] * kk * 100), 2), round(float(Z[j][2] * kk * 100), 2),
                    round(tb["win"][j] * 100, 1), round(tb["big"][j] * 100, 1)))
    return out


def blend_scores(s5, s1, dates, w):
    """2.33.0: the night's place in the 5-session ranking plus w times its place in the next-day ranking (a stock
    the next-day model has no score for sits in the middle of that ranking)."""
    r5 = pd.Series(np.asarray(s5, float), index=dates).groupby(level=0).rank(pct=True).to_numpy()
    r1 = pd.Series(np.asarray(s1, float), index=dates).groupby(level=0).rank(pct=True).to_numpy()
    return r5 + w * np.where(np.isfinite(r1), r1, 0.5)


def day_pct(score, dates):
    return pd.Series(np.asarray(score, float), index=dates).groupby(level=0).rank(pct=True).to_numpy()


def drift(X, h, before):
    """The typical move of any stock over h sessions in the 3 years before a date (1-99% clipped): the level the
    score's excess is added to. A single year's level swings with the market (a bull year told the next year's
    stocks they would all rise), so the map keeps only each score's edge over the year's average."""
    rc = _ret_col(h)
    d = X.index.get_level_values("date")
    # only moves already over by then: 20 sessions are about 28 days (2.69.0; it was 10 days for every horizon)
    w = X.loc[(d < before - pd.Timedelta(days=max(10, round(1.5 * h)))) & (d >= before - pd.Timedelta(days=3 * 365)), rc].dropna().to_numpy()
    if len(w) < 1000:
        return None
    return round(float(np.clip(w, *np.percentile(w, [1, 99])).mean()), 5)


def apply_map(mp, s):
    """Returns (the 19 quantiles of z for each score, P(rise)). Quantiles interpolated between bin centres."""
    s = np.asarray(s, float)
    xs = np.asarray(mp["s"])
    Q = np.asarray(mp["q"])
    qs = np.column_stack([np.interp(s, xs, Q[:, j]) for j in range(Q.shape[1])])
    qs = np.sort(qs, axis=1)
    up = np.interp(s, xs, np.asarray(mp["up"]))
    return qs, up


def mean_ret(mp, s, dr=None):
    """2.0.1: the expected move as a plain return: the real average move (1st-99th percentile) of the previous
    unseen year's stocks with this score. Scaling the average z by each stock's own volatility (mean_z) told the
    wildest stocks they would move 3x what such stocks really did; this is calibrated by construction."""
    if not mp.get("mr"):
        return None
    if dr is not None and mp.get("mx"):
        return np.interp(np.asarray(s, float), np.asarray(mp["s"]), np.asarray(mp["mx"])) + dr
    return np.interp(np.asarray(s, float), np.asarray(mp["s"]), np.asarray(mp["mr"]))


def mean_z(mp, s):
    """The real average scaled move of stocks with this score (the centre the top-10 record measures; the median
    sits lower because big up days are bigger than big down days)."""
    if not mp.get("m"):
        return np.interp(np.asarray(s, float), np.asarray(mp["s"]), np.asarray(mp["q"])[:, QI[0.5]])
    return np.interp(np.asarray(s, float), np.asarray(mp["s"]), np.asarray(mp["m"]))


def p_above(qs, zt):
    """P(z >= zt) read off the 19 quantiles (linear between them, 2.5% beyond the ends)."""
    lv = np.asarray(QS)
    out = np.empty(len(qs))
    for i in range(len(qs)):
        q = qs[i]
        if zt[i] <= q[0]:
            out[i] = 1 - lv[0] / 2
        elif zt[i] >= q[-1]:
            out[i] = (1 - lv[-1]) / 2
        else:
            out[i] = 1 - float(np.interp(zt[i], q, lv))
    return out


def _sel(qs):
    return {k: qs[:, j] for k, j in (("q10", QI[0.10]), ("q25", QI[0.25]), ("q50", QI[0.50]), ("q75", QI[0.75]), ("q90", QI[0.90]))}


# ---------- the honest record
def _t(s):
    s = pd.Series(s).dropna()
    return round(float(s.mean() / (s.std(ddof=1) / math.sqrt(len(s)))), 2) if len(s) > 2 and s.std(ddof=1) > 0 else None


def _metrics(te, h, fee_rt_pct):
    rc = _ret_col(h)
    r = te[rc].to_numpy()
    k = te["sig"].to_numpy() * math.sqrt(h)
    lo, q25, mid, q75, hi = (te[c].to_numpy() * k for c in ("q10", "q25", "q50", "q75", "q90"))
    up = te["p_up"].to_numpy()
    avg = te["avg_r"].to_numpy() if "avg_r" in te else te["avg_z"].to_numpy() * k
    yu = (r > 0).astype(float)
    dq = pd.qcut(pd.Series(avg).rank(method="first"), 10, labels=False).to_numpy()
    avg_rel = [{"said_pct": round(float(avg[dq == b].mean()) * 100, 2), "real_pct": round(float(r[dq == b].mean()) * 100, 2)}
               for b in range(10) if (dq == b).any()]
    base_up = te["base_prior"].to_numpy()
    g = te.groupby(level="date")
    ic = g.apply(lambda d: d["score"].rank().corr(d[rc].rank()) if len(d) >= 10 else np.nan).dropna()
    # with a 5-session horizon, overlapping days are not independent: the t-stat uses every 5th day
    ic_t = _t(ic.iloc[::h]) if h > 1 else _t(ic)
    top = g.apply(lambda d: d.nlargest(TOP, "score")).droplevel(0)
    bot = g.apply(lambda d: d.nsmallest(TOP, "score")).droplevel(0)
    top_r = top.groupby(level="date")[rc].mean()
    mkt_r = g[rc].mean().reindex(top_r.index)
    ex = (top_r - mkt_r).dropna()
    net = (top_r - fee_rt_pct / 100).dropna()
    yrs = {}
    for yr, d in te.groupby(te.index.get_level_values("date").year):
        icy = ic[ic.index.year == yr]
        tp = top[top.index.get_level_values("date").year == yr]
        rr = d[rc].to_numpy()
        kk = d["sig"].to_numpy() * math.sqrt(h)
        yrs[str(yr)] = {"ic": round(float(icy.mean()), 3) if len(icy) else None,
                        "cover80_pct": round(float(np.mean((rr >= d["q10"] * kk) & (rr <= d["q90"] * kk)) * 100), 1),
                        "top_pct": round(float(tp[rc].mean() * 100), 2) if len(tp) else None,
                        "mkt_pct": round(float(d[rc].mean() * 100), 2)}
    yb = (r >= BIG / 100).astype(float)
    pb = te["p_big"].to_numpy()
    bq = pd.qcut(pd.Series(pb).rank(method="first"), 10, labels=False).to_numpy()
    big_rel = [{"said_pct": round(float(pb[bq == b].mean()) * 100, 1), "real_pct": round(float(yb[bq == b].mean()) * 100, 1),
                "n": int((bq == b).sum())} for b in range(10) if (bq == b).any()]
    # 2.10: the chance-to-rise check, in fifths: "we said X in 10 would rise, and Y in 10 really did"
    uq = pd.qcut(pd.Series(up).rank(method="first"), 5, labels=False).to_numpy()
    up_rel = [{"said_pct": round(float(up[uq == b].mean()) * 100, 1), "real_pct": round(float(yu[uq == b].mean()) * 100, 1),
               "n": int((uq == b).sum())} for b in range(5) if (uq == b).any()]
    return {
        "up_rel": up_rel,
        "big_base_pct": round(float(yb.mean() * 100), 2), "big_brier": round(float(np.mean((pb - yb) ** 2)), 5),
        "big_brier_ref": round(float(np.mean((te["big_prior"].to_numpy() - yb) ** 2)), 5),
        "big_top_decile_real_pct": big_rel[-1]["real_pct"] if big_rel else None, "big_rel": big_rel, "avg_rel": avg_rel,
        "rmse_avg_pct": round(float(np.sqrt(np.mean((r - avg) ** 2))) * 100, 3), "rmse_zero_pct": round(float(np.sqrt(np.mean(r ** 2))) * 100, 3),
        "rows": int(len(te)), "days": int(te.index.get_level_values("date").nunique()),
        "ic_mean": round(float(ic.mean()), 4), "ic_t": ic_t, "ic_pos_days_pct": round(float((ic > 0).mean() * 100), 1),
        "cover80_pct": round(float(np.mean((r >= lo) & (r <= hi)) * 100), 1),
        "cover50_pct": round(float(np.mean((r >= q25) & (r <= q75)) * 100), 1),
        "width80_pct": round(float(np.median(hi - lo) * 100), 2),
        "mae_model_pct": round(float(np.mean(np.abs(r - mid)) * 100), 3),
        "mae_zero_pct": round(float(np.mean(np.abs(r)) * 100), 3),
        "dir_hit_pct": round(float(np.mean(np.sign(mid[np.abs(mid) > 1e-9]) == np.sign(r[np.abs(mid) > 1e-9])) * 100), 1),
        "up_brier": round(float(np.mean((up - yu) ** 2)), 4), "up_brier_ref": round(float(np.mean((base_up - yu) ** 2)), 4),
        "up_base_pct": round(float(yu.mean() * 100), 1),
        "top_ret_pct": round(float(top_r.mean() * 100), 3), "mkt_ret_pct": round(float(mkt_r.mean() * 100), 3),
        "bottom_ret_pct": round(float(bot.groupby(level="date")[rc].mean().mean() * 100), 3),
        "top_excess_pct": round(float(ex.mean() * 100), 3), "top_excess_t": _t(ex.iloc[::h]) if h > 1 else _t(ex),
        "top_hit_up_pct": round(float((top[rc] > 0).mean() * 100), 1),
        "top_net_pct": round(float(net.mean() * 100), 3), "top_net_t": _t(net.iloc[::h]) if h > 1 else _t(net),
        "years": yrs,
    }


def _until(p, ends):
    """A judged year's rows up to the last night whose outcome was known before the next year began."""
    d = p.index.get_level_values("date")
    return p[d <= ends[int(d.year.min())]]


def study(frames, fee_rt_pct=0.67, X=None, kinds=None, first_year=FIRST_YEAR, flow=False, keep=None, cfg=None):
    """Walk-forward for both horizons and both learners. Returns (model, report). cfg: the training setup (CFG)."""
    X = nextday.features(frames) if X is None else X
    X = add_targets(X, frames)
    dates = X.index.get_level_values("date")
    years = [y for y in sorted(set(dates.year)) if y >= first_year]
    global _FLOW, _CFG
    _FLOW = flow
    _CFG = cfg or CFG
    model, rep = {"feats": cols(flow), "horizons": {}, "cfg": {k: v for k, v in _CFG.items() if k not in ("gbm", "by_h")}}, \
        {"horizons": {}, "fee_rt_pct": fee_rt_pct, "cfg": _CFG}
    if not years:
        return model, rep
    base = _CFG
    ud_ = np.sort(dates.unique())
    day_oos = {}
    trade_t = {}   # 2.86.0: the tradeable move after cost, by horizon
    s1_all = {}   # 2.33.0: the next-day model's out-of-sample score of every judged and warm-up year, by learner
    for h in HORIZONS:
        _CFG = {**base, **(base.get("by_h") or {}).get(h, {})}   # 2.6.0: a horizon can keep its own training setup
        rc = _ret_col(h)
        hrep = {}
        best = None
        ch1 = (rep["horizons"].get("1") or {}).get("chosen")
        for kind in (kinds or tuple(_CFG.get("kinds") or ("lin", "gbm"))):
            bk = kind if kind in s1_all else ch1   # 2.53.0: the 5-session model blends with the served next-day model
            parts, prev_map, ends = [], None, {}
            for yr in [years[0] - 1] + years:
                start = pd.Timestamp(f"{yr}-01-01")
                m = _train(X, h, start, kind)
                if m is None:
                    continue
                te = X[(dates.year == yr) & X[f"z{h}"].notna()]
                if te.empty:
                    continue
                s = predict(m, te[cols(_FLOW)].to_numpy())
                # 2.69.0: what this year teaches the next one stops at the last night whose outcome was known when it began
                nx = int(np.searchsorted(ud_, np.datetime64(f"{yr + 1}-01-01")))
                ends[yr] = ud_[max(nx - h - 1, 0)] if nx < len(ud_) else ud_[-1]
                if h == 1:
                    s1_all.setdefault(kind, []).append(pd.Series(s, index=te.index))
                elif h == 5 and _CFG.get("blend1") and s1_all.get(bk):
                    s = blend_scores(s, pd.concat(s1_all[bk]).reindex(te.index).to_numpy(), te.index.get_level_values("date"), _CFG["blend1"])
                if prev_map is not None and yr >= years[0]:
                    qs, up = apply_map(prev_map, s)
                    trn = X[(dates < start) & X[rc].notna()]
                    zt = (BIG / 100) / (te["sig"].to_numpy() * math.sqrt(h))
                    big_prior = float((trn[rc] >= BIG / 100).mean())
                    pct = day_pct(s, te.index.get_level_values("date"))
                    prior = [_until(p_, ends) for p_ in parts if p_.index.get_level_values("date").year.min() >= yr - EDGE_YEARS]
                    ed = fit_edge(pd.concat(prior)[["pct", rc]] if prior else None, rc)
                    dr = drift(X, h, start)
                    avg_r = apply_edge(ed, pct, dr) if ed else mean_ret(prev_map, s, dr)
                    k = te["sig"].to_numpy() * math.sqrt(h)
                    rm = fit_res(pd.concat(prior)[["pct", rc, "avg_r", "sig"]] if (prior and ed) else None, rc, h)
                    if rm:
                        qs = apply_res(rm, pct, avg_r / k)
                        up = edge_up(ed, pct)
                    parts.append(te.assign(score=s, pct=pct, **_sel(qs), p_up=up, avg_z=mean_z(prev_map, s), avg_r=avg_r, base_prior=float((trn[rc] > 0).mean()),
                                           p_big=p_above(qs, zt), big_prior=big_prior))
                kn = np.asarray(te.index.get_level_values("date") <= ends[yr])
                prev_map = fit_map(s[kn], te[f"z{h}"].to_numpy()[kn], te[rc].to_numpy()[kn])
            if not parts:
                continue
            oos = pd.concat(parts)
            if keep is not None:   # a study tool can ask for the out-of-sample night-by-night numbers
                keep[(h, kind)] = oos[["score", "pct", "avg_r"]]
            if h == 1:
                day_oos[kind] = oos["score"]
            met = _metrics(oos, h, fee_rt_pct)
            met["first_year"] = int(years[0])
            hrep[kind] = met
            if best is None or met["ic_mean"] > hrep[best]["ic_mean"]:
                best = kind
            hrep[kind]["_map"] = prev_map
            last = [_until(p_, ends) for p_ in parts if p_.index.get_level_values("date").year.min() > years[-1] - EDGE_YEARS]
            hrep[kind]["_edge"] = fit_edge(pd.concat(last)[["pct", rc]] if last else None, rc)
            hrep[kind]["_res"] = fit_res(pd.concat(last)[["pct", rc, "avg_r", "sig"]] if last else None, rc, h)
            if h in TRADE_H and last:
                try:
                    if h not in trade_t:
                        trade_t[h] = tradeable(frames, h)
                    hrep[kind]["_trade"] = fit_trade(pd.concat(last)[["pct", "sig"]], trade_t[h], h)
                except Exception:  # noqa: BLE001
                    hrep[kind]["_trade"] = None
        if best is None:
            continue
        # tonight's model: the champion, trained on everything; its map = the last judged year's
        mt = _train(X, h, dates.max() + pd.Timedelta(days=1), best)
        mp = hrep[best].pop("_map")
        ed = hrep[best].pop("_edge", None)
        res = hrep[best].pop("_res", None)
        trade = hrep[best].pop("_trade", None)
        for k in hrep:
            hrep[k].pop("_map", None)
            hrep[k].pop("_edge", None)
            hrep[k].pop("_res", None)
            hrep[k].pop("_trade", None)
        model["horizons"][str(h)] = {"model": mt, "map": mp, "drift": drift(X, h, dates.max() + pd.Timedelta(days=1)), "edge": ed,
                                     "res": res if ed else None, "kind": best, "trade": trade,
                                     "blend1": (_CFG.get("blend1") or 0) if (h == 5 and s1_all.get(best if best in s1_all else ch1)) else 0,
                                     "blend_kind": best if best in s1_all else ch1}
        hrep["chosen"] = best
        rep["horizons"][str(h)] = hrep
    _CFG = base
    ch1 = (rep["horizons"].get("1") or {}).get("chosen")
    if ch1 in day_oos:
        try:
            rep["day"] = day_by_capital(day_oos[ch1], frames)
        except Exception:  # noqa: BLE001
            rep["day"] = None
    rep["trained_until"] = str(pd.Timestamp(dates.max()).date())
    rep["n_feats"] = len(cols(flow))
    rep["embargo"] = EMBARGO
    rep["method"] = ("volatility-scaled return forecast (ridge vs gradient-boosted trees, the better out-of-sample IC "
                     "serves), walk-forward by year with a horizon+embargo purge; ranges and chances from the "
                     "previous unseen year's real outcomes; from 2.0 the expected move is what that place in the night's ranking "
                     "really made over the last 3 judged years, and the ranges are that place's real spread around it")
    return model, rep


# 2.50: "why this number" for the 5-session model. Each measure in turn is set to the day's middle value (0 for the
# ranked measures) for every stock, and the change in the score is that measure's push for that stock (occlusion).
# The 3 biggest pushes are kept with the stock's own value, so the page can say "fell a lot over the last month,
# which lifts the forecast". Market-wide measures are left out (the same for every stock). What the model weighs,
# not a proven cause.
def explain(m, A, sc, feats, k=3):
    skip = set(nextday.MKT_FEATS)
    js = [j for j, c in enumerate(feats) if c not in skip]
    if not js or len(A) == 0:
        return None
    n = len(A)
    big = np.repeat(A[None, :, :], len(js), axis=0)
    for t_, j in enumerate(js):
        big[t_, :, j] = 0.0
    alt = predict(m, big.reshape(-1, A.shape[1])).reshape(len(js), n)
    push = sc[None, :] - alt
    out = []
    for i in range(n):
        o = np.argsort(-np.abs(push[:, i]))[:k]
        out.append([[feats[js[t_]], round(float(push[t_, i]), 4), round(float(A[i, js[t_]]), 3)] for t_ in o if abs(push[t_, i]) > 1e-6])
    return out


# 2.62.0: how far the price has already moved, in the middle case, between tonight's close (what every forecast is counted from)
# and the next session's average price (what a person pays), by place in the 5-session ranking. Years 2023-2026, unseen.
GAP_NEXT = ((1, 0.69), (3, 0.49), (5, 0.34), (10, 0.25), (20, 0.23), (40, 0.18), (70, 0.11))


def gap_next(rank):
    return next((g for r, g in GAP_NEXT if rank <= r), 0.0)


def today(model, frames, rep=None, day=None, X=None, prices=None, only=None):
    """Tonight's numbers for every liquid stock: per horizon the centre, 80% and 50% ranges (in %, and as prices),
    the chance of a rise, and the record's real coverage next to them."""
    if not model or not model.get("horizons"):
        return []
    X = nextday.features(frames) if X is None else X
    if X.empty:
        return []
    X = add_targets(X, frames)
    last = X.index.get_level_values("date").max()
    if day and str(pd.Timestamp(last).date()) != day:
        return []
    T = X.xs(last, level="date")
    fc = model.get("feats") or cols()
    if any(c not in T.columns for c in fc):
        return []
    A = T[fc].to_numpy()
    out = {s: {"s": s} for s in T.index}
    why = None
    for hk, hm in model["horizons"].items():
        h = int(hk)
        if not hm.get("model") or not hm.get("map"):
            continue
        sc = predict(hm["model"], A)
        if h == 5:
            why = explain(hm["model"], A, sc, fc)
        h1m = model["horizons"].get("1") or {}
        if h == 5 and hm.get("blend1") and h1m.get("model") and h1m.get("kind", hm.get("kind")) == hm.get("blend_kind", hm.get("kind")):
            d0 = pd.Index([last] * len(sc))
            sc = blend_scores(sc, predict(h1m["model"], A), d0, hm["blend1"])
        qs, up = apply_map(hm["map"], sc)
        k = T["sig"].to_numpy() * math.sqrt(h)
        pr = pd.Series(sc).rank(pct=True).to_numpy()
        mr = apply_edge(hm["edge"], pr, hm.get("drift")) if hm.get("edge") else mean_ret(hm["map"], sc, hm.get("drift"))
        if hm.get("res") and mr is not None:
            qs = apply_res(hm["res"], pr, mr / k)
            up = edge_up(hm["edge"], pr) if hm["edge"].get("u") else p_above(qs, np.zeros(len(qs)))
        sel = _sel(qs)
        pbig = p_above(qs, (BIG / 100) / k)
        pdrop = 1 - p_above(qs, -(BIG / 100) / k)
        pct = {q: np.round(v * k * 100, 2) for q, v in sel.items()}
        avg = np.round((mr if mr is not None else mean_z(hm["map"], sc) * k) * 100, 2)
        tb = (hm.get("trade") or trade_seed(h)) if h in TRADE_H else None
        try:
            tv = apply_trade(tb, pr, k) if tb else [None] * len(sc)
        except Exception:  # noqa: BLE001  (a broken band file must not stop tonight's forecast)
            tv = [None] * len(sc)
        for i, s in enumerate(T.index):
            out[s][f"h{h}"] = {"avg": float(avg[i]), "mid": float(pct["q50"][i]), "lo": float(pct["q10"][i]), "hi": float(pct["q90"][i]),
                               "lo50": float(pct["q25"][i]), "hi50": float(pct["q75"][i]),
                               "up": round(float(up[i]) * 100, 1), "big": round(float(pbig[i]) * 100, 1),
                               "drop": round(float(pdrop[i]) * 100, 1), "score": round(float(sc[i]), 4)}
            if tv[i]:
                out[s][f"h{h}"].update(dict(zip(("tlo", "tmid", "thi", "win", "tbig"), tv[i])))
    close = nextday._panel(frames, "close")
    for s, x in out.items():
        px = (prices or {}).get(s) or (float(close[s].dropna().iloc[-1]) if s in close and close[s].notna().any() else None)
        if px:
            x["px"] = round(px, 3)
            for hk in ("h1", "h5", "h20"):
                if hk in x:
                    x[hk]["px_lo"] = round(px * (1 + x[hk]["lo"] / 100), 3)
                    x[hk]["px_mid"] = round(px * (1 + x[hk]["mid"] / 100), 3)
                    x[hk]["px_hi"] = round(px * (1 + x[hk]["hi"] / 100), 3)
        row = T.loc[s]
        if row.get("lim_up", 0) > 0.5:
            x["lock"] = "up"
        elif row.get("lim_dn", 0) > 0.5:
            x["lock"] = "dn"
        x["sig"] = round(float(row["sig"]) * 100, 2)
        if "tier" in row and row["tier"] == row["tier"]:
            x["lim"] = int(round(float(row["tier"]) * 100))   # 2.15: the stock's daily price band (5, 10 or 20%)
    if why is not None:
        for i, s in enumerate(T.index):
            if why[i]:
                out[s]["why"] = why[i]
    res = [x for x in out.values() if ("h5" in x or "h1" in x) and (only is None or x["s"] in only)]
    res.sort(key=lambda x: (-(x.get("h5", {}).get("score", -9)), -(x.get("h5", {}).get("avg", -99))))
    for i, x in enumerate(res):
        x["rank"] = i + 1
        for hk in ("h1", "h5", "h20"):
            if hk in x:
                x[hk]["gap"] = gap_next(i + 1)
    return res


# ---------- 2.7.0 التداول اليومي: the next-day list traded every session, judged on years the model never saw
# Tonight's top DAY["k"] by the next-day score are bought at tomorrow's open and kept while they stay in the top k; one
# that drops out is sold at the next open (fees only on the changes). No new buys while the market (every stock in the
# list, equal weight) is under its 50-session average; then the account sits in cash. A stock that opens at +9% or more
# is skipped: at the limit there is usually nobody selling. Chosen in the lab (15 Dec, 2019-2026 unseen): buying at
# the close isn't possible after the list comes out, and buying at the open and selling the same close lost after fees
# in 6 years of 8; keeping the names while they stay on top cut the fees by about a seventh, and the market rule cut
# the worst fall from about -90% to about -69%.
# 2.7.2: the cost is Thndr's real one on each stock's share of the account (2 EGP a order is a lot on small sums),
# plus our usual 0.10% a side for the fill at the open. Judged that way, 2 names beat 3 at every account size tried
# (3,000 to 30,000 EGP): fewer, bigger orders pay less of the fixed part. One name alone fell -95% in 2023.
# 2.9.0: a name already held is kept while it stays in the top DAY["hold"] (3), not only the top k (2). Fewer swaps,
# so less of Thndr's fee: on the unseen years it did better in 6 of 8 at every account size from 3,000 to 50,000 EGP
# (worse in 2019 and 2023, worst fall 1 to 3 points deeper). Chosen on those same years, said so in the research log.
DAY = {"k": 2, "ma": 50, "gap_skip": 0.09, "gap_lim": 0.9, "hold": 3}
DAY_CAPS = (2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, 50000, 100000)


def market_on(frames, ma=None):
    """Per session: is the equal-weight market above its own `ma`-session average (True = new buys allowed)."""
    ma = ma or DAY["ma"]
    C = nextday._panel(frames, "close")
    mk = (1 + nextday.moves(C).mean(axis=1).fillna(0)).cumprod()
    return (mk > mk.rolling(ma, min_periods=ma).mean()), mk


def bad_prices(frames):
    """The moves `market_on` left out in the sessions its average looks at: [(sym, day, move %)]."""
    return nextday.bad_prices(nextday._panel(frames, "close"), DAY["ma"]) if frames else []


def market_now(frames):
    """Tonight's market rule for the daily list: on/off and how far the market is from its average, in %."""
    on, mk = market_on(frames)
    if mk.empty:
        return None
    avg = mk.rolling(DAY["ma"], min_periods=DAY["ma"]).mean().iloc[-1]
    return {"on": bool(on.iloc[-1]), "vs_ma_pct": round(float((mk.iloc[-1] / avg - 1) * 100), 2) if avg == avg else None,
            "ma": DAY["ma"], "date": str(pd.Timestamp(mk.index[-1]).date()), **_breadth_now(frames)}


def _breadth_now(frames):
    try:
        on, b = breadth_on(frames)
        v = b.iloc[-1]
        return {"b_on": bool(on.iloc[-1]), "b_pct": round(float(v * 100), 1), "b_th": round(DAY.get("breadth", 0.5) * 100)} if v == v else {}
    except Exception:
        return {}


def breadth_on(frames, th=None, n=None):
    """2.14 (a trial, not the rule): per session, the share of stocks above their own `n`-session average, and whether
    it is over `th`. Tested on 2019-2026 at 5,000 EGP as the daily list's market rule, on the server's own history with
    the 2.16 model (tools/lab_day_ab.py): worst fall -78% -> -44%, per day +0.58% -> +0.66%, the same 6 of 8 years up,
    but much less in the big years (2020, 2021, 2024), so it is followed on the real record beside the rule in use
    until the user picks one."""
    th = DAY.get("breadth", 0.5) if th is None else th
    n = n or DAY["ma"]
    C = nextday._panel(frames, "close")
    b = (C > C.rolling(n, min_periods=n).mean()).astype(float).where(C.notna()).mean(axis=1)
    return b > th, b


def day_fee_pct(capital, k=None):
    """Round trip on one stock's share of the account: Thndr's real fees on that sum + the fill at the open, in %."""
    pos = capital / (k or DAY["k"])
    return round(costs.round_trip_pct(pos) + 2 * costs.SLIPPAGE_PCT, 3)


def gap_line(tier):
    """2.15: the opening gap at which a name on the daily list is skipped: 90% of its own daily band (4.5% for a stock
    held to 5%, 9% for 10%), at most DAY["gap_skip"]. Until 2.14 it was 9% for every stock, so a 5%-band stock opening
    locked at its limit counted as bought, though at the limit there is usually nobody selling."""
    t = np.asarray(tier, float)
    return np.where(np.isfinite(t), np.minimum(DAY["gap_skip"], DAY.get("gap_lim", 1.0) * t), DAY["gap_skip"])


def _day_rows(score, frames, k, hold=None):
    """The rotation session by session before costs: gross % of the account, the share of names bought new
    (each pays a round trip), whether the account was in the market, the share of names that went up, and
    whether the account went to cash that session (the names it held are sold).
    2.62.0: bought and sold at the session's average price (engine/fair.py). The feed's open is yesterday's close on 4
    stock-days of 5, so until 2.61 this record bought at a price nobody could get. A name is skipped when even the lowest
    price of the session was above its skip line (nobody could buy it any lower)."""
    C = nextday._panel(frames, "close")
    H, W = (nextday._panel(frames, k).reindex(C.index) for k in ("high", "low"))
    A = (H + W + C) / 3
    oo = (A.shift(-2) / A.shift(-1) - 1).stack(future_stack=True)
    gap = (W.shift(-1) / C - 1).stack(future_stack=True)
    _, tier = nextday._limits(C, H)
    on, _ = market_on(frames)
    df = pd.DataFrame({"score": score})
    df["oo"] = oo.reindex(df.index).to_numpy()
    df["gap"] = gap.reindex(df.index).to_numpy()
    df["skip"] = gap_line(tier.stack(future_stack=True).reindex(df.index).to_numpy())
    df = df[np.isfinite(df["oo"])]
    hold = DAY.get("hold", k) if hold is None else hold
    rows, prev = [], set()
    for d, g in df.groupby(level="date"):
        g = g[~(g["gap"] >= g["skip"])]
        if bool(on.get(d, True)):
            order = list(g.sort_values("score", ascending=False).index.get_level_values(1))
            keep = [s for s in order[:max(hold, k)] if s in prev]
            names = set(keep[:k] + [s for s in order if s not in keep][:k - len(keep[:k])])
            pick = g[g.index.get_level_values(1).isin(names)]
        else:
            pick, names = g.iloc[:0], set()
        if not names:
            rows.append((d, 0.0, 0.0, 0, 0.0, 1.0 if prev else 0.0))
            prev = set()
            continue
        rows.append((d, float(pick["oo"].mean() * 100), len(names - prev) / len(names), 1, float((pick["oo"] > 0).mean()), 0.0))
        prev = names
    if not rows:
        return None
    R = pd.DataFrame(rows, columns=["d", "gross", "turn", "in", "hit", "out"]).set_index("d")
    R.index = pd.to_datetime(R.index)
    return R


def _day_block(x):
    eq = (1 + x["net"] / 100).cumprod()
    inn = x[x["in"] > 0]
    return {"acct_pct": round(float((eq.iloc[-1] - 1) * 100), 1), "worst_pct": round(float((eq / eq.cummax() - 1).min() * 100), 1),
            "per_day_pct": round(float(inn["net"].mean()), 3) if len(inn) else None, "in_pct": round(float(x["in"].mean() * 100), 1),
            "hit_pct": round(float(inn["hit"].mean() * 100), 1) if len(inn) else None, "days": int(len(x))}


def _day_net(R, fee_rt_pct, k):
    R = R.copy()
    R["net"] = R["gross"] - fee_rt_pct * R["turn"] - (fee_rt_pct / 2) * R["out"]
    yrs = {str(y): _day_block(x) for y, x in R.groupby(R.index.year)}
    return {"k": k, "hold": DAY.get("hold", k), "ma": DAY["ma"], "gap_skip_pct": DAY["gap_skip"] * 100, "fee_rt_pct": fee_rt_pct, "all": _day_block(R),
            "years": yrs, "pos_years": sum(1 for v in yrs.values() if v["acct_pct"] > 0)}


def day_record(score, frames, fee_rt_pct=0.67, k=None):
    """score: out-of-sample next-day scores (index date, symbol). The rotation above, session by session, in % of
    the account after a fixed round-trip cost. Returns per year the account's change, its worst fall and the share
    of sessions in the market, and the same for the whole run."""
    k = k or DAY["k"]
    R = _day_rows(score, frames, k)
    return _day_net(R, fee_rt_pct, k) if R is not None else None


def day_by_capital(score, frames, caps=DAY_CAPS, k=None):
    """The same record at Thndr's real cost for each account size in `caps` (the page shows the row for the
    user's own account, rounded down to the nearest size, so the cost is never lower than theirs)."""
    k = k or DAY["k"]
    R = _day_rows(score, frames, k)
    if R is None:
        return None
    by = {}
    for c in caps:
        r = _day_net(R, day_fee_pct(c, k), k)
        r["capital"] = c
        r["pos_egp"] = round(c / k)
        by[str(c)] = r
    return {"k": k, "hold": DAY.get("hold", k), "ma": DAY["ma"], "gap_skip_pct": DAY["gap_skip"] * 100, "slip_side_pct": costs.SLIPPAGE_PCT,
            "fair": 1, "caps": by}   # fair: priced at the session's average (2.62.0); the page ignores a record without it


def summary(rep):
    """The page's copy of the study: per horizon the champion's record (without the per-bin detail), the
    challenger's IC, and the year-by-year lines."""
    out = {}
    for h, r in ((rep or {}).get("horizons") or {}).items():
        ch = r.get("chosen")
        best = dict(r.get(ch) or {})
        yrs = best.pop("years", None)
        best.pop("big_rel", None)
        out[h] = {"chosen": ch, **best, "ic_by_model": {k: (r.get(k) or {}).get("ic_mean") for k in ("lin", "gbm", "lgbm") if k in r}, "years": yrs}
    return out


def coverage_line(rep, h):
    """The record's own numbers for one horizon (the champion's), for the page and the report."""
    hr = ((rep or {}).get("horizons") or {}).get(str(h)) or {}
    return hr.get(hr.get("chosen") or "", {})


RULE_FIX = {"2026-12-27": False}   # 2.81.0: booked while bad prices turned the market rule (see nextday.moves); right before it is judged


def settled(t, day, now):
    """2.92.0 one night, one answer. t: a file's `tonight`; now: Cairo time. The night's numbers are final from 3 PM, when the first complete run
    also rings them. Until 28 Dec 2026 every retrain of the same evening worked the night out again: the pair changed four times on the evening
    of 24 Dec and of 27 Dec, and OCDI was "sell" in the evening's ring and "keep" by the morning. A retrain now counts from the next night,
    as in the study, where a model never saw the night it ranks. To redo a night by hand, take `at` and `preds` out of the file."""
    if not t or t.get("date") != day or not t.get("preds"):
        return False
    at = dt.datetime.fromisoformat(t["at"]) if t.get("at") else None
    return (at or now).date().isoformat() > day or bool(at and at.hour >= 15)


def log(st, day, preds, stamp=None, on=None, on_b=None):
    """Book tonight's numbers (5 sessions ahead and tomorrow) and judge them once their sessions have closed:
    did the real move land inside the 80% range, and did the top of the list beat the rest?
    A night is booked once. The one exception: the model was retrained while the newest bar is still that same night
    (stamp = the study's time). The new numbers use the same closes and a model that saw nothing after them, so
    the night is re-booked with them and marked "re", and the old ones are dropped before anything was judged."""
    days = st.setdefault("days", [])
    for d in days:
        if d.get("date") in RULE_FIX and not d.get("x1_done") and d.get("on") != RULE_FIX[d["date"]]:
            d["on"], d["onfix"] = RULE_FIX[d["date"]], 1
    if day and preds:
        # 2.10: each stock also carries tomorrow's ranking score and both chances to rise, so the real record can
        # follow the daily list, the top of tomorrow's list and the chances, not only the ranges
        row = {"date": day, "p": {x["s"]: [x.get("px"), (x.get("h1") or {}).get("lo"), (x.get("h1") or {}).get("hi"),
                                           (x.get("h5") or {}).get("lo"), (x.get("h5") or {}).get("hi"), x["rank"],
                                           (x.get("h1") or {}).get("score"), (x.get("h1") or {}).get("up"), (x.get("h5") or {}).get("up"), x.get("lim")]
                                  # 2.49: the month forecast too (range, score, chance to rise), judged 20 sessions later
                                  + ([(x.get("h20") or {}).get("lo"), (x.get("h20") or {}).get("hi"), (x.get("h20") or {}).get("score"),
                                      (x.get("h20") or {}).get("up")] if x.get("h20") else [])
                                  for x in preds if x.get("px")}}
        if stamp:
            row["m"] = stamp
        if on is not None:
            row["on"] = bool(on)
        if on_b is not None:   # 2.14: the breadth rule on trial, followed beside the rule in use
            row["ob"] = bool(on_b)
        old = [i for i, d in enumerate(days) if d["date"] == day]
        if not old:
            days.append(row)
        elif stamp and days[old[0]].get("m") != stamp and old[0] == len(days) - 1 and not days[old[0]].get("h1_done"):
            row["re"] = 1
            days[old[0]] = row
        elif old[0] == len(days) - 1 and not days[old[0]].get("h1_done") and days[old[0]].get("m") == stamp:
            # the same night and the same model, booked before 2.10: add the new fields (same numbers, still before the session)
            d0 = days[old[0]]
            for s, v in row["p"].items():
                if s in d0.get("p", {}) and len(d0["p"][s]) < len(v) and d0["p"][s][:6] == v[:6]:
                    d0["p"][s] = v
            if on is not None:                       # 2.79.1: the rule's answer may still be put right the same night, before the session
                d0["on"] = bool(on)
            if on_b is not None and "ob" not in d0:
                d0["ob"] = bool(on_b)
    st["days"] = days[-60:]
    return st


def _day_pick(ok, held, on, k, hold):
    """The daily list's names for one night: cash when the rule is off, else keep held names still in the top `hold`."""
    if not on:
        return []
    keep = [s for s in ok[:max(hold, k)] if s in held]
    return keep[:k] + [s for s in ok if s not in keep][:k - len(keep[:k])]


def _day_book(d, names, held, oo, sfx):
    d["dn" + sfx] = sorted(names)
    d["day_pct" + sfx] = round(float(np.mean([oo[s] for s in names])), 2) if names else 0.0
    d["day_turn" + sfx] = round(len(set(names) - held) / len(names), 2) if names else 0.0
    d["day_out" + sfx] = int(bool(held) and not names)


def judge(st, frames):
    """Fill in each booked evening's real outcome (1 session and 5 sessions later)."""
    agg = {"h1_n": 0, "h1_in": 0, "h5_n": 0, "h5_in": 0, "h1_up": 0, "h1_upn": 0, "h5_up": 0, "h5_upn": 0, "top_days": 0, "top_ex_sum": 0.0,
           "h20_n": 0, "h20_in": 0, "h20_up": 0, "h20_upn": 0, "top20_days": 0, "top20_ex_sum": 0.0}
    pos = {}

    def _pos(s, f):
        if s not in pos:
            tail = f.index[-120:]
            cl = f["close"].iloc[-120:].to_numpy(float)
            ok = "high" in f and "low" in f
            lo = f["low"].iloc[-120:].to_numpy(float) if ok else None
            pos[s] = ({str(t.date()): i for i, t in enumerate(tail)}, cl,
                      ((f["high"].iloc[-120:].to_numpy(float) + lo + cl) / 3, lo) if ok else None)
        return pos[s]

    for d in st.get("days", []):   # 2.62.0: nights booked at the feed's open (yesterday's close) are re-priced once
        if not d.get("x1_done") or d.get("fp"):
            continue
        done = True
        for sfx in ("", "b"):
            xs = []
            for s in d.get("dn" + sfx) or []:
                f = frames.get(s)
                where, _c, av = _pos(s, f) if f is not None else ({}, None, None)
                i = where.get(d["date"])
                if i is None or av is None or i + 2 >= len(av[0]):
                    done = False
                    continue
                xs.append(float((av[0][i + 2] / av[0][i + 1] - 1) * 100))
            if xs and len(xs) == len(d.get("dn" + sfx) or []):
                d["day_pct" + sfx] = round(float(np.mean(xs)), 2)
        if done:
            d["fp"] = 1

    for d in st.get("days", []):
        for h, lo_i, hi_i, key in ((1, 1, 2, "h1"), (5, 3, 4, "h5"), (20, 10, 11, "h20")):
            if d.get(key + "_done"):
                continue
            if h == 20 and not any(len(v) >= 14 for v in (d.get("p") or {}).values()):
                continue   # booked before the month forecast existed
            n = inside = above = 0
            rets = {}
            for s, v in d["p"].items():
                f = frames.get(s)
                if f is None or not v[0]:
                    continue
                where, close, _o = _pos(s, f)
                i = where.get(d["date"])
                if i is None or i + h >= len(close):
                    continue
                r = float((close[i + h] / close[i] - 1) * 100)
                rets[s] = r
                if len(v) > hi_i and v[lo_i] is not None and v[hi_i] is not None:
                    n += 1
                    inside += v[lo_i] <= r <= v[hi_i]
                    above += r > v[hi_i]
            if len(rets) >= max(10, int(0.8 * len(d["p"]))):
                d[key + "_done"] = True
                d[key + "_n"], d[key + "_in"], d[key + "_up"] = int(n), int(inside), int(above)
                if h == 5:
                    top = sorted(rets, key=lambda s: d["p"][s][5])[:TOP]
                    d["top5_pct"] = round(float(np.mean([rets[s] for s in top])), 2)
                    d["all5_pct"] = round(float(np.mean(list(rets.values()))), 2)
                if h == 20:
                    sc = {s: d["p"][s][12] for s in rets if len(d["p"][s]) >= 14 and d["p"][s][12] is not None}
                    if len(sc) >= 20:
                        top = sorted(sc, key=lambda s: -sc[s])[:TOP]
                        d["top20_pct"] = round(float(np.mean([rets[s] for s in top])), 2)
                        d["all20_pct"] = round(float(np.mean([rets[s] for s in sc])), 2)
                ui = {1: 7, 5: 8, 20: 13}[h]
                ch = [(d["p"][s][ui], rets[s] > 0) for s in rets if len(d["p"][s]) > ui and d["p"][s][ui] is not None]
                if ch:   # 2.10: the chance to rise, said vs what happened
                    d[key + "_up_said"] = round(float(np.mean([c[0] for c in ch])), 1)
                    d[key + "_up_real"] = round(float(np.mean([c[1] for c in ch]) * 100), 1)
                    d[key + "_up_n"] = len(ch)
    prev, prevb = set(), set()
    for d in st.get("days", []):
        # 2.10: tomorrow's list and the daily list, judged on what really happened. The daily list buys at the next
        # session's average price and sells at the average price after (2.62.0), with the same rules as the page (skip a
        # 9%+ gap up, keep a held name while it stays in the top `hold`, cash when the market rule is off)
        if d.get("x1_done"):
            prev = set(d.get("dn") or [])
            prevb = set(d.get("dnb") or []) if "ob" in d else set()
            continue
        P = {s: v for s, v in (d.get("p") or {}).items() if len(v) >= 9 and v[6] is not None}
        if not P:
            prev, prevb = set(), set()
            continue
        c1, oo, gp = {}, {}, {}
        for s, v in P.items():
            f = frames.get(s)
            if f is None or not v[0]:
                continue
            where, close, av = _pos(s, f)
            i = where.get(d["date"])
            if i is None or av is None or i + 2 >= len(close):
                continue
            c1[s] = float((close[i + 1] / close[i] - 1) * 100)
            oo[s] = float((av[0][i + 2] / av[0][i + 1] - 1) * 100)
            gp[s] = float(av[1][i + 1] / close[i] - 1)
        if len(c1) < max(10, int(0.8 * len(P))):
            break   # later nights can't be judged before this one (the daily list carries its names forward)
        order = sorted(c1, key=lambda s: -P[s][6])
        top = order[:TOP]
        d["top1_pct"] = round(float(np.mean([c1[s] for s in top])), 2)
        d["all1_pct"] = round(float(np.mean(list(c1.values()))), 2)
        k, hold = DAY["k"], DAY.get("hold", DAY["k"])
        ok = [s for s in order if not gp[s] >= float(gap_line([P[s][9] / 100 if len(P[s]) >= 10 and P[s][9] else np.nan])[0])]

        names = _day_pick(ok, prev, d.get("on", True), k, hold)
        _day_book(d, names, prev, oo, "")
        if "ob" in d:
            nb = _day_pick(ok, prevb, d["ob"], k, hold)
            _day_book(d, nb, prevb, oo, "b")
            prevb = set(nb)
        else:
            prevb = set()
        d["x1_done"], d["fp"] = True, 1
        prev = set(names)
    for d in st.get("days", []):
        for key in ("h1", "h5", "h20"):
            if d.get(key + "_done"):
                agg[key + "_n"] += d.get(key + "_n", 0)
                agg[key + "_in"] += d.get(key + "_in", 0)
                if key + "_up" in d:   # misses split by side (kept from 2.5.0 on): a lopsided split means the centre is off
                    agg[key + "_upn"] += d[key + "_n"] - d[key + "_in"]
                    agg[key + "_up"] += d[key + "_up"]
        if d.get("top5_pct") is not None:
            agg["top_days"] += 1
            agg["top_ex_sum"] += d["top5_pct"] - d["all5_pct"]
        if d.get("top20_pct") is not None:
            agg["top20_days"] += 1
            agg["top20_ex_sum"] += d["top20_pct"] - d["all20_pct"]
    up = {"h1": [0.0, 0.0, 0], "h5": [0.0, 0.0, 0], "h20": [0.0, 0.0, 0]}
    t1 = []
    drow, brow = [], []
    for d in st.get("days", []):
        for key in ("h1", "h5", "h20"):
            if d.get(key + "_up_n"):
                n = d[key + "_up_n"]
                up[key][0] += d[key + "_up_said"] * n
                up[key][1] += d[key + "_up_real"] * n
                up[key][2] += n
        if d.get("top1_pct") is not None:
            t1.append(d["top1_pct"] - d["all1_pct"])
        if d.get("x1_done"):
            drow.append([d["date"], d.get("day_pct", 0.0), d.get("day_turn", 0.0), int(bool(d.get("dn"))), d.get("day_out", 0), d.get("dn") or []])
            if "ob" in d:
                brow.append([d["date"], d.get("day_pctb", 0.0), d.get("day_turnb", 0.0), int(bool(d.get("dnb"))), d.get("day_outb", 0), d.get("dnb") or []])
    for d in st.get("days", [])[:-6]:
        v0 = next(iter((d.get("p") or {"": [0]}).values()), [])
        if d.get("h1_done") and d.get("h5_done") and (d.get("h20_done") or len(v0) < 14) and (d.get("x1_done") or len(v0) < 9):
            d.pop("p", None)
    st["live"] = {"h1_cover80_pct": round(agg["h1_in"] / agg["h1_n"] * 100, 1) if agg["h1_n"] else None, "h1_n": agg["h1_n"],
                  "h5_cover80_pct": round(agg["h5_in"] / agg["h5_n"] * 100, 1) if agg["h5_n"] else None, "h5_n": agg["h5_n"],
                  "h1_miss_n": agg["h1_upn"], "h1_miss_above": agg["h1_up"], "h5_miss_n": agg["h5_upn"], "h5_miss_above": agg["h5_up"],
                  "top5_days": agg["top_days"],
                  "top5_excess_pct": round(agg["top_ex_sum"] / agg["top_days"], 2) if agg["top_days"] else None,
                  "top1_days": len(t1), "top1_excess_pct": round(float(np.mean(t1)), 2) if t1 else None,
                  "up1_said": round(up["h1"][0] / up["h1"][2], 1) if up["h1"][2] else None,
                  "up1_real": round(up["h1"][1] / up["h1"][2], 1) if up["h1"][2] else None, "up1_n": up["h1"][2],
                  "up5_said": round(up["h5"][0] / up["h5"][2], 1) if up["h5"][2] else None,
                  "up5_real": round(up["h5"][1] / up["h5"][2], 1) if up["h5"][2] else None, "up5_n": up["h5"][2],
                  # 2.49: the month forecast's own record (it needs 20 sessions before the first night is judged)
                  "h20_cover80_pct": round(agg["h20_in"] / agg["h20_n"] * 100, 1) if agg["h20_n"] else None, "h20_n": agg["h20_n"],
                  "top20_days": agg["top20_days"],
                  "top20_excess_pct": round(agg["top20_ex_sum"] / agg["top20_days"], 2) if agg["top20_days"] else None,
                  "up20_said": round(up["h20"][0] / up["h20"][2], 1) if up["h20"][2] else None,
                  "up20_real": round(up["h20"][1] / up["h20"][2], 1) if up["h20"][2] else None, "up20_n": up["h20"][2],
                  # the daily list night by night: [night, gross % before fees, share of names bought new, in the market, went to cash, names]
                  "day_rows": drow[-60:],
                  # 2.14: the same list with the breadth rule on trial, from the first night it was booked
                  "day_rows_b": brow[-60:]}
    return st
