"""توقع بكرة: for every liquid EGX stock, the chance it beats the market tomorrow and the chance it closes up,
each shown next to the error rate it really had on days it was never trained on.

What it predicts (two targets, both from today's close to tomorrow's close):
- "beat": the stock's next-session return is above the median of all liquid stocks that day. The base rate is
  ~50% by construction and the market's own move cancels out, so this is the target where skill can show
  (Krauss et al. 2017, Fischer & Krauss 2018; qlib labels returns as a cross-sectional rank the same way).
- "up": the stock simply closes higher. Its base rate moves with the market, so it is always shown next to it
  (a model that "is right 60%" in a month when 60% of stocks rose has no skill: "When Directional Accuracy Lies").

How (numpy only, so the model is a few numbers in a JSON file):
- features: cheap qlib Alpha158-style price/volume measures (KMID, KLEN, KSFT, ROC, MA, STD, RSV, CNTP, SUMP,
  VMA) plus short reversal, Amihud illiquidity and zero-volume share; each turned into a cross-sectional rank
  every day, so a feature means "where this stock stands today", not a raw level that drifts over the years;
- model: L2-regularised logistic regression (the strong simple baseline in this literature);
- walk-forward by calendar year with a purge + embargo: the model for year Y is trained only on days that end
  EMBARGO sessions before Y starts. Its raw scores are turned into honest chances by isotonic regression fitted on
  the PREVIOUS year's out-of-sample scores (a model trained before Y-1, judged on Y-1). So every probability in the
  record was produced the way tonight's is: by a model and a calibration that never saw that day;
- the error rate shown is measured on those out-of-sample years only: hit rate of the top picks, overall
  accuracy, Brier score against always saying the base rate (Brier skill), calibration table, daily rank IC.
- every evening's predictions are written down and judged the next session (docs/nextday.json "live"), the
  forward record that confirms or contradicts the backtest.

A probability is not a certainty: a calibrated 58% is wrong 42 times in 100. Nothing here places a trade.
"""
import math

import numpy as np
import pandas as pd

FEATS = ["kmid", "klen", "ksft", "r1", "roc5", "roc20", "roc60", "ma5", "ma20", "std20", "rsv20", "cntp20",
         "sump14", "vma5", "vma20", "gap", "d_hi250", "amihud20", "zero20", "liq",
         "r1sq", "roc5sq", "liq_r1",   # three bends: extreme moves either way, and reversal that depends on liquidity
         "lim_pos", "lim_up", "lim_dn", "lim_fail"]   # EGX daily price limits (1.7): see _limits()
LIM_FEATS = ["lim_pos", "lim_up", "lim_dn", "lim_fail"]   # kept raw (bounded), not ranked
MKT_FEATS = ["mkt_r1", "mkt_r5", "breadth", "mkt_trend"]   # used by the "up" model only (same value for all stocks)
EMBARGO = 5          # sessions dropped between training and the year judged (labels look one day ahead)
L2 = 1.0
MIN_PRICE = 1.0
LIQ_MIN = 0.3        # bottom 30% by 20-day traded value left out: stale closes there fake predictability
TOP = 10
FIRST_YEAR = 2019    # first year judged out of sample (2017-2018 only train)
PROB_BINS = 10


MAX_MOVE = 0.30           # the exchange stops a stock at 20% a day: a bigger "move" is a bad price or an unadjusted split, never a day


def moves(C):
    """Daily changes for a market average. 2.79.1: a move over 30% is left out: on 27 Dec 2026 one bad price in a small stock lifted the
    average of 228 stocks to 3.5% above its 50 sessions while the market was 2% below it. 2019-2026 the rule says the same on 99.5% of days."""
    r = C.pct_change(fill_method=None)
    return r.where(r.abs() <= MAX_MOVE)


def bad_prices(C, last=50):
    """[(sym, day, move %)] of the last sessions that `moves` leaves out, so the data report names them."""
    r = C.pct_change(fill_method=None).iloc[-last:].stack()
    return [(s, str(pd.Timestamp(d).date()), round(float(x) * 100)) for (d, s), x in r[r.abs() > MAX_MOVE].items()]


def _panel(frames, col):
    return pd.DataFrame({s: f[col] for s, f in frames.items()}).sort_index()


def _limits(C, H):
    """EGX stocks move inside a daily band (5%, 10% or 20%, by activity tier). The tier is not in the price feed, so it
    is read from the stock's own largest move of the 120 sessions before today. Today's close as a share of that
    limit, a close locked at the limit (up or down), and a touch of the upper limit that did not hold."""
    r1 = C / C.shift(1) - 1
    mx = r1.abs().rolling(120, min_periods=40).max().shift(1)
    tier = pd.DataFrame(np.where(mx <= 0.055, 0.05, np.where(mx <= 0.105, 0.10, 0.20)),
                        index=C.index, columns=C.columns).where(mx.notna())
    hi = H / C.shift(1) - 1
    known = tier.notna()
    return {"lim_pos": (r1 / tier).clip(-1.2, 1.2),
            "lim_up": (r1 >= 0.95 * tier).astype(float).where(known),
            "lim_dn": (r1 <= -0.95 * tier).astype(float).where(known),
            "lim_fail": ((hi >= 0.95 * tier) & (r1 < 0.95 * tier)).astype(float).where(known)}, tier


def features(frames):
    """frames: {sym: OHLCV DataFrame}. Returns a long DataFrame indexed (date, sym) with FEATS, MKT_FEATS and the
    labels nxt (close->next close), oc_nxt (next open->next close) and mkt_nxt (median next return)."""
    C = _panel(frames, "close")
    O, H, L, V = (_panel(frames, k).reindex(C.index) for k in ("open", "high", "low", "volume"))
    prev = C.shift(1)
    r1 = C / prev - 1
    val = C * V
    val20 = val.rolling(20, min_periods=10).mean()
    liq = val20.rank(axis=1, pct=True)
    ok = (liq >= LIQ_MIN) & (C >= MIN_PRICE) & (V > 0) & C.notna()
    d = C.diff()
    up14 = d.clip(lower=0).rolling(14, min_periods=7).sum()
    ab14 = d.abs().rolling(14, min_periods=7).sum().replace(0, np.nan)
    hi20, lo20 = H.rolling(20, min_periods=10).max(), L.rolling(20, min_periods=10).min()
    raw = {
        "kmid": (C - O) / O, "klen": (H - L) / O, "ksft": (2 * C - H - L) / O, "r1": r1,
        "roc5": C / C.shift(5) - 1, "roc20": C / C.shift(20) - 1, "roc60": C / C.shift(60) - 1,
        "ma5": C.rolling(5).mean() / C, "ma20": C.rolling(20, min_periods=10).mean() / C,
        "std20": r1.rolling(20, min_periods=10).std(), "rsv20": (C - lo20) / (hi20 - lo20).replace(0, np.nan),
        "cntp20": (r1 > 0).astype(float).where(r1.notna()).rolling(20, min_periods=10).mean(),
        "sump14": up14 / ab14,
        "vma5": V.rolling(5).mean() / V.rolling(60, min_periods=20).mean().replace(0, np.nan),
        "vma20": V.rolling(20, min_periods=10).mean() / V.rolling(120, min_periods=40).mean().replace(0, np.nan),
        "gap": O / prev - 1, "d_hi250": C / H.rolling(250, min_periods=60).max() - 1,
        "amihud20": (r1.abs() / val.replace(0, np.nan)).rolling(20, min_periods=10).mean(),
        "zero20": (V <= 0).astype(float).rolling(20, min_periods=10).mean(), "liq": liq,
    }
    # every feature as a cross-sectional rank among today's liquid stocks, centred on 0 (-0.5 .. +0.5)
    F = {k: v.where(ok).rank(axis=1, pct=True) - 0.5 for k, v in raw.items()}
    lim, tier = _limits(C, H)
    F.update({k: v.where(ok) for k, v in lim.items()})
    F["r1sq"], F["roc5sq"], F["liq_r1"] = F["r1"] ** 2, F["roc5"] ** 2, F["liq"] * F["r1"]
    r1ok = r1.where(ok)
    eq = (1 + r1ok.mean(axis=1).fillna(0)).cumprod()
    mkt = pd.DataFrame({"mkt_r1": r1ok.mean(axis=1), "mkt_r5": eq / eq.shift(5) - 1,
                        "breadth": (r1ok > 0).sum(axis=1) / r1ok.notna().sum(axis=1).replace(0, np.nan) - 0.5,
                        "mkt_trend": (eq / eq.rolling(200, min_periods=100).mean() - 1)})
    nxt = C.shift(-1) / C - 1
    out = pd.concat({k: v for k, v in F.items()}, axis=1).stack(level=1, future_stack=True)
    out.index.names = ["date", "sym"]
    out = out.dropna(subset=["r1", "liq", "roc5"])
    out["nxt"] = nxt.stack(future_stack=True).reindex(out.index)
    out["tier"] = tier.stack(future_stack=True).reindex(out.index)
    # 2.62.0: bought at the session's average price (engine/fair.py), not at the feed's open, which is often yesterday's close
    out["oc_nxt"] = (C.shift(-1) / ((H + L + C) / 3).shift(-1) - 1).stack(future_stack=True).reindex(out.index)
    dates = out.index.get_level_values("date")
    med = out["nxt"].groupby(level="date").transform("median")
    out["mkt_nxt"] = med
    for k in MKT_FEATS:
        out[k] = mkt[k].reindex(dates).to_numpy()
    out[FEATS] = out[FEATS].fillna(0.0)
    out[MKT_FEATS] = out[MKT_FEATS].fillna(0.0)
    return out.replace([np.inf, -np.inf], np.nan)


def _labels(X, target):
    if target == "beat":
        return (X["nxt"] > X["mkt_nxt"]).astype(float)
    return (X["nxt"] > 0).astype(float)


def _cols(target):
    return FEATS + (MKT_FEATS if target == "up" else [])


# ---------- model: L2 logistic regression (Newton / IRLS), isotonic calibration (pool adjacent violators)
def fit_logit(A, y, l2=L2, iters=25):
    A = np.asarray(A, float)
    y = np.asarray(y, float)
    n, k = A.shape
    Z = np.hstack([np.ones((n, 1)), A])
    w = np.zeros(k + 1)
    w[0] = math.log(max(y.mean(), 1e-6) / max(1 - y.mean(), 1e-6))
    R = np.eye(k + 1) * l2
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (p - y) + R @ w
        Hm = (Z * (p * (1 - p))[:, None]).T @ Z + R
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def predict_raw(w, A):
    Z = np.hstack([np.ones((len(A), 1)), np.asarray(A, float)])
    return 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))


def fit_isotonic(p, y, n_knots=40):
    """Monotone map raw score -> real hit rate (PAV), stored as (x, y) knots for np.interp."""
    o = np.argsort(p)
    p, y = np.asarray(p, float)[o], np.asarray(y, float)[o]
    # pre-bin into equal-count blocks so the map is smooth and the JSON stays small
    b = np.array_split(np.arange(len(p)), min(n_knots * 5, max(len(p) // 50, 2)))
    xs = np.array([p[i].mean() for i in b])
    ys = np.array([y[i].mean() for i in b])
    ws = np.array([len(i) for i in b], float)
    vals, wts, xsum = list(ys), list(ws), list(xs * ws)
    i = 0
    while i < len(vals) - 1:
        if vals[i] > vals[i + 1] + 1e-12:
            nw = wts[i] + wts[i + 1]
            vals[i] = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / nw
            xsum[i] += xsum[i + 1]
            wts[i] = nw
            del vals[i + 1], wts[i + 1], xsum[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    kx = [xsum[j] / wts[j] for j in range(len(vals))]
    return {"x": [round(float(v), 5) for v in kx], "y": [round(float(v), 4) for v in vals]}


def calibrate(p, cal):
    if not cal or not cal.get("x"):
        return np.asarray(p, float)
    return np.interp(np.asarray(p, float), cal["x"], cal["y"])


def _fit_on(X, target, end):
    """Train on every row whose label is known EMBARGO sessions before `end`."""
    dates = X.index.get_level_values("date")
    ud = np.sort(dates.unique())
    cut_i = np.searchsorted(ud, np.datetime64(end)) - EMBARGO
    if cut_i <= 250:
        return None
    tr = X[(dates < ud[cut_i]) & X["nxt"].notna()]
    return fit_logit(tr[_cols(target)].to_numpy(), _labels(tr, target).to_numpy())


# ---------- the honest record
def _metrics(te, target, fee_rt_pct):
    y = te["y"].to_numpy()
    p = te["p"].to_numpy()
    base = float(y.mean())
    brier = float(np.mean((p - y) ** 2))
    # reference: always saying the base rate known beforehand (the training years' share), "climatology"
    ref = float(np.mean((te["base_prior"].to_numpy() - y) ** 2))
    eps = 1e-6
    ll = float(-np.mean(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))))
    acc = float(np.mean((p >= 0.5) == (y == 1)))
    bins = pd.qcut(pd.Series(p).rank(method="first"), PROB_BINS, labels=False)
    yrs = te.index.get_level_values("date").year.to_numpy()
    rel, ece = [], 0.0
    for b in range(PROB_BINS):
        m = (bins == b).to_numpy()
        if not m.any():
            continue
        pm, ym = float(p[m].mean()), float(y[m].mean())
        ece += m.mean() * abs(pm - ym)
        # the error range of a prediction in this band: the best and worst year of what really happened
        yr = pd.Series(y[m]).groupby(yrs[m]).agg(["mean", "size"])
        yr = yr[yr["size"] >= 100]["mean"]
        rel.append({"said_pct": round(pm * 100, 1), "real_pct": round(ym * 100, 1), "n": int(m.sum()),
                    "p_lo": round(float(p[m].min()) * 100, 2), "p_hi": round(float(p[m].max()) * 100, 2),
                    "lo_pct": round(float(yr.min()) * 100, 1) if len(yr) else None,
                    "hi_pct": round(float(yr.max()) * 100, 1) if len(yr) else None, "years": int(len(yr))})
    g = te.groupby(level="date")
    ic = g.apply(lambda d: d["p"].rank().corr(d["nxt"].rank()) if len(d) >= 10 else np.nan).dropna()
    top = g.apply(lambda d: d.nlargest(TOP, "p")).droplevel(0)
    bot = g.apply(lambda d: d.nsmallest(TOP, "p")).droplevel(0)
    # a stock that closed locked at its upper limit usually has no sellers at that price: count the top list without them
    lk = te["lim_up"] if "lim_up" in te else pd.Series(0.0, index=te.index)
    topb = te[lk.to_numpy() < 0.5].groupby(level="date").apply(lambda d: d.nlargest(TOP, "p")).droplevel(0)
    tday = top.groupby(level="date")
    top_ret = tday["nxt"].mean()
    mkt_ret = g["nxt"].mean().reindex(top_ret.index)
    top_oc = tday["oc_nxt"].mean()
    ex = (top_ret - mkt_ret).dropna()
    oc_net = (top_oc - fee_rt_pct / 100).dropna()
    t = lambda s: round(float(s.mean() / (s.std(ddof=1) / math.sqrt(len(s)))), 2) if len(s) > 2 and s.std(ddof=1) > 0 else None  # noqa: E731
    years = {}
    for yr, d in te.groupby(te.index.get_level_values("date").year):
        tp = top[top.index.get_level_values("date").year == yr]
        icy = ic[ic.index.year == yr]
        years[str(yr)] = {"days": int(d.index.get_level_values("date").nunique()),
                          "top_hit_pct": round(float(tp["y"].mean() * 100), 1) if len(tp) else None,
                          "base_pct": round(float(d["y"].mean() * 100), 1),
                          "acc_pct": round(float(np.mean((d["p"] >= 0.5) == (d["y"] == 1)) * 100), 1),
                          "ic": round(float(icy.mean()), 3) if len(icy) else None}
    return {
        "rows": int(len(te)), "days": int(te.index.get_level_values("date").nunique()),
        "base_pct": round(base * 100, 1),
        "acc_pct": round(acc * 100, 1), "err_pct": round((1 - acc) * 100, 1),
        "top_hit_pct": round(float(top["y"].mean() * 100), 1), "top_err_pct": round(float((1 - top["y"].mean()) * 100), 1),
        "bottom_hit_pct": round(float(bot["y"].mean() * 100), 1),
        "top_buyable_hit_pct": round(float(topb["y"].mean() * 100), 1) if len(topb) else None,
        "top_locked_pct": round(float((lk.reindex(top.index).to_numpy() > 0.5).mean() * 100), 1),
        "brier": round(brier, 4), "brier_ref": round(ref, 4), "brier_skill_pct": round((1 - brier / ref) * 100, 2) if ref else None,
        "logloss": round(ll, 4), "ece_pct": round(float(ece) * 100, 2),
        "ic_mean": round(float(ic.mean()), 4), "ic_t": t(ic), "ic_pos_days_pct": round(float((ic > 0).mean() * 100), 1),
        "top_next_pct": round(float(top_ret.mean() * 100), 3), "market_next_pct": round(float(mkt_ret.mean() * 100), 3),
        "top_excess_pct": round(float(ex.mean() * 100), 3), "top_excess_t": t(ex),
        "top_open_close_pct": round(float(top_oc.mean() * 100), 3),
        "top_open_close_net_pct": round(float(oc_net.mean() * 100), 3), "top_open_close_net_t": t(oc_net),
        "reliability": rel, "years": years,
    }


def study(frames, fee_rt_pct=0.67, first_year=FIRST_YEAR, X=None):
    """Walk-forward by year. Returns (model, report): model = weights + calibration for tonight, fitted on all
    history; report = the out-of-sample record of both targets."""
    X = features(frames) if X is None else X
    X = X[X["nxt"].notna()]
    dates = X.index.get_level_values("date")
    years = sorted(set(dates.year))
    years = [y for y in years if y >= first_year]
    model, rep = {"feats": list(FEATS), "mkt_feats": list(MKT_FEATS)}, {"targets": {}}
    if not years or X.empty:
        return model, rep
    for target in ("beat", "up"):
        cols = _cols(target)
        parts = []
        prev_cal = None
        for yr in [years[0] - 1] + years:
            start = pd.Timestamp(f"{yr}-01-01")
            w = _fit_on(X, target, start)
            if w is None:
                continue
            te = X[dates.year == yr]
            if te.empty:
                continue
            raw = predict_raw(w, te[cols].to_numpy())
            y = _labels(te, target).to_numpy()
            if prev_cal is not None and yr >= years[0]:
                trn = X[(dates < start) & X["nxt"].notna()]
                parts.append(te.assign(p=calibrate(raw, prev_cal), raw=raw, y=y,
                                       base_prior=float(_labels(trn, target).mean())))
            prev_cal = fit_isotonic(raw, y)   # judged on this year, used for the next one
        if not parts:
            continue
        oos = pd.concat(parts)
        m = _metrics(oos, target, fee_rt_pct)
        m["first_year"] = int(years[0])
        rep["targets"][target] = m
        # tonight's model: trained on everything up to now; calibration = the last judged year's map
        wl = _fit_on(X, target, dates.max() + pd.Timedelta(days=1))
        model[target] = {"w": [round(float(v), 6) for v in wl], "cal": prev_cal}
    rep["fee_rt_pct"] = fee_rt_pct
    rep["top_n"] = TOP
    rep["trained_until"] = str(pd.Timestamp(dates.max()).date())
    rep["n_feats"] = len(_cols("beat"))
    rep["embargo"] = EMBARGO
    rep["method"] = (f"logistic regression on daily cross-sectional ranks of {rep['n_feats']} price/volume features, "
                     f"plus EGX daily price-limit position, retrained every year with a {EMBARGO}-session embargo; isotonic calibration from the previous unseen year")
    return model, rep


# 2.38.0: "will it beat the market tomorrow" is ranked by the next-day forecast's trees, not the logistic model.
# Judged on the same rows, each year by models that never saw it (tools/lab_next_blend.py, 21 Dec): the ranking (IC)
# 0.079 -> 0.138 and the top 10's real hit rate 52.9% -> 57.9%, their margin over the market 0.51% -> 0.82% a day,
# better in all 8 years 2019-2026. The trees' night-by-night place (0..1) is turned into a chance with the same yearly
# isotonic map as before (fitted on the year before the one it is judged on), so the chance stays honest.
def tree_beat(X, s1, fee_rt_pct=0.67, first_year=FIRST_YEAR):
    """(model part, report) for P(beat) from the trees' out-of-sample next-day scores s1 (index date, symbol)."""
    X = X[X["nxt"].notna()]
    D = X.join(s1.rename("s1_tree"), how="inner")
    D = D[D["s1_tree"].notna()]
    if D.empty:
        return None, None
    D = D.assign(raw=D.groupby(level="date")["s1_tree"].rank(pct=True))
    dates = D.index.get_level_values("date")
    xd = X.index.get_level_values("date")
    parts, prev = [], None
    for yr in sorted(set(dates.year)):
        te = D[dates.year == yr]
        y = _labels(te, "beat").to_numpy()
        if prev is not None and yr >= first_year:
            trn = X[xd < pd.Timestamp(f"{yr}-01-01")]
            parts.append(te.assign(p=calibrate(te["raw"].to_numpy(), prev), y=y, base_prior=float(_labels(trn, "beat").mean())))
        prev = fit_isotonic(te["raw"].to_numpy(), y)
    if not parts:
        return None, None
    oos = pd.concat(parts)
    m = _metrics(oos, "beat", fee_rt_pct)
    m["first_year"] = int(oos.index.get_level_values("date").year.min())
    return {"cal": prev}, m


def add_tree(model, rep, X, s1, fee_rt_pct=0.67):
    """Put the trees' P(beat) into the stored model and report (the logistic record kept as beat_logit)."""
    tb, tm = tree_beat(X, s1, fee_rt_pct)
    if not tb:
        return model, rep
    model = dict(model, beat_tree=tb)
    rep = dict(rep)
    t = dict(rep.get("targets") or {})
    if "beat" in t:
        t["beat_logit"] = t["beat"]
    t["beat"] = tm
    rep["targets"] = t
    rep["beat_source"] = "trees"
    rep["method"] = ("chance to beat the market: the next-day forecast's gradient-boosted trees (their night-by-night rank), "
                     "turned into a chance by an isotonic map fitted on the year before; chance to close up: " + str(rep.get("method", "")))
    return model, rep


def today(model, frames, rep, day=None, X=None, tree=None, only=None):
    """Tonight's prediction for every liquid stock: calibrated P(beat the market) and P(close up) tomorrow."""
    X = features(frames) if X is None else X
    if X.empty or not model or "beat" not in model:
        return []
    last = X.index.get_level_values("date").max()
    if day and str(pd.Timestamp(last).date()) != day:
        return []
    T = X.xs(last, level="date")
    out = []
    # the columns the stored model was trained on (a model from before a feature was added keeps working)
    fb = [c for c in (model.get("feats") or FEATS)]
    fu = fb + list(model.get("mkt_feats") or MKT_FEATS)
    if any(c not in T.columns for c in fu):
        return []
    pb = calibrate(predict_raw(np.array(model["beat"]["w"]), T[fb].to_numpy()), model["beat"]["cal"])
    if tree and model.get("beat_tree"):   # 2.38.0: the trees' rank tonight, where the forecast has a score
        sc = pd.Series({k: v for k, v in tree.items() if v is not None}, dtype=float)
        sc = sc[sc.index.isin(T.index)]
        if len(sc) >= 10:
            pt = pd.Series(calibrate(sc.rank(pct=True).to_numpy(), model["beat_tree"]["cal"]), index=sc.index)
            pb = np.array([pt.get(s, b) for s, b in zip(T.index, pb)], float)
    pu = calibrate(predict_raw(np.array(model["up"]["w"]), T[fu].to_numpy()), model["up"]["cal"]) if "up" in model else [None] * len(T)
    rel = [q for q in (((rep or {}).get("targets", {}).get("beat", {}) or {}).get("reliability") or []) if "p_lo" in q]
    for (s, row), b, u in zip(T.iterrows(), pb, pu):
        x = {"s": s, "beat": round(float(b) * 100, 1), "up": round(float(u) * 100, 1) if u is not None else None}
        if rel:   # the band this number falls in, and the best/worst year of what really happened there
            r = min(rel, key=lambda q: 0 if q.get("p_lo", 0) <= x["beat"] <= q.get("p_hi", 100) else abs(q["said_pct"] - x["beat"]))
            if r.get("lo_pct") is not None:
                x["lo"], x["hi"] = r["lo_pct"], r["hi_pct"]
        if row.get("lim_up", 0) > 0.5:
            x["lock"] = "up"
        elif row.get("lim_dn", 0) > 0.5:
            x["lock"] = "dn"
        if pd.notna(row.get("tier")):
            x["lim"] = int(round(float(row["tier"]) * 100))
        out.append(x)
    if only is not None:       # ranked inside the whole market, shown for the stocks the page follows
        out = [x for x in out if x["s"] in only]
    out.sort(key=lambda x: -x["beat"])
    for i, x in enumerate(out):
        x["rank"] = i + 1
    return out


def log(st, day, preds, frames):
    """Book tonight's predictions once and judge every earlier evening whose next session has closed."""
    days = st.setdefault("days", [])
    if day and preds and not any(d["date"] == day for d in days):
        days.append({"date": day, "p": {x["s"]: [x["beat"], x["up"]] for x in preds}})
    for d in days:
        if d.get("done"):
            continue
        rets = {}
        for s in d["p"]:
            f = frames.get(s)
            if f is None:
                continue
            idx = [str(t.date()) for t in f.index]
            if d["date"] not in idx:
                continue
            i = idx.index(d["date"])
            if i + 1 >= len(idx):
                continue
            rets[s] = float(f["close"].iloc[i + 1]) / float(f["close"].iloc[i]) - 1
        if len(rets) >= max(10, int(0.8 * len(d["p"]))):
            med = float(np.median(list(rets.values())))
            res = []
            for s, r in rets.items():
                pb, pu = d["p"][s]
                res.append((pb, pu, r > med, r > 0))
            top = sorted(res, key=lambda x: -x[0])[:TOP]
            d["done"] = True
            d["n"] = len(res)
            d["top_hits"] = sum(1 for x in top if x[2])
            d["top_up"] = sum(1 for x in top if x[3])
            d["brier_beat"] = round(float(np.mean([(x[0] / 100 - x[2]) ** 2 for x in res])), 4)
            d["acc_beat"] = round(float(np.mean([(x[0] >= 50) == x[2] for x in res])) * 100, 1)
            d["said_top"] = round(float(np.mean([x[0] for x in top])), 1)
    for d in days[:-5]:
        if d.get("done"):
            d.pop("p", None)      # keep the file small: older evenings keep only their scores
    st["days"] = days[-250:]
    done = [d for d in st["days"] if d.get("done")]
    n = sum(min(TOP, d["n"]) for d in done)
    h = sum(d["top_hits"] for d in done)
    st["live"] = {"days": len(done), "top_picks": n, "top_hits": h,
                  "top_hit_pct": round(h / n * 100, 1) if n else None,
                  "said_pct": round(float(np.mean([d["said_top"] for d in done])), 1) if done else None,
                  "acc_beat_pct": round(float(np.mean([d["acc_beat"] for d in done])), 1) if done else None}
    return st
