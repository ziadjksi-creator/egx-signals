"""Confidence model: how likely a setup is to end in profit (after fees), learned from history.

Every candidate stock-day (a selected bullish pattern fired, stop <= 8%, reward/risk >= 1.5, liquid) gets
14 features that join the pieces of the analysis: the patterns and their edge, the market (regime, breadth),
the stock's own trend, its strength against the market, momentum, volume, RSI, volatility, distance from the
52-week high, reward/risk and liquidity. A regularised logistic regression (numpy only) maps them to the
probability that the standard trade (enter next open, 1.5 ATR stop, 2.5 ATR target, max 10 days) ends positive.

Honesty rules:
- The model is trained on the in-sample years only and scored on the later, unseen years (AUC, calibration);
  the confidence shown on a card is mapped through that unseen-years calibration table, so "60%" means
  setups scored like this won about 60% of the time on data the model never saw.
- The live model is then refit on all years (same features, same settings).
- Expected holding days come from how long winning trades with a similar volatility actually took.
"""
import math
import numpy as np
import pandas as pd
from .strategy import REAL_EXTRA_RT_PCT

FEATS = [  # key, Arabic reason when it pushes confidence up, Arabic reason when it pushes it down
    ("edge", "الأنماط دي تاريخيًا كسبانة", "الأنماط ميزتها ضعيفة"),
    ("npat", "أكتر من نمط بيأكدوا بعض", "نمط واحد بس"),
    ("breadth", "أغلب السوق صاعد", "أغلب السوق هابط"),
    ("bull", "اتجاه السوق العام صاعد", "اتجاه السوق العام مش صاعد"),
    ("t200", "السهم فوق متوسط 200 يوم", "السهم تحت متوسط 200 يوم"),
    ("t50", "السهم فوق متوسط 50 يوم", "السهم تحت متوسط 50 يوم"),
    ("rs60", "السهم أقوى من السوق آخر 3 شهور", "السهم أضعف من السوق آخر 3 شهور"),
    ("r5", "زخم قصير المدى", "نزل الأيام اللي فاتت"),
    ("vol", "حجم تداول أعلى من المعتاد", "حجم تداول ضعيف"),
    ("rsi", "RSI في منطقة قوة", "RSI ضعيف"),
    ("atrp", "تذبذب مناسب", "تذبذب عالي"),
    ("hi252", "قريب من أعلى سعر في سنة", "بعيد عن أعلى سعر في سنة"),
    ("rr", "العائد للمخاطرة كويس", "العائد للمخاطرة محدود"),
    ("liq", "سيولة عالية", "سيولة أقل"),
    ("sector", "قطاعه من أقوى القطاعات دلوقتي", "قطاعه ضعيف دلوقتي"),
    ("tscan", "ترند صاعد ثابت إحصائيًا", "مفيش ترند واضح"),
    ("hmm", "حالة السوق الخفية هادية وصاعدة (HMM)", "حالة السوق الخفية متقلبة (HMM)"),
    ("rs_high", "قوته قدام السوق في أعلى مستوى في 3 شهور", "قوته قدام السوق مش في القمة"),
    ("tom", "توقيت آخر/أول الشهر (السيولة بتدخل)", "نص الشهر"),
    ("ramadan", "موسم رمضان", "برا موسم رمضان"),
    ("dow", "يوم الأسبوع ده تاريخيًا أحسن للدخول", "يوم الأسبوع ده تاريخيًا أضعف للدخول"),
]
RAMADAN = ["2013-07-09", "2014-06-28", "2015-06-18", "2016-06-06", "2017-05-27", "2018-05-16", "2019-05-06",
           "2020-04-24", "2021-04-13", "2022-04-02", "2023-03-23", "2024-03-11", "2025-03-01", "2026-02-18",
           "2027-02-08", "2028-01-28"]


def seasonal(dates):
    """Calendar effects known in advance (no look-ahead): turn of the month, Ramadan, day of the week."""
    d = pd.DatetimeIndex(dates)
    tom = ((d.day >= 25) | (d.day <= 3)).astype(float)
    ram = np.zeros(len(d))
    for s0 in RAMADAN:
        a = pd.Timestamp(s0)
        ram[(d >= a) & (d < a + pd.Timedelta(days=30))] = 1.0
    dow = d.day_of_week.to_numpy(float)   # Sun=6 ... Thu=3 on EGX; the model learns the effect per value
    return np.column_stack([tom, ram, dow])


def fit_hmm(r, iters=60):
    """2-state Gaussian hidden Markov model of the market's daily returns (Baum-Welch, numpy). One state ends
    up calm/rising, the other volatile/falling. Fitted on the in-sample years only."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    mu = np.array([np.percentile(r, 70), np.percentile(r, 30)])
    var = np.array([r.var() * 0.5, r.var() * 2.0])
    A = np.array([[0.97, 0.03], [0.05, 0.95]])
    pi = np.array([0.5, 0.5])
    for _ in range(iters):
        B = np.exp(-0.5 * (r[:, None] - mu) ** 2 / var) / np.sqrt(2 * np.pi * var) + 1e-300
        n = len(r)
        al, c = np.zeros((n, 2)), np.zeros(n)
        al[0] = pi * B[0]; c[0] = al[0].sum(); al[0] /= c[0]
        for t in range(1, n):
            al[t] = (al[t - 1] @ A) * B[t]; c[t] = al[t].sum(); al[t] /= c[t]
        be = np.ones((n, 2))
        for t in range(n - 2, -1, -1):
            be[t] = (A @ (B[t + 1] * be[t + 1])) / c[t + 1]
        g = al * be
        g /= g.sum(1, keepdims=True)
        xi = (al[:-1, :, None] * A[None] * (B[1:] * be[1:])[:, None, :]) / c[1:, None, None]
        A = xi.sum(0) / xi.sum((0, 2))[:, None]
        pi = g[0]
        mu = (g * r[:, None]).sum(0) / g.sum(0)
        var = np.maximum((g * (r[:, None] - mu) ** 2).sum(0) / g.sum(0), 1e-10)
    bull = int(np.argmax(mu / np.sqrt(var)))
    return {"mu": mu.tolist(), "var": var.tolist(), "A": A.tolist(), "bull": bull}


def hmm_filter(params, r):
    """Causal (forward-only) probability of being in the calm/rising state each day."""
    mu, var, A = (np.asarray(params[k], float) for k in ("mu", "var", "A"))
    r = np.asarray(r, float)
    p = np.array([0.5, 0.5])
    out = np.full(len(r), np.nan)
    for t in range(len(r)):
        p = p @ A
        if np.isfinite(r[t]):
            b = np.exp(-0.5 * (r[t] - mu) ** 2 / var) / np.sqrt(2 * np.pi * var) + 1e-300
            p = p * b
            p /= p.sum()
        out[t] = p[params["bull"]]
    return out


def add_hmm(mkt, params):
    if not params:
        return mkt
    ew = mkt["ew"]
    r = np.log(ew / ew.shift(1)).to_numpy()
    return dict(mkt, hmm=pd.Series(hmm_filter(params, r), index=ew.index))
KEYS = [k for k, _, _ in FEATS]


def _shift(a, k):
    out = np.full_like(a, np.nan, dtype=float)
    if k < len(a):
        out[k:] = a[:-k]
    return out


def add_sectors(stocks, mkt, industry_map):
    """Sector rotation: each stock gets its industry's average 60-day return minus the market's, per date
    (money moves between sectors; a setup in a leading sector has the wind behind it)."""
    if not industry_map:
        return mkt
    close = pd.DataFrame({s["sym"]: pd.Series(s["close"], index=s["dates"]) for s in stocks}).sort_index()
    r60 = close / close.shift(60) - 1
    ew = mkt["ew"].reindex(close.index)
    mr = ew / ew.shift(60) - 1
    ind = pd.Series({c: industry_map.get(c) for c in close.columns}).dropna()
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for name, members in ind.groupby(ind).groups.items():
        cols = list(members)
        if len(cols) < 2:
            continue
        sec = r60[cols].mean(axis=1, skipna=True)
        for c in cols:
            out[c] = sec - mr
    return dict(mkt, sector_rs=out)


def _rs_high(c, ew):
    """1 when the stock's price relative to the market is at its highest in 60 sessions (RS-line breakout)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        rs = pd.Series(c / ew)
    return (rs >= rs.rolling(60, min_periods=40).max()).astype(float).to_numpy()


def matrix(st, mkt, sel):
    """Feature matrix (n_bars x 14) for one prepared stock, plus the pattern score/count arrays."""
    c = st["close"]
    n = len(c)
    edge, cnt = np.zeros(n), np.zeros(n)
    for name, e in sel.items():
        f = st["flags"].get(name)
        if f is not None:
            edge += f * e
            cnt += f
    d = st["dates"]
    ew = mkt["ew"].reindex(d).to_numpy(float)
    breadth = mkt["breadth"].reindex(d).to_numpy(float)
    bull = (mkt["regime"].reindex(d) == "bull").to_numpy(float)
    liq = mkt["liq"][st["sym"]].reindex(d).to_numpy(float) if st["sym"] in mkt["liq"] else np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r60 = c / _shift(c, 60) - 1
        ew60 = ew / _shift(ew, 60) - 1
        hi = pd.Series(st["high"]).rolling(252, min_periods=60).max().to_numpy()
        X = np.column_stack([
            edge, np.maximum(cnt - 1, 0), breadth, bull,
            np.clip(c / st["sma200"] - 1, -0.6, 0.6), np.clip(c / st["sma50"] - 1, -0.4, 0.4),
            np.clip(r60 - ew60, -0.8, 0.8), np.clip(c / _shift(c, 5) - 1, -0.3, 0.3),
            np.log(np.clip(st["vol_ratio"], 0.05, 20)), st["rsi"] / 100,
            np.clip(st["atr"] / c, 0, 0.2), np.clip(c / hi - 1, -0.9, 0),
            np.clip(st["gain"] / st["risk"], 0, 5), liq,
            np.clip(mkt["sector_rs"][st["sym"]].reindex(d).to_numpy(float), -0.5, 0.5)
            if "sector_rs" in mkt and st["sym"] in mkt["sector_rs"] else np.full(n, np.nan),
            np.clip(st["tscan"], -10, 10) if "tscan" in st else np.full(n, np.nan),
            mkt["hmm"].reindex(d).to_numpy(float) if "hmm" in mkt else np.full(n, np.nan),
            _rs_high(c, ew),
            seasonal(d)])
    return X, edge, cnt


def candidate_rows(stocks, mkt, sel, bear):
    """All historical candidate stock-days: X, y (trade ended positive), held bars, ret, date, atr%."""
    Xs, ys, hs, rs, ds, ts = [], [], [], [], [], []
    for st in stocks:
        X, edge, cnt = matrix(st, mkt, sel)
        b = np.zeros(len(edge), bool)
        for name in bear:
            if name in st["flags"]:
                b |= st["flags"][name]
        recent = b | np.r_[False, b[:-1]] | np.r_[False, False, b[:-2]]
        with np.errstate(invalid="ignore"):
            ok = st["valid"] & (cnt > 0) & ~recent & (st["risk"] <= 8) & (st["gain"] / st["risk"] >= 1.5)
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        Xs.append(X[idx])
        ys.append(st["ret"][idx] > 0)
        hs.append(st["jx"][idx] - idx)
        rs.append(st["ret"][idx])
        ts.append(st["ret"][idx] >= st["gain"][idx] - 0.5)  # reached the target (allowing for fees/rounding)
        ds.append(st["dates"][idx])
    if not Xs:
        return None
    return {"X": np.vstack(Xs), "y": np.concatenate(ys).astype(float), "held": np.concatenate(hs),
            "ret": np.concatenate(rs), "hit": np.concatenate(ts).astype(float), "date": pd.DatetimeIndex(np.concatenate([x.values for x in ds]))}


def fit(X, y, lam=2.0, iters=25):
    """L2 logistic regression by Newton/IRLS on standardised features. NaN -> feature mean."""
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~(sd > 1e-9)] = 1.0
    Z = np.nan_to_num((X - mu) / sd)
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    w = np.zeros(Z1.shape[1])
    w[0] = math.log(max(y.mean(), 1e-6) / max(1 - y.mean(), 1e-6))
    R = lam * np.eye(len(w))
    R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z1 @ w, -30, 30)))
        g = Z1.T @ (p - y) + R @ w
        H = (Z1 * (p * (1 - p))[:, None]).T @ Z1 + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return {"keys": KEYS, "w": [round(float(x), 5) for x in w], "mu": [round(float(x), 6) for x in mu],
            "sd": [round(float(x), 6) for x in sd]}


def fit_ridge(X, y, lam=50.0):
    """Ridge regression on standardised features (for the trade-return target)."""
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~(sd > 1e-9)] = 1.0
    Z = np.nan_to_num((X - mu) / sd)
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    R = lam * np.eye(Z1.shape[1])
    R[0, 0] = 0
    w = np.linalg.solve(Z1.T @ Z1 + R, Z1.T @ y)
    return {"keys": KEYS, "kind": "ridge", "w": [round(float(x), 6) for x in w],
            "mu": [round(float(x), 6) for x in mu], "sd": [round(float(x), 6) for x in sd]}


def _export_trees(m):
    """The fitted trees as plain lists (JSON), so a model file is data and never code to execute."""
    trees = []
    for it in m._predictors:
        nd = it[0].nodes
        trees.append({k: nd[k].tolist() for k in ("value", "feature_idx", "num_threshold", "missing_go_to_left",
                                                   "left", "right", "is_leaf")})
    return {"base": float(np.ravel(m._baseline_prediction)[0]), "trees": trees}


def _tree_predict(boost, X):
    X = np.atleast_2d(np.asarray(X, float))
    out = np.full(len(X), boost["base"])
    rows = np.arange(len(X))
    for t in boost["trees"]:
        feat, thr = np.asarray(t["feature_idx"]), np.asarray(t["num_threshold"], float)
        mgl, left, right = np.asarray(t["missing_go_to_left"], bool), np.asarray(t["left"]), np.asarray(t["right"])
        leaf, val = np.asarray(t["is_leaf"], bool), np.asarray(t["value"], float)
        node = np.zeros(len(X), dtype=int)
        for _ in range(len(leaf)):
            act = ~leaf[node]
            if not act.any():
                break
            x = X[rows, feat[node]]
            go_left = np.where(np.isnan(x), mgl[node], x <= thr[node])
            node = np.where(act, np.where(go_left, left[node], right[node]), node)
        out += val[node]
    return out


def fit_boost(X, y):
    """Gradient-boosted trees (scikit-learn), shallow and regularised: catches non-linear mixes (e.g. a
    pattern that only works in a rising market) that the linear models can't. Stored as plain JSON trees
    (no pickle: loading a model file never runs code)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=200,
                                      l2_regularization=1.0, random_state=0).fit(X, y)
    return {"keys": KEYS, "kind": "boost", "boost": _export_trees(m), "explain": fit_ridge(X, y)}


def predict(model, X):
    if model.get("cols") is not None:
        X = np.atleast_2d(np.asarray(X, float))
        X = X[:, [c for c in model["cols"] if c < X.shape[1]]]
        model = dict(model, cols=None)
        if model.get("explain") is not None:
            model["explain"] = dict(model["explain"], cols=None)
    if model.get("kind") == "boost" and "boost" not in model:
        # a file written before trees were stored as JSON: never unpickle it, use its linear twin until the
        # next research run rewrites the model
        return predict(model["explain"], X)
    if model.get("kind") == "boost":
        X = np.atleast_2d(np.asarray(X, float))
        return _tree_predict(model["boost"], X[:, :len(model["explain"]["mu"])])
    mu, sd, w = (np.asarray(model[k], float) for k in ("mu", "sd", "w"))
    Z = np.nan_to_num((np.atleast_2d(X)[:, :len(mu)] - mu) / sd)  # a model trained before a feature was added
    z = w[0] + Z @ w[1:]
    if model.get("kind") == "ridge":
        return z
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def auc(p, y):
    """Probability a random winner is scored above a random loser (0.5 = no skill)."""
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y > 0.5
    npos, nneg = pos.sum(), (~pos).sum()
    if not npos or not nneg:
        return None
    return float((ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def calibration(p, y, ret, bins=5):
    """Quantile buckets of the score: average predicted vs actual win rate and average trade return."""
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = min(edges[0], 0.0) - 1e9, max(edges[-1], 1.0) + 1e9
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p <= b) if b == edges[-1] else (p >= a) & (p < b)
        if m.sum() < 20:
            continue
        real = ret[m] - REAL_EXTRA_RT_PCT          # the same trades at Thndr's real cost on 5,000 EGP
        rows.append({"lo": round(float(a), 5), "hi": round(float(b), 5), "n": int(m.sum()),
                     "pred_pct": round(float(p[m].mean() * 100), 1), "win_pct": round(float(y[m].mean() * 100), 1),
                     "avg_ret_pct": round(float(ret[m].mean()), 2),
                     "win_real_pct": round(float((real > 0).mean() * 100), 1), "avg_ret_real_pct": round(float(real.mean()), 2)})
    return rows


def hold_table(rows, bins=4):
    """Bars to exit for WINNING trades by volatility (ATR%) bucket: median and the middle half."""
    win = rows["y"] > 0.5
    atrp = rows["X"][:, KEYS.index("atrp")]
    qs = np.nanquantile(atrp[win], np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = 0.0, 1.0
    out = []
    for a, b in zip(qs[:-1], qs[1:]):
        m = win & (atrp >= a) & (atrp < b if b < 1 else atrp <= b)
        h = rows["held"][m]
        if len(h) < 10:
            continue
        out.append({"atr_lo": round(float(a), 4), "atr_hi": round(float(b), 4), "n": int(len(h)),
                    "p25": int(np.percentile(h, 25)), "median": int(np.median(h)), "p75": int(np.percentile(h, 75))})
    return out


def calibrated(model_or_cal, p, real=False):
    """Map a raw score to the unseen-years win rate of its bucket (piecewise-linear between bucket centres).
    real=True: the win rate at Thndr's real cost, when the buckets carry it (else None)."""
    cal = model_or_cal.get("calibration") if isinstance(model_or_cal, dict) else model_or_cal
    if not cal:
        return None if real else float(p)
    key = "win_real_pct" if real else "win_pct"
    if any(r.get(key) is None for r in cal):
        return None
    xs = [r["pred_pct"] / 100 for r in cal]
    return float(np.interp(p, xs, _pav([r[key] / 100 for r in cal], [r["n"] for r in cal])))


def expected_ret(model, p, real=False):
    """Average trade of the score's bucket in the unseen years. real=True: at Thndr's real cost on 5,000 EGP
    (a model trained before the real columns existed is shifted by the exact cost difference)."""
    cal = model.get("calibration")
    if not cal:
        return None
    xs = [r["pred_pct"] / 100 for r in cal]
    if real and all(r.get("avg_ret_real_pct") is not None for r in cal):
        return round(float(np.interp(p, xs, _pav([r["avg_ret_real_pct"] for r in cal], [r["n"] for r in cal]))), 2)
    v = float(np.interp(p, xs, _pav([r["avg_ret_pct"] for r in cal], [r["n"] for r in cal])))
    return round(v - REAL_EXTRA_RT_PCT if real else v, 2)


def _pav(ys, ws):
    """Isotonic (pool-adjacent-violators): a higher score never maps to a lower win rate, and buckets that
    disagree are averaged instead of the best one being copied upward. No skill -> a flat line."""
    blocks = [[y, w, 1] for y, w in zip(ys, ws)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for y, _, k in blocks:
        out += [y] * k
    return out


def hold_days(model, atrp):
    for r in model.get("hold") or []:
        if atrp is not None and r["atr_lo"] <= atrp <= r["atr_hi"]:
            return r
    h = model.get("hold") or []
    return h[len(h) // 2] if h else None


def reasons(model, x, top=3):
    """The features that moved this setup's score most, as Arabic phrases (positive first)."""
    cols = model.get("cols")
    if model.get("kind") == "boost":
        model = model["explain"]
    x = np.asarray(x, float)
    idx = list(cols) if cols is not None else list(range(len(x)))
    x = x[idx]
    mu, sd, w = (np.asarray(model[k], float) for k in ("mu", "sd", "w"))
    z = np.nan_to_num((x[:len(mu)] - mu) / sd)
    contrib = w[1:] * z
    order = np.argsort(-np.abs(contrib))
    up, down = [], []
    for j in order[:8]:
        # only features whose learned direction matches the phrase (higher value -> higher chance), so the
        # text never says "the market is up" as a reason against a trade
        if abs(contrib[j]) < 0.05 or w[1 + j] <= 0:
            continue
        fj = idx[j]
        (up if contrib[j] > 0 else down).append(FEATS[fj][1] if contrib[j] > 0 else FEATS[fj][2])
    return up[:top], down[:2]


SEASONAL = [KEYS.index(k) for k in ("tom", "ramadan", "dow")]
FEATURE_SETS = {"all": None, "no_season": [i for i in range(len(KEYS)) if i not in SEASONAL]}


def _variant(kind, X, rows, mask, cols=None):
    if cols is not None:
        m = _variant(kind, X[:, cols], rows, mask)
        return dict(m, cols=list(cols))
    return _variant_all(kind, X, rows, mask)


def _variant_all(kind, X, rows, mask):
    if kind == "win":
        return fit(X[mask], rows["y"][mask])
    if kind == "target":
        return fit(X[mask], rows["hit"][mask])
    if kind == "boost":
        return fit_boost(X[mask], np.clip(rows["ret"][mask], -15, 15))
    return fit_ridge(X[mask], np.clip(rows["ret"][mask], -15, 15))


def train(stocks, mkt, kb_is, kb_full, split):
    """Three targets are tried on the in-sample years and judged on the unseen years: did the trade end positive
    (win), did it reach its target (target), and how much did it make (return). The one whose top-scored 20% of
    unseen setups beat the average setup by the most is kept; its unseen-years buckets give the confidence
    (win rate) and the expected return shown on a card. The live model is then refit on all years."""
    rows = candidate_rows(stocks, mkt, kb_is["sel"], kb_is["bear"])
    if rows is None or len(rows["y"]) < 500:
        return None
    is_m = np.asarray(rows["date"] < split)
    trials = {}
    kinds = ["win", "target", "return"]
    try:
        import sklearn  # noqa: F401
        kinds.append("boost")
    except ImportError:
        pass
    for kind0 in kinds:
      for fs, cols in FEATURE_SETS.items():
        kind = kind0 if fs == "all" else f"{kind0}:{fs}"
        try:
            m = _variant(kind0, rows["X"], rows, is_m, cols)
        except Exception:  # noqa: BLE001 - e.g. too little data for the trees: skip that trial
            continue
        p = predict(m, rows["X"][~is_m])
        y, r = rows["y"][~is_m], rows["ret"][~is_m]
        top = p >= np.quantile(p, 0.8)
        trials[kind] = {"model": m, "p": p,
                        "stats": {"auc_win": round(auc(p, y) or 0.5, 3),
                                  "top20_win_pct": round(float(y[top].mean() * 100), 1),
                                  "top20_ret_pct": round(float(r[top].mean()), 2),
                                  "bottom20_ret_pct": round(float(r[p <= np.quantile(p, 0.2)].mean()), 2),
                                  "lift_pct": round(float(r[top].mean() - r.mean()), 2)}}
    best = max(trials, key=lambda k: trials[k]["stats"]["lift_pct"])
    T = trials[best]
    m_is, p_oos = T["model"], T["p"]
    y_oos, r_oos = rows["y"][~is_m], rows["ret"][~is_m]
    cal = calibration(p_oos, y_oos, r_oos)
    full_rows = candidate_rows(stocks, mkt, kb_full["sel"], kb_full["bear"]) or rows
    bk, _, bfs = best.partition(":")
    live = _variant(bk, full_rows["X"], full_rows, np.ones(len(full_rows["y"]), bool), FEATURE_SETS.get(bfs or "all"))
    # the calibration buckets were measured with the IS model; carry them to the live model's score scale
    p_live_oos = predict(live, rows["X"][~is_m])
    live_cal = []
    for r in cal:
        msk = (p_oos >= r["lo"]) & (p_oos <= r["hi"])
        if msk.sum():
            live_cal.append(dict(r, pred_pct=round(float(p_live_oos[msk].mean() * 100), 3)))
    live_cal.sort(key=lambda r: r["pred_pct"])
    S = T["stats"]
    return dict(live, target=best, calibration=live_cal, hold=hold_table(full_rows),
                score_q=[round(float(q), 5) for q in np.quantile(p_live_oos, np.linspace(0, 1, 21))],
                test={"train_rows": int(is_m.sum()), "test_rows": int((~is_m).sum()), "target": best,
                      "auc": S["auc_win"], "base_win_pct": round(float(y_oos.mean() * 100), 1),
                      "top20_win_pct": S["top20_win_pct"], "top20_ret_pct": S["top20_ret_pct"],
                      "bottom20_ret_pct": S["bottom20_ret_pct"], "all_ret_pct": round(float(r_oos.mean()), 2),
                      "lift_pct": S["lift_pct"], "skill": bool(S["lift_pct"] > 0.15),
                      "trials": {k: v["stats"] for k, v in trials.items()}, "calibration_is_model": cal,
                      # 2.99.0: pred_pct is a rank score (x100), it can be under 0 or over 100; the chance is win_pct
                      "pred_scale": "score"},
                _is_model=m_is)


def percentile(model, p):
    """Share of historical setups (unseen years) this score beats, 0-100."""
    q = model.get("score_q")
    if not q:
        return None
    return int(round(float(np.interp(p, q, np.linspace(0, 100, len(q))))))


def card(model, x, atrp):
    """Everything a decision card shows about confidence for one setup."""
    p = float(predict(model, x)[0])
    up, down = reasons(model, x)
    h = hold_days(model, atrp)
    ref = int(round(calibrated(model, p) * 100))
    real = calibrated(model, p, real=True)
    # conf_ref / exp_ret_ref: the reference-cost numbers the ranking and the alert thresholds were set on
    return {"conf": int(round(real * 100)) if real is not None else ref, "conf_ref": ref,
            "conf_real": real is not None, "beats_pct": percentile(model, p),
            "exp_ret": expected_ret(model, p, real=True), "exp_ret_ref": expected_ret(model, p),
            "hold": {k: h[k] for k in ("p25", "median", "p75")} if h else None, "why_up": up, "why_down": down}
