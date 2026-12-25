"""2.65.0 الرئيسية: the night's ten best stocks to enter, whatever the market does, each with a price for five sessions ahead.

What it answers: "if I wanted in tomorrow, which ones, in what order, and where would they be in five sessions?"

  * the ten: the first ten of the 5-session forecast's own ranking (12 rankings were tried on 2019-2026, on years never trained on;
    the one the app already uses gave the best margin over the ordinary stock, in 8 of 8 years and in 7 of 8 when the market was
    falling), without the names locked at their upper limit,
  * the order: confidence = how often a stock like this one ended ahead of the ordinary stock of its day, learned and then
    checked on unseen years. It is not the chance of a profit: that one is about 43 in 100 for every place among the ten, and
    nothing tried could tell them apart. Winners are bigger than losers, which is where the average comes from,
  * the price: the forecast's own expected move as the centre, with a spread learned from how the stock has been moving (it used
    to be the plain 20-session volatility). Better than the old range in 7 of 7 unseen years,
  * the touch: the highest price it reaches on some day of the five in half (and in 7 of 10) of the cases,
  * every night's ten are booked in docs/top10.json before the session and judged five sessions later.

The middle price is no better at hitting the exact number than "it stays where it is" (off by 5.3% on average either way), so
the page always shows it with its range. Nothing here buys, sells or changes another rule.
"""
import math

import numpy as np
import pandas as pd

from . import book, costs, forecast, nextday

N, H = 10, 5
REF = 2500.0                       # EGP per stock, for the fee in "after fees"
FEE = costs.round_trip_pct(REF) + 2 * costs.SLIPPAGE_PCT
BANDS = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0001]
GROUPS = ((1, 3), (4, 7), (8, 10))
YEARS = 3                          # judged years a spread and a level are read from
JUMP = 0.45                        # an unadjusted corporate action or a bad tick: never a label
STOCK = ["sd5", "sd10", "sd20", "sd60", "sd120", "hl5", "hl20", "hl1", "ew", "a1", "a5", "m20", "mx20", "mn20", "vs", "lv", "zr", "lp"]
MARKET = ["mv20", "mv5", "mr5", "mr20", "br", "tr"]
SPREAD = STOCK + MARKET + ["sig", "tier"]
CONF_R = ["sd5", "sd20", "sd60", "hl5", "hl20", "ew", "a1", "a5", "m20", "mx20", "mn20", "vs", "lv", "zr", "lp", "vh", "sig", "tier"]
CONF = CONF_R + ["mv20", "mr5", "br", "tr", "pct", "h1p"]   # CONF_R enter as their place among the day's stocks
P_SPREAD = {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 400, "feature_fraction": 0.6,
            "bagging_fraction": 0.7, "bagging_freq": 1, "objective": "regression"}
P_CONF = {"n_estimators": 150, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 1000, "feature_fraction": 0.5,
          "bagging_fraction": 0.7, "bagging_freq": 1, "objective": "binary"}
SEEDS = 3
KEEP_DAYS = 160


# ---------- how each stock and the market have been moving (raw numbers, nothing after the day itself) ----------
def measures(frames, index):
    C = nextday._panel(frames, "close")
    Hi, Lo, V = (nextday._panel(frames, k).reindex(C.index) for k in ("high", "low", "volume"))
    r = (C / C.shift(1) - 1).clip(-.25, .25)
    hl = np.log(Hi / Lo).clip(0, .4)
    mk = r.clip(-.2, .2).mean(axis=1)
    ix = (1 + mk.fillna(0)).cumprod()

    def sd(n):
        return r.rolling(n, min_periods=max(3, n // 2)).std()
    P = {"sd5": sd(5), "sd10": sd(10), "sd20": sd(20), "sd60": sd(60), "sd120": sd(120), "hl5": hl.rolling(5, min_periods=2).mean(),
         "hl20": hl.rolling(20, min_periods=8).mean(), "hl1": hl, "ew": r.ewm(halflife=5, min_periods=5).std(), "a1": r.abs(),
         "a5": (C / C.shift(5) - 1).abs(), "m20": C / C.shift(20) - 1, "mx20": r.rolling(20, min_periods=8).max(),
         "mn20": r.rolling(20, min_periods=8).min(),
         "vs": np.log((V.rolling(3).mean() + 1) / (V.rolling(20, min_periods=8).mean() + 1)).clip(-3, 3),
         "lv": np.log((C * V).rolling(20, min_periods=8).mean() + 1), "zr": (r.abs() < 1e-9).astype(float).rolling(20, min_periods=8).mean(),
         "lp": np.log(C.where(C > 0))}
    out = pd.DataFrame(index=index)
    for k, v in P.items():
        out[k] = v.stack(future_stack=True).reindex(index).astype(float)
    d = index.get_level_values("date")
    above = (C > C.rolling(50, min_periods=50).mean()).astype(float).where(C.notna()).mean(axis=1)
    ma = ix.rolling(50, min_periods=50).mean()
    for k, v in {"mv20": mk.rolling(20).std(), "mv5": mk.rolling(5).std(), "mr5": mk.rolling(5).sum(), "mr20": mk.rolling(20).sum(),
                 "br": above, "tr": ix / ma - 1}.items():
        out[k] = v.reindex(d).to_numpy(float)
    return out


def outcomes(frames, index):
    """What happened after each night: the fifth session's close and the highest price of the five against tonight's close, and
    what a buyer at the next session's average price had left after fees."""
    C = nextday._panel(frames, "close")
    Hi, Lo, V = (nextday._panel(frames, k).reindex(C.index) for k in ("high", "low", "volume"))
    A = ((Hi + Lo + C) / 3).where(V > 0)
    bad = ((C / C.shift(1) - 1).abs() > JUMP)[::-1].rolling(H + 1, min_periods=1).max()[::-1].astype(bool)
    top = Hi[::-1].rolling(H, min_periods=H).max()[::-1].shift(-1)
    out = pd.DataFrame(index=index)
    for k, v in {"r5": C.shift(-H) / C - 1, "hi5": top / C - 1, "net": C.shift(-H) / A.shift(-1) - 1 - FEE / 100}.items():
        out[k] = v.where(~bad).stack(future_stack=True).reindex(index).astype(float)
    return out


# ---------- small learners, stored as plain node lists like every other model here ----------
def _fit(A, y, w, params, seeds):
    import lightgbm as lgb
    trees = []
    for s in range(seeds):
        p = {k: v for k, v in params.items() if k != "n_estimators"}
        p.update(verbose=-1, num_threads=0, seed=s, deterministic=True, force_row_wise=True)
        b = lgb.train(p, lgb.Dataset(np.asarray(A, float), np.asarray(y, float), weight=w), params["n_estimators"])
        for t in forecast.export_lgbm(b)["trees"]:
            t["value"] = [v / seeds for v in t["value"]]
            trees.append(t)
    return {"kind": "gbm", "boost": forecast._compact({"base": 0.0, "trees": trees}), "lib": "lightgbm"}


def _age_w(dates, end, half):
    return 0.5 ** ((np.datetime64(end) - dates.values).astype("timedelta64[D]").astype(float) / 365.0 / half)


def _ranked(D):
    R = D[CONF].copy()
    R[CONF_R] = R[CONF_R].groupby(level="date").rank(pct=True)
    return R


def _sigm(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def _platt(m, y):
    """Two numbers that turn the model's margin into the share really seen (Newton steps, slightly held toward 'as is')."""
    m, y = np.asarray(m, float), np.asarray(y, float)
    a, b = 0.0, 1.0
    for _ in range(25):
        p = _sigm(a + b * m)
        w = np.maximum(p * (1 - p), 1e-6)
        g = np.array([np.sum(y - p) - a, np.sum((y - p) * m) - 50 * (b - 1)])
        hs = np.array([[np.sum(w) + 1, np.sum(w * m)], [np.sum(w * m), np.sum(w * m * m) + 50]])
        st = np.linalg.solve(hs, g)
        a, b = a + st[0], b + st[1]
        if np.abs(st).max() < 1e-7:
            break
    return [round(float(a), 5), round(float(max(b, 0.0)), 5)]


def _bands(rows):
    """Per place in the night's ranking: the real quantiles of (move - expected move) / learned spread."""
    z = ((rows["r5"] - rows["avg_r"]) / rows["vh"]).clip(-15, 15).to_numpy(float)
    pc, ps, q = rows["pct"].to_numpy(float), [], []
    for a, b in zip(BANDS[:-1], BANDS[1:]):
        m = (pc > a) & (pc <= b) & np.isfinite(z)
        if m.sum() >= 200:
            ps.append(round(float(pc[m].mean()), 4))
            q.append([round(float(v), 4) for v in np.quantile(z[m], forecast.QS)])
    return {"p": ps, "q": q} if len(ps) >= 4 else None


def _touch(rows):
    t = rows[(rows["place0"] <= N) & rows["hi5"].notna()]     # the ten themselves, on the judged years before
    return {str(k): round(float(np.quantile(t["hi5"] / t["vh"], 1 - k / 100)), 4) for k in (50, 70)} if len(t) >= 300 else None


def quantiles(bands, pct, vh, avg):
    """The 19 quantiles of the 5-session move (as a return) for each stock."""
    Q, p = np.asarray(bands["q"]), np.asarray(bands["p"])
    z = np.column_stack([np.interp(np.asarray(pct, float), p, Q[:, j]) for j in range(Q.shape[1])])
    return np.sort(z, axis=1) * np.asarray(vh, float)[:, None] + np.asarray(avg, float)[:, None]


# ---------- the study: every number below comes from years the pieces were not fitted on ----------
def _avg(x, k=2):
    x = pd.Series(x).dropna()
    return round(float(x.mean()), k) if len(x) else None


def _block(t, on=None):
    """One kind of night: the ten by confidence group, next to the ordinary stock of the same nights."""
    t = t if on is None else t[t["on"] == on]
    if t.empty:
        return None
    night = t.groupby(level="date")
    ten, mk = night["net"].mean() * 100, night["mkt"].first() * 100
    out = {"nights": int(len(ten)), "ten_pct": _avg(ten), "mkt_pct": _avg(mk), "won_nights_pct": _avg((ten > mk) * 100.0, 0),
           "pos_nights_pct": _avg((ten > 0) * 100.0, 0), "win_pct": _avg((t["net"] > 0) * 100.0, 0),
           "bad_night_pct": round(float(ten.quantile(0.05)), 1), "groups": []}
    for a, b in GROUPS:
        g = t[(t["place"] >= a) & (t["place"] <= b)]
        out["groups"].append({"from": a, "to": b, "net_pct": _avg(g["net"] * 100), "win_pct": _avg((g["net"] > 0) * 100.0, 0),
                              "beat_pct": _avg(g["beat"] * 100.0, 0), "bad_pct": _avg((g["net"] < -.05) * 100.0, 0)})
    return out


def train(frames, X, keep, kinds):
    """X: forecast.add_targets rows; keep: forecast.study's out-of-sample scores; kinds: (next-day learner, 5-session learner).
    Returns (model for tonight, study) or (None, None) when there is too little history."""
    s5, s1 = keep.get((H, kinds[1])), keep.get((1, kinds[0]))
    if s5 is None or s1 is None:
        return None, None
    M = measures(frames, X.index).join(outcomes(frames, X.index))
    M["sig"], M["tier"] = X["sig"].astype(float), (X["tier"] if "tier" in X else pd.Series(0.2, index=X.index)).astype(float)
    M["lock"] = (X["lim_up"] > 0.5) if "lim_up" in X else False
    M["score"], M["pct"], M["avg_r"] = (s5[k].reindex(M.index) for k in ("score", "pct", "avg_r"))
    M["h1p"] = s1["score"].groupby(level="date").rank(pct=True).reindex(M.index).fillna(0.5)
    d = M.index.get_level_values("date")
    yr, ud = d.year.to_numpy(), np.sort(d.unique())
    base = (M["sig"] * math.sqrt(H)).to_numpy()
    known = M["r5"].notna().to_numpy()
    ly = np.log(np.clip((M["r5"] - M["r5"].mean()).abs(), .002, .6) / base)

    def cut(y):
        i = np.searchsorted(ud, np.datetime64(f"{y}-01-01")) - forecast.EMBARGO - H - 1
        return ud[i] if i > 250 else None

    def spread(tr, end):
        return _fit(M.loc[tr, SPREAD], ly[tr], _age_w(d[tr], end, 3.0), P_SPREAD, 1)
    years = [y for y in sorted(set(yr[M["score"].notna().to_numpy()])) if cut(y) is not None]
    M["vh"] = np.nan
    for y in years:
        m = spread(known & (d < cut(y)), cut(y))
        te = yr == y
        M.loc[te, "vh"] = np.exp(forecast.predict(m, M.loc[te, SPREAD].to_numpy(float))) * base[te]
    M = M[M["score"].notna() & M["vh"].notna() & M["avg_r"].notna()].copy()
    if len(years) < 2 or len(M) < 3000:
        return None, None
    d = M.index.get_level_values("date")
    yr = d.year.to_numpy()
    M["mkt"] = M.groupby(level="date")["net"].transform("mean")
    M["beat"] = (M["net"] > M.groupby(level="date")["net"].transform("median")).astype(float).where(M["net"].notna())
    M["on"] = book.market(frames).reindex(d).fillna(False).to_numpy(bool)     # 2.69.0: one market rule for the whole page (it was "tr" > 0)
    ok = M["net"].notna().to_numpy() & M["r5"].notna().to_numpy()
    M["place0"] = M["score"].where(~M["lock"].astype(bool)).groupby(level="date").rank(ascending=False, method="first")
    ten = (M["place0"] <= N).to_numpy()
    R = _ranked(M)

    def conf(tr):
        return _fit(R[tr], M["beat"][tr], None, P_CONF, SEEDS)
    M["mg"], M["conf"] = np.nan, np.nan
    qs = {}
    for y in years[1:]:
        c, te = cut(y), yr == y
        tr = ok & (d < c)
        if tr.sum() < 3000:
            continue
        M.loc[te, "mg"] = forecast.predict(conf(tr), R[te].to_numpy(float))
        seen = ten & ok & M["mg"].notna().to_numpy() & (yr < y) & (d < c)
        a, b = _platt(M["mg"][seen], M["beat"][seen]) if seen.sum() >= 1500 else (0.0, 1.0)
        M.loc[te, "conf"] = _sigm(a + b * M.loc[te, "mg"])
        past = M[tr & (yr >= y - YEARS)]
        bd, tc = _bands(past), _touch(past)
        if bd:
            qs[y] = pd.DataFrame(quantiles(bd, M["pct"][te], M["vh"][te], M["avg_r"][te]), index=M.index[te])
            for k in (50, 70):
                M.loc[te, f"t{k}"] = tc[str(k)] * M.loc[te, "vh"] if tc else np.nan
    if not qs:
        return None, None
    J = M[M["conf"].notna().to_numpy() & ok]
    T = J[J["place0"] <= N].copy()
    T["place"] = T.groupby(level="date")["conf"].rank(ascending=False, method="first")
    Q = pd.concat(qs.values()).reindex(J.index)
    has = Q[0].notna().to_numpy()
    lo, hi, q1, q3, md = (Q[forecast.QI[k]].to_numpy() for k in (.10, .90, .25, .75, .50))
    r = J["r5"].to_numpy()
    inn, half = (r >= lo) & (r <= hi), (r >= q1) & (r <= q3)
    j10 = (J["place0"] <= N).to_numpy() & has
    dn = ~J["on"].to_numpy()
    jy = J.index.get_level_values("date").year.to_numpy()

    def pc(a):
        return round(float(np.mean(a) * 100), 1) if len(a) else None
    fifth = pd.qcut(T["conf"].rank(method="first"), 5, labels=False).to_numpy()
    rel = [[round(float(T["conf"][fifth == i].mean() * 100)), round(float(T["beat"][fifth == i].mean() * 100))] for i in range(5)]
    big = forecast.p_above(Q[has].to_numpy(), np.full(int(has.sum()), forecast.BIG / 100))
    yb = (r[has] >= forecast.BIG / 100).astype(float)
    dec = pd.qcut(pd.Series(big).rank(method="first"), 10, labels=False).to_numpy()
    study = {
        "v": 1, "years": f"{int(jy.min())}-{int(jy.max())}", "fee_pct": round(FEE, 2), "ref_egp": REF,
        "all": _block(T), "down": _block(T, False), "up": _block(T, True), "conf_rel": rel,
        "cover80_pct": pc(inn[j10]), "cover50_pct": pc(half[j10]), "cover80_down_pct": pc(inn[j10 & dn]),
        "below_mid_pct": pc((r < md)[j10]), "miss_pct": round(float(np.abs(r - md)[j10].mean() * 100), 1),
        "still_miss_pct": round(float(np.abs(r)[j10].mean() * 100), 1),
        "touch50_pct": pc((T["hi5"] >= T["t50"])[T["t50"].notna()]), "touch70_pct": pc((T["hi5"] >= T["t70"])[T["t70"].notna()]),
        "by_year": {str(y): [_avg(g["net"] * 100), _avg(g.groupby(level="date")["mkt"].first() * 100)]
                    for y, g in T.groupby(T.index.get_level_values("date").year)},
        # the same range for the whole list, so the forecasts page's own record speaks about the range it now shows
        "list": {"cover80_pct": pc(inn[has]), "cover50_pct": pc(half[has]), "width80_pct": round(float(np.median((hi - lo)[has]) * 100), 2),
                 "mae_model_pct": round(float(np.abs(r - md)[has].mean() * 100), 3), "mae_zero_pct": round(float(np.abs(r[has]).mean() * 100), 3),
                 "big_base_pct": pc(yb), "big_brier": round(float(np.mean((big - yb) ** 2)), 5),
                 "big_brier_ref": round(float(np.mean((yb.mean() - yb) ** 2)), 5),
                 "big_top_decile_real_pct": pc(yb[dec == 9]),
                 "big_rel": [{"said_pct": pc(big[dec == i]), "real_pct": pc(yb[dec == i]), "n": int((dec == i).sum())} for i in range(10)],
                 "cover80_by_year": {str(y): pc(inn[has & (jy == y)]) for y in sorted(set(jy))}},
    }
    # tonight's pieces: everything known so far
    end = ud[-1]
    Z = measures(frames, X.index)
    Z["sig"], Z["tier"] = X["sig"].astype(float), (X["tier"] if "tier" in X else pd.Series(0.2, index=X.index)).astype(float)
    dz = Z.index.get_level_values("date")
    last = M[ok & (yr > years[-1] - YEARS)]
    fin = ten & ok & M["mg"].notna().to_numpy()
    model = {"v": 1, "spread": _fit(Z.loc[known, SPREAD], ly[known], _age_w(dz[known], end, 3.0), P_SPREAD, 1), "conf": conf(ok),
             "platt": _platt(M["mg"][fin], M["beat"][fin]), "bands": _bands(last), "touch": _touch(last),
             "trained_until": str(pd.Timestamp(end).date()), "study": study}
    return (model, study) if model["bands"] and model["touch"] else (None, None)


# ---------- tonight ----------
def tonight(model, frames, preds, day):
    """Gives every stock in the forecast's list its learned range (h5 of preds is updated in place) and returns the ten."""
    if not model or model.get("v") != 1 or not preds:
        return []
    X = nextday.features(frames)
    last = X.index.get_level_values("date").max()
    if X.empty or str(pd.Timestamp(last).date()) != str(day):
        return []
    X = X[X.index.get_level_values("date") == last]
    P = {x["s"]: x for x in preds if x.get("h5") and x.get("px")}
    X = X[X.index.get_level_values("sym").isin(P)]
    names = list(X.index.get_level_values("sym"))
    D = measures(frames, X.index)
    D["sig"] = [P[s]["sig"] / 100 for s in names]
    D["tier"] = X["tier"].to_numpy(float) if "tier" in X else 0.2
    D["pct"] = pd.Series([P[s]["h5"]["score"] for s in names]).rank(pct=True).to_numpy()
    D["h1p"] = pd.Series([(P[s].get("h1") or {}).get("score", np.nan) for s in names]).rank(pct=True).fillna(0.5).to_numpy()
    D["vh"] = np.exp(forecast.predict(model["spread"], D[SPREAD].to_numpy(float))) * D["sig"] * math.sqrt(H)
    a, b = model["platt"]
    D["conf"] = _sigm(a + b * forecast.predict(model["conf"], _ranked(D)[CONF].to_numpy(float)))
    Q = quantiles(model["bands"], D["pct"], D["vh"], [P[s]["h5"]["avg"] / 100 for s in names])
    big = forecast.p_above(Q, np.full(len(Q), forecast.BIG / 100))
    drop = 1 - forecast.p_above(Q, np.full(len(Q), -forecast.BIG / 100))
    out = []
    for i, s in enumerate(names):
        x, h, vh = P[s], P[s]["h5"], float(D["vh"].iloc[i])
        for k, q in (("lo", .10), ("hi", .90), ("lo50", .25), ("hi50", .75), ("mid", .50)):
            h[k] = round(float(Q[i, forecast.QI[q]]) * 100, 2)
        for k in ("lo", "mid", "hi"):
            h["px_" + k] = round(x["px"] * (1 + h[k] / 100), 3)
        h["big"], h["drop"] = round(float(big[i]) * 100, 1), round(float(drop[i]) * 100, 1)
        if x.get("lock") == "up":
            continue
        t = {k: round(model["touch"][k] * vh * 100, 2) for k in ("50", "70")}
        out.append({"s": s, "rank": x["rank"], "px": x["px"], "conf": round(float(D["conf"].iloc[i]) * 100, 1), "avg": h["avg"],
                    "mid": h["mid"], "lo": h["lo"], "hi": h["hi"], "lo50": h["lo50"], "hi50": h["hi50"], "t50": t["50"], "t70": t["70"]})
    out = sorted(sorted(out, key=lambda x: x["rank"])[:N], key=lambda x: (-x["conf"], x["rank"]))
    for i, x in enumerate(out):
        x["place"] = i + 1
    return out


# ---------- the live record ----------
def log(st, day, ten, on):
    """Book tonight's ten once, before the session. A second run on the same night may replace them only while nothing of the
    next session is known (judge() has not touched them)."""
    days = st.setdefault("days", [])
    if day and len(ten) == N:
        row = {"date": day, "on": on, "ten": ten}
        if days and days[-1]["date"] == day and not days[-1].get("seen"):
            days[-1] = row
        elif not days or days[-1]["date"] < day:
            days.append(row)
        st["tonight"] = row
    st["days"] = days[-KEEP_DAYS:]
    return st


def _in_study(f, i):
    """The study's own pool on that night: 1 EGP or more and trading that day. Returns the 20-session traded value, or None."""
    w = f.iloc[max(0, i - 19):i + 1]
    if len(w) < 10 or not (float(w["close"].iloc[-1]) >= nextday.MIN_PRICE and float(w["volume"].iloc[-1]) > 0):
        return None
    return float((w["close"] * w["volume"]).mean())


def judge(st, frames):
    """Five sessions later: where each one closed, the highest price on the way, and what was left after fees. The ordinary stock is
    the average of the same kind of stocks the study compared with: the 70% most traded of the night."""
    idx = {}
    for d in st.get("days") or []:
        if d.get("done"):
            continue
        n5, res, mk, val = 0, {}, {}, {}
        for s, f in frames.items():
            if s not in idx:
                idx[s] = {str(t.date()): i for i, t in enumerate(f.index)}
            i = idx[s].get(d["date"])
            if i is None:
                continue
            w = f.iloc[i:i + H + 1]
            c0 = float(w["close"].iloc[0])
            if len(w) > 1:
                d["seen"] = 1
            if len(w) < H + 1 or not c0 > 0 or ((w["close"] / w["close"].shift(1) - 1).abs() > JUMP).any():
                continue
            n5 += 1
            if not float(w["volume"].iloc[1]) > 0:            # nobody could buy it the next session
                continue
            av = float((w["high"].iloc[1] + w["low"].iloc[1] + w["close"].iloc[1]) / 3)
            net = (float(w["close"].iloc[H]) / av - 1) * 100 - FEE
            v20 = _in_study(f, i)
            if v20 is not None:
                val[s], mk[s] = v20, net
            for x in d["ten"]:
                if x["s"] == s:
                    res[s] = {"r": round((float(w["close"].iloc[H]) / c0 - 1) * 100, 2),
                              "h": round((float(w["high"].iloc[1:].max()) / c0 - 1) * 100, 2), "net": round(net, 2)}
        if n5 >= max(20, 0.6 * len(frames)) and len(res) >= 8:
            pool = pd.Series(val).rank(pct=True)
            mk = [mk[s] for s in pool.index[pool >= nextday.LIQ_MIN]] or [0.0]
            d["done"], d["res"], d["mkt"] = 1, res, round(float(np.mean(mk)), 2)
    st["live"] = live(st)
    return st


def live(st):
    D = [d for d in st.get("days") or [] if d.get("done")]
    if not D:
        return {"nights": 0}
    R = [(x, d["res"][x["s"]]) for d in D for x in d["ten"] if x["s"] in d["res"]]
    ten = [float(np.mean([r["net"] for r in d["res"].values()])) for d in D]
    return {"nights": len(D), "stocks": len(R), "ten_pct": _avg(ten), "mkt_pct": _avg([d["mkt"] for d in D]),
            "won_nights": int(sum(t > d["mkt"] for t, d in zip(ten, D))), "win_pct": _avg([100.0 * (r["net"] > 0) for _, r in R], 0),
            "cover80_pct": _avg([100.0 * (x["lo"] <= r["r"] <= x["hi"]) for x, r in R], 0),
            "touch50_pct": _avg([100.0 * (r["h"] >= x["t50"]) for x, r in R], 0),
            "top3_pct": _avg([r["net"] for x, r in R if x["place"] <= 3])}


def update(st, day, frames, preds, model, on, every=None):
    """One evening. frames: the stocks with tonight's bar; every: all of them (for judging)."""
    st = st if (st or {}).get("v") == 1 else {"v": 1}
    ten = tonight(model, frames, preds, day)
    log(st, day, ten, on)
    judge(st, every if every is not None else frames)
    if model and model.get("study"):
        st["study"] = model["study"]
        st["trained_until"] = model.get("trained_until")
    return st
