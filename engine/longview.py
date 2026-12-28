"""2.88.0 المستقبل: three months ahead. Which stocks stood where in the ranking, and what such places made 60 sessions later.

Tried on 28 Dec 2026 (tools/lab_longview.py), rules written before the result: 60 and 120 sessions, the 5-session model's own measures, trained on the net
move a person can trade, walk-forward by year with a purge as long as the hold. 60 sessions passed in both parts (rank correlation 0.13 and 0.07; the ten
best beat the market of the same days by 3.7 and 3.0% in three months, in 8 of 8 years). 120 sessions did not (t 1.4 before 2024).

What it is not: a price. Eight of ten of the best names ended anywhere between about -19 and +38%, so the page gives the width beside the average.
What to doubt: companies that left the exchange are not in the data, so the past looks a little better than it was; and 60-session holds overlap, so eight
years hold only about 31 separate periods.
It is information. It chooses nothing else in the app. A list a week is kept (docs/longview.json `lists`) and judged when its 60 sessions are over."""
import gzip
import json

import numpy as np
import pandas as pd

from . import forecast, nextday, referee, think

H, SEEDS, TOP = 60, 2, 10
GAP = 6                       # sessions left out between what a year's model saw and its first night, on top of the hold
EDGES = (0, .2, .4, .6, .8, .9, 1.0001)
KEEP = 60


def _fit(A, y, w):
    old = forecast._CFG
    forecast._CFG = {"gbm": forecast.CFG_DAY_GBM, "lgbm": {"extra_trees": True}, "bag": SEEDS}
    try:
        return forecast.fit_lgbm(A, y, w)
    finally:
        forecast._CFG = old


def _table(frames, X=None):
    X = forecast.add_targets(nextday.features(frames) if X is None else X, frames)
    y = think.outcomes(think.panels(frames), H)
    y = y.where(y.abs() < 400).stack(future_stack=True)
    y.index.names = X.index.names
    X["y"] = y.reindex(X.index)
    X["r"] = X["y"].groupby(level="date").rank(pct=True) - .5
    return X


def _model(X, end, days):
    """Trained on what was known on session number `end` of `days`."""
    i = end - H - GAP
    if i < 250:
        return None
    d = X.index.get_level_values("date")
    tr = X[(d < days[i]) & X["r"].notna()]
    age = (days[i] - tr.index.get_level_values("date").values).astype("timedelta64[D]").astype(float) / 365
    return _fit(tr[forecast.cols()].to_numpy(), tr["r"].to_numpy(), 0.5 ** (age / 2))


def _by_block(x):
    """Mean and t of a nightly series, one value a separate 60-session period."""
    z = pd.Series(np.asarray(x, float)).groupby(np.arange(len(x)) // H).mean()
    return float(z.mean()), float(z.mean() / z.std() * len(z) ** .5) if len(z) > 2 and z.std() > 0 else None


def study(frames, X=None, first=2019):
    """(tonight's model, the report). None when there is too little history."""
    X = _table(frames, X)
    dates = X.index.get_level_values("date")
    days = np.sort(dates.unique())
    S = []
    for yr in [y for y in sorted(set(dates.year)) if y >= first]:
        m = _model(X, int(np.searchsorted(days, np.datetime64(f"{yr}-01-01"))), days)
        te = X[dates.year == yr]
        if m is not None and len(te):
            S.append(pd.Series(forecast.predict(m, te[forecast.cols()].to_numpy()), te.index))
    if not S:
        return None, None
    s = pd.concat(S)
    D = pd.DataFrame({"s": s, "y": X["y"].reindex(s.index)}).dropna()
    D["p"] = D.groupby(level="date")["s"].rank(pct=True)
    D["m"] = D.groupby(level="date")["y"].transform("mean")
    rep = {"h": H, "to": str(pd.Timestamp(days[-1]).date()), "from": str(D.index[0][0].date()), "parts": {}, "bands": []}
    cut = np.datetime64(referee.cut(days.astype("datetime64[D]").astype(np.int64)), "D")
    nights = D.groupby(level="date").agg(n=("y", "size"))
    nights["ic"] = D.groupby(level="date").apply(lambda q: q["s"].corr(q["y"], method="spearman") if len(q) >= 30 else np.nan)
    b = D.sort_values("s").groupby(level="date").tail(TOP)
    nights["over"] = b.groupby(level="date").apply(lambda q: q["y"].mean() - q["m"].iloc[0])
    nights = nights[nights["n"] >= 30]
    for k, q in (("seen", nights[nights.index < cut]), ("sealed", nights[nights.index >= cut])):
        if len(q) >= 2 * H:
            (ic, tic), (ov, tov) = _by_block(q["ic"]), _by_block(q["over"])
            yr = q["over"].groupby(q.index.year).mean()
            rep["parts"][k] = {"n": len(q), "ic": round(ic, 3), "ic_t": round(tic, 1) if tic else None, "over": round(ov, 1), "over_t": round(tov, 1) if tov else None,
                               "yrs": int((yr > 0).sum()), "of": len(yr)}
    rep["cut"] = str(cut)
    for a, z in zip(EDGES[:-1], EDGES[1:]):
        q = D[(D["p"] > a) & (D["p"] <= z)]
        rep["bands"].append({"from": a, "n": len(q), "avg": round(float(q["y"].mean()), 1), "mkt": round(float(q["m"].mean()), 1), "mid": round(float(q["y"].median()), 1),
                             "lo": round(float(q["y"].quantile(.1)), 1), "hi": round(float(q["y"].quantile(.9)), 1), "up": round(100 * float((q["y"] > 0).mean())),
                             "deep": round(100 * float((q["y"] <= -20).mean()))})
    m = _model(X, len(days) + GAP, days)        # everything whose 60 sessions are over
    return (dict(m, made=rep["to"], feats=forecast.cols()) if m else None), rep


def save(path, model, rep):
    with open(path, "wb") as f:
        f.write(gzip.compress(json.dumps({"v": 1, "model": model, "rep": rep}).encode(), 9, mtime=0))


def load(path):
    try:
        with gzip.open(path) as f:
            d = json.loads(f.read())
        return (d["model"], d["rep"]) if d.get("v") == 1 and d["model"]["feats"] == forecast.cols() else (None, None)
    except (OSError, ValueError, KeyError, TypeError):
        return None, None


def stale(path, day, keep=7):
    m, r = load(path)
    return not m or (pd.Timestamp(day) - pd.Timestamp(m["made"])).days >= keep


def tonight(model, frames, day, only=None):
    """[(stock, close)], the best first."""
    X = nextday.features(frames)
    if X.empty or str(X.index.get_level_values("date").max().date()) != day:
        return []
    T = forecast.add_targets(X, frames).xs(pd.Timestamp(day), level="date")
    T = T[T.index.isin(only)] if only else T
    if len(T) < 20:
        return []
    s = pd.Series(forecast.predict(model, T[model["feats"]].to_numpy()), T.index).sort_values(ascending=False, kind="stable")
    return [(k, round(float(frames[k]["close"].dropna().iloc[-1]), 4)) for k in s.index]


def follow(st, frames):
    """Each weekly list at prices a person can get: bought at the next session's average, sold at the average 60 sessions later, after costs, beside the
    average stock of the same days. Before that, what it stands at tonight."""
    P = think.panels({s: f.iloc[-140:] for s, f in frames.items() if len(f)})
    C, v = P["close"].ffill(), think.value(P)
    A = ((P["high"] + P["low"] + P["close"]) / 3)
    sess = [str(d.date()) for d in C.index]
    for r in st["lists"]:
        if r.get("done") or r["d"] not in sess:
            continue
        t = sess.index(r["d"])
        if t + 1 >= len(sess):
            continue
        over = t + 1 + H < len(sess)
        end = A.iloc[t + 1 + H].fillna(C.iloc[t + 1 + H]) if over else C.iloc[-1]
        x = (end / A.iloc[t + 1] - 1).where(lambda z: z.abs() < 4) * 100 - pd.Series(referee.cost_pct(v.iloc[t].to_numpy(float)), v.columns).where(v.iloc[t] > 0)
        mine = x.reindex(r["s"]).dropna()
        if len(mine):
            r.update(net=round(float(mine.mean()), 1), mk=round(float(x.dropna().mean()), 1), up=int((mine > 0).sum()), n=len(mine), held=(t + 1 + H if over else len(sess) - 1) - t - 1)
            r["done"] = over
    return st


def update(st, day, frames, model, rep, only=None):
    st = st if st and st.get("lists") is not None else {"lists": []}
    if model and ((st.get("tonight") or {}).get("date") != day or st.get("made") != model["made"]):
        R = tonight(model, frames, day, only)
        if R:
            st["tonight"], st["made"] = {"date": day, "of": len(R), "top": [{"s": s, "px": p} for s, p in R[:TOP]], "place": {s: k + 1 for k, (s, _) in enumerate(R)}}, model["made"]
            last = max((r["d"] for r in st["lists"] if r["d"] != day), default="")
            if not last or (pd.Timestamp(day) - pd.Timestamp(last)).days >= 7:
                st["lists"] = [r for r in st["lists"] if r["d"] != day] + [{"d": day, "s": [s for s, _ in R[:TOP]]}]
                st["lists"] = st["lists"][-KEEP:]
    follow(st, frames)
    if rep:
        st["lab"] = rep
    return st
