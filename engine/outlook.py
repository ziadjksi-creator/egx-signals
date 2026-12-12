"""Outlook: the probability that a stock (and the market) is higher in 5, 10 and 20 sessions, with its range.

This is a calibrated probability, not a prediction. The honest way to put a number on the future is:

1. Pool every stock-day in history, describe it with a few features (momentum, RSI, volume, distance from the
   averages and the yearly high, volatility, and the state of the whole market that day), and learn how often a
   day like that was followed by a higher price N sessions later (regularised logistic regression).
2. Train only on the early years (with a gap of N sessions so no future leaks in) and score on the later years the
   model never saw. The probability shown is mapped through THAT unseen-years table, so "58%" means days scored
   like this were higher about 58% of the time on data the model never saw.
3. Say how good the model really is: AUC, and the Brier score against just quoting the base rate. If it does not
   beat the base rate, every stock shows the base rate (an honest "no edge") and the page says so.
4. Show the uncertainty: a Wilson interval for the bucket the score fell in, with the sample shrunk because
   neighbouring days overlap.
5. Keep a forward ledger: every probability issued is stored, and when the days have passed it is scored against
   what really happened. The live score, not the backtest, is the real test.

It is research output only; nothing here can touch the trading rules or the account.
"""
import json
import math
import os

import numpy as np
import pandas as pd

from . import confidence as C
from . import shady_mind

HORIZONS = (5, 10, 20)
FEATS = ["ret5", "ret20", "rsi", "vol_ratio", "dist_ma50", "dist_ma200", "dist_high", "vol20", "breadth", "mkt_ret20"]
AR = {"ret5": "تغير 5 أيام", "ret20": "تغير 20 يوم", "rsi": "RSI", "vol_ratio": "حجم التداول", "dist_ma50": "البعد عن متوسط 50",
      "dist_ma200": "البعد عن متوسط 200", "dist_high": "البعد عن أعلى سعر في سنة", "vol20": "تذبذب السهم",
      "breadth": "اتساع السوق", "mkt_ret20": "حركة السوق 20 يوم"}
TEST_YEARS = 2
STEP = 3            # one row in three: neighbouring days share most of their future, so they add little new
MIN_BARS = 300
MIN_TEST = 3000     # fewer unseen rows than this and no verdict is given
EDGE_AUC = 0.53
EDGE_SKILL = 0.003  # Brier skill over the base rate that counts as an edge
EDGE_T = 2.5        # and it must hold across independent blocks of dates, not just on average


def wilson(p, n, z=1.28):
    """80% interval for a rate p seen over n independent cases."""
    if n <= 0:
        return 0.0, 1.0
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _frames(dfs):
    """One feature frame per stock plus the market-wide columns, aligned by date."""
    per, ma50, r20 = {}, {}, {}
    for s, d in dfs.items():
        if d is None or len(d) < MIN_BARS:
            continue
        try:
            F = shady_mind._features(d)
        except Exception:  # noqa: BLE001 - one bad stock must not stop the rest
            continue
        c = d["close"].to_numpy(float)
        r = np.r_[np.nan, np.diff(c) / c[:-1]]
        vol20 = pd.Series(r).rolling(20).std().to_numpy() * 100
        f = pd.DataFrame({k: F[k] for k in ("ret5", "ret20", "rsi", "vol_ratio", "dist_ma50", "dist_ma200", "dist_high")},
                         index=pd.DatetimeIndex(d.index))
        f["vol20"] = vol20
        f["close"] = c
        per[s] = f
        ma50[s] = f["dist_ma50"]
        r20[s] = f["ret20"]
    if not per:
        return {}, None
    W = pd.DataFrame(ma50)
    mk = pd.DataFrame({"breadth": (W > 0).where(W.notna()).mean(axis=1) * 100, "mkt_ret20": pd.DataFrame(r20).median(axis=1)})
    return per, mk


def _index_df(per):
    """An equal-weight index of everything that has traded, as a price frame the stock features can read."""
    R = pd.DataFrame({s: f["close"].pct_change() for s, f in per.items()})
    ix = (1 + R.mean(axis=1).fillna(0)).cumprod() * 100
    return pd.DataFrame({"open": ix, "high": ix, "low": ix, "close": ix, "volume": 1.0})


def _forward(c, h):
    out = np.full(len(c), np.nan)
    out[:-h] = c[h:] / c[:-h] - 1
    return out


def _dataset(per, mk, h, step=STEP):
    rows = []
    for s, f in per.items():
        g = f.join(mk)
        g["fwd"] = _forward(f["close"].to_numpy(float), h)
        g["sym"] = s
        rows.append(g.iloc[::step])
    D = pd.concat(rows)
    return D


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def fit_horizon(per, mk, h, step=STEP, mins=(5000, MIN_TEST)):
    """Train on the early years, calibrate and score on the later ones, refit on everything for the live use."""
    D = _dataset(per, mk, h, step)
    D = D[D["fwd"].notna()]
    if D.empty:
        return None
    last = D.index.max()
    cut = last - pd.DateOffset(years=TEST_YEARS)
    gap = cut - pd.tseries.offsets.BDay(h + 1)
    tr, te = D[D.index < gap], D[D.index >= cut]
    if len(tr) < mins[0] or len(te) < mins[1]:
        return {"h": h, "verdict": "no_data", "n_test": int(len(te))}
    X = lambda x: x[FEATS].to_numpy(float)  # noqa: E731
    ytr, yte = (tr["fwd"].to_numpy() > 0).astype(float), (te["fwd"].to_numpy() > 0).astype(float)
    m_tr = C.fit(X(tr), ytr, lam=50.0)
    p_te = C.predict(m_tr, X(te))
    base_tr = float(ytr.mean())
    ret_te = te["fwd"].to_numpy() * 100
    cal = C.calibration(p_te, yte, ret_te, bins=8)
    auc = C.auc(p_te, yte)
    base_te = float(yte.mean())
    # Skill is scored out-of-fold by blocks of dates: calibrate on every other block, score on the rest. Days inside a
    # block share their future, so the blocks (not the rows) are the independent cases the t-statistic counts.
    days = {d: i for i, d in enumerate(sorted(set(te.index)))}
    blk = np.array([days[d] for d in te.index]) // max(h, 20)
    gain = np.zeros(len(yte))
    pc = np.zeros(len(yte))
    for k in (0, 1):
        fit_m, sc_m = blk % 2 != k, blk % 2 == k
        c_k = C.calibration(p_te[fit_m], yte[fit_m], ret_te[fit_m], bins=8) or cal
        pc[sc_m] = [C.calibrated(c_k, v) for v in p_te[sc_m]]
    gain = (base_tr - yte) ** 2 - (pc - yte) ** 2
    per_blk = np.array([gain[blk == b].mean() for b in np.unique(blk)])
    t_stat = float(per_blk.mean() / (per_blk.std(ddof=1) / math.sqrt(len(per_blk)))) if len(per_blk) > 3 and per_blk.std(ddof=1) > 0 else 0.0
    b_model, b_base = _brier(pc, yte), _brier(np.full(len(yte), base_tr), yte)
    skill = 1 - b_model / b_base
    edge = bool(auc is not None and auc >= EDGE_AUC and skill >= EDGE_SKILL and t_stat >= EDGE_T)
    m_all = C.fit(X(D), (D["fwd"].to_numpy() > 0).astype(float), lam=50.0)
    return {"h": h, "verdict": "edge" if edge else "no_edge", "auc": None if auc is None else round(auc, 4),
            "brier": round(b_model, 5), "t_blocks": round(t_stat, 2), "brier_base": round(b_base, 5), "skill": round(skill, 4),
            "base_train": round(base_tr, 4), "base_test": round(base_te, 4), "n_train": int(len(tr)), "n_test": int(len(te)),
            "cutoff": str(cut.date()), "bins": cal, "_model": m_all}


def _issue(res, X, h):
    """(p, lo, hi) for each row: calibrated probability, shrunk to the base rate when the model has no proven edge."""
    base = res["base_test"]
    p_raw = C.predict(res["_model"], X)
    out = []
    for v in p_raw:
        pc = C.calibrated(res["bins"], v)
        if res["verdict"] != "edge":
            pc = base
        b = min(res["bins"], key=lambda r: abs(r["pred_pct"] / 100 - v)) if res["bins"] else None
        n_eff = max(30, (b["n"] if b else res["n_test"]) / max(h, 1) / 2)   # overlapping days: far fewer independent cases
        lo, hi = wilson(pc, n_eff)
        out.append((pc, lo, hi))
    return out


def _why(model, x):
    """The two features that moved this score most, as [key, +1 up / -1 down]."""
    mu, sd, w = (np.asarray(model[k], float) for k in ("mu", "sd", "w"))
    z = np.nan_to_num((np.asarray(x, float) - mu) / sd)
    contrib = w[1:1 + len(z)] * z
    order = np.argsort(-np.abs(contrib))[:2]
    return [[FEATS[i], 1 if contrib[i] > 0 else -1] for i in order if abs(contrib[i]) > 0.02]


def build(dfs, horizons=HORIZONS, step=STEP, mins=(5000, MIN_TEST)):
    """The whole outlook for the latest bar of every stock and for the market."""
    per, mk = _frames(dfs)
    if not per:
        return None
    last = max(f.index.max() for f in per.values())
    models = {h: fit_horizon(per, mk, h, step, mins) for h in horizons}
    # live feature rows: each stock's latest bar
    live = []
    for s, f in per.items():
        row = f.iloc[-1:].join(mk).iloc[0]
        if f.index[-1] != last or any(pd.isna(row[k]) for k in ("ret20", "dist_ma200", "vol20", "rsi")):
            continue
        live.append((s, row[FEATS].to_numpy(float)))
    syms = [s for s, _ in live]
    XL = np.array([x for _, x in live]) if live else np.empty((0, len(FEATS)))
    stocks = {s: {"p": {}, "why": []} for s in syms}
    summary = {}
    for h, res in models.items():
        if not res:
            continue
        if res["verdict"] != "no_data" and len(XL):
            for s, (p, lo, hi), x in zip(syms, _issue(res, XL, h), XL):
                stocks[s]["p"][str(h)] = [round(p * 100, 1), round(lo * 100), round(hi * 100)]
                if h == 10 and res["verdict"] == "edge":
                    stocks[s]["why"] = _why(res["_model"], x)
        summary[str(h)] = {k: v for k, v in res.items() if k != "_model"}
    # the market itself: an equal-weight index with the same machinery (few independent cases, so it is often "no edge")
    market = {}
    try:
        ix = _index_df(per)
        f = shady_mind_frame(ix)
        f["close"] = ix["close"].to_numpy(float)
        iper, imk = {"EW": f}, mk.reindex(f.index)
        for h in horizons:
            res = fit_horizon(iper, imk, h, step=1, mins=(600, 300))
            if not res or res["verdict"] == "no_data":
                continue
            row = iper["EW"].iloc[-1:].join(imk).iloc[0]
            if any(pd.isna(row[k]) for k in ("ret20", "dist_ma200", "vol20", "rsi")):
                continue
            p, lo, hi = _issue(res, row[FEATS].to_numpy(float).reshape(1, -1), h)[0]
            market[str(h)] = {"p": round(p * 100, 1), "lo": round(lo * 100), "hi": round(hi * 100), "verdict": res["verdict"],
                              "auc": res.get("auc"), "skill": res.get("skill"), "base": round(res["base_test"] * 100, 1)}
    except Exception:  # noqa: BLE001 - the market line is a bonus
        market = {}
    return {"bar_date": str(last.date()), "horizons": list(horizons), "stocks": stocks, "market": market, "model": summary,
            "breadth": None if mk is None else round(float(mk["breadth"].iloc[-1]), 1)}


def shady_mind_frame(ix):
    """Feature frame of the index, shaped like a stock's."""
    F = shady_mind._features(ix)
    f = pd.DataFrame({k: F[k] for k in ("ret5", "ret20", "rsi", "vol_ratio", "dist_ma50", "dist_ma200", "dist_high")}, index=ix.index)
    r = ix["close"].pct_change().to_numpy()
    f["vol20"] = pd.Series(r, index=ix.index).rolling(20).std().to_numpy() * 100
    return f


# ---------- the forward ledger: every issued probability is scored later against what happened ----------
def load_log(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return {"pending": [], "scored": {}}


def record(log, out):
    """Store today's issued probabilities (once per bar date) so they can be scored when the days have passed."""
    if not out or any(p["date"] == out["bar_date"] for p in log["pending"]):
        return log
    for h in out["horizons"]:
        pm = {s: int(round(v["p"][str(h)][0] * 10)) for s, v in out["stocks"].items() if str(h) in v["p"]}
        if pm:
            log["pending"].append({"date": out["bar_date"], "h": h, "p": pm})
    log["pending"] = log["pending"][-(3 * 45):]
    return log


def resolve(log, dfs):
    """Score every pending batch whose horizon has passed; the score is kept as running sums, the batch is dropped."""
    keep = []
    for b in log["pending"]:
        h, day = b["h"], pd.Timestamp(b["date"])
        hits = []
        for s, p10 in b["p"].items():
            d = dfs.get(s)
            if d is None:
                continue
            idx = d.index
            pos = idx.searchsorted(day)
            if pos >= len(idx) or idx[pos] != day or pos + h >= len(idx):
                continue
            c = d["close"].to_numpy(float)
            hits.append((p10 / 1000, 1.0 if c[pos + h] > c[pos] else 0.0))
        covered = any(dfs.get(s) is not None and len(dfs[s]) and dfs[s].index[-1] >= day + pd.tseries.offsets.BDay(h + 2) for s in b["p"])
        if not hits or not covered:
            keep.append(b)
            continue
        p = np.array([a for a, _ in hits])
        y = np.array([c for _, c in hits])
        S = log["scored"].setdefault(str(h), {"n": 0, "brier": 0.0, "brier_base": 0.0, "bins": {}, "days": 0})
        base = float(y.mean())   # what quoting the day's overall rate would have scored
        S["n"] += int(len(y))
        S["days"] += 1
        S["brier"] += float(((p - y) ** 2).sum())
        S["brier_base"] += float(((base - y) ** 2).sum())
        for k, a, b in (("0.0", 0, 0.4), ("0.4", 0.4, 0.5), ("0.5", 0.5, 0.6), ("0.6", 0.6, 1.01)):
            m = (p >= a) & (p < b)
            e = S["bins"].setdefault(k, [0, 0.0, 0.0])
            e[0] += int(m.sum())
            e[1] += float(y[m].sum())
            e[2] += float(p[m].sum())
    log["pending"] = keep
    return log


def live_summary(log):
    out = {}
    for h, S in (log.get("scored") or {}).items():
        if not S.get("n"):
            continue
        bins = [{"from": k, "n": n, "win_pct": round(100 * w / n, 1), "pred_pct": round(100 * ps / n, 1)}
                for k, (n, w, ps) in sorted(S["bins"].items()) if n]
        out[h] = {"n": S["n"], "days": S["days"], "brier": round(S["brier"] / S["n"], 5), "brier_base": round(S["brier_base"] / S["n"], 5),
                  "skill": round(1 - S["brier"] / S["brier_base"], 4) if S["brier_base"] else None, "bins": bins}
    return out


def run(dfs, out_dir, log_path, mins=(5000, MIN_TEST)):
    """Build, score the ledger, write docs/outlook.json. Returns the output (or None)."""
    out = build(dfs, mins=mins)
    if not out:
        return None
    log = resolve(record(load_log(log_path), out), dfs)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, separators=(",", ":"))
    out["live"] = live_summary(log)
    out["pending_days"] = len({b["date"] for b in log["pending"]})
    out["features"] = {k: AR[k] for k in FEATS}
    with open(os.path.join(out_dir, "outlook.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    return out
