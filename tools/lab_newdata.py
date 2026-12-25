"""2.68.0 study (25 Dec 2026): does information the model never had, or a newer kind of model, make the forecast book better?

The owner asked for newer methods, new data and proven research. Read first: zero-shot time-series foundation models (Chronos, TimesFM)
lose to plain boosted trees on daily stock returns, so none is tried; emerging-market machine-learning studies point to small neural nets
next to trees, and to measures this model already has (52-week high, idiosyncratic volatility, turnover). What it does not have is other
information. Groups, bar and rules were written down before any result: see GROUPS and verdict()."""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

import lab_real as lr
from lab_common import ROOT, frames, save
from engine import book, corp, forecast, nextday

warnings.filterwarnings("ignore")
WORLD = {"EEM": "EEM", "SPY": "SPY", "OIL": "BZ=F", "GOLD": "GC=F", "USD": "DX-Y.NYB", "VIX": "^VIX", "EGP": "EGP=X"}
GDR = ("CBKD.IL", "CBKD.L")
RAMADAN = ["2016-06-06", "2017-05-27", "2018-05-17", "2019-05-06", "2020-04-24", "2021-04-13", "2022-04-02", "2023-03-23", "2024-03-11",
           "2025-03-01", "2026-02-18", "2027-02-08"]
DRAWS = 60


def fetch(syms):
    """Closes of the outside series, the London receipt and the dividend dates, straight from Yahoo (not stored in the repo)."""
    import yfinance as yf
    out, gdr, div = {}, None, {}

    def close(t):
        for k in range(3):
            try:
                d = yf.Ticker(t).history(period="11y", auto_adjust=False)
                if d is not None and len(d) > 200:
                    c = d["Close"].dropna()
                    c.index = pd.to_datetime([str(x)[:10] for x in c.index])
                    return c[~c.index.duplicated(keep="last")]
            except Exception as e:  # noqa: BLE001
                print("fetch", t, str(e)[:80], flush=True)
            time.sleep(2 + 3 * k)
        return None
    for k, t in WORLD.items():
        c = close(t)
        if c is not None:
            out[k] = c
    for t in GDR:
        gdr = close(t)
        if gdr is not None:
            break
    for s in syms:
        try:
            a = yf.Ticker(s).history(period="11y", auto_adjust=False)["Dividends"]
            a = a[a > 0]
            if len(a):
                div[s] = pd.Series(a.to_numpy(), index=pd.to_datetime([str(x)[:10] for x in a.index]))
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.15)
    return out, gdr, div


def stack(df, index):
    return df.stack(future_stack=True).reindex(index).to_numpy(float)


def peers(C, ind, index):
    r = (C / C.shift(1) - 1).clip(-.25, .25)
    ex = r.sub(r.mean(axis=1), axis=0)
    F = {}
    for n in (1, 5, 20):
        rn = (C / C.shift(n) - 1).clip(-.6, .6)
        ok = rn.notna().astype(float)
        G = pd.DataFrame(index=C.index, columns=C.columns, dtype=float)
        for g in sorted(set(ind.values())):
            m = [s for s in C.columns if ind.get(s) == g]
            if len(m) < 3:
                continue
            tot, cnt = rn[m].sum(axis=1), ok[m].sum(axis=1)
            G[m] = rn[m].rsub(tot, axis=0).where(rn[m].notna()).div((cnt - 1).where(cnt > 2), axis=0)
        F[f"ind{n}"] = G
    # the ten stocks that moved most like it over the last 120 sessions, chosen again every 20 sessions from the past only
    K = {n: np.full(C.shape, np.nan) for n in (1, 5, 20)}
    rn = {n: (C / C.shift(n) - 1).clip(-.6, .6).to_numpy() for n in K}
    for i in range(140, len(C), 20):
        w = ex.iloc[i - 120:i]
        w = w.loc[:, w.notna().sum() >= 60]
        q = w.corr(min_periods=60).to_numpy(copy=True)
        np.fill_diagonal(q, -9)
        ix = [C.columns.get_loc(c) for c in w.columns]
        top = np.argsort(-np.nan_to_num(q, nan=-9), axis=1)[:, :10]
        for a, j in enumerate(ix):
            t = [ix[b] for b in top[a]]
            for n in K:
                K[n][i:i + 20, j] = np.nanmean(rn[n][i:i + 20][:, t], axis=1)
    for n in K:
        F[f"clu{n}"] = pd.DataFrame(K[n], index=C.index, columns=C.columns)
    own = (C / C.shift(5) - 1).clip(-.6, .6)
    F["gap_ind5"], F["gap_clu5"] = F["ind5"] - own, F["clu5"] - own
    return pd.DataFrame({k: stack(v, index) for k, v in F.items()}, index=index)


def season(C, index):
    r = (C / C.shift(1) - 1).clip(-.25, .25)
    ex = r.sub(r.mean(axis=1), axis=0)
    d = C.index
    nx = pd.Series(d[1:].append(pd.DatetimeIndex([d[-1] + pd.Timedelta(days=3 if d[-1].weekday() == 3 else 1)])), index=d)
    out = pd.DataFrame(index=index)
    W = pd.DataFrame(index=d, columns=C.columns, dtype=float)
    for wd in range(7):
        own = ex[d.weekday == wd].rolling(12, min_periods=6).mean()          # its last 12 such weekdays
        if len(own):
            m = (nx.dt.weekday == wd).to_numpy()
            W[m] = own.reindex(d, method="ffill")[m]
    out["same_wd"] = stack(W, index)
    mon = ex.groupby([d.year, d.month]).mean()
    S = pd.DataFrame(index=d, columns=C.columns, dtype=float)
    for (y, m) in sorted({(x.year, x.month) for x in nx}):
        past = [mon.loc[(q, m)] for q in range(y - 6, y) if (q, m) in mon.index]
        if past:
            S[((nx.dt.year == y) & (nx.dt.month == m)).to_numpy()] = pd.concat(past, axis=1).mean(axis=1).to_numpy()
    out["same_mo"] = stack(S, index)
    di = index.get_level_values("date")
    dom = nx.dt.day
    out["tom"] = ((dom <= 3) | (dom >= 28)).astype(float).reindex(di).to_numpy()
    st = pd.to_datetime(RAMADAN)
    near = pd.Series([min(((s - x).days for s in st if (s - x).days > -35), default=400) for x in nx], index=d).clip(upper=60)
    out["ramadan"] = near.reindex(di).to_numpy(float)
    return out


def dividends(C, div, index):
    d = C.index
    A, P, Y = (pd.DataFrame(np.nan, index=d, columns=C.columns) for _ in range(3))
    for s in C.columns:
        v = div.get(s)
        P[s] = 0.0
        if v is None:
            continue
        ann = v.index + pd.DateOffset(years=1)
        nxt, paid, yl = [], [], []
        for x, c in zip(d, C[s].to_numpy()):
            u = [(a - x).days for a in ann if -15 <= (a - x).days <= 60]
            nxt.append(min(u, key=abs) if u else np.nan)
            last = v[(v.index <= x) & (v.index > x - pd.Timedelta(days=395))]
            paid.append(float(len(last) > 0))
            yl.append(float(last.sum() / c) if len(last) and c > 0 else 0.0)
        A[s], P[s], Y[s] = nxt, paid, yl
    return pd.DataFrame({"div_days": stack(A, index), "div_paid": stack(P, index), "div_yield": np.clip(stack(Y, index), 0, .4)}, index=index)


def world(C, ext, gdr, index):
    """For the night of session t: the outside close known before session t+1 against the one known before session t."""
    d = C.index
    nx = d[1:].append(pd.DatetimeIndex([d[-1] + pd.Timedelta(days=3 if d[-1].weekday() == 3 else 1)]))
    r1 = (C / C.shift(1) - 1).clip(-.25, .25)
    di = index.get_level_values("date")
    out = pd.DataFrame(index=index)

    def before(c, days):   # the last outside close dated strictly before each day
        p = c.index.searchsorted(days, side="left") - 1
        return np.where(p >= 0, c.to_numpy()[np.maximum(p, 0)], np.nan)
    for k, c in ext.items():
        a, b = before(c, nx), before(c, d)
        mv = pd.Series(np.clip(a / b - 1, -.3, .3), index=d)
        out["w_" + k.lower()] = mv.reindex(di).to_numpy()
        out["w5_" + k.lower()] = pd.Series(np.clip(a / before(c, d - pd.Timedelta(days=7)) - 1, -.5, .5), index=d).reindex(di).to_numpy()
        x = mv.shift(1)                       # known before session t, set against session t's own move
        vx = x.rolling(250, min_periods=120).var()
        be = r1.rolling(250, min_periods=120).cov(x).div(vx.where(vx > 0), axis=0)
        out["s_" + k.lower()] = stack(be.clip(-3, 3).mul(mv, axis=0), index)
    if gdr is not None and "EGP" in ext and "COMI.CA" in C:
        fair = pd.Series(before(gdr, nx) * before(ext["EGP"], nx), index=d) / C["COMI.CA"]
        lvl = np.log(fair.where((fair > 0)))
        out["gdr"] = (lvl - lvl.rolling(60, min_periods=30).median()).clip(-.4, .4).reindex(di).to_numpy()
        out["gdr5"] = (lvl - lvl.shift(5)).clip(-.4, .4).reindex(di).to_numpy()
    return out


def trees(X, D, ud, cols, label):
    import lightgbm as lgb
    cfg, parts = {**forecast.CFG, **forecast.CFG["by_h"][5]}, []
    for yr in range(2019, int(pd.Timestamp(ud[-1]).year) + 1):
        tr, w = split(X, D, ud, yr)
        te = X[D.year == yr]
        p = 0
        for sd in range(int(cfg.get("bag", 1))):
            q = forecast.lgbm_params(cfg["gbm"], {**(cfg.get("lgbm") or {}), "random_state": sd + int(cfg.get("seed0", 0))})
            p = p + lgb.LGBMRegressor(**q).fit(tr[cols].to_numpy(), tr["y"].to_numpy(), sample_weight=w).predict(te[cols].to_numpy())
        parts.append(pd.Series(p, index=te.index))
    print(label, "trained", len(cols), flush=True)
    return pd.concat(parts)


def split(X, D, ud, yr):
    cut = ud[np.searchsorted(ud, np.datetime64(f"{yr}-01-01")) - forecast.EMBARGO - book.H - 1]
    tr = X[(D < cut) & X["y"].notna().to_numpy() & X["z1"].notna().to_numpy()].iloc[-forecast.MAX_TRAIN:]
    age = (cut - tr.index.get_level_values("date").values).astype("timedelta64[D]").astype(float) / 365.0
    return tr, 0.5 ** (age / 2.0)


def nets(X, D, ud, cols):
    """Six small nets on the day's ranks (market-wide columns as they are, standardised), averaged."""
    from sklearn.neural_network import MLPRegressor
    wide = [c for c in cols if X[c].groupby(level="date").nunique().median() <= 1]
    Z = X[cols].groupby(level="date").rank(pct=True).fillna(.5) * 2 - 1
    for c in wide:
        s = X[c].astype(float)
        Z[c] = ((s - s[D.year < 2019].mean()) / (s[D.year < 2019].std() or 1)).clip(-3, 3).fillna(0)
    Z, parts = Z.astype(np.float32), []
    for yr in range(2019, int(pd.Timestamp(ud[-1]).year) + 1):
        tr, w = split(X, D, ud, yr)
        rng, te, p = np.random.default_rng(yr), Z[D.year == yr], 0
        for sd in range(6):
            i = rng.choice(len(tr), size=min(len(tr), 110000), p=w / w.sum())          # age weights by sampling
            m = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, batch_size=2048, learning_rate_init=2e-3, max_iter=12, random_state=sd)
            p = p + m.fit(Z.loc[tr.index[i]].to_numpy(), tr["y"].to_numpy()[i] * 3).predict(te.to_numpy())
        parts.append(pd.Series(p, index=te.index))
    print("nets trained", flush=True)
    return pd.concat(parts)


def verdict(D_, ways):
    """ways: name -> (rank matrix, market rule). The bar of the pre-registration."""
    rng, yrs = np.random.default_rng(3), (D_["ix"][-1] - D_["ix"][0]).days / 365.25
    shape = D_["R"].shape
    noise = [(rng.normal(0, .05, shape), rng.random(shape[1]) < .25) for _ in range(DRAWS)]
    got = {}
    for k, (R, on) in ways.items():
        rows = []
        for nz, gone in noise:
            Q = pd.DataFrame(R + nz).rank(axis=1, pct=True).to_numpy(copy=True)
            Q[:, gone] = np.nan
            e = pd.Series(lr.play({**D_, "ON": on}, Q, slip=.002), index=D_["ix"])
            y = e.groupby(e.index.year).last()
            rows.append([((e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1) * 100, float((e / e.cummax() - 1).min() * 100)]
                        + ((y / y.shift(1).fillna(e.iloc[0]) - 1) * 100).loc[2019:].tolist())
        got[k] = np.array(rows)
    B, out = got["base"], {}
    mb = np.median(B, axis=0)

    def grow(v):
        return np.prod(1 + v / 100) - 1
    for k, v in got.items():
        m = np.median(v, axis=0)
        r = {"median": round(float(m[0]), 1), "fall": round(float(m[1]), 1), "pairs": int((v[:, 0] > B[:, 0]).sum()), "years": int((m[2:] > mb[2:]).sum()),
             "h1": round(float((grow(m[2:6]) - grow(mb[2:6])) * 100), 1), "h2": round(float((grow(m[6:]) - grow(mb[6:])) * 100), 1),
             "by_year": [round(float(x)) for x in m[2:]]}
        r["pass"] = bool(k != "base" and r["pairs"] >= 45 * DRAWS / 60 and m[1] >= mb[1] - 2 and r["years"] >= 5 and r["h1"] > 0 and r["h2"] > 0)
        out[k] = r
        print(k, r, flush=True)
    return out


def main():
    t0 = time.time()
    fr, notes = frames(fresh=False)
    fr = {s: corp.adjust(f[~f.index.duplicated()])[0] for s, f in fr.items()}
    ext, gdr, div = fetch(sorted(fr))
    out = {"notes": notes, "world": {k: [str(v.index[0].date()), str(v.index[-1].date()), len(v)] for k, v in ext.items()},
           "gdr": None if gdr is None else [str(gdr.index[0].date()), str(gdr.index[-1].date()), len(gdr)], "dividend_stocks": len(div)}
    print(json.dumps(out), round(time.time() - t0), flush=True)
    X = forecast.add_targets(nextday.features(fr), fr)
    X["y"] = book.target(fr, X.index)
    C = nextday._panel(fr, "close")
    prof = json.load(open(os.path.join(ROOT, "docs", "universe.json"), encoding="utf-8"))["profiles"]
    ind = {s: (prof.get(s) or {}).get("industry") or "?" for s in C.columns}
    ind = {s: v for s, v in ind.items() if v != "?"}
    G = {"peer": peers(C, ind, X.index), "season": season(C, X.index), "div": dividends(C, div, X.index), "global": world(C, ext, gdr, X.index)}
    base, d = forecast.cols(), X.index.get_level_values("date")
    ud = np.sort(d.unique())
    test = np.asarray(d >= pd.Timestamp("2019-01-01"))
    out["ic"] = {}
    for g, F in G.items():
        for c in F.columns:
            X[g + "_" + c] = F[c]
            ic = pd.DataFrame({"a": F[c], "y": X["y"]})[test].dropna().groupby(level="date").apply(lambda q: q["a"].corr(q["y"], method="spearman") if len(q) > 20 and q["a"].nunique() > 5 else np.nan)
            out["ic"][g + "_" + c] = [round(float(F[c][test].notna().mean()), 2), None if ic.dropna().empty else round(float(ic.mean()), 4), None if ic.dropna().empty else round(float(ic.mean() / ic.std() * len(ic.dropna()) ** .5 / 5 ** .5), 1)]
    print("ic [coverage, mean, t]", json.dumps(out["ic"]), round(time.time() - t0), flush=True)
    names = {g: [c for c in X.columns if c.startswith(g + "_")] for g in G}
    sc = {"base": trees(X, d, ud, base, "base")}
    for g in G:
        sc[g] = trees(X, d, ud, base + names[g], g)
    sc["all"] = trees(X, d, ud, base + sum(names.values(), []), "all")
    nn = nets(X, d, ud, base)
    print("models", round(time.time() - t0), flush=True)
    D_ = lr.panels(fr, sc["base"])

    def rk(s):
        return lr.panels(fr, s)["R"]
    ways = {"base": (D_["R"], D_["ON"])}
    for g in list(G) + ["all"]:
        ways[g] = (rk(sc[g]), D_["ON"])
    ways["nn"] = (pd.DataFrame(D_["R"] + rk(nn)).rank(axis=1, pct=True).to_numpy(), D_["ON"])
    ways["nn_alone"] = (rk(nn), D_["ON"])
    if "EEM" in ext:
        e = ext["EEM"]
        up = (e > e.rolling(50).mean()).astype(float)
        p = np.maximum(up.index.searchsorted(D_["ix"], side="left") - 1, 0)
        ways["risk"] = (D_["R"], D_["ON"] & (up.to_numpy()[p] > 0))
    y = X["y"]
    out["rank_ic"] = {}
    for k, s in {**sc, "nn": nn}.items():
        q = pd.DataFrame({"s": s, "y": y.reindex(s.index)}).dropna()
        out["rank_ic"][k] = round(float(q.groupby(level="date").apply(lambda z: z["s"].corr(z["y"], method="spearman")).mean()), 4)
    print("rank ic", out["rank_ic"], flush=True)
    out["verdict"] = verdict(D_, ways)
    mk = (C / C.shift(1) - 1).clip(-.2, .2).mean(axis=1)
    out["ramadan"] = {}
    for a in RAMADAN[:-1]:
        a = pd.Timestamp(a)
        i = mk.index.searchsorted(a)
        if 12 < i < len(mk) - 5:
            w = mk.iloc[i:mk.index.searchsorted(a + pd.Timedelta(days=30))]
            out["ramadan"][str(a.year)] = {"before10": round(float(mk.iloc[i - 10:i].sum() * 100), 1), "during": round(float(w.sum() * 100), 1), "days": len(w),
                                           "usual": round(float(mk.mean() * 100 * len(w)), 1)}
    print("ramadan", json.dumps(out["ramadan"]), round(time.time() - t0), flush=True)
    save("newdata.json", out)


if __name__ == "__main__":
    main()
