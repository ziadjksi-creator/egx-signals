"""2.68.0 study, round 2 (25 Dec 2026): the book never counted cash dividends. Does paying them change the picture?

The label, the paper account and the studies all read the fall on an ex-dividend day as a loss, although the holder is paid. First the
feed is checked (does the price really fall on Yahoo's ex-dates?), then the same bar is applied again with dividends paid to everyone.
Written down before the run: four candidates, three separate bags of seeds, 180 pairs; see verdict()."""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

import lab_newdata as ld
import lab_real as lr
from lab_common import ROOT, frames, save
from engine import book, corp, fair, forecast, nextday

warnings.filterwarnings("ignore")
TAX, BAGS, DRAWS = 0.05, 3, 60


def factors(C, div):
    """What every earlier price is multiplied by so that a dividend is not a fall (backward, ex-day itself untouched)."""
    pc = C.ffill().shift(1)
    m = pd.DataFrame(1.0, index=C.index, columns=C.columns)
    n = 0
    for s, v in div.items():
        if s not in C:
            continue
        for x, a in v.items():
            i = C.index.searchsorted(x)                       # the ex-date, or the first session after it
            if 0 < i < len(C) and (C.index[i] - x).days <= 7:
                p = pc.iat[i, C.columns.get_loc(s)]
                y = a * (1 - TAX) / p if p and p > 0 else np.nan
                if 0 < y < .5:
                    m.iat[i, C.columns.get_loc(s)] *= 1 - y
                    n += 1
    return m[::-1].cumprod()[::-1].shift(-1).fillna(1.0), n


def exdays(C, div):
    """Average excess move around the ex-date, in units of the dividend itself (-1 = the price fell by all of it)."""
    r = (C / C.ffill().shift(1) - 1).clip(-.25, .25)
    ex, pc, rows = r.sub(r.mean(axis=1), axis=0), C.ffill().shift(1), []
    for s, v in div.items():
        if s not in C:
            continue
        for x, a in v.items():
            i = C.index.searchsorted(x)
            if 10 < i < len(C) - 6 and (C.index[i] - x).days <= 7:
                p = pc.iat[i, C.columns.get_loc(s)]
                if p and p > 0 and .02 < a / p < .5:
                    rows.append((ex[s].iloc[i - 5:i + 6].fillna(0) / (a / p)).to_numpy())
    A = np.array(rows)
    return len(A), dict(zip(range(-5, 6), np.round(np.median(A, axis=0), 2).tolist())), dict(zip(range(-5, 6), np.round(A.clip(-4, 4).mean(axis=0), 2).tolist()))


def target(fr, index, k):
    """book.target with the dividends paid."""
    C = nextday._panel(fr, "close")
    A = pd.DataFrame({s: fair.price(f).where(f["volume"] > 0) for s, f in fr.items()}).reindex(C.index) * k
    r = A.shift(-1 - book.H) / A.shift(-1) - 1
    bad = (C / C.shift(1) - 1).abs() > book.JUMP
    near = bad[::-1].rolling(book.H + 2, min_periods=1).max()[::-1].astype(bool)
    return r.where(~near).stack(future_stack=True).reindex(index).groupby(level="date").rank(pct=True) - 0.5


def bag(X, D, ud, cols, b):
    keep = forecast.CFG["by_h"][5]
    forecast.CFG["by_h"][5] = {**keep, "seed0": 100 * b}
    try:
        return ld.trees(X, D, ud, cols, f"bag {b}")
    finally:
        forecast.CFG["by_h"][5] = keep


def verdict(D_, ways):
    """ways: name -> one rank matrix per bag."""
    yrs = (D_["ix"][-1] - D_["ix"][0]).days / 365.25
    rng, shape = np.random.default_rng(11), D_["R"].shape
    noise = [[(rng.normal(0, .05, shape).astype(np.float32), rng.random(shape[1]) < .25) for _ in range(DRAWS)] for _ in range(BAGS)]
    got = {}
    for k, Rs in ways.items():
        rows = []
        for b in range(BAGS):
            for nz, gone in noise[b]:
                Q = pd.DataFrame(Rs[b] + nz).rank(axis=1, pct=True).to_numpy(copy=True)
                Q[:, gone] = np.nan
                e = pd.Series(lr.play(D_, Q, slip=.002), index=D_["ix"])
                y = e.groupby(e.index.year).last()
                rows.append([((e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1) * 100, float((e / e.cummax() - 1).min() * 100)]
                            + ((y / y.shift(1).fillna(e.iloc[0]) - 1) * 100).loc[2019:].tolist())
        got[k] = np.array(rows)
    B, out = got["base"], {}
    mb = np.median(B, axis=0)

    def grow(v):
        return float((np.prod(1 + v / 100) - 1) * 100)
    for k, v in got.items():
        m = np.median(v, axis=0)
        w = (v[:, 0] > B[:, 0]).reshape(BAGS, DRAWS).sum(axis=1)
        r = {"median": round(float(m[0]), 1), "fall": round(float(m[1]), 1), "pairs": int(w.sum()), "bags": w.tolist(), "years": int((m[2:] > mb[2:]).sum()),
             "h1": round(grow(m[2:6]) - grow(mb[2:6]), 1), "h2": round(grow(m[6:]) - grow(mb[6:]), 1), "by_year": [round(float(x)) for x in m[2:]],
             "bag_medians": [round(float(np.median(v[b * DRAWS:(b + 1) * DRAWS, 0])), 1) for b in range(BAGS)]}
        r["pass"] = bool(k != "base" and r["pairs"] >= .75 * BAGS * DRAWS and (w > DRAWS / 2).all() and m[1] >= mb[1] - 2 and r["years"] >= 5 and r["h1"] > 0 and r["h2"] > 0)
        out[k] = r
        print(k, r, flush=True)
    return out


def main():
    t0 = time.time()
    fr, notes = frames(fresh=False)
    fr = {s: corp.adjust(f[~f.index.duplicated()])[0] for s, f in fr.items()}
    ext, gdr, div = ld.fetch(sorted(fr))
    C = nextday._panel(fr, "close")
    out = {"notes": notes, "exdays [n, median, mean]": exdays(C, div)}
    K, out["paid"] = factors(C, div)
    print(json.dumps(out), round(time.time() - t0), flush=True)
    X = forecast.add_targets(nextday.features(fr), fr)
    y0, y1 = book.target(fr, X.index), target(fr, X.index, K)
    print("label changed by dividends", round(float((y0 - y1).abs().gt(.02).mean() * 100), 1), "% of rows", flush=True)
    prof = json.load(open(os.path.join(ROOT, "docs", "universe.json"), encoding="utf-8"))["profiles"]
    ind = {s: (prof.get(s) or {}).get("industry") for s in C.columns}
    G = {"peer": ld.peers(C, {s: v for s, v in ind.items() if v}, X.index), "season": ld.season(C, X.index), "div": ld.dividends(C, div, X.index),
         "global": ld.world(C, ext, gdr, X.index)}
    base, d = forecast.cols(), X.index.get_level_values("date")
    names = {}
    for g, F in G.items():
        names[g] = [g + "_" + c for c in F.columns]
        for c in F.columns:
            X[g + "_" + c] = F[c]
    ud = np.sort(d.unique())
    # the same 55 measures on prices with the dividends paid back; what depends on the level of the price stays raw
    f2 = {s: f.assign(**{c: f[c] * K[s].reindex(f.index).ffill().bfill() for c in ("open", "high", "low", "close")}) for s, f in fr.items()}
    X2 = forecast.add_targets(nextday.features(f2), f2).reindex(X.index)
    for c in ("lprice", "liq", "amihud20"):
        X2[c] = X[c]
    X2["z1"] = X["z1"]
    print("measures changed by dividends", {c: round(float((X2[c] - X[c]).abs().gt(1e-9).mean() * 100), 1) for c in ("r1", "roc5", "roc20", "d_hi250", "lim_dn")}, flush=True)
    sets = {"base": (y0, base), "tr": (y1, base), "tr_div": (y1, base + names["div"]), "tr_global": (y1, base + names["global"]),
            "tr_all": (y1, base + sum(names.values(), [])), "trf": (y1, base)}
    D0, ways, ic = None, {}, {}
    for k, (y, cols) in sets.items():
        Z = X2 if k == "trf" else X
        Z["y"], ways[k] = y, []
        for b in range(BAGS):
            s = bag(Z, d, ud, cols, b)
            if D0 is None:
                D0 = lr.panels(fr, s)
            ways[k].append(lr.panels(fr, s)["R"].astype(np.float32))
            q = pd.DataFrame({"s": s, "y": y1.reindex(s.index)}).dropna()
            ic.setdefault(k, []).append(round(float(q.groupby(level="date").apply(lambda z: z["s"].corr(z["y"], method="spearman")).mean()), 4))
        print(k, ic[k], round(time.time() - t0), flush=True)
    out["rank_ic"] = ic
    print("dividends NOT paid", flush=True)
    out["unpaid"] = verdict(D0, {k: ways[k] for k in ("base", "tr", "tr_div")})
    k_ = K.reindex(index=D0["ix"]).to_numpy()
    kp = K.shift(1).fillna(1.0).reindex(index=D0["ix"]).to_numpy()
    # the previous close on an ex-day is the exchange's own reference: last close minus the dividend
    D1 = {**D0, "P": D0["P"] * k_, "C": D0["C"] * k_, "PC": pd.DataFrame(D0["C"] * k_).ffill().shift(1).to_numpy(copy=True)}
    D1["PC"][0] = D0["PC"][0] * kp[0]
    print("dividends paid", flush=True)
    out["verdict"] = verdict(D1, ways)
    print(round(time.time() - t0), flush=True)
    save("dividends.json", out)


if __name__ == "__main__":
    main()
