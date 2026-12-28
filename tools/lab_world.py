"""lab_world: does the 5-session model learn better when it also reads other markets like ours? Written down before it was run, 28 Dec 2026.

Why: the model learns from about 220 Egyptian stocks, and the test of its first two names moved from +4.2 to +3.0% a trade in one day only because
the data was refreshed. More examples of the same behaviour (what fell comes back, what is quiet stays quiet) should steady it. Nobody tried other
markets: the research log has 227 trials, and the world only entered it as an overnight signal.

What: the same measures, computed inside each market against its own stocks and its own index, Saudi Arabia (.SR), Kuwait (.KW) and Qatar (.QA) from
Yahoo, added to the training rows only. Egypt alone is judged. Walk-forward by year with the same purge.
  base  Egypt only (what runs today)
  sa03  + Saudi Arabia, each row weighing 0.3 of an Egyptian one
  sa10  + Saudi Arabia at full weight
  gu03  + all three at 0.3
Judged on the move a person can trade (referee: next session's average, after the cost):
  ic   rank correlation by night with the net 10-session move (steady, so it decides)
  u    the pair of the page, booked, kept by think.leave up to 40 sessions with the model's own ranking: mean over the market - half the mean loss
Chosen on 2019-2023: the best ic among those whose u is not more than 0.2 under base. Then 2024 on is opened for base and the chosen one only.
Pass: ic higher than base in both parts, better in at least 5 of 8 years, and u on 2024 on not under base. A pass earns a place in the shade, beside the
running model, and nothing more; 2024 on has been looked at many times by other studies, so only new nights can prove it.
"""
import json
import subprocess
import sys
import time
import urllib.request

T0 = time.time()

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0", "yfinance"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lab_common import frames, save  # noqa: E402
from engine import data, duo, forecast, nextday, referee, think  # noqa: E402

MARKETS = {"sa": ("ksa", ".SR"), "kw": ("kuwait", ".KW"), "qa": ("qatar", ".QA")}


def names(scan):
    body = {"filter": [{"left": "type", "operation": "equal", "right": "stock"}], "columns": ["name", "Value.Traded"],
            "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"}, "range": [0, 320]}
    q = urllib.request.Request(f"https://scanner.tradingview.com/{scan}/scan", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    return [r["d"][0] for r in json.load(urllib.request.urlopen(q, timeout=30)).get("data", [])]


def foreign(key):
    import yfinance as yf
    scan, end = MARKETS[key]
    syms, out = [n + end for n in names(scan)], {}
    for k in range(0, len(syms), 40):
        d = yf.download(syms[k:k + 40], start="2013-01-01", interval="1d", auto_adjust=True, group_by="ticker", threads=True, progress=False)
        for s in syms[k:k + 40]:
            try:
                f = d[s].rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
                f = data._clean(f)
            except Exception:  # noqa: BLE001
                continue
            if len(f) >= 250:
                out[s] = f
    print(key, "listed", len(syms), "with history", len(out), "rows", sum(map(len, out.values())), flush=True)
    return out


fr, notes = frames(fresh=False)
fee = 0.67
X0 = nextday.features(fr)
F = {}
for m in MARKETS:
    try:
        w = foreign(m)
        if len(w) >= 30:
            x = nextday.features(w)
            x = forecast.add_targets(x, w)
            F[m] = x[x["n5"].abs().fillna(0) < 0.6]
    except Exception as e:  # noqa: BLE001
        print(m, "failed", type(e).__name__, str(e)[:120], flush=True)
print({k: (len(v), str(v.index.get_level_values("date").min().date())) for k, v in F.items()}, flush=True)
forecast.HORIZONS = (1, 5)
ORIG, ADD = forecast._train, {"rows": None, "w": 0.0}


def train(X, h, end, kind):
    """The model's own _train with the other markets' rows added. Same days, same purge, same half-life."""
    if ADD["rows"] is None or kind == "lin":
        return ORIG(X, h, end, kind)
    dates = X.index.get_level_values("date")
    ud = np.sort(dates.unique())
    i = np.searchsorted(ud, np.datetime64(end)) - forecast.EMBARGO - h
    if i <= 250:
        return None
    C, t = forecast._CFG, f"k{h}"
    tr = X[(dates < ud[i]) & X[f"z{h}"].notna() & X[t].notna()]
    tr = tr.iloc[-forecast.MAX_TRAIN:] if len(tr) > forecast.MAX_TRAIN else tr
    parts, ws = [tr], [np.ones(len(tr))]
    for f in ADD["rows"]:
        g = f[(f.index.get_level_values("date") < ud[i] - np.timedelta64(4, "D")) & f[f"z{h}"].notna() & f[t].notna()]
        if len(g):
            g = g.iloc[-300_000:]           # the newest rows of each market: a run has to end inside its hour and a half
            parts.append(g)
            ws.append(np.full(len(g), ADD["w"]))
    al = pd.concat([p[[*forecast.cols(forecast._FLOW), t]] for p in parts])
    age = (ud[i] - al.index.get_level_values("date").values).astype("timedelta64[D]").astype(float) / 365.0
    return forecast.LEARNERS[kind](al[forecast.cols(forecast._FLOW)].to_numpy(), al[t].to_numpy(), np.concatenate(ws) * 0.5 ** (age / C["half_life"]))


forecast._train = train
VARS = {"base": ([], 0), "sa03": (["sa"], .3), "sa10": (["sa"], 1.0), "gu03": (["sa", "kw", "qa"], .3)}
P = T = None
R = {}


def judge(score):
    P = think.panels(fr, score.unstack().index)
    pct = think._pct(score, P)
    idx, pc = P["close"].index, pct.to_numpy(float)
    n = len(idx)
    days = idx.values.astype("datetime64[D]").astype(np.int64)
    seen, sealed = referee.parts(days)
    use = np.asarray(idx >= pd.Timestamp("2019-01-01")) & (np.arange(n) < n - think.LONG - 6)
    C, A = P["close"].ffill().to_numpy(float), ((P["high"] + P["low"] + P["close"]) / 3).to_numpy(float)
    v = think.value(P)
    cost = np.where(v > 0, referee.cost_pct(v.to_numpy(float)), np.nan)
    a = (P["high"] + P["low"] + P["close"]) / 3
    r = (a / a.ffill().shift(1) - 1).where((P["volume"] > 0) & (v.shift(1) >= referee.MIN_VALUE))
    mk = (1 + r.where(r.abs() < 0.3).mean(axis=1).fillna(0)).cumprod().to_numpy(float)
    net, held, sale = think.kept(P, pct)
    lock = C / np.vstack([C[:1], C[:-1]]) - 1 >= duo.LOCK
    order = [[int(s) for s in np.argsort(-np.where(np.isfinite(pc[t]) & ~lock[t] & (cost[t] > 0), pc[t], -9), kind="stable")[:20]] for t in range(n)]
    Y = think.outcomes(P, 10)
    ic = pd.Series([pct.iloc[t].corr(Y.iloc[t].rank()) if np.isfinite(pc[t] + Y.iloc[t].to_numpy(float)).sum() >= 20 else np.nan for t in range(n)], idx)
    out = {"ic_year": {int(y): round(float(z), 4) for y, z in ic[use].groupby(idx[use].year).mean().items()}}
    for p, m in (("seen", seen & use), ("sealed", sealed & use)):
        rows, _ = duo.walk(order, C, A, cost, net, sale, np.where(m)[0], gifts=False)
        o = np.array([(t, net[t, s], net[t, s] - (mk[sale[t, s]] / mk[t + 1] - 1) * 100, held[t, s]) for t, s in rows if np.isfinite(net[t, s])])
        out[p] = {"ic": round(float(ic[m].mean()), 4), "u": round(float(o[:, 2].mean() - .5 * np.maximum(-o[:, 1], 0).mean()), 2),
                  **think._say(o, days, idx.year.to_numpy())}
    return out


for name, (ms, w) in VARS.items():
    if time.time() - T0 > 62 * 60:
        print(name, "skipped: no time left", flush=True)
        continue
    rows = [F[m] for m in ms if m in F]
    if ms and not rows:
        print(name, "skipped: no data", flush=True)
        continue
    ADD.update(rows=rows or None, w=w)
    keep = {}
    forecast.study(fr, fee_rt_pct=fee, X=X0, keep=keep)
    sc = keep[(5, "lgbm")]["score"]
    R[name] = judge(sc)
    print(round((time.time() - T0) / 60), "min", name, "2019-2023", json.dumps(R[name]["seen"]), flush=True)
b = R["base"]["seen"]
ok = [k for k in R if k != "base" and R[k]["seen"]["u"] >= b["u"] - 0.2 and R[k]["seen"]["ic"] > b["ic"]]
best = max(ok, key=lambda k: R[k]["seen"]["ic"]) if ok else None
print("chosen on 2019-2023:", best, flush=True)
for k in ["base"] + ([best] if best else []):
    print(k, "2024 on", json.dumps(R[k]["sealed"]), "ic by year", R[k]["ic_year"], flush=True)
save("world.json", {"notes": notes, "rows": {k: len(v) for k, v in F.items()}, "chosen": best,
                    "seen": {k: R[k]["seen"] for k in R}, "opened": {k: [R[k]["sealed"], R[k]["ic_year"]] for k in ["base"] + ([best] if best else [])}})
