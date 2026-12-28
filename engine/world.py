"""2.89.0 المنافس في الظل: the 5-session model taught by Saudi stocks as well, followed beside the one that runs. It chooses nothing in the app.

Tried on 28 Dec 2026 (tools/lab_world.py), rules written before the result. 2019-2023 chose Saudi Arabia at full weight among three mixes; then 2024 on was
opened once. The nightly rank correlation with the net 10-session move went from .092 to .109 before 2024 and from .102 to .107 after it, higher in 7 of 8
years (2025 was lower). That passed. What it did not do: the pair of the page made no more money after 2024 (+2.0% a trade against +2.2%).
So the order is a little better and the profit is not shown to be. Only new nights can say, and this file keeps them.

Every evening both orders are written down before the next session. A night is judged when its 10 sessions are over: which order was nearer to what
happened, on the same names. Its first two are booked by the page's own rule (duo.walk, myfield.trace), beside the page's own two of the same nights.
The verdict was fixed on the first day (`verdict`): 60 judged nights at least, higher, t of 1.5 or more counted by separate 10-night blocks, and a pair not
behind; after 120 without that it is not proven. A "better" is a line for the owner to read. Nothing here moves a rule by itself.

The Saudi prices are read from Yahoo when the model is trained, once a week, and are not kept: only the trees are saved. The running model is trained
every night and this one weekly, a small handicap for this one."""
import gzip
import json

import numpy as np
import pandas as pd

from . import data, duo, forecast, myfield, nextday, think

SCAN = "https://scanner.tradingview.com/ksa/scan"
MOST, WEIGHT, ROWS, LEAST = 320, 1.0, 300_000, 100
H = 10                                     # sessions a night is judged after
KIND = {1: "gbm", 5: "lgbm"}               # the learners the study used
NEED, LAST, T_MIN, BLOCK = 60, 120, 1.5, 10
KEEP = 400
LAB = {"seen": {"ic0": .0921, "ic1": .1089, "net0": 1.41, "net1": 1.65}, "sealed": {"ic0": .1024, "ic1": .1074, "net0": 2.17, "net1": 2.03}, "yrs": 7, "of": 8}


# ---------- once a week, in the research run ----------
def names():
    import urllib.request
    body = {"filter": [{"left": "type", "operation": "equal", "right": "stock"}], "columns": ["name"],
            "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"}, "range": [0, MOST]}
    q = urllib.request.Request(SCAN, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    return [r["d"][0] + ".SR" for r in json.load(urllib.request.urlopen(q, timeout=30)).get("data", [])]


def prices(syms):
    import yfinance as yf
    out = {}
    for k in range(0, len(syms), 40):
        d = yf.download(syms[k:k + 40], start="2013-01-01", interval="1d", auto_adjust=True, group_by="ticker", threads=True, progress=False)
        for s in syms[k:k + 40]:
            try:
                f = data._clean(d[s])
            except (KeyError, ValueError, TypeError):
                continue
            if len(f) >= 250:
                out[s] = f
    return out


def table(frames):
    X = forecast.add_targets(nextday.features(frames), frames)
    return X[X["n5"].abs().fillna(0) < 0.6]


def _fit(X, W, h):
    """The model's own _train on everything known tonight, with the other market's rows added: same purge, same half-life."""
    d = X.index.get_level_values("date")
    ud = np.sort(d.unique())
    i = len(ud) - forecast.EMBARGO - h
    if i <= 250:
        return None
    old, base = forecast._CFG, forecast.CFG
    forecast._CFG = C = {**base, **(base.get("by_h") or {}).get(h, {})}
    try:
        t, fc = f"k{h}", forecast.cols()
        a = X[(d < ud[i]) & X[f"z{h}"].notna() & X[t].notna()].iloc[-forecast.MAX_TRAIN:]
        b = W[(W.index.get_level_values("date") < ud[i] - np.timedelta64(4, "D")) & W[f"z{h}"].notna() & W[t].notna()].iloc[-ROWS:]
        al = pd.concat([q[[*fc, t]] for q in (a, b)])
        age = (ud[i] - al.index.get_level_values("date").values).astype("timedelta64[D]").astype(float) / 365.0
        w = np.r_[np.ones(len(a)), np.full(len(b), WEIGHT)] * 0.5 ** (age / C["half_life"])
        return forecast.LEARNERS[KIND[h]](al[fc].to_numpy(), al[t].to_numpy(), w)
    finally:
        forecast._CFG = old


def train(frames, X=None, other=None):
    """Tonight's model, or an error that says why there is none: the old one then stays."""
    other = prices(names()) if other is None else other
    if len(other) < LEAST:
        raise ValueError(f"only {len(other)} Saudi stocks came")
    X = forecast.add_targets(nextday.features(frames) if X is None else X, frames)
    W = table(other)
    m = {str(h): _fit(X, W, h) for h in KIND}
    if not all(m.values()):
        return None
    return {"h": m, "feats": forecast.cols(), "blend1": forecast.CFG["blend1"], "made": str(X.index.get_level_values("date").max().date()),
            "from": {"stocks": len(other), "rows": int(min(len(W), ROWS))}}


def save(path, model):
    with open(path, "wb") as f:
        f.write(gzip.compress(json.dumps({"v": 1, "model": model}).encode(), 9, mtime=0))


def load(path):
    try:
        with gzip.open(path) as f:
            d = json.loads(f.read())
        return d["model"] if d.get("v") == 1 and d["model"]["feats"] == forecast.cols() else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def stale(path, day, keep=7):
    m = load(path)
    return not m or (pd.Timestamp(day) - pd.Timestamp(m["made"])).days >= keep


# ---------- every evening ----------
def order(model, frames, day, only):
    """The names of `only`, the best first. The night's own ranking is made over every stock, as the running model does, then cut to these."""
    X = nextday.features(frames)
    if X.empty or str(X.index.get_level_values("date").max().date()) != day:
        return []
    T = forecast.add_targets(X, frames).xs(pd.Timestamp(day), level="date")
    A = T[model["feats"]].to_numpy()
    s = forecast.blend_scores(forecast.predict(model["h"]["5"], A), forecast.predict(model["h"]["1"], A), pd.Index([day] * len(A)), model["blend1"])
    s = pd.Series(s, T.index).sort_values(ascending=False, kind="stable")
    return [k for k in s.index if k in only]


def _as_log(nights):
    """Its own nights in the shape of the forecast's log, so the same code follows its pair."""
    return [{"date": n["d"], "p": {s: [0, 0, 0, 0, 0, k + 1] for k, s in enumerate(n["r"])}} for n in nights if n.get("r")]


def judge(nights, frames):
    """Both orders of a night against the net move a person could make in the 10 sessions after it, on the same names. The night keeps the running
    model's order too (`b`): the forecast's own log drops a night's ranking after 5 sessions."""
    wait = [n for n in nights if n.get("r")]
    if not wait:
        return
    P = think.panels({s: f.iloc[-140:] for s, f in frames.items() if len(f)})
    sess = [str(d.date()) for d in P["close"].index]
    Y = think.outcomes(P, H)
    for n in wait:
        if n["d"] not in sess or sess.index(n["d"]) + 1 + H >= len(sess):
            continue
        a, b = (pd.Series({s: k + 1.0 for k, s in enumerate(n.pop(q))}, dtype=float) for q in ("b", "r"))
        D = pd.concat([a, b, Y.iloc[sess.index(n["d"])]], axis=1, keys=("a", "b", "y"), join="inner").dropna()
        if len(D) >= 20:
            n.update(ic0=round(float(-D["a"].corr(D["y"], method="spearman")), 4), ic1=round(float(-D["b"].corr(D["y"], method="spearman")), 4), n=len(D))


def _pair(rows):
    F = [b["f"] for b in rows if (b.get("f") or {}).get("net") is not None]
    return {"n": len(F), "done": sum(f["act"] == "done" for f in F), "net": round(float(np.mean([f["net"] for f in F])), 2) if F else None}


def verdict(L):
    if L["n"] < NEED:
        return "wait"
    if L["ic1"] <= L["ic0"]:
        return "worse"
    a, b = L["main"]["net"], L["mine"]["net"]
    if (L["t"] or 0) >= T_MIN and (a is None or b is None or b >= a):
        return "better"
    return "unproven" if L["n"] >= LAST else "wait"


def live(st, book):
    """book: the page's own trades (duo.json), of which only the two of the same nights count."""
    J = [n for n in st["nights"] if n.get("ic1") is not None]
    L = {"n": len(J), "need": NEED, "ic0": None, "ic1": None, "won": 0, "t": None}
    if J:
        x = np.array([n["ic1"] - n["ic0"] for n in J])
        z = np.array([q.mean() for q in np.array_split(x, max(len(x) // BLOCK, 1))])
        L.update(ic0=round(float(np.mean([n["ic0"] for n in J])), 4), ic1=round(float(np.mean([n["ic1"] for n in J])), 4), won=int((x > 0).sum()),
                 t=round(float(z.mean() / z.std(ddof=1) * len(z) ** .5), 2) if len(z) > 2 and z.std(ddof=1) > 0 else None)
    first = st["nights"][0]["d"] if st["nights"] else "9"
    L["mine"], L["main"] = _pair(st["book"]), _pair([b for b in book or [] if b["role"] == "two" and b["d"] >= first and not b.get("late")])
    L["k"] = verdict(L)
    return L


def update(st, day, fresh, frames, fdays, model, book=None, fp=None):
    """fresh: tonight's frames (what the running model ranked). frames: every stock. fdays: the forecast's log, whose night of `day` is already in it."""
    st = st if st and st.get("nights") is not None else {"nights": [], "book": []}
    base = next((d for d in reversed(fdays or []) if str(d["date"]) == day), None)
    ranks = duo.ranks_of(base) if base else {}
    key = [day, model["made"], base.get("m")] if model and base else None
    if key and len(ranks) >= 20 and st.get("key") != key:
        r = order(model, fresh, day, ranks)
        if len(r) >= 20:
            top = sorted(ranks, key=ranks.get)
            st["nights"] = ([n for n in st["nights"] if n["d"] != day] + [{"d": day, "r": r, "b": top}])[-KEEP:]
            st["book"] = [b for b in st["book"] if b["d"] != day]
            lock = duo._locked(frames, r[:30]) | {x["s"] for x in fp or [] if x.get("lock") == "up"}
            held, two = duo._open(st), [s for s in r if s not in lock and s in frames][:2]
            st["book"] = (st["book"] + [{"d": day, "s": s, "role": "two", "pc": {}, "f": {"act": "wait"}} for s in two if s not in held])[-KEEP:]
            st["today"] = {"date": day, "two": two, "same": len(set(two) & set([s for s in top if s not in lock][:2])), "ten": len(set(r[:10]) & set(top[:10]))}
            st["key"], st["made"], st["from"] = key, model["made"], model.get("from")
    myfield.trace([(b["d"], b, think.LONG) for b in st["book"]], _as_log(st["nights"]), frames)
    judge(st["nights"], frames)
    st["live"], st["lab"] = live(st, book), LAB
    return st
