"""Does a stock's own news help the forecast, out of sample? (study, 15 Dec 2026)

1. Backfill: for every company with a checked Arabic name (engine/ar_names.json), Google News headlines quarter by
   quarter from 2021 (split into months when a quarter is full), kept only when the headline names that company.
2. Features per session d and stock: headlines published in the window (previous session 18:00 UTC, d 18:00 UTC],
   i.e. everything known before tonight's list (evening disclosures included), and the count over the last 5 windows.
3. Tests, all out of sample: (a) next-session and 5-session rank of news stock-days vs the rest, year by year, raw and
   after the forecast's own out-of-sample ranking; (b) the forecast walk-forward with and without the news measures,
   same setup, both horizons. The news measures go into the app's forecast only if (b) wins on the judged years.
4. Which free sources answer from a GitHub runner (disclosures, order book, foreign flow): status codes only.
"""
import collections
import concurrent.futures as cf
import datetime as dt
import json
import time
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import agency, costs, forecast, nextday

t0 = time.time()
START = dt.date(2021, 1, 1)
END = dt.date.today() + dt.timedelta(days=1)
CUT_H = 18          # UTC hour: a headline after 18:00 UTC counts for the next session
FULL = 95           # a quarter with this many results is fetched again month by month


def norm(s):
    return agency._norm(s).lower()


def mentions(title, names):
    t = norm(title)
    tight = t.replace(" ", "")
    for n in names:
        f = norm(n)
        if len(f) < agency.MIN_NAME:
            if agency._whole(f, t) and any(agency._norm(c) in t for c in agency.CUES):
                return True
        elif f in t or f.replace(" ", "") in tight:
            return True
    return False


def query(names, a, b):
    ns = sorted(set(names), key=len, reverse=True)[:3]
    q = " OR ".join(f'"{n}"' for n in ns) + f" after:{a:%Y-%m-%d} before:{b:%Y-%m-%d}"
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": q, "hl": "ar", "gl": "EG", "ceid": "EG:ar"})
    for attempt in range(4):
        try:
            root = ET.fromstring(agency._get(url, timeout=25, retries=0))
            out = []
            for it in root.iter("item"):
                title = (it.findtext("title") or "").strip()
                src = (it.find("source").text if it.find("source") is not None else "") or ""
                if src and title.endswith(" - " + src):
                    title = title[: -len(src) - 3]
                try:
                    when = dt.datetime.strptime(it.findtext("pubDate") or "", "%a, %d %b %Y %H:%M:%S %Z")
                except ValueError:
                    continue
                out.append((when, title))
            return out, None
        except Exception as e:  # noqa: BLE001
            err = str(e)[:80]
            time.sleep(5 * (attempt + 1))
    return None, err


def quarters():
    d = START
    while d < END:
        e = (pd.Timestamp(d) + pd.offsets.QuarterBegin(startingMonth=1)).date()
        yield d, min(e, END)
        d = e


def months(a, b):
    d = a
    while d < b:
        e = (pd.Timestamp(d) + pd.offsets.MonthBegin(1)).date()
        yield d, min(e, b)
        d = e


def fetch(sym, names):
    got, stats = {}, collections.Counter()
    for a, b in quarters():
        items, err = query(names, a, b)
        stats["q"] += 1
        if items is None:
            stats["fail"] += 1
            continue
        if len(items) >= FULL:
            stats["split"] += 1
            for ma, mb in months(a, b):
                more, err = query(names, ma, mb)
                stats["q"] += 1
                if more is None:
                    stats["fail"] += 1
                    continue
                stats["full_month"] += len(more) >= FULL
                items += more
        for when, title in items:
            stats["raw"] += 1
            if not (dt.datetime.combine(a, dt.time()) - dt.timedelta(days=3) <= when < dt.datetime.combine(b, dt.time()) + dt.timedelta(days=3)):
                stats["out_of_window"] += 1
            if mentions(title, names) and not agency.not_about_company(title):
                got[(agency._key({"t": title}), when.date())] = (when, title)
        time.sleep(0.3)
    return sym, sorted(got.values()), stats


fr, notes = frames(fresh=False)
names = {s: n for s, n in agency.AR.items() if s in fr}
print("stocks with names", len(names), "of", len(fr), flush=True)
news, stats = {}, {}
with cf.ThreadPoolExecutor(max_workers=8) as ex:
    for sym, items, st in ex.map(lambda kv: fetch(*kv), names.items()):
        news[sym], stats[sym] = items, dict(st)
tot = collections.Counter()
for st in stats.values():
    tot.update(st)
print("backfill", dict(tot), round(time.time() - t0), flush=True)
per_year = collections.Counter(w.year for v in news.values() for w, _ in v)
print("headlines by year", dict(sorted(per_year.items())), flush=True)

# ---------- features on the forecast's own index
X = nextday.features(fr)
idx = X.index
sessions = np.sort(idx.get_level_values("date").unique())
cut = pd.DatetimeIndex(sessions) + pd.Timedelta(hours=CUT_H)
ev_words = [agency._norm(w) for w, _ in agency.EVENTS if "فائدة" not in w]
cnt, evc = {}, {}
for sym, items in news.items():
    if not items:
        continue
    ts = pd.DatetimeIndex([w for w, _ in items])
    pos = np.searchsorted(cut.values, ts.values, side="left")     # first session whose cut-off is at/after the headline
    ok = pos < len(sessions)
    c = collections.Counter(pos[ok])
    e = collections.Counter(p for p, (_, t), k in zip(pos, items, ok) if k and any(w in agency._norm(t) for w in ev_words))
    cnt[sym], evc[sym] = c, e
syms = idx.get_level_values(1)
dpos = np.searchsorted(sessions, idx.get_level_values("date").values)
n1 = np.array([cnt.get(s, {}).get(p, 0) for s, p in zip(syms, dpos)], float)
e1 = np.array([evc.get(s, {}).get(p, 0) for s, p in zip(syms, dpos)], float)
N = pd.Series(n1, index=idx)
n5 = N.groupby(level=1).transform(lambda v: v.rolling(5, min_periods=1).sum()).to_numpy()
n60 = N.groupby(level=1).transform(lambda v: v.shift(1).rolling(60, min_periods=10).mean()).fillna(0).to_numpy()
NEWS = {"nw1": np.log1p(n1), "nev1": (e1 > 0).astype(float), "nw5": np.log1p(n5), "nwx": np.log1p(n1) - np.log1p(n60)}
covered = pd.Series(n1 > 0, index=idx).groupby(level="date").mean()
print("share of stock-days with news, by year", covered.groupby(covered.index.year).mean().round(4).to_dict(), flush=True)

# ---------- (b) the forecast with and without the news measures (same setup, both horizons)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
res = {"notes": notes, "fee_rt_pct": fee, "backfill": dict(tot), "by_year_headlines": dict(per_year),
       "stock_day_share": covered.groupby(covered.index.year).mean().round(4).to_dict(), "runs": {}}
keep_base = {}
for tag in ("base", "news"):
    t = time.time()
    if tag == "news":
        old = forecast.extra_features

        def ef(frames_, index, _old=old):
            F = _old(frames_, index)
            for k, v in NEWS.items():
                F[k] = pd.Series(v, index=idx).reindex(index).fillna(0).to_numpy()
            return F
        forecast.extra_features = ef
        forecast.EXTRA = list(forecast.EXTRA) + list(NEWS)
    keep = {}
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep)
    if tag == "base":
        keep_base = keep
    res["runs"][tag] = {"secs": round(time.time() - t), "horizons": rep["horizons"], "n_feats": rep.get("n_feats")}
    for h, r in rep["horizons"].items():
        g = r.get("gbm", {})
        print(tag, h, {k: g.get(k) for k in ("ic_mean", "ic_t", "top_excess_pct", "top_net_pct", "cover80_pct")}, flush=True)
        for y, v in (g.get("years") or {}).items():
            print("   ", y, v, flush=True)

# ---------- (a) event study: next-session / 5-session rank of news stock-days, raw and after the forecast
Xt = forecast.add_targets(X, fr)
ev = {}
for h in (1, 5):
    k = Xt[f"k{h}"]
    k = k - k.groupby(level="date").transform("mean")    # centred: 0 = the day's average stock
    P = keep_base.get((h, "gbm"))
    df = pd.DataFrame({"k": k, "nw": n1 > 0, "ev": e1 > 0}).dropna()
    if P is not None:
        df = df.join(P["pct"].rename("pct"), how="left")
        df["bucket"] = (df["pct"] * 10).clip(0, 9.999).floordiv(1)
        df["exp"] = df.groupby("bucket")["k"].transform("mean")
        df["res"] = df["k"] - df["exp"]
    rows = []
    for y, g in df.groupby(df.index.get_level_values("date").year):
        if y < 2021:
            continue
        r = {"year": int(y), "news_days": int(g["nw"].sum()), "event_days": int(g["ev"].sum()),
             "rank_news": round(float(g.loc[g["nw"], "k"].mean()) * 100, 2) if g["nw"].any() else None,
             "rank_event": round(float(g.loc[g["ev"], "k"].mean()) * 100, 2) if g["ev"].any() else None}
        if "res" in g:
            gg = g.dropna(subset=["res"])
            if gg["nw"].any():
                r["after_fc_news"] = round(float(gg.loc[gg["nw"], "res"].mean()) * 100, 2)
                # t-stat on day-level averages (stocks on the same day are not independent)
                dm = gg.loc[gg["nw"], "res"].groupby(level="date").mean()
                r["after_fc_news_t"] = round(float(dm.mean() / (dm.std(ddof=1) / np.sqrt(max(len(dm) / h, 1)))), 2) if len(dm) > 10 else None
            if gg["ev"].any():
                r["after_fc_event"] = round(float(gg.loc[gg["ev"], "res"].mean()) * 100, 2)
        rows.append(r)
        print("event", h, r, flush=True)
    ev[str(h)] = rows
res["event_study"] = ev
res["event_study_note"] = ("rank in points: 0 = the day's middle, +50 = the day's best. after_fc = the same minus what the "
                           "forecast's own out-of-sample ranking already expected for that place")

# ---------- 4. which free sources a runner can reach
probe = {}
for u in ["https://www.egx.com.eg/ar/NewsSearch.aspx", "https://www.egx.com.eg/en/NewsSearch.aspx",
          "https://www.egx.com.eg/ar/Disclosure.aspx", "https://www.egx.com.eg/en/prices.aspx",
          "https://www.mubasher.info/countries/eg/news", "https://english.mubasher.info/markets/EGX",
          "https://www.argaam.com/ar/company/companies-prices/36", "https://www.investing.com/equities/egypt"]:
    try:
        b = agency._get(u, timeout=20, retries=0)
        probe[u] = {"ok": True, "bytes": len(b), "title": (b.decode("utf-8", "ignore").split("<title>")[1].split("</title>")[0].strip()[:90]
                                                          if b"<title>" in b else "")}
    except Exception as e:  # noqa: BLE001
        probe[u] = {"ok": False, "err": str(e)[:90]}
    print("probe", u, probe[u], flush=True)
res["probe"] = probe
res["secs"] = round(time.time() - t0)
save("news_study.json", res)
# the backfill itself, for the next study (headline, UTC time, symbol)
with open("lab_out/news_backfill.jsonl", "w", encoding="utf-8") as f:
    for sym, items in news.items():
        for w, t in items:
            f.write(json.dumps({"s": sym, "at": w.isoformat(timespec="minutes"), "t": t}, ensure_ascii=False) + "\n")
print("done", res["secs"], flush=True)
