"""Who bought and who sold, per company, second pass (18 Dec 2026).

The first pass (lab_whobuys.py) asked Google News market-wide, month by month: it found only 228 events, mostly from
2026, and its day-by-day market-flow history came back almost empty before 2026 (old date filters were ignored).
Here every company is asked for on its own, quarter by quarter from 2021 (the way the news study got 14,665 dated
headlines), with the who-bought words in the query, and the earlier news backfill is added. Each headline is sorted
by its own words (engine/whobuys.family_of) and read for which company bought or sold (engine/whobuys.classify).
Tests: event study (next 1 and 5 sessions, raw and after the forecast's own out-of-sample ranking, year by year) and
the forecast walk-forward with and without the event measures.
"""
import collections
import concurrent.futures as cf
import datetime as dt
import gzip
import json
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from lab_common import ROOT, frames, save
from engine import agency, costs, forecast, nextday, whobuys as wb

t0 = time.time()
START = dt.date(2021, 1, 1)
END = dt.date.today() + dt.timedelta(days=1)
CUT_H = 18
FULL = 95
WORDS = '(خزينة OR حصة OR حصته OR حصتها OR صفقة OR الكبار OR يتخارج OR تتخارج OR "نقل ملكية")'


def query(names, a, b):
    ns = sorted(set(names), key=len, reverse=True)[:3]
    q = "(" + " OR ".join(f'"{n}"' for n in ns) + ") " + WORDS + f" after:{a:%Y-%m-%d} before:{b:%Y-%m-%d}"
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
            return out
        except Exception:  # noqa: BLE001
            time.sleep(5 * (attempt + 1))
    return None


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
    got, st = {}, collections.Counter()
    for a, b in quarters():
        items = query(names, a, b)
        st["q"] += 1
        if items is None:
            st["fail"] += 1
            continue
        if len(items) >= FULL:
            for ma, mb in months(a, b):
                more = query(names, ma, mb)
                st["q"] += 1
                if more is not None:
                    items += more
        for w, t in items:
            lo, hi = dt.datetime.combine(a, dt.time()) - dt.timedelta(days=3), dt.datetime.combine(b, dt.time()) + dt.timedelta(days=3)
            if not lo <= w < hi:
                st["out_of_window"] += 1
                continue
            got[(agency._key({"t": t}), w.date())] = (w, t)
        time.sleep(0.2)
    return sym, sorted(got.values()), st


fr, notes = frames(fresh=False)
universe = set(fr)
names = {s: n for s, n in agency.AR.items() if s in fr}
heads, tot = {}, collections.Counter()
with cf.ThreadPoolExecutor(max_workers=8) as ex:
    for sym, items, st in ex.map(lambda kv: fetch(*kv), names.items()):
        tot.update(st)
        for w, t in items:
            heads[(agency._key({"t": t}), w.date())] = (w, t)
print("fetched", dict(tot), len(heads), round(time.time() - t0), flush=True)
old = 0
with gzip.open(os.path.join(ROOT, "data", "news_backfill.jsonl.gz"), "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        w = dt.datetime.fromisoformat(r["at"])
        k = (agency._key({"t": r["t"]}), w.date())
        if k not in heads:
            heads[k] = (w, r["t"])
            old += 1
print("plus earlier backfill", old, "total", len(heads), flush=True)
events, fams = [], collections.Counter()
seen = set()
for w, t in heads.values():
    fam = wb.family_of(t)
    if not fam:
        continue
    fams[fam] += 1
    for s, kind in wb.classify(fam, t, universe):
        k = (s, kind, w.date())
        if k in seen:
            continue
        seen.add(k)
        events.append({"s": s, "at": w.isoformat(timespec="minutes"), "kind": kind, "fam": fam, "t": t})
print("headlines by family", dict(fams), flush=True)
print("events", collections.Counter(e["kind"] for e in events), flush=True)
by_year = collections.Counter((e["at"][:4], e["kind"]) for e in events)
print("by year", {y: {k: by_year[(y, k)] for k in ("buy", "sell", "treasury", "deal")} for y in sorted({y for y, _ in by_year})}, flush=True)

X = nextday.features(fr)
idx = X.index
sessions = pd.DatetimeIndex(np.sort(idx.get_level_values("date").unique()))
cut = sessions + pd.Timedelta(hours=CUT_H)
kinds = ("buy", "sell", "treasury", "deal")
cnt = {k: collections.defaultdict(collections.Counter) for k in kinds}
for e in events:
    p = np.searchsorted(cut.values, np.datetime64(pd.Timestamp(e["at"])), side="left")
    if p < len(sessions):
        cnt[e["kind"]][e["s"]][p] += 1
syms = idx.get_level_values(1)
dpos = sessions.searchsorted(idx.get_level_values("date"))
E1 = {k: np.array([cnt[k][s].get(p, 0) if s in cnt[k] else 0 for s, p in zip(syms, dpos)], float) for k in kinds}
E5 = {k: pd.Series(v, index=idx).groupby(level=1).transform(lambda x: x.rolling(5, min_periods=1).sum()).to_numpy() for k, v in E1.items()}
res = {"notes": notes, "fetch": dict(tot), "headlines": len(heads), "families": dict(fams),
       "events": dict(collections.Counter(e["kind"] for e in events)),
       "event_stock_days": {k: int((v > 0).sum()) for k, v in E1.items()}, "runs": {}}
print("event stock-days", res["event_stock_days"], flush=True)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
WHO = {"wb5": np.sign(E5["buy"] + E5["treasury"]), "ws5": np.sign(E5["sell"]), "wd5": np.sign(E5["deal"])}
keep_base = {}
for tag in ("base", "who"):
    t = time.time()
    if tag == "who":
        old_ef = forecast.extra_features

        def ef(frames_, index, _old=old_ef):
            Fx = _old(frames_, index)
            for k, v in WHO.items():
                Fx[k] = pd.Series(v, index=idx).reindex(index).fillna(0).to_numpy()
            return Fx
        forecast.extra_features = ef
        forecast.EXTRA = list(forecast.EXTRA) + list(WHO)
    keep = {}
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep)
    if tag == "base":
        keep_base = keep
    res["runs"][tag] = {"secs": round(time.time() - t), "horizons": rep["horizons"]}
    for h, r in rep["horizons"].items():
        g = r.get("gbm", {})
        print(tag, h, {k: g.get(k) for k in ("ic_mean", "ic_t", "top_excess_pct", "top_net_pct")}, flush=True)
        for y, v in (g.get("years") or {}).items():
            print("   ", y, v, flush=True)
Xt = forecast.add_targets(X, fr)
B = {}
for h in (1, 5):
    k = Xt[f"k{h}"]
    k = k - k.groupby(level="date").transform("mean")
    P = keep_base[(h, "gbm")]
    cols = {"k": k}
    for kind in kinds:
        cols[kind] = E1[kind] > 0
    cols["buy_any"] = (E1["buy"] + E1["treasury"]) > 0
    df = pd.DataFrame(cols, index=idx).join(P["pct"].rename("pct"), how="inner").dropna()
    df["exp"] = df.groupby((df["pct"] * 10).clip(0, 9.999).floordiv(1))["k"].transform("mean")
    df["res"] = df["k"] - df["exp"]
    rows = []
    for y, g in list(df.groupby(df.index.get_level_values("date").year)) + [("all", df)]:
        if y != "all" and y < 2021:
            continue
        r = {"year": y if y == "all" else int(y)}
        for col in ("buy_any", "treasury", "buy", "sell", "deal"):
            gg = g[g[col]]
            r[col + "_n"] = int(len(gg))
            if len(gg):
                r[col + "_raw"] = round(float(gg["k"].mean()) * 100, 2)
                r[col + "_after_fc"] = round(float(gg["res"].mean()) * 100, 2)
                dm = gg["res"].groupby(level="date").mean()
                r[col + "_t"] = round(float(dm.mean() / (dm.std(ddof=1) / np.sqrt(max(len(dm) / h, 1)))), 2) if len(dm) > 10 else None
        rows.append(r)
        print("event", h, r, flush=True)
    B[str(h)] = rows
res["event_study"] = B
res["note"] = "rank points: 0 = the day's middle stock, +50 the best; after_fc = minus what the forecast's own out-of-sample rank expected"
res["secs"] = round(time.time() - t0)
save("whobuys_study2.json", res)
with open("lab_out/whobuys_events2.jsonl", "w", encoding="utf-8") as f:
    for e in sorted(events, key=lambda e: e["at"]):
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
print("done", res["secs"], flush=True)
