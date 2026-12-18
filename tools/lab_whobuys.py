"""Who bought and who sold: does it help the forecast, out of sample? (study, 18 Dec 2026)

EGX does not publish, for free, who traded each stock (per-stock Egyptian/Arab/foreign or institution/individual
splits). What is public:
  A. market-wide: each session's net buying or selling by foreigners, Arabs, Egyptians, institutions and
     individuals, reported every evening in the press ("بدعم مشتريات الأجانب", "الأجانب يتجهون للبيع");
  B. per company, as events: a company buying its own shares (أسهم خزينة), a holder raising or cutting a stake,
     insiders' trades, big deals on a stock, and the press round-ups of the big holders' trades ("تحركات الكبار").
Both are rebuilt from Google News headlines 2021+, day by day (A) and month by month (B), and tested:
  A. sign of each group's net on session d (headlines up to d 18:00 UTC) against the market's next session and next
     5 sessions, year by year, with and without the day's own move as a control;
  B. event study: the stock's place among all stocks over the next 1 and 5 sessions, raw and after the forecast's
     own out-of-sample ranking, year by year; plus the forecast walk-forward with and without event measures.
Nothing here changes the app: a measure goes into the forecast only if it wins on the judged years.
"""
import collections
import concurrent.futures as cf
import datetime as dt
import json
import re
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
CUT_H = 18
FULL = 95
N = agency._norm


def rss(q, a, b):
    q = f"{q} after:{a:%Y-%m-%d} before:{b:%Y-%m-%d}"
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
            time.sleep(6 * (attempt + 1))
    return None


def spans(a, b, freq):
    d = a
    while d < b:
        e = (pd.Timestamp(d) + (pd.offsets.MonthBegin(1) if freq == "M" else pd.Timedelta(days=7))).date()
        yield d, min(e, b)
        d = e


def fetch_split(q):
    """month by month; a full month again week by week"""
    got, st = {}, collections.Counter()
    for a, b in spans(START, END, "M"):
        items = rss(q, a, b)
        st["q"] += 1
        if items is None:
            st["fail"] += 1
            continue
        if len(items) >= FULL:
            st["split"] += 1
            for wa, wb in spans(a, b, "W"):
                more = rss(q, wa, wb)
                st["q"] += 1
                if more is None:
                    st["fail"] += 1
                    continue
                items += more
        for w, t in items:
            got[(agency._key({"t": t}), w.date())] = (w, t)
        time.sleep(0.2)
    return q, sorted(got.values()), st


# ---------------------------------------------------------------- B. per-company events
EVQ = {
    "treasury": '"أسهم خزينة" OR "سهم خزينة" OR "أسهم الخزينة"',
    "roundup": '"تحركات الكبار" OR "صفقات الكبار" OR "تحركات كبار المستثمرين" OR "تحركات المساهمين الرئيسيين"',
    "stake_up": '"ترفع حصتها" OR "يرفع حصته" OR "رفع حصته" OR "زيادة حصته" OR "زيادة حصتها" OR "يزيد حصته" OR "تزيد حصتها"',
    "stake_down": '"تخفض حصتها" OR "يخفض حصته" OR "خفض حصته" OR "تقلص حصتها" OR "يقلص حصته" OR "يتخارج" OR "تتخارج"',
    "deal": '"تنفيذ صفقة على" OR "صفقة على أسهم" OR "صفقة على سهم" OR "صفقات على أسهم" OR "نقل ملكية"',
    "insider": '("عضو مجلس" OR "رئيس مجلس" OR "مساهم رئيسي" OR "أطراف مرتبطة" OR "العضو المنتدب") (يشتري OR يبيع OR شراء OR بيع) سهم',
}
BUY_W = [N(w) for w in ("شراء", "يشتري", "تشتري", "اشترى", "اشترت", "مشتريات", "يرفع", "ترفع", "رفع", "زيادة", "يزيد", "تزيد", "تجميع", "يستحوذ", "تستحوذ")]
SELL_W = [N(w) for w in ("بيع", "يبيع", "تبيع", "باع", "باعت", "مبيعات", "يخفض", "تخفض", "خفض", "تقلص", "يقلص", "تخارج", "يتخارج", "تتخارج", "تسييل")]


def name_spans(title, universe):
    """every company named in the headline, with where its name starts (longest names first, no overlap)"""
    t = N(title).lower()
    taken, out = [], []
    for frag, s in agency.name_index({}):
        if s not in universe:
            continue
        if len(frag) < agency.MIN_NAME:
            pat = "(?<![" + agency.AR_LETTER + "])" + re.escape(frag) + "(?![" + agency.AR_LETTER + "])"
            if not any(N(c) in t for c in agency.CUES):
                continue
        else:
            pat = re.escape(frag)
        for m in re.finditer(pat, t):
            if any(a <= m.start() < b or a < m.end() <= b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            out.append((m.start(), s))
    return t, sorted(out)


def nearest_dir(t, pos, back=45, fwd=0):
    lo, best = max(0, pos - back), None
    seg = t[lo:pos + fwd]
    for words, d in ((BUY_W, 1), (SELL_W, -1)):
        for w in words:
            for m in re.finditer(re.escape(w), seg):
                dist = abs((lo + m.start()) - pos)
                if best is None or dist < best[0]:
                    best = (dist, d)
    return best[1] if best else 0


def classify(fam, title, universe):
    """-> list of (symbol, kind) with kind in buy/sell/treasury/deal"""
    if agency.not_about_company(title):
        return []
    t, names = name_spans(title, universe)
    if not names:
        return []
    if fam == "treasury":
        if not re.search(N("خزين"), t):
            return []
        if any(N(w) in t for w in ("بيع أسهم الخزينة", "بيع أسهم خزينة", "إعدام", "اعدام", "تخفيض رأس")):
            return []
        return [(names[0][1], "treasury")]
    if fam in ("stake_up", "stake_down"):
        m = re.search(N(" في "), t)
        tgt = [s for p, s in names if m and p > m.start()] or [names[-1][1]]
        return [(tgt[0], "buy" if fam == "stake_up" else "sell")]
    if fam == "deal":
        return [(names[0][1], "deal")]
    if fam in ("roundup", "insider"):
        out = []
        for p, s in names:
            d = nearest_dir(t, p, back=45 if fam == "roundup" else 80)
            if d == 0 and fam == "insider":
                d = 1 if any(w in t for w in BUY_W) and not any(w in t for w in SELL_W) else (-1 if any(w in t for w in SELL_W) and not any(w in t for w in BUY_W) else 0)
            if d:
                out.append((s, "buy" if d > 0 else "sell"))
        return out
    return []


# ---------------------------------------------------------------- A. market-wide flows by group
GROUPS = {
    "foreign": ["الأجانب", "أجانب", "الأجنبية", "أجنبية", "الاجانب", "اجانب", "الاجنبيه", "اجنبيه"],
    "arab": ["العرب", "عربية", "عربيه"],
    "egyptian": ["المصريين", "مصريين", "المصريون"],
    "institutions": ["المؤسسات"],
    "individuals": ["الأفراد", "الافراد"],
}
FLOWQ = ('البورصة (الأجانب OR العرب OR المصريين OR المؤسسات OR الأفراد) '
         '(مشتريات OR مبيعات OR "صافي شراء" OR "صافي بيع" OR "للشراء" OR "للبيع")')


BEFORE = [(N(x), 1) for x in ("مشتريات", "صافي شراء")] + [(N(x), -1) for x in ("مبيعات", "صافي بيع")]
AFTER = ([(N(x), 1) for x in ("مشتريات", "شراء", "للشراء", "الشراء", "يشترون")] +
         [(N(x), -1) for x in ("مبيعات", "بيع", "للبيع", "البيع", "يبيعون", "تخارج")])


def flow_votes(title):
    """each group's direction in a market report headline: a noun right before the group ("مشتريات الأجانب"),
    else the first direction word after it ("الأجانب يتجهون للبيع")"""
    t = N(title)
    if not any(w in t for w in (N("البورصة"), N("الأسهم"), N("المؤشر"), N("إيجي إكس"), "egx")):
        return {}
    out = {}
    for g, ws in GROUPS.items():
        for w in ws:
            pat = "(?<![" + agency.AR_LETTER + "])(?:و|ب|ل)?" + re.escape(N(w)) + "(?![" + agency.AR_LETTER + "])"
            for m in re.finditer(pat, t):
                d = 0
                pre = t[max(0, m.start() - 14):m.start()]
                hits = [(pre.rfind(x), v) for x, v in BEFORE if pre.rfind(x) >= 0]
                if hits:
                    d = max(hits)[1]
                else:
                    post = t[m.end():m.end() + 30]
                    hits = [(post.find(x), v) for x, v in AFTER if post.find(x) >= 0]
                    if hits:
                        d = min(hits)[1]
                if d:
                    out[g] = out.get(g, 0) + d
    return {g: int(np.sign(v)) for g, v in out.items() if v}


def flow_day(d):
    items = rss(FLOWQ, d, d + dt.timedelta(days=1))
    return d, items


fr, notes = frames(fresh=False)
universe = set(fr)
print("stocks", len(fr), notes, flush=True)

# ---- B fetch
ev_raw, ev_stats = {}, {}
with cf.ThreadPoolExecutor(max_workers=6) as ex:
    for (fam, q), (_, items, st) in zip(EVQ.items(), ex.map(lambda q: fetch_split(q), EVQ.values())):
        ev_raw[fam], ev_stats[fam] = items, dict(st)
        print("events", fam, len(items), dict(st), round(time.time() - t0), flush=True)
events = []
for fam, items in ev_raw.items():
    for w, t in items:
        for s, kind in classify(fam, t, universe):
            events.append({"s": s, "at": w.isoformat(timespec="minutes"), "kind": kind, "fam": fam, "t": t})
seen, ev = set(), []
for e in events:
    k = (e["s"], e["kind"], e["at"][:10])
    if k not in seen:
        seen.add(k)
        ev.append(e)
events = ev
print("classified events", collections.Counter(e["kind"] for e in events), flush=True)
print("by year", dict(sorted(collections.Counter(e["at"][:4] for e in events).items())), flush=True)

# ---- A fetch (one query per calendar day; weekends included, Friday/Saturday reports are about Thursday)
days = list(pd.date_range(START, END - dt.timedelta(days=1)).date)
flow_items = {}
with cf.ThreadPoolExecutor(max_workers=8) as ex:
    for d, items in ex.map(flow_day, days):
        flow_items[d] = items or []
print("flow headlines", sum(len(v) for v in flow_items.values()), "days with none", sum(1 for v in flow_items.values() if not v),
      round(time.time() - t0), flush=True)

# ---------------------------------------------------------------- shared: sessions, returns
X = nextday.features(fr)
idx = X.index
sessions = pd.DatetimeIndex(np.sort(idx.get_level_values("date").unique()))
cut = sessions + pd.Timedelta(hours=CUT_H)
C = nextday._panel(fr, "close")
R = (C / C.shift(1) - 1).clip(-0.3, 0.3)
tov = (nextday._panel(fr, "close") * nextday._panel(fr, "volume")).rolling(60, min_periods=20).mean()
big = tov.rank(axis=1, ascending=False) <= 50
mkt = pd.DataFrame({"ew": R.mean(axis=1), "big": R.where(big.shift(1, fill_value=False)).mean(axis=1)}).reindex(sessions)


def session_of(ts):
    p = np.searchsorted(cut.values, np.datetime64(ts), side="left")
    return p if p < len(sessions) else None


# ---- A test
votes = collections.defaultdict(lambda: collections.defaultdict(int))
nh = collections.Counter()
for d, items in flow_items.items():
    for w, t in items:
        p = session_of(w)
        if p is None:
            continue
        v = flow_votes(t)
        if v:
            nh[p] += 1
        for g, s in v.items():
            votes[g][p] += s
res = {"notes": notes, "ev_stats": ev_stats, "flow_headlines_used": sum(nh.values()),
       "flow_sessions_covered": {str(y): float(np.mean([nh.get(i, 0) > 0 for i in range(len(sessions)) if sessions[i].year == y]))
                                 for y in sorted(set(sessions.year)) if y >= 2021}}
print("flow coverage", res["flow_sessions_covered"], flush=True)
flow = {}
for g in GROUPS:
    s = pd.Series(0.0, index=sessions)
    for p, v in votes[g].items():
        s.iloc[p] = np.sign(v)
    flow[g] = s
F = pd.DataFrame(flow)
A = {}
for g in GROUPS:
    out = {}
    for col in ("ew", "big"):
        r = mkt[col]
        n1 = r.shift(-1)
        n5 = sum(r.shift(-k) for k in range(1, 6))
        df = pd.DataFrame({"s": F[g], "r0": r, "n1": n1, "n5": n5}).dropna()
        df = df[(df.index.year >= 2021) & (df["s"] != 0)]
        rows = {}
        for y, gg in list(df.groupby(df.index.year)) + [("all", df)]:
            b, s_ = gg[gg["s"] > 0], gg[gg["s"] < 0]
            if len(b) < 10 or len(s_) < 10:
                continue
            row = {"buy_days": len(b), "sell_days": len(s_)}
            for h, col2, scale in (("1", "n1", 1), ("5", "n5", 5)):
                diff = b[col2].mean() - s_[col2].mean()
                se = np.sqrt(b[col2].var() / max(len(b) / scale, 1) + s_[col2].var() / max(len(s_) / scale, 1))
                row[f"diff{h}_pct"] = round(float(diff) * 100, 3)
                row[f"t{h}"] = round(float(diff / se), 2) if se > 0 else None
                # control for the day's own move (flows follow the day's move): OLS n ~ s + r0
                M = np.column_stack([np.ones(len(gg)), gg["s"], gg["r0"]])
                beta, *_ = np.linalg.lstsq(M, gg[col2].to_numpy(), rcond=None)
                row[f"ctrl{h}_pct"] = round(float(beta[1]) * 100, 3)
            row["same_day_diff_pct"] = round(float(b["r0"].mean() - s_["r0"].mean()) * 100, 3)
            rows[str(y)] = row
        out[col] = rows
        print("flow", g, col, json.dumps(rows.get("all")), flush=True)
        for y, row in rows.items():
            if y != "all":
                print("   ", y, row, flush=True)
    A[g] = out
res["A_market_flow"] = A
res["A_note"] = ("diff = next-session (or next-5) market return after net-buy days minus after net-sell days; ctrl = the same "
                 "with the day's own move held fixed; same_day = how much the flow just echoes that day's move")

# ---- B features on the forecast index
kinds = ("buy", "sell", "treasury", "deal")
cnt = {k: collections.defaultdict(collections.Counter) for k in kinds}
for e in events:
    p = session_of(pd.Timestamp(e["at"]))
    if p is not None:
        cnt[e["kind"]][e["s"]][p] += 1
syms = idx.get_level_values(1)
dpos = sessions.searchsorted(idx.get_level_values("date"))
E1 = {k: np.array([cnt[k][s].get(p, 0) if s in cnt[k] else 0 for s, p in zip(syms, dpos)], float) for k in kinds}
E5 = {k: pd.Series(v, index=idx).groupby(level=1).transform(lambda x: x.rolling(5, min_periods=1).sum()).to_numpy() for k, v in E1.items()}
cover = {k: int((v > 0).sum()) for k, v in E1.items()}
print("event stock-days", cover, flush=True)
res["B_event_stock_days"] = cover
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
WHO = {"wb5": np.sign(E5["buy"] + E5["treasury"]), "ws5": np.sign(E5["sell"]), "wd5": np.sign(E5["deal"])}
res["runs"] = {}
keep_base = {}
for tag in ("base", "who"):
    t = time.time()
    if tag == "who":
        old = forecast.extra_features

        def ef(frames_, index, _old=old):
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
res["B_event_study"] = B
res["B_note"] = "rank points: 0 = the day's middle stock; after_fc = minus what the forecast's own out-of-sample rank expected"
res["secs"] = round(time.time() - t0)
save("whobuys_study.json", res)
with open("lab_out/whobuys_events.jsonl", "w", encoding="utf-8") as f:
    for e in events:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
with open("lab_out/whobuys_flow_headlines.jsonl", "w", encoding="utf-8") as f:
    for d, items in sorted(flow_items.items()):
        for w, t in items:
            f.write(json.dumps({"at": w.isoformat(timespec="minutes"), "t": t, "v": flow_votes(t)}, ensure_ascii=False) + "\n")
F.to_csv("lab_out/whobuys_flow_daily.csv")
print("done", res["secs"], flush=True)
