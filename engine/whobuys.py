"""Who bought and who sold (information on the page, not part of the forecast unless a study proves it).

1. Market-wide, per session: net buying/selling of stocks by Egyptians, Arabs and foreigners, as institutions and as
   individuals. EGX publishes it on its investor-categories page; that page needs a real browser, so the numbers are
   read from an open project that collects the same EGX endpoint every session (github.com/ahmedetrby/egx-data).
   Every row is checked (the three nationality nets of each group must cancel out) and kept in data/ so our own
   history grows even if that project stops.
2. Per company, as events from the press: a company buying its own shares (treasury shares), a holder raising or
   cutting a stake, insiders' trades, big deals on a stock, and the round-ups of the big holders' trades.
"""
import csv
import datetime as dt
import io
import json
import os
import re

from . import agency, safejson

FLOWS_URL = "https://raw.githubusercontent.com/ahmedetrby/egx-data/main/EGX_Instruments.csv"
FLOWS_TTL_MIN = 120
EVENTS_TTL_MIN = 60
KEEP_DAYS = 14
GROUP = {"اجمالي": "total", "افراد": "individuals", "مؤسسات": "institutions"}
NAT = {"مصريين": "egy", "مصرين": "egy", "عرب": "arab", "اجانب": "foreign"}
N = agency._norm

EVQ = {
    "treasury": '"أسهم خزينة" OR "سهم خزينة" OR "أسهم الخزينة"',
    "roundup": '"تحركات الكبار" OR "صفقات الكبار" OR "تحركات كبار المستثمرين" OR "تحركات المساهمين الرئيسيين"',
    "stake_up": '"ترفع حصتها" OR "يرفع حصته" OR "رفع حصته" OR "زيادة حصته" OR "زيادة حصتها" OR "يزيد حصته" OR "تزيد حصتها"',
    "stake_down": '"تخفض حصتها" OR "يخفض حصته" OR "خفض حصته" OR "تقلص حصتها" OR "يقلص حصته" OR "يتخارج" OR "تتخارج"',
    "deal": '"تنفيذ صفقة على" OR "صفقة على أسهم" OR "صفقة على سهم" OR "صفقات على أسهم" OR "نقل ملكية"',
    "insider": '("عضو مجلس" OR "رئيس مجلس" OR "مساهم رئيسي" OR "أطراف مرتبطة" OR "العضو المنتدب") (يشتري OR يبيع OR شراء OR بيع) سهم',
}
BUY_W = [N(w) for w in ("شراء", "يشتري", "تشتري", "اشترى", "اشترت", "اشتروا", "مشتريات", "يرفع", "ترفع", "رفع", "زيادة", "يزيد", "تزيد",
                        "تجميع", "يستحوذ", "تستحوذ")]
SELL_W = [N(w) for w in ("بيع", "يبيع", "تبيع", "باع", "باعت", "باعوا", "مبيعات", "يخفض", "تخفض", "خفض", "تقلص", "يقلص", "تخارج", "يتخارج",
                         "تتخارج", "تسييل")]
KIND_AR = {"buy": "شراء", "sell": "بيع", "treasury": "الشركة بتشتري أسهمها", "deal": "صفقة كبيرة"}


# ---------------------------------------------------------------- 1. market-wide flows
def parse_flows(text):
    """EGX_Instruments.csv -> {date: {group: {nat: {buy, sell, net, share}}}}, stocks only, checked rows only."""
    days = {}
    for r in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
        if (r.get("أداة") or "").strip() != "اسهم":
            continue
        g, n = GROUP.get((r.get("مجموعة") or "").strip()), NAT.get((r.get("جنسية") or "").strip())
        if not g or not n:
            continue
        try:
            row = {"buy": float(r["شراء"]), "sell": float(r["بيع"]), "net": float(r["صافي"])}
            if r.get("نسبة_من_التداول"):
                row["share"] = float(r["نسبة_من_التداول"])
        except (KeyError, TypeError, ValueError):
            continue
        d = (r.get("تاريخ") or "").strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            continue
        days.setdefault(d, {}).setdefault(g, {})[n] = row
    good = {}
    for d, gs in days.items():
        tot = gs.get("total") or {}
        if len(tot) != 3:
            continue
        nets = [v["net"] for v in tot.values()]
        turnover = sum(v["buy"] for v in tot.values())
        if turnover <= 0 or abs(sum(nets)) > max(1.0, 1e-6 * turnover):
            continue
        good[d] = gs
    return good


def flows_summary(days, last=20):
    """The newest sessions, with plain numbers for the page (EGP millions)."""
    out = []
    for d in sorted(days)[-last:]:
        gs = days[d]
        tot = gs["total"]
        turnover = sum(v["buy"] for v in tot.values())
        row = {"d": d, "turnover_m": round(turnover / 1e6, 1)}
        for g in ("total", "institutions", "individuals"):
            for n in ("egy", "arab", "foreign"):
                v = (gs.get(g) or {}).get(n)
                if v:
                    row[f"{g}_{n}"] = round(v["net"] / 1e6, 1)
        for n in ("egy", "arab", "foreign"):
            if tot[n].get("share") is not None:
                row[f"share_{n}"] = tot[n]["share"]
        out.append(row)
    return out


def refresh_flows(store, now, errors=None, get=None):
    """Read the source when stale; merge new checked sessions into the stored history."""
    last = store.get("flows_at")
    if last and (now - dt.datetime.fromisoformat(last)).total_seconds() < FLOWS_TTL_MIN * 60:
        return False
    try:
        text = (get or agency._get)(FLOWS_URL, timeout=25).decode("utf-8", "ignore")
        new = parse_flows(text)
    except Exception as e:  # noqa: BLE001 - this box must never stop the signals
        if errors is not None:
            errors.append(f"investor flows: {type(e).__name__}: {str(e)[:60]}")
        return False
    store["flows_at"] = now.isoformat(timespec="seconds")
    hist = store.setdefault("flows", {})
    hist.update(new)
    return bool(new)


# ---------------------------------------------------------------- 2. per-company events
def name_spans(title, universe):
    """every listed company named in the headline, with where its name starts"""
    t = N(title).lower()
    taken, out = [], []
    cue = any(N(c) in t for c in agency.CUES + ("الكبار", "حصة", "حصته", "حصتها", "صفقة", "خزينة"))
    for frag, s in agency.name_index({}):
        if s not in universe:
            continue
        if len(frag) < agency.MIN_NAME:
            if not cue:
                continue
            pat = "(?<![" + agency.AR_LETTER + "])" + re.escape(frag) + "(?![" + agency.AR_LETTER + "])"
        else:
            pat = re.escape(frag)
        for m in re.finditer(pat, t):
            if any(a <= m.start() < b or a < m.end() <= b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            out.append((m.start(), s))
    return t, sorted(out)


def _nearest_dir(t, pos, back=45):
    lo, best = max(0, pos - back), None
    seg = t[lo:pos]
    for words, d in ((BUY_W, 1), (SELL_W, -1)):
        for w in words:
            for m in re.finditer(re.escape(w), seg):
                dist = pos - (lo + m.start())
                if best is None or dist < best[0]:
                    best = (dist, d)
    return best[1] if best else 0


FAM_RX_DEAL = "|".join(N(w) for w in ("صفقة على", "صفقات على", "على أسهم", "على سهم", "نقل ملكية"))


def classify(fam, title, universe):
    """-> [(symbol, kind)], kind in buy / sell / treasury / deal"""
    if not title or agency.not_about_company(title):
        return []
    t, names = name_spans(title, universe)
    if not names:
        return []
    if fam == "treasury":
        if N("خزينة") not in t or any(N(w) in t for w in ("بيع أسهم الخزينة", "بيع أسهم خزينة", "إعدام", "تخفيض رأس")):
            return []
        return [(names[0][1], "treasury")]
    if fam in ("stake_up", "stake_down"):
        m = re.search(" " + N("في") + " ", t)
        tgt = [s for p, s in names if p > m.start()] if m else [names[-1][1]]
        if not tgt:          # "raises its stake in its subsidiary": the stock that changed hands is not named
            return []
        return [(tgt[0], "buy" if fam == "stake_up" else "sell")]
    if fam == "deal":
        if not re.search(FAM_RX_DEAL, t):
            return []
        return [(names[0][1], "deal")]
    out = []
    for p, s in names:
        d = _nearest_dir(t, p, back=45 if fam == "roundup" else 80)
        if d == 0 and fam == "insider":
            b, se = any(w in t for w in BUY_W), any(w in t for w in SELL_W)
            d = 1 if b and not se else (-1 if se and not b else 0)
        if d:
            out.append((s, "buy" if d > 0 else "sell"))
    return out


FAM_RX = [
    ("treasury", N("خزينة")),
    ("roundup", N("الكبار")),
    ("stake_up", "(" + "|".join(N(w) for w in ("ترفع", "يرفع", "رفع", "زيادة", "يزيد", "تزيد")) + ")" + r"\s+" + N("حص")),
    ("stake_down", "(" + "|".join(N(w) for w in ("تخفض", "يخفض", "خفض", "تقلص", "يقلص", "تبيع", "يبيع", "بيع")) + ")" + r"\s+" + N("حص")
     + "|" + N("تخارج") + "|" + N("يتخارج") + "|" + N("تتخارج")),
    ("deal", N("صفقة على") + "|" + N("صفقات على") + "|" + N("على أسهم") + "|" + N("على سهم") + "|" + N("نقل ملكية")),
    ("insider", "|".join(N(w) for w in ("عضو مجلس", "رئيس مجلس", "مساهم رئيسي", "أطراف مرتبطة", "العضو المنتدب"))),
]


def family_of(title):
    """which kind of who-bought headline this is, from its own words (None: not one)"""
    t = N(title or "")
    for fam, rx in FAM_RX:
        if re.search(rx, t):
            if fam == "insider" and not (any(w in t for w in BUY_W) or any(w in t for w in SELL_W)):
                continue
            return fam
    return None


def refresh_events(store, universe, now, errors=None, news=None):
    last = store.get("events_at")
    if last and (now - dt.datetime.fromisoformat(last)).total_seconds() < EVENTS_TTL_MIN * 60:
        return []
    news = news or agency.google_news
    have = {(e["k"], e["s"]) for e in store.get("events", [])}
    new = []
    for fam, q in EVQ.items():
        try:
            for h in news(q, days=3):
                k = agency._key(h)
                for s, kind in classify(fam, h.get("t"), universe):
                    if (k, s) in have:
                        continue
                    have.add((k, s))
                    at = h.get("at")
                    if isinstance(at, dt.datetime):
                        at = at.isoformat(timespec="minutes")
                    new.append({"k": k, "s": s, "kind": kind, "t": h["t"][:200], "src": h.get("src") or "",
                                "at": at or now.isoformat(timespec="minutes")})
        except Exception as e:  # noqa: BLE001
            if errors is not None:
                errors.append(f"who-bought news: {type(e).__name__}: {str(e)[:60]}")
    store["events_at"] = now.isoformat(timespec="seconds")
    cut = (now - dt.timedelta(days=KEEP_DAYS)).isoformat(timespec="minutes")
    store["events"] = sorted([e for e in new + store.get("events", []) if (e.get("at") or "") >= cut],
                             key=lambda e: e.get("at") or "", reverse=True)[:300]
    return new


def run(out_dir, data_dir, universe, now=None, errors=None, get=None, news=None):
    """Refresh both parts; writes docs/whobuys.json (the page) and keeps the full flow history and every event in data/."""
    now = now or dt.datetime.now(dt.timezone.utc)
    os.makedirs(data_dir, exist_ok=True)
    sp = os.path.join(data_dir, "whobuys_store.json")
    try:
        store = json.load(open(sp, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        store = {}
    refresh_flows(store, now, errors, get)
    new = refresh_events(store, universe, now, errors, news)
    if new:
        with open(os.path.join(data_dir, "whobuys_events.jsonl"), "a", encoding="utf-8") as f:
            for e in new:
                f.write(json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n")
    with open(sp, "w", encoding="utf-8") as f:
        safejson.dump(store, f, ensure_ascii=False, indent=0)
    page = {"at": max(store.get("flows_at") or "", store.get("events_at") or ""), "flows": flows_summary(store.get("flows", {})),
            "flows_source": "EGX (صفحة فئات المستثمرين)، بيجمعها مشروع مفتوح على GitHub",
            "events": [{k: e[k] for k in ("s", "kind", "t", "src", "at") if k in e} for e in store.get("events", [])]}
    with open(os.path.join(out_dir, "whobuys.json"), "w", encoding="utf-8") as f:
        safejson.dump(page, f, ensure_ascii=False, indent=0)
    return page
