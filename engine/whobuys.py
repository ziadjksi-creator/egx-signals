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
RULES = 2            # raise it when classify() changes, so the stored events are read again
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
# 2.69.1: whole words with their usual prefixes and endings. Before, any run of letters counted: "الطبيعي" read as a
# sale, "ارتفاع ... بزيادة 75%" as a purchase, and "ويشترون في النساجون" was not seen at all, so it showed as a sale.
_PRE = r"(?<![\w])(?:[وفبل]|ال|بال|وال|لل)?"
BUY_RX = _PRE + r"(?:شراء|يشتر\w*|تشتر\w*|اشتر\w*|بيشتر\w*|مشتريات|تجميع|يستحوذ\w*|تستحوذ|استحوذ\w*)(?![\w])"
SELL_RX = _PRE + r"(?:بيع|بيعيه|يبيع\w*|تبيع|بيبيع\w*|باع|باعت|باعوا|مبيعات|تخارج|يتخارج|تتخارج|تسييل)(?![\w])"
_STAKE = r"(?:حص|حيازت|ملكيت)"
UP_RX = _PRE + r"(?:رفع|يرفع|ترفع|زياده|يزيد|تزيد|يعزز|تعزز)\s+" + _STAKE
DOWN_RX = _PRE + r"(?:خفض|تخفض|يخفض|تقليص|تقلص|يقلص)\s+" + _STAKE
# a change of the company's own capital, an information page or a price move is nobody buying or selling
NOT_TRADE = [N(w) for w in ("رأس المال", "رأسمال", "رأس مال", "تعدم", "إعدام", "معلومات مباشر", "بيانات الشركة", "سعر سهم",
                            "سعر السهم")]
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
    t = agency.without_others(N(title).lower())
    taken, out = [], []
    cue = any(N(c) in t for c in agency.CUES + ("الكبار", "حصة", "حصته", "حصتها", "صفقة", "خزينة"))
    for frag, s in agency.name_index({}):
        if s not in universe:
            continue
        if len(frag) < agency.MIN_NAME:
            if not cue:
                continue
            pat = "(?<![" + agency.LETTER + "])" + re.escape(frag.lower()) + "(?![" + agency.LETTER + "])"
        else:
            pat = re.escape(frag.lower())
        for m in re.finditer(pat, t):
            if any(a <= m.start() < b or a < m.end() <= b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            out.append((m.start(), s))
    return t, sorted(out)


def _words(t):
    """[(position, +1 bought / -1 sold / 0 both in one breath)] in reading order"""
    out = [(m.start(), m.end(), d) for rx, d in ((BUY_RX, 1), (UP_RX, 1), (SELL_RX, -1), (DOWN_RX, -1)) for m in re.finditer(rx, t)]
    out.sort()
    for i in range(len(out) - 1):      # "شراء وبيع", "باع واشترى", "بيبيعوا ولا بيشتروا": says nothing about the direction
        (a, b, d), (c, e, f) = out[i], out[i + 1]
        if d * f < 0 and re.fullmatch(r"\W*(?:و|او|ولا|ام)?\W*", t[b:c]):
            out[i], out[i + 1] = (a, b, 0), (c, e, 0)
    return [(a, d) for a, _b, d in out]


def _nearest_dir(t, pos, back=45):
    near = [(p, d) for p, d in _words(t) if pos - back <= p < pos]
    return near[-1][1] if near else None


FAM_RX_DEAL = "|".join(N(w) for w in ("صفقة على", "صفقات على", "على أسهم", "على سهم", "نقل ملكية"))


def classify(fam, title, universe):
    """-> [(symbol, kind)], kind in buy / sell / treasury / deal. What the headline itself says it is wins over the
    query that found it (a search for insiders also returns stake changes and treasury shares)."""
    if not title or agency.not_about_company(title):
        return []
    fam = family_of(title) or fam
    t, names = name_spans(title, universe)
    if not names:
        return []
    if fam == "treasury":
        if N("خزينة") not in t or any(N(w) in t for w in ("بيع أسهم الخزينة", "بيع أسهم خزينة", "إعدام", "تعدم", "تخفيض رأس")):
            return []
        return [(names[0][1], "treasury")]
    if any(w in t for w in NOT_TRADE):
        return []
    if fam in ("stake_up", "stake_down"):
        m = re.search(_STAKE + r"|تخارج", t)
        tgt = [s for p, s in names if m and p > m.start()]
        if not tgt:          # "buys rights in X and raises its stake to 5.8%": the stock is the one after "في"
            tgt = [s for p, s in names if re.search(r"(?<!\w)في\W+$", t[:p])]
        if not tgt:          # "raises its stake in its subsidiary": the stock that changed hands is not a listed one
            return []
        return [(tgt[0], "buy" if fam == "stake_up" else "sell")]
    if fam == "deal":
        if not re.search(FAM_RX_DEAL, t):
            return []
        return [(names[0][1], "deal")]
    if fam == "insider" and not re.search(r"(?<!\w)(?:ال|ب|لل|و)?(?:سهم|اسهم|سهما|اسهما)|" + _STAKE, t):
        return []            # "the chairman: we are buying land": a purchase, but not of shares
    out = []
    for p, s in names:
        d = _nearest_dir(t, p, back=45 if fam == "roundup" else 80)
        if d is None and (len(names) == 1 or N("قائمة") in t):      # the direction may come after the name ("... في قائمة مبيعات الكبار")
            ds = {x for _p, x in _words(t)}
            d = ds.pop() if len(ds) == 1 else 0
        if d:
            out.append((s, "buy" if d > 0 else "sell"))
    return out


FAM_RX = [
    ("treasury", N("خزينة")),
    ("roundup", N("الكبار")),
    ("stake_up", UP_RX),
    ("stake_down", DOWN_RX + "|" + _PRE + r"(?:بيع|يبيع|تبيع)\s+" + _STAKE + "|" + _PRE + r"(?:تخارج|يتخارج|تتخارج)(?![\w])"),
    ("deal", N("صفقة على") + "|" + N("صفقات على") + "|" + N("على أسهم") + "|" + N("على سهم") + "|" + N("نقل ملكية")),
    ("insider", "|".join(N(w) for w in ("عضو مجلس", "رئيس مجلس", "مساهم رئيسي", "أطراف مرتبطة", "العضو المنتدب"))),
]


def family_of(title):
    """which kind of who-bought headline this is, from its own words (None: not one)"""
    t = N(title or "")
    for fam, rx in FAM_RX:
        if re.search(rx, t):
            if fam == "insider" and not _words(t):
                continue
            return fam
    return None


def refresh_events(store, universe, now, errors=None, news=None):
    last = store.get("events_at")
    if store.get("rules") == RULES and last and (now - dt.datetime.fromisoformat(last)).total_seconds() < EVENTS_TTL_MIN * 60:
        return []
    news = news or agency.google_news
    if store.get("rules") != RULES:      # the rules were sharpened: what is already on the page is read again with them
        keep = []
        for e in store.get("events", []):
            now_says = dict(classify(e.get("kind"), e.get("t"), universe | {e["s"]}))
            if e["s"] in now_says:
                keep.append(dict(e, kind=now_says[e["s"]]))
        store["events"], store["rules"] = keep, RULES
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
