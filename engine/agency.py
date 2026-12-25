"""The news desk: an always-on collector that runs with every signals run.

* Market feed: Google News headlines (no key needed) for the Egyptian market and the central bank, refreshed
  at most every FEED_TTL_MIN minutes, de-duplicated, newest first (docs/news_feed.json).
* Stock news: headlines that name a listed company, matched to its symbol, so each stock page can show them.
* Events: a headline about a stock you hold or watch (or a central-bank rate decision) that matches an event
  word (dividends, results, capital increase, acquisition, trading halt...) becomes an alert, once.
* Library: every headline seen is appended to data/library/YYYY/MM/DD.jsonl.gz, so the archive grows by itself
  and later research can measure how prices reacted to each kind of event.
Headlines are facts about what was published, not trade signals; nothing here changes a decision.
"""
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo
from . import safejson

# Arabic company names as the Egyptian press writes them, each checked against that company's English name
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ar_names.json"), encoding="utf-8") as _f:
    AR = json.load(_f)

FEED_TTL_MIN = 45
KEEP = 120
QUERIES = ["البورصة المصرية تداولات", "مؤشر EGX30", "البنك المركزي المصري أسعار الفائدة قرار",
           "إفصاح شركة البورصة المصرية", "نتائج أعمال شركة البورصة المصرية", "توزيعات أرباح البورصة المصرية",
           "البورصة المصرية إجازة رسمية تعطيل العمل"]
DROP = ("سعر الذهب", "أسعار الذهب", "سعر الدولار", "اليوان", "الين الياباني", "اليورو مقابل", "العملات الرقمية",
        "بيتكوين", "السعودية", "الإمارات", "الكويت", "قطر", "البحرين", "عمان", "تداول السعودية",
        "المركزي السويسري", "المركزي التركي", "المركزي الأوروبي", "المركزي الياباني", "بنك إنجلترا")
EVENTS = [("توزيع", "توزيعات"), ("كوبون", "توزيعات"), ("صافي ربح", "نتايج"), ("صافي أرباح", "نتايج"), ("نتائج أعمال", "نتايج"),
          ("القوائم المالية", "نتايج"),
          ("زيادة رأس", "زيادة رأس مال"), ("أسهم مجانية", "أسهم مجانية"), ("تجزئة", "تجزئة سهم"), ("استحواذ", "استحواذ"),
          ("عرض شراء", "عرض شراء"), ("اندماج", "اندماج"), ("إيقاف التداول", "إيقاف تداول"), ("شطب", "شطب"),
          ("سعر الفائدة", "الفايدة"), ("أسعار الفائدة", "الفايدة")]


# 2.4: every company's own headlines, not only the ones that reach the market queries above. The traded companies
# with a checked Arabic name are asked about in groups (a few names OR'ed in one query), a slice of groups per run,
# so a whole round takes about an hour of 15-minute runs and no run waits long on Google.
SWEEP_GROUP = 5          # companies per query
SWEEP_SLICE = 9          # queries per run
SWEEP_DAYS = 2           # each query looks this many days back
STOCK_KEEP_H = 72        # a stock headline stays in the feed this long
STOCK_KEEP = 800

# a company name in a headline that is not about the company: bank exchange-rate tables ("the dollar at CIB") and
# football (Abu Qir Fertilizers, ENPPI and others field league teams)
STOCK_DROP = ("سعر الدولار", "سعر اليورو", "سعر الريال", "سعر الجنيه الإسترليني", "سعر الدرهم", "أسعار العملات", "سعر صرف",
              "تردد قناة", "تردد القناة", "الدوري", "مباراة", "مواجهة", "المباراة", "لاعب", "المدير الفني", "كأس مصر", "كأس الرابطة", "منتخب", "التشكيل")


# a company headline counts on the stock only when it says something about the business or the share
MARKET_WORDS = ("سهم", "أسهم", "البورصة", "أرباح", "ارباح", "نتائج", "توزيع", "كوبون", "رأس المال", "رأسمال", "استحواذ", "صفقة",
                "إفصاح", "عمومية", "الجمعية العامة", "مجلس الإدارة", "إيرادات", "مبيعات", "خسائر", "القوائم المالية", "عرض شراء",
                "زيادة رأس", "عقد", "تعاقد", "اتفاقية", "قرض", "تمويل", "سندات", "صكوك", "طرح", "اندماج", "تجزئة", "شطب", "إيقاف")


def about_market(title):
    t = _norm(title)
    return any(_norm(w) in t for w in MARKET_WORDS)


def not_about_company(title):
    t = _norm(title)
    return any(_norm(w) in t for w in STOCK_DROP)


RETRY_WAIT_S = 6   # Google News sometimes answers a burst of queries with 429: one calm retry usually gets through


def _get(url, timeout=20, retries=1):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (egx-signals news desk)"})
    for attempt in range(retries + 1):
        try:
            return urllib.request.urlopen(req, timeout=timeout).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt >= retries:
                raise
            time.sleep(RETRY_WAIT_S * (attempt + 1))


def google_news(q, days=3):
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": f"{q} when:{days}d", "hl": "ar", "gl": "EG", "ceid": "EG:ar"})
    root = ET.fromstring(_get(url))
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        src = (it.find("source").text if it.find("source") is not None else "") or ""
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3]
        try:
            when = dt.datetime.strptime(it.findtext("pubDate") or "", "%a, %d %b %Y %H:%M:%S %Z").replace(tzinfo=dt.timezone.utc)
        except ValueError:
            when = None
        out.append({"t": title, "src": src.strip(), "u": it.findtext("link") or "",
                    "at": when.isoformat(timespec="minutes") if when else None})
    return out


def _key(h):
    return hashlib.md5(re.sub(r"\W+", "", h["t"])[:80].encode("utf-8")).hexdigest()[:12]


def _norm(s):
    s = re.sub(r"[إأآا]", "ا", s or "")
    s = s.replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"\s+", " ", s).strip()


def name_index(profiles):
    """Arabic (and English) company names -> symbol, longest first, for matching headlines.

    The Arabic names are a checked list in ar_names.json; the English description is kept as a fallback for
    the companies the list does not cover yet. A name shorter than MIN_NAME characters ("كيما", "فوري") is
    only matched as a whole word, so ordinary prose can't drag a stock into a headline."""
    idx = []
    for sym, names in AR.items():
        for n in names:
            idx.append((_norm(n), sym))
    for s, p in (profiles or {}).items():
        d = (p or {}).get("description") or ""
        if len(d) >= 8 and s not in AR:
            idx.append((d.lower(), s))
    seen, out = set(), []
    for n, s in sorted(idx, key=lambda x: -len(x[0])):
        if n and (n, s) not in seen:
            seen.add((n, s))
            out.append((n, s))
    return out


MIN_NAME = 8
AR_LETTER = "\u0621-\u064a\u0671-\u06d3"
# a short name ("كيما", "فوري", "زجاج") is a normal Arabic word too, so it only counts as a company
# when the headline is clearly about a listed company
CUES = ("شركة", "سهم", "أسهم", "البورصة", "أرباح", "نتائج", "توزيع", "رأس المال", "رأسمال", "مجلس الإدارة", "إفصاح")


LETTER = AR_LETTER + "a-zA-Z"      # 2.69.1: "we" is Telecom Egypt's brand, not the middle of "Elsewedy" or "tower"
# other companies whose name starts with a listed one's name: cut out before any matching
OTHER_COMPANY = ("السويدي للأسمنت", "السويدي للاسمنت", "سويدي للأسمنت", "وزارة التربية والتعليم", "وزير التربية والتعليم")


def without_others(t):
    """A normalised headline without the names of other companies that contain a listed company's name."""
    for w in OTHER_COMPANY:
        t = t.replace(_norm(w).lower(), "،")
    return t


def _whole(frag, text):
    return re.search("(?<![" + LETTER + "])" + re.escape(frag) + "(?![" + LETTER + "])", text) is not None


def match(title, idx, universe):
    t = without_others(_norm(title).lower())
    tight = t.replace(" ", "")     # "أبو قير" also matches "أبوقير"
    for frag, s in idx:
        if s not in universe:
            continue
        if len(frag) < MIN_NAME:
            if _whole(frag, t) and any(_norm(c) in t for c in CUES):
                return s
            continue
        if frag in t or frag.replace(" ", "") in tight:
            return s
    return None


# a rate alert is only for Egypt's own central bank, and only for a decision already taken, not for
# "when is the meeting" or "what analysts expect" stories, which repeat for days before every meeting
RATE_DONE = ("قرر", "يقرر", "رفع", "يرفع", "خفض", "يخفض", "تثبيت", "ثبت", "يثبت", "أبقى", "ابقي")
RATE_NOT = ("موعد", "توقع", "متوقع", "هل ", "ترقب", "قبل اجتماع", "استطلاع")


def _still_alertable(alert, item, watch):
    """Would today's rules raise this stored alert again? If not, it is dropped before it can ring."""
    if item is None:
        return False
    return bool((item.get("s") in watch and item.get("ev")) or egypt_rate_decision(item))


def egypt_rate_decision(h):
    t = _norm(h.get("t"))
    if h.get("ev") != "الفايدة" or "المركزي المصري" not in t and "البنك المركزي المصري" not in t:
        return False
    if any(_norm(w) in t for w in RATE_NOT):
        return False
    return any(_norm(w) in t for w in RATE_DONE)


def event_of(title):
    tn = _norm(title)
    for w, k in EVENTS:
        if _norm(w) in tn:
            return k
    return None


def add_to_library(lib_dir, items, now):
    """Append each headline ONCE (keyed by k) to data/library/YYYY/MM/DD.jsonl.
    Plain text, append-only and without the ~1.3 KB Google redirect link: git stores each 15-minute run as a
    small delta, where a rewritten .gz file was stored whole every time (the repo grew ~6 MB a day)."""
    day = now.astimezone(ZoneInfo("Africa/Cairo")).date()
    d = os.path.join(lib_dir, f"{day:%Y}", f"{day:%m}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{day:%d}.jsonl")
    have = set()
    for p_ in (path, path + ".gz"):          # today's earlier runs (and the old gzip format, read only)
        if os.path.exists(p_):
            opener = gzip.open if p_.endswith(".gz") else open
            with opener(p_, "rt", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        have.add(json.loads(line).get("k"))
                    except ValueError:
                        continue
    fresh = [h for h in items if h.get("k") and h["k"] not in have]
    if fresh:
        with open(path, "a", encoding="utf-8") as fh:
            for h in fresh:
                fh.write(json.dumps({k: v for k, v in h.items() if k != "u"}, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(fresh)


def sweep_groups(universe):
    """The query groups: traded companies with a checked Arabic name, two press names each."""
    syms = sorted(s for s in AR if s in universe)
    out = []
    for i in range(0, len(syms), SWEEP_GROUP):
        part = syms[i:i + SWEEP_GROUP]
        names = [n for s in part for n in sorted(AR[s], key=len, reverse=True)[:2]]
        out.append((part, " OR ".join(f'"{n}"' for n in names)))
    return out


def sweep(feed, idx, universe, now, errors=None):
    """One slice of the per-company round. Returns the headlines that are new to the feed (with s set)."""
    groups = sweep_groups(universe)
    st = feed.get("sweep") or {}
    if not groups:
        return []
    i = int(st.get("i", 0)) % len(groups)
    have = {it.get("k") for it in feed.get("stock_items", [])} | {it.get("k") for it in feed.get("items", [])}
    new = []
    for j in range(min(SWEEP_SLICE, len(groups))):
        part, q = groups[(i + j) % len(groups)]
        try:
            for h in google_news(q, days=SWEEP_DAYS):
                h["k"] = _key(h)
                if not h["t"] or h["k"] in have or not_about_company(h["t"]) or not about_market(h["t"]):
                    continue
                s = match(h["t"], idx, universe)
                if s is None:
                    continue          # the headline names none of the listed companies after all
                have.add(h["k"])
                h["s"], h["ev"] = s, event_of(h["t"])
                new.append(h)
        except Exception as e:  # noqa: BLE001 - news must never stop the signals
            if errors is not None:
                errors.append(f"news sweep: {type(e).__name__}: {str(e)[:60]}")
    feed["sweep"] = {"i": (i + SWEEP_SLICE) % len(groups), "groups": len(groups), "at": now.isoformat(timespec="seconds")}
    cut = (now - dt.timedelta(hours=STOCK_KEEP_H)).isoformat(timespec="minutes")
    items = [it for it in new + feed.get("stock_items", []) if (it.get("at") or "") >= cut and not not_about_company(it.get("t")) and about_market(it.get("t") or "")]
    feed["stock_items"] = sorted(items, key=lambda h: h.get("at") or "", reverse=True)[:STOCK_KEEP]
    return new


def _alerts_for(new, watch, alerted, now):
    out = []
    for h in new:
        if (h.get("s") in watch and h.get("ev")) or egypt_rate_decision(h):
            aid = "news:" + h["k"]
            if aid in alerted:
                continue
            alerted.append(aid)
            out.append({"id": aid, "type": "news", "symbol": h["s"] or "", "at": 0, "made": now.isoformat(timespec="seconds"),
                        "title": f"📰 {h['s'].replace('.CA', '') if h['s'] else 'السوق'}: {h['ev']}",
                        "body": h["t"][:180] + (f" ({h['src']})" if h.get("src") else "")})
    return out[:3]


def run(out_dir, lib_dir, profiles, universe, watch, now=None, errors=None):
    """Refresh the feed when stale; returns (feed dict, new alerts list)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    path = os.path.join(out_dir, "news_feed.json")
    try:
        feed = json.load(open(path, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        feed = {"items": [], "alerted": []}
    def recent(lst):  # alerts stay in signals.json for a day, so a phone that checks late still gets them once
        return [a for a in lst if (now - dt.datetime.fromisoformat(a["made"])).total_seconds() < 86400]

    # the rules above change as they are sharpened, so re-apply them to what is already stored: headlines
    # that no longer belong go, stocks are matched again, and an alert that today's rules would not raise
    # is withdrawn before any phone rings for it
    idx0 = name_index(profiles)
    kept = []
    for it in feed.get("items", []):
        if any(_norm(w) in _norm(it.get("t")) for w in DROP):
            continue
        it["s"] = match(it.get("t"), idx0, universe)
        it["ev"] = event_of(it.get("t"))
        kept.append(it)
    feed["items"] = kept
    by_key = {it["k"]: it for it in kept if it.get("k")}
    feed["recent_alerts"] = [a for a in feed.get("recent_alerts", [])
                             if _still_alertable(a, by_key.get(str(a.get("id", "")).replace("news:", "")), watch)]
    swept = sweep(feed, idx0, universe, now, errors)
    if swept:
        feed.setdefault("alerted", [])
        feed["recent_alerts"] = recent(feed.get("recent_alerts", []) + _alerts_for(swept, watch, feed["alerted"], now))
        if lib_dir:
            try:
                add_to_library(lib_dir, swept, now)
            except Exception as e:  # noqa: BLE001
                if errors is not None:
                    errors.append(f"library: {type(e).__name__}: {str(e)[:60]}")
    last = feed.get("fetched_at")
    if last and (now - dt.datetime.fromisoformat(last)).total_seconds() < FEED_TTL_MIN * 60:
        try:    # the sweep moved on (and the clean-up may have changed what is stored): the page sees it now
            with open(path, "w", encoding="utf-8") as f:
                safejson.dump(feed, f, ensure_ascii=False, indent=1)
        except OSError:
            pass
        return feed, recent(feed.get("recent_alerts", []))
    idx = name_index(profiles)
    seen = {it["k"] for it in feed.get("items", [])}
    new = []
    for q in QUERIES:
        try:
            for h in google_news(q):
                h["k"] = _key(h)
                if h["k"] in seen or not h["t"]:
                    continue
                if any(_norm(w) in _norm(h["t"]) for w in DROP):
                    continue   # not about the Egyptian market
                seen.add(h["k"])
                h["s"] = match(h["t"], idx, universe)
                h["ev"] = event_of(h["t"])
                new.append(h)
        except Exception as e:  # noqa: BLE001 - news must never stop the signals
            if errors is not None:
                errors.append(f"news desk ({q}): {type(e).__name__}: {str(e)[:60]}")
    items = sorted(new + feed.get("items", []), key=lambda h: h.get("at") or "", reverse=True)[:KEEP]
    alerted = feed.get("alerted", [])
    alerts = _alerts_for(new, watch, alerted, now)
    rec = recent(feed.get("recent_alerts", []) + alerts)
    feed = {"fetched_at": now.isoformat(timespec="seconds"), "items": items, "alerted": alerted[-300:],
            "recent_alerts": rec, "queries": QUERIES, "new": len(new),
            "stock_items": feed.get("stock_items", []), "sweep": feed.get("sweep")}
    try:
        with open(path, "w", encoding="utf-8") as f:
            safejson.dump(feed, f, ensure_ascii=False, indent=1)
    except Exception:  # noqa: BLE001
        pass
    if new and lib_dir:
        try:  # the library: every headline ever seen, one plain-text file per day
            add_to_library(lib_dir, new, now)
        except Exception as e:  # noqa: BLE001
            if errors is not None:
                errors.append(f"library: {type(e).__name__}: {str(e)[:60]}")
    return feed, rec
