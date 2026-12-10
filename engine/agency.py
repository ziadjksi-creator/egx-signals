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
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

FEED_TTL_MIN = 45
KEEP = 120
QUERIES = ["البورصة المصرية تداولات", "مؤشر EGX30", "البنك المركزي المصري أسعار الفائدة قرار",
           "إفصاح شركة البورصة المصرية", "نتائج أعمال شركة البورصة المصرية", "توزيعات أرباح البورصة المصرية"]
DROP = ("سعر الذهب", "أسعار الذهب", "سعر الدولار", "اليوان", "الين الياباني", "اليورو مقابل", "العملات الرقمية",
        "بيتكوين", "السعودية", "الإمارات", "الكويت", "قطر", "البحرين", "عمان", "تداول السعودية")
EVENTS = [("توزيع", "توزيعات"), ("كوبون", "توزيعات"), ("صافي ربح", "نتايج"), ("صافي أرباح", "نتايج"), ("نتائج أعمال", "نتايج"),
          ("القوائم المالية", "نتايج"),
          ("زيادة رأس", "زيادة رأس مال"), ("أسهم مجانية", "أسهم مجانية"), ("تجزئة", "تجزئة سهم"), ("استحواذ", "استحواذ"),
          ("عرض شراء", "عرض شراء"), ("اندماج", "اندماج"), ("إيقاف التداول", "إيقاف تداول"), ("شطب", "شطب"),
          ("سعر الفائدة", "الفايدة"), ("أسعار الفائدة", "الفايدة")]


def _get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (egx-signals news desk)"})
    return urllib.request.urlopen(req, timeout=timeout).read()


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
    """Arabic/English company-name fragments -> symbol, for matching headlines (long names first)."""
    idx = []
    for s, p in (profiles or {}).items():
        d = (p or {}).get("description") or ""
        for frag in {d, re.sub(r"\b(S\.?A\.?E\.?|Co\.?|Company|Holding|Group)\b", "", d).strip()}:
            if len(frag) >= 6:
                idx.append((frag.lower(), s))
        idx.append((s.replace(".CA", "").lower(), s))
    for ar, s in AR_NAMES.items():
        idx.append((_norm(ar), s))
    return sorted(idx, key=lambda x: -len(x[0]))


# Arabic names as the Egyptian press writes them (the profiles carry English names only)
AR_NAMES = {"التجاري الدولي": "COMI.CA", "البنك التجاري الدولي": "COMI.CA", "طلعت مصطفى": "TMGH.CA", "المصرية للاتصالات": "ETEL.CA",
            "السويدي": "SWDY.CA", "الشرقية للدخان": "EAST.CA", "إيسترن كومباني": "EAST.CA", "أبوقير للأسمدة": "ABUK.CA",
            "أبو قير للأسمدة": "ABUK.CA", "مصر الجديدة للإسكان": "HELI.CA", "هيرميس": "HRHO.CA", "إي إف جي": "HRHO.CA",
            "فوري": "FWRY.CA", "حديد عز": "ESRS.CA", "عز الدخيلة": "IRON.CA", "بالم هيلز": "PHDC.CA", "مدينة مصر": "MASR.CA",
            "إعمار مصر": "EMFD.CA", "جهينة": "JUFO.CA", "أوراسكوم للإنشاءات": "ORAS.CA", "أوراسكوم كونستراكشون": "ORAS.CA",
            "سيدي كرير": "SKPC.CA", "موبكو": "MFPC.CA", "مصر للألومنيوم": "EGAL.CA", "القلعة": "CCAP.CA", "كيما": "EGCH.CA",
            "بنك قطر الوطني": "QNBE.CA", "كريدي أجريكول": "CIEB.CA", "بنك فيصل": "FAIT.CA", "ابن سينا فارما": "ISPH.CA",
            "راميدا": "RMDA.CA", "كليوباترا": "CLHO.CA", "النساجون الشرقيون": "ORWE.CA", "جي بي أوتو": "AUTO.CA",
            "جي بي كوربوريشن": "AUTO.CA", "المصرية للمنتجعات": "EGTS.CA", "بلتون": "BTFH.CA", "إي فاينانس": "EFIH.CA",
            "أبو ظبي الإسلامي": "ADIB.CA", "مصرف أبوظبي الإسلامي": "ADIB.CA", "سوديك": "OCDI.CA", "الصعيد العامة": "UEGC.CA"}


def match(title, idx, universe):
    t, tn = (title or "").lower(), _norm(title).lower()
    for frag, s in idx:
        if s in universe and (frag in t or frag in tn):
            if len(frag) <= 5 and not re.search(r"\b" + re.escape(frag) + r"\b", t):
                continue
            return s
    return None


# a rate alert is only for Egypt's own central bank, and only for a decision already taken, not for
# "when is the meeting" or "what analysts expect" stories, which repeat for days before every meeting
RATE_DONE = ("قرر", "يقرر", "رفع", "يرفع", "خفض", "يخفض", "تثبيت", "ثبت", "يثبت", "أبقى", "ابقي")
RATE_NOT = ("موعد", "توقع", "متوقع", "هل ", "ترقب", "قبل اجتماع", "استطلاع")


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
    last = feed.get("fetched_at")
    if last and (now - dt.datetime.fromisoformat(last)).total_seconds() < FEED_TTL_MIN * 60:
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
    alerts = []
    for h in new:
        if (h["s"] in watch and h["ev"]) or egypt_rate_decision(h):
            aid = "news:" + h["k"]
            if aid in alerted:
                continue
            alerted.append(aid)
            alerts.append({"id": aid, "type": "news", "symbol": h["s"] or "", "at": 0, "made": now.isoformat(timespec="seconds"),
                           "title": f"📰 {h['s'].replace('.CA', '') if h['s'] else 'السوق'}: {h['ev']}",
                           "body": h["t"][:180] + (f" ({h['src']})" if h["src"] else "")})
    alerts = alerts[:3]
    rec = recent(feed.get("recent_alerts", []) + alerts)
    feed = {"fetched_at": now.isoformat(timespec="seconds"), "items": items, "alerted": alerted[-300:],
            "recent_alerts": rec, "queries": QUERIES, "new": len(new)}
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(feed, f, ensure_ascii=False, indent=1)
    except Exception:  # noqa: BLE001
        pass
    if new and lib_dir:
        try:  # the library: every headline ever seen, one gzip file per day
            day = now.astimezone(dt.timezone(dt.timedelta(hours=2))).date()
            d = os.path.join(lib_dir, f"{day:%Y}", f"{day:%m}")
            os.makedirs(d, exist_ok=True)
            with gzip.open(os.path.join(d, f"{day:%d}.jsonl.gz"), "at", encoding="utf-8") as f:
                for h in new:
                    f.write(json.dumps(h, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001
            if errors is not None:
                errors.append(f"library: {type(e).__name__}: {str(e)[:60]}")
    return feed, rec
