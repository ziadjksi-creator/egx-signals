"""News check for the stocks on the cards, through Gemini with Google Search grounding.

Needs the repository secret GEMINI_API_KEY (passed to the workflow as an env var); without it nothing runs.
One request covers all card symbols, and the result is cached for a few hours in docs/news.json so the
15-minute runs don't spend the quota. News can't be backtested, so its effect on confidence is small
(at most +-8 points) and always written on the card.
"""
import datetime as dt
import json
import os
import re
import urllib.error
import urllib.request

MODELS = list(dict.fromkeys([os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite", "gemini-3.8-flash",
                              "gemini-flash-lite-latest", "gemini-flash-latest"]))
API = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
TTL_H = 3


def _prompt(symbols, names):
    lines = "\n".join(f"- {s.replace('.CA', '')} ({names.get(s, '')})" for s in symbols)
    return (
        "أنت محلل أخبار للبورصة المصرية. ابحث في جوجل عن أخبار آخر 7 أيام لكل سهم من دول (البورصة المصرية EGX):\n"
        f"{lines}\n\n"
        "لكل سهم: هل في خبر مهم ممكن يأثر على السعر في الأسبوعين الجايين (نتائج أعمال، توزيعات، استحواذ، "
        "زيادة رأس مال، قضايا، تغيير إدارة، عقود كبيرة)؟\n"
        "رد بـ JSON بس بالشكل ده من غير أي كلام تاني:\n"
        '{"SYMBOL": {"score": رقم من -1 (سلبي جدًا) لـ 1 (إيجابي جدًا)، 0 لو مفيش أخبار مهمة, '
        '"summary": "جملة واحدة بالعامية المصرية", "date": "YYYY-MM-DD لآخر خبر أو null"}}\n'
        "لو مش متأكد خلّي score صفر. متخترعش أخبار.")


def headlines(symbols, names, per=6):
    """Last week's Google News headlines per stock (RSS, no key needed), for the no-search fallback."""
    import urllib.parse
    import xml.etree.ElementTree as ET
    out = {}
    for s in symbols:
        q = f'"{names.get(s) or s.replace(".CA", "")}" OR "{s.replace(".CA", "")}" البورصة when:7d'
        url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": q, "hl": "ar", "gl": "EG", "ceid": "EG:ar"})
        try:
            root = ET.fromstring(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read())
            out[s] = [f"{i.findtext('pubDate', '')[:16]}: {i.findtext('title', '')}" for i in root.iter("item")][:per]
        except Exception:  # noqa: BLE001
            out[s] = []
    return out


def _prompt_headlines(heads, names):
    blocks = "\n".join(f"- {s.replace('.CA', '')} ({names.get(s, '')}):\n" + ("\n".join("  * " + h for h in hs) or "  (مفيش عناوين)")
                       for s, hs in heads.items())
    return ("أنت محلل أخبار للبورصة المصرية. دي عناوين أخبار آخر 7 أيام لكل سهم (ممكن يكون فيها عناوين مش عن الشركة نفسها، تجاهلها):\n"
            f"{blocks}\n\nقيّم أثر الأخبار على السهم في الأسبوعين الجايين. رد بـ JSON بس:\n"
            '{"SYMBOL": {"score": رقم من -1 لـ 1 (0 لو مفيش خبر مهم), "summary": "جملة واحدة بالعامية المصرية", "date": "YYYY-MM-DD أو null"}}\n'
            "متخترعش أي معلومة مش موجودة في العناوين.")


def _call(key, text, search=True):
    body = json.dumps({"contents": [{"parts": [{"text": text}]}], **({"tools": [{"google_search": {}}]} if search else {}),
                       "generationConfig": {"temperature": 0.1}}).encode()
    errs, queue, tried = [], list(MODELS), set()
    while queue:
        m = queue.pop(0)
        if m in tried:
            continue
        tried.add(m)
        for how in ("header", "query"):
            url = API.format(m=m) + (f"?key={key}" if how == "query" else "")
            hdr = {"Content-Type": "application/json"}
            if how == "header":
                hdr["x-goog-api-key"] = key
            try:
                r = json.load(urllib.request.urlopen(urllib.request.Request(url, data=body, headers=hdr), timeout=90))
                parts = r["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts), m
            except urllib.error.HTTPError as e:
                txt = e.read().decode("utf-8", "replace")
                msg = re.search(r'"message":\s*"([^"]{0,140})', txt)
                errs.append(f"{m}: {e.code} {msg.group(1) if msg else ''}")
                hint = re.search(r"use models/([\w.\-]+)", txt)  # Google names the replacement model
                if hint:
                    queue.insert(0, hint.group(1))
                if e.code in (404, 429, 403):
                    break  # unknown model / no quota for it: the other auth style won't help, try the next model
            except Exception as e:  # noqa: BLE001
                errs.append(f"{m}: {type(e).__name__}: {str(e)[:100]}")
    raise RuntimeError(" | ".join(errs) or "no response")


def _parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    out = {}
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        sym = k.upper().replace("EGX:", "").split(".")[0] + ".CA"
        try:
            score = max(-1.0, min(1.0, float(v.get("score") or 0)))
        except (TypeError, ValueError):
            score = 0.0
        out[sym] = {"score": round(score, 2), "summary": str(v.get("summary") or "")[:200], "date": v.get("date")}
    return out


def check(symbols, cache_path, names=None, now=None, errors=None):
    """{symbol: {score, summary, date, at}} for the given symbols, from cache when fresh."""
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        cache = json.load(open(cache_path, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        cache = {"items": {}}
    items = cache.get("items", {})
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    fresh = lambda s: s in items and (now - dt.datetime.fromisoformat(items[s]["at"])).total_seconds() < TTL_H * 3600
    need = [s for s in dict.fromkeys(symbols) if not fresh(s)][:8]
    status = "ok"
    if need and key:
        try:
            try:
                text, model = _call(key, _prompt(need, names or {}))
            except RuntimeError as e1:
                # Google Search grounding may have no quota on this key: read the headlines ourselves and let
                # the model only judge them (no search tool)
                heads = headlines(need, names or {})
                text, model = _call(key, _prompt_headlines(heads, names or {}), search=False)
                model += " (عناوين Google News)"
                cache["grounding_error"] = str(e1)[:300].replace(key, "***")
            got = _parse(text)
            stamp = now.isoformat(timespec="seconds")
            for s in need:
                items[s] = dict(got.get(s) or {"score": 0.0, "summary": "مفيش أخبار مهمة", "date": None}, at=stamp)
            cache["model"] = model
        except Exception as e:  # noqa: BLE001 - news must never break the run
            status = f"error: {str(e)[:600]}".replace(key, "***")
            if errors is not None:
                errors.append(f"news: {status}"[:600])
    elif need:
        status = "no_key"
    cache.update(items=items, status=status, checked_at=now.isoformat(timespec="seconds"))
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)
    except Exception:  # noqa: BLE001
        pass
    return {s: items[s] for s in symbols if s in items}, status
