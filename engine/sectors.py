"""2.97.0 تاريخ القطاعات (زياد, 30 Dec 2026, night shift): which sector and industry each stock was in, and since when.

TradingView only says where a stock is today. To judge a stock against its own sector on past nights, the program has to
remember where each one was. Every research run adds a line for a stock when its sector or industry is new or has changed,
dated with the run's day, so the file grows only when something moves. Nothing here changes a forecast or a pick."""
import json
import os

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sectors.json")


def load(path=PATH):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) and isinstance(d.get("symbols"), dict) else {"symbols": {}}
    except (OSError, ValueError):
        return {"symbols": {}}


def record(profiles, day, path=PATH):
    """Add [day, sector, industry] for every stock whose sector or industry is new or changed. Returns how many lines were added."""
    d, n = load(path), 0
    for s, p in (profiles or {}).items():
        sec, ind = (p or {}).get("sector"), (p or {}).get("industry")
        if not sec and not ind:
            continue
        rows = d["symbols"].setdefault(s, [])
        if rows and rows[-1][1] == sec and rows[-1][2] == ind:
            continue
        rows.append([str(day), sec, ind])
        n += 1
    if n:
        d["updated"] = str(day)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return n


def at(symbol, day, d=None):
    """The sector and industry a stock had on a day: the last line on or before it, else its first line (older nights carry
    the first sector seen, which is the honest guess when nothing older was kept)."""
    rows = (d or load()).get("symbols", {}).get(symbol) or []
    if not rows:
        return None, None
    best = rows[0]
    for r in rows:
        if r[0] <= str(day):
            best = r
    return best[1], best[2]
