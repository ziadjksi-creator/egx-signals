"""Shared loader for lab studies (run on GitHub Actions by .github/workflows/lab.yml).

Prices: the research cache (10 years) with the newest bars from the live cache on top. Optionally the last
month straight from Yahoo, so the most recent sessions are present even when both caches lag."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import data  # noqa: E402
from engine.universe import ALL  # noqa: E402

OUT = os.path.join(ROOT, "lab_out")


def _load(d, s):
    p = data._cache_path(d, s)
    if not os.path.exists(p):
        return None
    try:
        return data._clean(pd.read_csv(p, index_col=0, parse_dates=True, compression="gzip"))
    except Exception:  # noqa: BLE001
        return None


def frames(fresh=True):
    out, notes = {}, {"research": 0, "live": 0, "fresh": 0}
    for s in ALL:
        a = _load(os.path.join(ROOT, ".cache", "research"), s)
        b = _load(os.path.join(ROOT, ".cache", "live"), s)
        if a is not None:
            notes["research"] += 1
        if b is not None:
            notes["live"] += 1
        f = a if a is not None else b
        if f is None:
            continue
        if a is not None and b is not None:
            f = pd.concat([a, b[b.index > a.index[-1]]])
        out[s] = f
    if fresh:
        for s in list(out):
            try:
                n = data.yahoo(s, period="1mo")
                if n is not None and len(n):
                    f = out[s]
                    out[s] = pd.concat([f[f.index < n.index[0]], n])
                    notes["fresh"] += 1
            except Exception:  # noqa: BLE001
                pass
    out = {s: f[~f.index.duplicated(keep="last")].sort_index() for s, f in out.items() if len(f) >= 60}
    return out, notes


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
