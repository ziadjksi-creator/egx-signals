"""Experiment helper (not part of the app): dump the research price panel + industries so a backtest can be
rerun offline on exactly the data the research uses."""
import json
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import data, universe  # noqa: E402

syms = list(universe.ALL)
sym_cache = os.path.join(ROOT, ".cache", "prices", "_symbols.json")
try:
    tv = data.tradingview_profiles()
    extra = [s for s, p in tv.items() if re.fullmatch(r"[A-Z]{2,6}\.CA", s) and p.get("market_cap_basic")]
    syms = list(dict.fromkeys(syms + sorted(extra)))
except Exception:  # noqa: BLE001
    tv = {}
    try:
        syms = list(dict.fromkeys(syms + json.load(open(sym_cache))))
    except Exception:  # noqa: BLE001
        pass
dfs, _, _, errors = data.fetch_universe("yahoo", "10y", syms, with_index=False,
                                        cache_dir=os.path.join(ROOT, ".cache", "prices"), stable_source=True)
out = os.path.join(ROOT, "expdata")
os.makedirs(out, exist_ok=True)
frames = []
for s, d in dfs.items():
    d = d.copy()
    d["sym"] = s
    frames.append(d)
pd.concat(frames).to_csv(os.path.join(out, "prices.csv.gz"), compression="gzip")
ind = {s: p.get("industry") for s, p in tv.items() if p.get("industry")}
try:
    dv = data.tradingview_dividends()
except Exception:  # noqa: BLE001
    dv = {}
json.dump({"industry": ind, "dividends": dv, "errors": errors}, open(os.path.join(out, "meta.json"), "w"), default=str)
print(len(dfs), "stocks", sum(len(d) for d in dfs.values()), "bars")
