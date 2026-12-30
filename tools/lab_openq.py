"""2.98 check (30 Dec 2026, night shift). The open in the price data equals the last close on about 8 of 10 days (lab_entry). The
next-day features kmid, klen, ksft and gap use the open. If the newest bars (live cache) carry a real open while the history does
not, the model is fed numbers at night that it never saw while learning. Measured: share of bars whose open equals the last close,
by year, for the last 60 sessions, and for the newest 10, plus how far the gap feature spreads in each."""
import json

import pandas as pd

from lab_common import frames, save

fr, notes = frames(fresh=False)
C = pd.DataFrame({s: f["close"].astype(float) for s, f in fr.items() if "close" in f}).sort_index()
O = pd.DataFrame({s: f["open"].astype(float) for s, f in fr.items() if "open" in f}).sort_index().reindex_like(C)
prev = C.shift(1)
same = (O == prev).where(O.notna() & prev.notna())
gap = (O / prev - 1).where(O.notna() & prev.notna())
out = {"notes": notes, "by_year": {}, "recent": {}}
for y, g in same.groupby(same.index.year):
    out["by_year"][int(y)] = {"same_pct": round(float(g.stack().mean() * 100), 1), "gap_sd_pct": round(float(gap.loc[g.index].stack().std() * 100), 3)}
for n in (60, 20, 10, 5):
    g = same.iloc[-n:]
    out["recent"][n] = {"same_pct": round(float(g.stack().mean() * 100), 1), "gap_sd_pct": round(float(gap.iloc[-n:].stack().std() * 100), 3),
                        "from": str(g.index[0].date())}
print(json.dumps(out), flush=True)
save("openq.json", out)
