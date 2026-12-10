"""Measurements that need the open network, so they run on GitHub Actions and commit their answer.

Right now it answers one question: Yahoo gives EGX prices unadjusted, so a bonus-share issue or a split shows
up as a price that halves overnight. The backtest throws those windows away and drops any stock with five or
more of them (nine stocks so far). If Yahoo also publishes the split factors, the prices can be adjusted
properly instead, and all that history comes back. This measures whether it does.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import universe                      # noqa: E402
from engine.knowledge import jump_mask           # noqa: E402

# the nine stocks the research drops for impossible price jumps: is their history bad at the source, or only
# in the fallback feed we use when Yahoo has nothing?
WATCH = ("ALEX.CA", "CRST.CA", "DCRC.CA", "GTHE.CA", "NBKE.CA", "NCGC.CA", "PACH.CA", "SMPP.CA", "SUCE.CA")

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "probe.json")


def main(period="5y", limit=None):
    import yfinance as yf
    syms = universe.ALL[: int(limit)] if limit else universe.ALL
    rows, actions, errors = [], 0, []
    for s in syms:
        try:
            d = yf.Ticker(s).history(period=period, auto_adjust=False)
            if d is None or d.empty or len(d) < 60:
                continue
            o, c = d["Open"].to_numpy(float), d["Close"].to_numpy(float)
            raw = int(jump_mask(o, c).sum())
            sp = d["Stock Splits"].to_numpy(float) if "Stock Splits" in d else np.zeros(len(d))
            dv = d["Dividends"].to_numpy(float) if "Dividends" in d else np.zeros(len(d))
            nsp = int((sp > 0).sum())
            actions += nsp
            # back-adjust for splits only: prices stay as traded, the artificial jump goes
            f = np.ones(len(d))
            for i in np.where(sp > 0)[0]:
                f[:i] /= sp[i]
            adj = int(jump_mask(o * f, c * f).sum())
            rows.append({"s": s, "bars": len(d), "jumps_raw": raw, "jumps_adj": adj, "splits": nsp,
                         "dividends": int((dv > 0).sum()),
                         "first": str(d.index[0].date()), "last": str(d.index[-1].date())})
        except Exception as e:  # noqa: BLE001
            errors.append(f"{s}: {type(e).__name__}: {str(e)[:60]}")
    bad_raw = [r for r in rows if r["jumps_raw"] >= 5]
    bad_adj = [r for r in rows if r["jumps_adj"] >= 5]
    out = {"period": period, "stocks": len(rows), "splits_published": actions,
           "dividends_published": sum(r["dividends"] for r in rows),
           "jumps_raw": sum(r["jumps_raw"] for r in rows), "jumps_adj": sum(r["jumps_adj"] for r in rows),
           "dropped_raw": sorted(r["s"] for r in bad_raw), "dropped_adj": sorted(r["s"] for r in bad_adj),
           "worst": sorted(rows, key=lambda r: -r["jumps_raw"])[:12], "errors": errors[:20],
           "watch": {r["s"]: {k: r[k] for k in ("bars", "jumps_raw", "splits", "first", "last")}
                     for r in rows if r["s"] in WATCH},
           "missing": sorted(set(WATCH) - {r["s"] for r in rows})}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("worst", "errors")}, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:])
