"""Does engine.corp find real corporate actions in the nine dropped stocks, and nothing in clean feeds?

Runs on Actions (open network). For each dropped stock: TradingView history, jumps before and after the repair.
Controls: stocks Yahoo carries (already adjusted), through both Yahoo and TradingView. A repair that finds
something in a control feed would be changing real moves, and must not be wired in.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import corp, data, tvhist, universe   # noqa: E402
from engine.knowledge import jump_mask            # noqa: E402

WATCH = ("ALEX.CA", "CRST.CA", "DCRC.CA", "GTHE.CA", "NBKE.CA", "NCGC.CA", "PACH.CA", "SMPP.CA", "SUCE.CA")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "corp_probe.json")


def jumps(d):
    return int(jump_mask(d["open"].to_numpy(float), d["close"].to_numpy(float)).sum())


def row(s, d):
    fixed, found = corp.adjust(d)
    return {"s": s, "bars": len(d), "jumps": jumps(d), "actions": [(x["date"], x["as_fraction"], x["gap_pct"]) for x in found],
            "jumps_after": jumps(fixed)}


def main(n_control=40):
    out = {"watch": [], "control_yahoo": [], "control_tv": [], "errors": []}
    for s in WATCH:
        try:
            d = tvhist.history(s, 1300)
            out["watch"].append(row(s, data._clean(d)) if d is not None and len(d) > 60 else {"s": s, "bars": 0})
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"{s}: {type(e).__name__} {str(e)[:80]}")
    ctl = [s for s in universe.ALL if s not in WATCH][:int(n_control)]
    for s in ctl:
        try:
            out["control_yahoo"].append(row(s, data.yahoo(s, "5y")))
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"yahoo {s}: {str(e)[:60]}")
    for s in ctl[:15]:
        try:
            d = tvhist.history(s, 1300)
            if d is not None and len(d) > 60:
                out["control_tv"].append(row(s, data._clean(d)))
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"tv {s}: {str(e)[:60]}")
    out["summary"] = {k: {"stocks": len(v), "with_actions": sum(1 for r in v if r.get("actions")),
                          "jumps": sum(r.get("jumps", 0) for r in v), "jumps_after": sum(r.get("jumps_after", 0) for r in v)}
                      for k, v in out.items() if k.startswith(("watch", "control"))}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
