"""Run the big-risers study (engine/movers.py) on its own, outside the daily research: python tools/movers_probe.py 10y
(or "5y synthetic" offline). The daily research run writes the same docs/movers.json."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import data, knowledge, movers, universe   # noqa: E402

OUT = os.path.join(ROOT, "docs", "movers.json")


def load(period, provider="yahoo"):
    if provider != "yahoo":   # offline self-test on the synthetic market
        dfs, _, _, errors = data.fetch_universe(provider, period, [f"S{i}.CA" for i in range(30)], with_index=False)
        return [knowledge.prepare(s, df) for s, df in dfs.items()], errors
    syms = list(universe.ALL)
    try:
        syms = list(dict.fromkeys(syms + json.load(open(os.path.join(ROOT, ".cache", "prices", "_symbols.json")))))
    except Exception:  # noqa: BLE001 - the fixed list is enough
        pass
    dfs, _, _, errors = data.fetch_universe("yahoo", period, syms, with_index=False,
                                            cache_dir=os.path.join(ROOT, ".cache", "prices"), stable_source=True)
    stocks = []
    for s, df in dfs.items():
        try:
            stocks.append(knowledge.prepare(s, df))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{s}: {e!r}"[:100])
    bad = {st["sym"] for st in stocks if int(knowledge.jump_mask(st["open"], st["close"]).sum()) >= knowledge.BAD_JUMPS}
    return [st for st in stocks if st["sym"] not in bad], errors


def main(period="10y", provider="yahoo"):
    stocks, errors = load(period, provider)
    mkt = knowledge.market(stocks)
    kb = knowledge.build_kb(stocks, mkt)
    out = movers.study(stocks, mkt, kb)
    out["errors"] = errors[:10]
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("per_day", "base_rate", "foresight", "hindsight_top1")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*(a for a in sys.argv[1:3] if a))
