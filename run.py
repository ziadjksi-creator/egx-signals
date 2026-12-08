"""Live run: fetch -> research -> analyse -> decide -> write docs/signals.json (+ optional ntfy push)."""
import json, os, sys, datetime as dt, urllib.request
from engine import data, strategy

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(ROOT, "docs")


def notify(sig):
    """Optional server push via ntfy topic in env NTFY_TOPIC (no-op if unset). The Android app polls on its own."""
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        return
    msg = f"ادخل {sig['symbol']} بسعر {sig['entry']} | هدف {sig['target']} | وقف {sig['stop']} | كمية {sig['shares']}"
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode("utf-8"),
                                 headers={"Title": "EGX signal", "Tags": "chart_with_upwards_trend"})
    urllib.request.urlopen(req, timeout=15)


def strategy_validated(out_dir):
    """True only if the latest real-data backtest shows a positive, statistically meaningful edge."""
    try:
        b = json.load(open(os.path.join(out_dir, "backtest.json"), encoding="utf-8"))
        e, t, n = b.get("edge_pct_per_trade"), b.get("edge_t"), b.get("strategy", {}).get("n", 0)
        return bool(n >= 30 and e is not None and e > 0 and t is not None and t >= 2), e
    except Exception:
        return False, None


def main(provider="yahoo", capital=None, out_dir=None, period="1y"):
    out_dir = out_dir or DOCS
    version = open(os.path.join(ROOT, "VERSION")).read().strip()
    capital = float(capital or os.environ.get("CAPITAL", 100))
    dfs, index_df, index_src, errors = data.fetch_universe(provider, period)
    analysed = []
    for sym, df in dfs.items():
        try:
            analysed.append(strategy.analyse(sym, df, index_df))
        except Exception as e:
            errors.append(f"{sym}: {e!r}"[:120])
    picks, watch = strategy.decide(analysed, capital)
    cands = sorted([s for s in analysed if s], key=lambda s: s.score, reverse=True)[:6]
    now = dt.datetime.now(dt.timezone.utc)
    validated, edge = strategy_validated(out_dir)
    out = {"version": version, "generated_at": now.isoformat(timespec="seconds").replace("+00:00", "Z"),
           "provider": provider, "regime": strategy.market_regime(index_df), "index_source": index_src,
           "universe_size": len(dfs), "capital": capital, "validated": validated, "backtest_edge": edge,
           "picks": [p.to_dict() for p in picks], "watchlist": [w.to_dict() for w in watch],
           "candidates": [c.to_dict() for c in cands], "errors": errors,
           "disclaimer": "اشارات تحليلية وليست نصيحة مالية"}
    os.makedirs(out_dir, exist_ok=True)
    state_p = os.path.join(out_dir, "state.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {"sent": []}
    day = now.date().isoformat()
    for p in out["picks"]:
        key = f"{day}:{p['symbol']}"
        if key not in state["sent"]:
            try:
                notify(p)
            except Exception as e:
                errors.append(f"notify: {e!r}"[:120])
            state["sent"].append(key)
    state["sent"] = state["sent"][-200:]
    with open(os.path.join(out_dir, "signals.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(state_p, "w") as f:
        json.dump(state, f)
    print(f"v{version}: universe {len(dfs)}, index {index_src}, regime {out['regime']}, "
          f"{len(watch)} watch, {len(picks)} picks, {len(errors)} errors")
    for e in errors[:40]:
        print("  error:", e)
    return out


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["yahoo"]))
