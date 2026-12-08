"""Live run (every 15 min in the session): Scout -> Analyst -> Executive -> docs/signals.json (+ optional ntfy)."""
import json, os, sys, datetime as dt, urllib.request
from engine import data, universe
from engine.agents import Scout, Analyst, Executive

ROOT = os.path.dirname(os.path.abspath(__file__))


def _jsonable(o):
    """numpy scalars -> plain Python (json can't write numpy bool/int)."""
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")
DOCS = os.path.join(ROOT, "docs")


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def strategy_validated(out_dir):
    """True only if the latest research run showed the full system beating random picks on unseen data."""
    b = _load(os.path.join(out_dir, "backtest.json"))
    return bool(b and b.get("validated") is True)


def notify(dec):
    """Optional server push via ntfy topic in env NTFY_TOPIC. The Android app polls on its own."""
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        return
    msg = f"ادخل {dec['symbol']} عند {dec['entry']} | وقف {dec['stop']} | هدف {dec['target']} | {dec.get('shares', 0)} سهم"
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode("utf-8"),
                                 headers={"Title": "EGX signal", "Tags": "chart_with_upwards_trend"})
    urllib.request.urlopen(req, timeout=15)


def main(provider="yahoo", capital=None, out_dir=None, period="2y"):
    out_dir = out_dir or DOCS
    version = open(os.path.join(ROOT, "VERSION")).read().strip()
    capital = float(capital or os.environ.get("CAPITAL", 100))
    kb = _load(os.path.join(out_dir, "patterns.json"))
    uni = _load(os.path.join(out_dir, "universe.json"))
    liquid = (uni or {}).get("liquid") or None
    if provider == "yahoo":
        symbols = liquid or universe.ALL
    else:
        symbols = [f"S{i}.CA" for i in range(30)]
    dfs, _, _, errors = data.fetch_universe(provider, period, symbols, with_index=False)
    scout = Scout().run(dfs, liquid=set(liquid) if liquid and provider == "yahoo" else None)
    analyst = Analyst(kb).run(scout)
    validated = strategy_validated(out_dir)
    exe = Executive(kb).run(analyst, scout, capital, validated)
    now = dt.datetime.now(dt.timezone.utc)
    approved = [d for d in exe["decisions"] if d["action"] == "ادخل"]
    keep = ("symbol", "entry", "entry_max", "target", "target2", "stop", "score", "risk_pct", "gain_pct", "rr",
            "patterns_ar", "expected_edge", "hist_win_rate")
    out = {"version": version, "generated_at": now.isoformat(timespec="seconds").replace("+00:00", "Z"),
           "provider": provider, "validated": validated, "mode": exe["mode"], "regime": scout["market"]["regime"],
           "universe_size": scout["market"]["stocks_scanned"], "capital": capital, "market": scout["market"],
           "agents": {
               "scout": {"summary_ar": scout["summary_ar"], "patterns_today": scout["patterns_today"],
                         "bearish_today": scout["bearish_today"]},
               "analyst": {k: analyst[k] for k in ("summary_ar", "basis", "good_patterns", "setups", "pending")},
               "executive": {k: exe[k] for k in ("summary_ar", "mode", "gate_closed", "decisions", "rules")}},
           "watchlist": [{k: e.get(k) for k in keep} for e in exe["eligible"][:4]],
           "picks": approved, "errors": (errors + scout["errors"])[:60],
           "kb_date": (kb or {}).get("generated_at"), "disclaimer": "اشارات تحليلية وليست نصيحة مالية"}
    os.makedirs(out_dir, exist_ok=True)
    state_p = os.path.join(out_dir, "state.json")
    state = _load(state_p) or {"sent": []}
    day = now.date().isoformat()
    for p in approved:
        key = f"{day}:{p['symbol']}"
        if key not in state["sent"]:
            try:
                notify(p)
            except Exception as e:
                out["errors"].append(f"notify: {e!r}"[:120])
            state["sent"].append(key)
    state["sent"] = state["sent"][-200:]
    with open(os.path.join(out_dir, "signals.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=_jsonable)
    with open(state_p, "w") as f:
        json.dump(state, f)
    print(f"v{version} [{exe['mode']}] {scout['summary_ar']}")
    print(" analyst:", analyst["summary_ar"])
    print(" executive:", exe["summary_ar"])
    for d in exe["decisions"][:8]:
        print(f"   {d['action']:5s} {d['symbol']:9s} entry {d['entry']} stop {d['stop']} target {d['target']} "
              f"{', '.join(d['patterns_ar'])} {d.get('reason', '')}")
    return out


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["yahoo"]))
