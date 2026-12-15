"""One command that checks the repo the way the daily review does, so a broken release is caught before it ships.

    python3 tools/selfcheck.py            # prints every finding; exit 1 if any is an error
    python3 tools/selfcheck.py --json     # the same as JSON (for a workflow or another tool)

It only reads files. It checks:
  * no merge markers in tracked text files
  * VERSION == UI_VERSION in docs/index.html, CHANGES starts with that version, no version twice
  * every docs/*.json parses as strict JSON (no NaN / Infinity) and no file is over the size budget
  * the numbers that must never happen: stop < entry < target on every card and paper trade, risk/gain % that
    match the prices, no "ادخل" while the market gate is closed, no stock open twice in one book, closed trades
    exiting on a trading day, تنبؤ chances inside the model's own calibration table, a judged تنبؤ list that is
    the list the page shows
  * no API key or token pasted into docs/ or data/
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE_ERR = 2_000_000          # bytes: a page JSON over this slows the phone on a weak network
SIZE_WARN = 1_000_000
SIZE_FREE = {"employee.json"}   # the owner's call (2026-12-13): the team's records may grow as they need
PCT_TOL = 0.15                # percentage points: rounding of risk/gain % against the prices
SECRET = re.compile(r"(AIza[0-9A-Za-z_\-]{30,}|ghp_[0-9A-Za-z]{30,}|github_pat_[0-9A-Za-z_]{30,}|sk-[A-Za-z0-9]{32,}"
                    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
MARKER = re.compile(r"^(<<<<<<< |>>>>>>> |=======$)", re.M)


def _strict(text):
    def bad(x):
        raise ValueError(f"non-standard number {x}")
    return json.loads(text, parse_constant=bad)


def _load(root, rel):
    p = os.path.join(root, rel)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


class Report:
    def __init__(self):
        self.items = []

    def err(self, area, msg):
        self.items.append({"level": "error", "area": area, "msg": msg})

    def warn(self, area, msg):
        self.items.append({"level": "warn", "area": area, "msg": msg})

    @property
    def errors(self):
        return [x for x in self.items if x["level"] == "error"]


def check_markers(root, rep, files=None):
    if files is None:
        try:
            files = subprocess.run(["git", "-C", root, "ls-files"], capture_output=True, text=True, check=True).stdout.split()
        except Exception:  # noqa: BLE001 - not a git checkout: walk the tree
            files = [os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) if "/." not in d for f in fs]
    for rel in files:
        if not rel.endswith((".py", ".html", ".json", ".yml", ".yaml", ".md", ".sh", ".js", ".kt", ".gradle", ".txt")):
            continue
        try:
            with open(os.path.join(root, rel), encoding="utf-8") as f:
                if MARKER.search(f.read()):
                    rep.err("conflict", f"merge marker in {rel}")
        except (OSError, UnicodeDecodeError):
            continue


def check_versions(root, rep):
    try:
        v = open(os.path.join(root, "VERSION")).read().strip()
        html = open(os.path.join(root, "docs", "index.html"), encoding="utf-8").read()
    except OSError as e:
        rep.err("version", f"can't read: {e}")
        return
    m = re.search(r"const UI_VERSION='([^']+)'", html)
    if not m or m.group(1) != v:
        rep.err("version", f"VERSION {v} != UI_VERSION {m.group(1) if m else 'missing'}")
    line = next((x for x in html.split("\n") if x.startswith("const CHANGES=")), None)
    if not line:
        rep.err("version", "const CHANGES not found")
        return
    try:
        ch = json.loads(line[len("const CHANGES="):].rstrip().rstrip(";"))
    except ValueError as e:
        rep.err("version", f"CHANGES is not a plain list: {e}")
        return
    vs = [c[0] for c in ch]
    old = os.path.join(root, "docs", "changes.json")   # 2.5.0: the older notes live beside the page, loaded when opened
    if os.path.exists(old):
        try:
            with open(old, encoding="utf-8") as fh:
                vs_old = [c[0] for c in json.load(fh)]
        except ValueError as e:
            rep.err("version", f"docs/changes.json is not a plain list: {e}")
            vs_old = []
        vs = vs + vs_old
    if not vs or vs[0] != v:
        rep.err("version", f"first CHANGES entry is {vs[0] if vs else None}, VERSION is {v}")
    dup = sorted({x for x in vs if vs.count(x) > 1})
    if dup:
        rep.err("version", f"CHANGES has a version twice: {dup}")


def check_json(root, rep):
    d = os.path.join(root, "docs")
    for name in sorted(os.listdir(d)):
        if not name.endswith(".json"):
            continue
        p = os.path.join(d, name)
        size = os.path.getsize(p)
        try:
            with open(p, encoding="utf-8") as f:
                _strict(f.read())
        except ValueError as e:
            rep.err("json", f"docs/{name} is not strict JSON: {str(e)[:80]}")
        if name in SIZE_FREE:
            continue
        if size > SIZE_ERR:
            rep.err("size", f"docs/{name} is {size / 1e6:.1f} MB (budget {SIZE_ERR / 1e6:.0f} MB)")
        elif size > SIZE_WARN:
            rep.warn("size", f"docs/{name} is {size / 1e6:.1f} MB, getting close to the {SIZE_ERR / 1e6:.0f} MB budget")


def _trio(p):
    if p.get("entry_price"):
        return p.get("stop_price"), p.get("entry_price"), p.get("target_price")
    return p.get("stop_ref"), p.get("entry_ref"), p.get("target_ref")


def check_cards(sig, rep):
    ex = ((sig or {}).get("agents") or {}).get("executive") or {}
    for d in ex.get("decisions") or []:
        s, e, t, sym = d.get("stop"), d.get("entry"), d.get("target"), d.get("symbol")
        if None in (s, e, t):
            rep.err("cards", f"{sym}: card without stop/entry/target")
            continue
        if not s < e < t:
            rep.err("cards", f"{sym}: stop {s} < entry {e} < target {t} broken")
            continue
        if d.get("risk_pct") is not None and abs((1 - s / e) * 100 - d["risk_pct"]) > PCT_TOL:
            rep.err("cards", f"{sym}: risk {d['risk_pct']}% but prices say {(1 - s / e) * 100:.2f}%")
        if d.get("gain_pct") is not None and abs((t / e - 1) * 100 - d["gain_pct"]) > PCT_TOL:
            rep.err("cards", f"{sym}: gain {d['gain_pct']}% but prices say {(t / e - 1) * 100:.2f}%")
        for k in ("hist_win_rate", "score", "confidence"):
            if d.get(k) is not None and not 0 <= d[k] <= 100:
                rep.err("cards", f"{sym}: {k} {d[k]} outside 0-100")
        if ex.get("gate_closed") and d.get("action") == "ادخل":
            rep.err("cards", f"{sym}: says ادخل while the market gate is closed")


def check_journal(jr, rep, is_trading_day=None):
    for book, P in ([("positions", jr.get("positions") or [])] +
                    [(k, (v or {}).get("positions") or []) for k, v in jr.items() if isinstance(v, dict)]):
        live = {}
        for p in P:
            st, sym = p.get("status"), p.get("symbol")
            if st in ("open", "pending"):
                live.setdefault(sym, []).append(p.get("id"))
            if st == "skipped":
                continue
            s, e, t = _trio(p)
            if None not in (s, e, t) and not s < e < t:
                rep.err("journal", f"{book}/{p.get('id')}: stop {s} < entry {e} < target {t} broken")
            if st in ("win", "loss") and p.get("exit_date") and is_trading_day and not is_trading_day(p["exit_date"]):
                rep.err("journal", f"{book}/{p.get('id')}: exited on {p['exit_date']}, not a trading day")
        for sym, ids in live.items():
            if len(ids) > 1:
                rep.err("journal", f"{book}: {sym} is open twice ({', '.join(map(str, ids))})")


def check_jumpcast(jc, study, rep):
    if not jc:
        return
    cal = (study or {}).get("calibration") or []
    lo = min((c["hit_pct"] for c in cal), default=0)
    hi = max((c["hit_pct"] for c in cal), default=100)
    t = jc.get("tonight") or {}
    for x in t.get("picks") or []:
        c = x.get("chance_pct")
        if c is not None and not lo <= c <= hi:
            rep.err("jumpcast", f"{x.get('s')}: chance {c}% outside the calibration table {lo}-{hi}%")
    booked = next((d for d in jc.get("days") or [] if d.get("date") == t.get("date") and not d.get("void")), None)
    if booked and t.get("picks"):
        a, b = {x["s"] for x in booked["picks"]}, {x["s"] for x in t["picks"]}
        if a != b and not t.get("booked"):
            rep.err("jumpcast", f"{t.get('date')}: the page shows a different list from the one that will be judged")
    for d in jc.get("days") or []:
        if d.get("done") and d.get("hits", 0) > len(d.get("picks") or []):
            rep.err("jumpcast", f"{d.get('date')}: more hits than picks")


def check_secrets(root, rep):
    for top in ("docs", "data"):
        for d, _, fs in os.walk(os.path.join(root, top)):
            for f in fs:
                if f.endswith((".png", ".apk", ".pkl", ".gz", ".jpg", ".webp")):
                    continue
                try:
                    with open(os.path.join(d, f), encoding="utf-8", errors="ignore") as fh:
                        if SECRET.search(fh.read()):
                            rep.err("secret", f"something that looks like a key in {os.path.relpath(os.path.join(d, f), root)}")
                except OSError:
                    continue


def run(root=ROOT):
    rep = Report()
    check_markers(root, rep)
    check_versions(root, rep)
    check_json(root, rep)
    try:
        sys.path.insert(0, root)
        from engine.calendar_egx import Calendar, load
        is_td = Calendar(load(os.path.join(root, "docs"))).is_trading_day
    except Exception:  # noqa: BLE001
        is_td = None
    for rel, fn in (("docs/signals.json", lambda x: check_cards(x, rep)),
                    ("docs/journal.json", lambda x: check_journal(x, rep, is_td))):
        try:
            fn(_load(root, rel))
        except (ValueError, OSError) as e:
            rep.err("load", f"{rel}: {e}")
    try:
        check_jumpcast(_load(root, "docs/jumpcast.json"), _load(root, "docs/jumpcast_study.json"), rep)
    except (ValueError, OSError) as e:
        rep.err("load", f"jumpcast: {e}")
    check_secrets(root, rep)
    return rep


def main(argv):
    rep = run()
    if "--json" in argv:
        print(json.dumps(rep.items, ensure_ascii=False, indent=1))
    else:
        for x in rep.items:
            print(f"{'ERROR' if x['level'] == 'error' else 'warn '} [{x['area']}] {x['msg']}")
        print(f"selfcheck: {len(rep.errors)} error(s), {len(rep.items) - len(rep.errors)} warning(s)")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
