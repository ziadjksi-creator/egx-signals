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
  * 2.21.0, the owner's top priority: تنبؤ / التوقعات / توقع بكرة carry the last finished session's night, every
    past day is judged once and only after its next session, and no live day waits unjudged for long
  * no API key or token pasted into docs/ or data/
  * 2.57.0: every data/*.json parses as strict JSON, and a warning when one passes DATA_WARN (each rewrite of a big
    file adds its whole size to the git history the workflows clone)
  * 2.73.0: the team's own paper books. Shady's «لو كنت دخلت» rows (employee.json whatif): stop < entry < target once
    entered, signal / entry / exit on trading days and in that order. The analyst desk (desk.json): days booked only on
    trading days, judged only after its HOLD sessions, and a warning when a day waits unjudged two sessions past that.
  * 2.99.0: nothing passes because it looked at nothing: core files, calendar, price date, the two-source comparison
  * 2.99.3: every library in requirements.txt is installed here and inside its pin (a warning that names the fix), so
    a missing one (lightgbm on 31 Dec) shows up as one clear line instead of a test failing deep in a model fit
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE_ERR = 2_000_000          # bytes: a page JSON over this slows the phone on a weak network
SIZE_WARN = 1_000_000
SIZE_FREE = {"employee.json"}   # the owner's call (2026-12-13): the team's records may grow as they need
DATA_WARN = 8_000_000         # bytes: data/ is not served, but every commit of a file this big grows the clone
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


def check_data_json(root, rep, warn_at=None):
    """data/ holds the engine's own state and models: they must stay strict JSON, and big ones are worth knowing about."""
    warn_at = DATA_WARN if warn_at is None else warn_at
    d = os.path.join(root, "data")
    if not os.path.isdir(d):
        return
    for name in sorted(os.listdir(d)):
        if not name.endswith(".json"):
            continue
        p = os.path.join(d, name)
        try:
            with open(p, encoding="utf-8") as f:
                _strict(f.read())
        except (ValueError, UnicodeDecodeError) as e:
            rep.err("json", f"data/{name} is not strict JSON: {str(e)[:80]}")
        size = os.path.getsize(p)
        if size > warn_at:
            rep.warn("size", f"data/{name} is {size / 1e6:.1f} MB: every commit that rewrites it adds that much to the git history")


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


DAILY = ("jumpcast", "forecast", "nextday")   # the owner's daily lists: their night must follow the market's
CLOSE_HOUR = 15                               # Cairo: after 15:00 on a trading day today's session is finished
GRACE_H = 14                                  # hours after the close for the evening runs to book the night


def last_session(now, is_td):
    """The last EGX session that has finished at `now` (an aware datetime), in Cairo time."""
    try:
        from zoneinfo import ZoneInfo
        loc = now.astimezone(ZoneInfo("Africa/Cairo"))
    except Exception:  # noqa: BLE001 - no tz database: Egypt's winter offset is close enough for a day count
        loc = now.astimezone(dt.timezone(dt.timedelta(hours=2)))
    d = loc.date()
    if is_td(d) and loc.hour >= CLOSE_HOUR:
        return d
    d -= dt.timedelta(days=1)
    while not is_td(d):
        d -= dt.timedelta(days=1)
    return d


def _hours_since_close(now, day):
    close = dt.datetime(day.year, day.month, day.day, CLOSE_HOUR, tzinfo=dt.timezone(dt.timedelta(hours=2)))
    return (now - close).total_seconds() / 3600


def sessions_after(day, last, is_td):
    """How many sessions finished after `day` up to and including `last` (0 when day is the last one)."""
    d, n = dt.date.fromisoformat(str(day)[:10]), 0
    while d < last:
        d += dt.timedelta(days=1)
        n += 1 if is_td(d) else 0
    return n


def check_daily(files, rep, now, is_td):
    """files: {"jumpcast": json, "forecast": json, "nextday": json}. Warn when tonight's list is one session behind
    in the evening (the runs may not have landed yet), error by the next morning or when two or more behind, when a day is booked
    twice, judged before its next session, or still unjudged more than two sessions later."""
    if not is_td:
        return
    last = last_session(now, is_td)
    for name in DAILY:
        j = files.get(name)
        if not j:
            rep.err("daily", f"{name}.json is missing")
            continue
        t = (j.get("tonight") or {}).get("date")
        if not t:
            rep.err("daily", f"{name}: no tonight list")
        else:
            lag = sessions_after(t, last, is_td)
            if lag >= 2 or (lag == 1 and _hours_since_close(now, last) > GRACE_H):
                rep.err("daily", f"{name}: tonight is {t}, {lag} session(s) behind the last finished session {last}")
            elif lag == 1:
                rep.warn("daily", f"{name}: tonight is {t}; the {last} night is not booked yet")
        if name == "forecast":   # 2.99.8: forecast judges 1, 5 and 20 sessions on its own fields (h1_done, h5_done, h20_done)
            check_horizons(j, rep, last, is_td)
            continue
        seen = {}
        for d in j.get("days") or []:
            day = d.get("date")
            if not day or d.get("void"):
                continue
            seen[day] = seen.get(day, 0) + 1
            gone = sessions_after(day, last, is_td)
            if d.get("done") and gone < 1:
                rep.err("daily", f"{name}: {day} was judged before its next session finished")
            elif not d.get("done") and gone > 2:
                rep.err("daily", f"{name}: {day} is still not judged {gone} sessions later")
        for day, k in seen.items():
            if k > 1:
                rep.err("daily", f"{name}: {day} is booked {k} times")


HORIZONS = ((1, "h1_done"), (5, "h5_done"), (20, "h20_done"))


def check_horizons(fc, rep, last, is_td):
    """2.99.8: each forecast night is judged once per horizon, and only after that many sessions have finished.
    Error when a horizon is marked judged too early, when the 1- or 5-session horizon is still open more than one
    session after it fell due (the 20-session one may be skipped for a thin night), or when a night is booked twice."""
    seen = {}
    for d in (fc or {}).get("days") or []:
        day = d.get("date") if isinstance(d, dict) else None
        if not day or d.get("void"):
            continue
        seen[day] = seen.get(day, 0) + 1
        gone = sessions_after(day, last, is_td)
        for h, key in HORIZONS:
            if d.get(key) and gone < h:
                rep.err("daily", f"forecast: {day} {h}-session forecast judged after {gone} session(s)")
            elif h < 20 and not d.get(key) and gone > h + 1:
                rep.err("daily", f"forecast: {day} {h}-session forecast still not judged {gone} sessions later")
    for day, k in seen.items():
        if k > 1:
            rep.err("daily", f"forecast: {day} is booked {k} times")


def _sessions_after(day, until, is_td):
    """Trading days d with day < d <= until (ISO dates)."""
    a, b = dt.date.fromisoformat(day), dt.date.fromisoformat(until)
    n, d = 0, a + dt.timedelta(days=1)
    while d <= b:
        n += bool(is_td(d.isoformat()))
        d += dt.timedelta(days=1)
    return n


def check_whatif(emp, rep, is_trading_day=None):
    for w in (emp or {}).get("whatif") or []:
        if not isinstance(w, dict):
            continue
        st, wid = w.get("status"), w.get("id")
        sd, ed, xd = w.get("signal_date"), w.get("entry_date"), w.get("exit_date")
        if is_trading_day and sd and not is_trading_day(sd):
            rep.err("whatif", f"{wid}: signal on {sd}, not a trading day")
        if st in ("open", "win", "loss"):
            s, e, t = w.get("stop_price"), w.get("entry_price"), w.get("target_price")
            if None not in (s, e, t) and not s < e < t:
                rep.err("whatif", f"{wid}: stop {s} < entry {e} < target {t} broken")
            if ed and sd and ed <= sd:
                rep.err("whatif", f"{wid}: entered {ed}, not after its signal {sd}")
            if ed and is_trading_day and not is_trading_day(ed):
                rep.err("whatif", f"{wid}: entered on {ed}, not a trading day")
        if st in ("win", "loss") and xd:
            if ed and xd < ed:
                rep.err("whatif", f"{wid}: exit {xd} before entry {ed}")
            if is_trading_day and not is_trading_day(xd):
                rep.err("whatif", f"{wid}: exited on {xd}, not a trading day")


def check_desk(desk, rep, now, is_trading_day=None):
    if not desk or not is_trading_day:
        return
    hold = int(desk.get("hold") or 10)
    today = (now + dt.timedelta(hours=2)).date().isoformat()   # Cairo
    for d in desk.get("days") or []:
        day = d.get("date")
        if not day:
            continue
        if not is_trading_day(day):
            rep.err("desk", f"{day}: booked on a day the market was closed")
            continue
        n = _sessions_after(day, today, is_trading_day)
        if d.get("done") and n < hold:
            rep.err("desk", f"{day}: judged after {n} session(s), before its {hold}")
        elif not d.get("done") and n >= hold + 2:
            rep.warn("desk", f"{day}: {n} sessions passed and still not judged (hold {hold})")


def check_guard(root, rep, now):
    """2.97.0: what tools/ledger_guard.py refused in the last two days. The record is whole, but the run that tried to cut it is broken."""
    try:
        log = _load(root, "docs/guard.json")
    except (ValueError, OSError):
        return
    for x in (log or [])[-10:]:
        if (now - dt.datetime.fromisoformat(x["at"])).total_seconds() < 2 * 86400:
            rep.err("ledger", f"{x['file']} was refused at {x['at']}: {x['why']}")


CORE = ("signals", "journal", "forecast", "nextday", "jumpcast", "myfield", "duo", "book", "stocks", "backtest", "patterns", "learned")


def check_alive(root, rep, now, is_td):
    """2.99.0: a check that looks at nothing must not pass. The core files exist and hold something, the trading calendar loads (without it
    half of the checks here are skipped), the prices are from the last session, and the two price sources were really compared lately."""
    for n in CORE:
        try:
            if not _load(root, f"docs/{n}.json"):
                rep.err("alive", f"docs/{n}.json is missing or empty")
        except (ValueError, OSError):
            continue            # check_json names it
    if is_td is None:
        rep.err("alive", "the trading calendar did not load, so the date checks were skipped")
        return
    try:
        sig = _load(root, "docs/signals.json") or {}
    except (ValueError, OSError):
        return
    last = last_session(now, is_td)
    if sig.get("bar_date"):
        lag = sessions_after(sig["bar_date"], last, is_td)
        if lag >= 2 or (lag == 1 and _hours_since_close(now, last) > GRACE_H):
            rep.err("alive", f"the prices are of {sig['bar_date']}, {lag} session(s) behind {last}")
    sc = (sig.get("health") or {}).get("source_check") or {}
    if "of" in sc:
        ok = sc.get("last_ok")
        if sc.get("low") and (not ok or sessions_after(ok, last, is_td) > 2):
            rep.err("alive", f"the two price sources were compared on {sc.get('compared')} of {sc['of']} stocks, last good check {ok}")
        elif sc.get("low"):
            rep.warn("alive", f"the two price sources were compared on {sc.get('compared')} of {sc['of']} stocks this run")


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


MODULE = {"scikit-learn": "sklearn", "websocket-client": "websocket"}   # pip name -> import name, where they differ


def _ver(s):
    return tuple(int(x) for x in re.findall(r"\d+", str(s))[:3])


def check_deps(root, rep, find=None, version=None):
    """2.99.3: the libraries the pipelines are pinned to (requirements.txt) are installed in this Python and inside
    their pin. Only warnings: the workflows install them themselves; this is for a local or review run whose tests
    would otherwise fail with a bare ModuleNotFoundError far from the cause."""
    import importlib.metadata as md
    import importlib.util as iu
    find = find or iu.find_spec
    version = version or md.version
    try:
        with open(os.path.join(root, "requirements.txt"), encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        rep.warn("deps", "requirements.txt is missing, so the libraries were not checked")
        return
    for ln in lines:
        ln = ln.split("#")[0].strip()
        m = re.match(r"([A-Za-z0-9_.\-]+)\s*(.*)", ln)
        if not m:
            continue
        name, pin = m.group(1), m.group(2).replace(" ", "")
        mod = MODULE.get(name.lower(), name.lower().replace("-", "_"))
        try:
            found = find(mod) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            rep.warn("deps", f"{name} is not installed here: pip install -r requirements.txt (tests that need it will fail)")
            continue
        try:
            v = _ver(version(name))
        except Exception:  # noqa: BLE001
            continue
        for op, want in re.findall(r"(>=|<=|<|>|==)([0-9][0-9.]*)", pin):
            w = _ver(want)
            ok = {">=": v >= w, "<": v < w, "<=": v <= w, ">": v > w, "==": v == w}[op]
            if not ok:
                rep.warn("deps", f"{name} {'.'.join(map(str, v))} is outside its pin {pin}: results may differ from the workflows")
                break


def run(root=ROOT, now=None):
    rep = Report()
    check_deps(root, rep)
    check_markers(root, rep)
    check_versions(root, rep)
    check_json(root, rep)
    check_data_json(root, rep)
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
    try:
        check_daily({n: _load(root, f"docs/{n}.json") for n in DAILY}, rep, now or dt.datetime.now(dt.timezone.utc), is_td)
    except (ValueError, OSError) as e:
        rep.err("load", f"daily lists: {e}")
    try:
        check_whatif(_load(root, "docs/employee.json"), rep, is_td)
        check_desk(_load(root, "docs/desk.json"), rep, now or dt.datetime.now(dt.timezone.utc), is_td)
    except (ValueError, OSError) as e:
        rep.err("load", f"team books: {e}")
    check_guard(root, rep, now or dt.datetime.now(dt.timezone.utc))
    check_alive(root, rep, now or dt.datetime.now(dt.timezone.utc), is_td)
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
