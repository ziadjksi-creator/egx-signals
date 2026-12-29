"""2.97.0 حارس السجلات: a bot's commit may add to a record, never lose it (زياد, 30 Dec 2026: «البرنامج ما يفقدش حاجة»).

Every run writes its files over the ones on main (scripts/commit_outputs.sh). A file that was read half-written comes back as "no history yet", the
books start again from nothing, and the next commit would make that the truth. This runs between the copy and the commit, on what main holds and
what the run wants to put there:
  - a JSON file that does not parse, or is empty where main's is not, is refused;
  - a record listed in BOOKS must still hold every row main has, by its key, apart from the oldest ones a record drops when it is full.
A refused file keeps main's version, everything else goes on, and docs/guard.json says what was refused and why. tools/selfcheck.py makes an error of
a refusal of the last two days, so the morning reviews see it. A person's own commit does not pass here: a real correction is made that way.
Usage: python3 tools/ledger_guard.py FILE...   (inside the checkout, before the commit)"""
import datetime as dt
import json
import os
import subprocess
import sys

BOOKS = {   # file: [(where the rows are, what names a row)]
    "docs/duo.json": [("book", ("d", "s", "role"))],
    "docs/myfield.json": [("days", ("date",))],
    "docs/forecast.json": [("days", ("date",))],
    "docs/nextday.json": [("days", ("date",))],
    "docs/jumpcast.json": [("days", ("date", "void"))],
    "docs/desk.json": [("days", ("date",))],
    "docs/book.json": [("trades", ("s", "out"))],
    "docs/world.json": [("nights", ("d",)), ("book", ("d", "s"))],
    "docs/pickstudy.json": [("rows", ("q",))],
    "docs/journal.json": [("signals.positions", ("id",)), ("ideas.positions", ("id",)), ("positions", ("id",))],
}
SPARE = 2          # rows of the newest night may be booked again by a correction of the same evening
LOG = "docs/guard.json"


def _strict(text):
    def no(x):
        raise ValueError(f"{x} is not JSON")
    return json.loads(text, parse_constant=no)


def _at(d, path):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d if isinstance(d, list) else []


def _keys(rows, names):
    if names is None:                     # a row nothing touches again
        return [json.dumps(r, sort_keys=True) for r in rows]
    return [json.dumps([r.get(k) for k in names]) for r in rows if isinstance(r, dict)]


def lost(old, new, path, names):
    """Rows of `old` that are gone from `new`. A full record drops from its oldest end, and only as many as came in."""
    a, b = _keys(_at(old, path), names), _keys(_at(new, path), names)
    have = set(b)
    gone = [i for i, k in enumerate(a) if k not in have]
    if not gone:
        return []
    came = len(have - set(a))
    front = 0
    while front < len(gone) and gone[front] == front:
        front += 1
    if front and front <= came and len(b) >= len(a) - SPARE:      # rolled
        gone = gone[front:]
    if gone and gone[0] >= len(a) - SPARE:                        # the newest night, booked again
        gone = []
    return [a[i] for i in gone]


def check(name, old, new):
    """Why `new` may not replace `old`, or None. Both are the files' text; old is None for a new file."""
    try:
        n = _strict(new)
    except (ValueError, RecursionError) as e:
        return f"not valid JSON: {str(e)[:60]}"
    if old is None:
        return None
    try:
        o = _strict(old)
    except (ValueError, RecursionError):
        return None                       # main's own copy is broken: anything whole is better
    if o and not n:
        return "empty where main has data"
    if type(o) is not type(n):
        return "changed its kind"
    for path, names in BOOKS.get(name, []):
        g = lost(o, n, path, names)
        if g:
            return f"{path}: {len(g)} of {len(_at(o, path))} rows gone, first {g[0][:60]}"
    return None


def _main(name):
    r = subprocess.run(["git", "show", f"HEAD:{name}"], capture_output=True)
    return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else None


def files(args):
    for a in args:
        if os.path.isdir(a):
            yield from (os.path.join(d, f) for d, _, fs in os.walk(a) for f in fs if f.endswith(".json"))
        elif a.endswith(".json") and os.path.exists(a):
            yield a


def guard(args, now=None):
    refused = []
    for name in files(args):
        old = _main(name)
        with open(name, "rb") as f:
            new = f.read().decode("utf-8", "replace")
        why = None if new == old else check(name, old, new)
        if why:
            refused.append({"at": (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="minutes"), "file": name, "why": why})
            if old is None:
                os.remove(name)
            else:
                subprocess.run(["git", "checkout", "-q", "HEAD", "--", name], check=True)
            print(f"::warning::ledger guard kept main's {name}: {why}")
    if refused:
        try:
            log = _strict(_main(LOG) or "[]")
        except ValueError:
            log = []
        with open(LOG, "w", encoding="utf-8") as f:
            json.dump((log + refused)[-60:], f, ensure_ascii=False, indent=0)
    return refused


if __name__ == "__main__":
    guard(sys.argv[1:])
