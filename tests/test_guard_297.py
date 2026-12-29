"""2.97.0: a record may grow and never shrink, the same run gives the same numbers however often it is made, and his trades survive a cut file."""
import contextlib
import datetime as dt
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ledger_guard as G  # noqa: E402
import selfcheck  # noqa: E402

PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")
J = lambda n, k="date": json.dumps({"days": [{k: i} for i in n]})


def test_what_is_refused_and_what_passes():
    f, old = "docs/forecast.json", J(range(12))
    assert G.check(f, old, J(range(13))) is None and G.check(f, old, old) is None
    assert "not valid JSON" in G.check(f, old, old[:40]) and "not valid JSON" in G.check(f, old, '{"days": [NaN]}')
    assert "empty" in G.check(f, old, "{}") and "rows gone" in G.check(f, old, J([])) and "rows gone" in G.check(f, old, J([12]))
    assert "1 of 12" in G.check(f, old, J([i for i in range(13) if i != 5]))                    # one night out of the middle
    assert G.check(f, old, J(range(1, 13))) is None                                           # full: the oldest left as a new one came
    assert "rows gone" in G.check(f, old, J(range(3, 13))) and "rows gone" in G.check(f, old, J(range(1, 12)))
    assert G.check(f, old, J([*range(11), 99])) is None                                       # the newest night booked again the same evening
    assert G.check("docs/x.json", None, "{") and G.check("docs/x.json", None, "{}") is None and G.check(f, "{broken", old) is None
    b = lambda S: json.dumps({"book": [{"d": "1", "s": s, "role": "two"} for s in S]})
    assert "book: 1 of 6" in G.check("docs/duo.json", b("ABCDEF"), b("ABDEFG"))


def test_every_record_it_watches_is_there_and_named_once():
    for name, L in G.BOOKS.items():
        text = (ROOT / name).read_text(encoding="utf-8")
        d = json.loads(text)
        for path, names in L:
            k = G._keys(G._at(d, path), names)
            assert len(set(k)) == len(k) and not any(x.replace("null", "").strip("[], ") == "" for x in k), (name, path)
        assert G.check(name, text, text) is None and "empty" in G.check(name, text, "{}")


def test_a_bots_commit_keeps_the_whole_file_and_takes_the_rest(tmp_path):
    sh = lambda *a, cwd: subprocess.run(a, cwd=cwd, check=True, capture_output=True, text=True).stdout
    o, w = tmp_path / "o.git", tmp_path / "w"
    sh("git", "init", "-q", "--bare", "-b", "main", str(o), cwd=tmp_path)
    sh("git", "clone", "-q", str(o), str(w), cwd=tmp_path)
    for d in ("docs", "scripts", "tools"):
        (w / d).mkdir()
    shutil.copy(ROOT / "scripts/commit_outputs.sh", w / "scripts")
    shutil.copy(ROOT / "tools/ledger_guard.py", w / "tools")
    old = J(range(12))
    (w / "docs/forecast.json").write_text(old)
    (w / "docs/signals.json").write_text('{"a": 1}')
    sh("git", "add", "-A", cwd=w)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x", cwd=w)
    sh("git", "push", "-q", "origin", "HEAD:main", cwd=w)
    (w / "docs/forecast.json").write_text(J([12]))
    (w / "docs/signals.json").write_text('{"a": 2}')
    out = sh("scripts/commit_outputs.sh", "run", "docs/forecast.json", "docs/signals.json", cwd=w)
    show = lambda f: sh("git", "--git-dir", str(o), "show", f"main:{f}", cwd=w)
    assert "ledger guard kept" in out and show("docs/forecast.json") == old and json.loads(show("docs/signals.json")) == {"a": 2}
    log = json.loads(show("docs/guard.json"))
    assert log[0]["file"] == "docs/forecast.json" and "rows gone" in log[0]["why"]
    rep = selfcheck.Report()
    selfcheck.check_guard(str(w), rep, dt.datetime.now(dt.timezone.utc))
    late = selfcheck.Report()
    selfcheck.check_guard(str(w), late, dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=3))
    assert len(rep.errors) == 1 and not late.errors


def test_the_same_run_again_and_again_gives_the_same_numbers(tmp_path):
    import run
    now = dt.datetime(2026, 12, 29, 14, 0, tzinfo=dt.timezone.utc)
    seen = []
    for _ in range(5):
        with contextlib.redirect_stdout(io.StringIO()):
            run.main("synthetic", capital=1000, out_dir=str(tmp_path), now=now)
        seen.append({p.name: json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("*.json") if p.name != "pickcheck.json"})
    assert len(seen[0]) >= 3
    for k in range(2, 5):
        assert {f for f in seen[1] if seen[1][f] != seen[k].get(f)} == set()


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_his_trades_survive_a_cut_text_and_a_full_phone():
    i = PAGE.index("function fillsOf(")
    js = ("let M={},full=false,T=[];const store={get:(k,d)=>k in M?M[k]:d,set:(k,v)=>{if(!full)M[k]=v}},syncApp=()=>{},toast=t=>T.push(t),setTimeout=f=>f();"
          + PAGE[i:PAGE.index("\n", PAGE.index("function saveFills(", i))]
          + "const o=[fills()];saveFills([{id:1}]);saveFills([{id:1},{id:2}]);o.push(fills());const w=M.fills;M.fills=w.slice(0,9);o.push(fills());M.fills='null';o.push(fills());"
            "M.fills=w;saveFills([]);o.push(fills());full=true;saveFills([{id:9}]);o.push(T.length);console.log(JSON.stringify(o))")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [[], [{"id": 1}, {"id": 2}], [{"id": 1}], [{"id": 1}], [], 1]
    assert len(re.findall(r"function fills\(\)", PAGE)) == 1
