"""2.94.0: the daily models live on a one-commit branch, and main keeps a copy that a run can fall back to."""
import datetime as dt
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")
MODELS = ("forecast_model.json", "book_model.json.gz", "top10_model.json.gz", "jumpcast_model.pkl", "nextday_model.json")


def _sh(cwd, *a):
    r = subprocess.run(a, cwd=cwd, capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_the_branch_holds_one_commit_and_main_is_refreshed_weekly(tmp_path):
    o, w = tmp_path / "o.git", tmp_path / "w"
    _sh(tmp_path, "git", "init", "-q", "--bare", "-b", "main", str(o))
    _sh(tmp_path, "git", "clone", "-q", str(o), str(w))
    (w / "data").mkdir()
    (w / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/models.sh", w / "scripts/models.sh")
    f, mark = w / "data/forecast_model.json", w / "data/models_main.txt"
    f.write_text("old")
    today = dt.datetime.now(dt.timezone.utc).date()
    mark.write_text(str(today - dt.timedelta(days=2)))
    _sh(w, "git", "add", "-A")
    _sh(w, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")
    _sh(w, "git", "push", "-q", "origin", "HEAD:main")
    save = lambda: _sh(w, "scripts/models.sh", "save", "data/forecast_model.json", "data/none.json")
    for k in ("one", "two"):
        f.write_text(k)
        assert save() == ""
    assert _sh(w, "git", "--git-dir", str(o), "rev-list", "--count", "models") == "1" and _sh(w, "git", "diff", "--cached", "--name-only") == ""
    _sh(w, "git", "checkout", "-q", "data/forecast_model.json")
    _sh(w, "scripts/models.sh", "load")
    assert f.read_text() == "two" and (w / "scripts/models.sh").exists()
    mark.write_text(str(today - dt.timedelta(days=8)))
    assert save() == "data/forecast_model.json data/models_main.txt" and mark.read_text().strip() == str(today)


def test_both_runs_use_it_in_the_right_order():
    y = lambda n: (ROOT / f".github/workflows/{n}.yml").read_text(encoding="utf-8")
    r, s = y("research"), y("signals")
    assert r.index("models.sh save") < r.index("commit_outputs.sh") and "$weekly" in r and s.index("models.sh load") < s.index("run.py yahoo\n        env")
    line = next(x for x in r.split("\n") if "commit_outputs.sh" in x)
    assert all(f"data/{m}" in r and f"data/{m}" not in line and (ROOT / "data" / m).exists() for m in MODELS)
    dt.date.fromisoformat((ROOT / "data/models_main.txt").read_text().strip())


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_results_are_told_only_when_near():
    i = PAGE.index("function duResults(")
    js = ("const L=x=>x,esc=x=>x,tk=x=>x,fcShort=x=>x,cairoDay=()=>'2026-12-29';let UNI={profiles:{A:{earnings_release_next_date:'2027-01-10'},B:{earnings_release_next_date:'2027-03-03'},C:{},D:{earnings_release_next_date:'2026-12-20'}}};"
          + PAGE[i:PAGE.index("function duBuy(", i)] + "console.log(JSON.stringify(['A','B','C','D','E'].map(duResults)))")
    o = json.loads(_sh(ROOT, "node", "-e", js))
    assert "2027-01-10" in o[0] and o[1:] == [""] * 4 and len(re.findall(r"duResults\(c\.s\)", PAGE)) == 1
