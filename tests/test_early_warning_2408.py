"""2.40.8: the scoreboard's early-warning voice, and the Android smoke script that can no longer hang."""
import os
import re
import subprocess
import time

import yaml

from engine import scoreboard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sig(closed, win, bench_win=47.7):
    return {"journal": {"signals": {"closed": closed, "win_rate_pct": win, "avg_gross_pct": -4.0, "open": 3,
                                    "bench": {"avg_gross_pct": 1.0, "win_pct": bench_win}},
                        "ideas": {"closed": 0}, "live_test": {}}}


def test_binomial_tail_is_exact():
    assert scoreboard._tail(0, 2, 0.5) == 25.0
    assert scoreboard._tail(2, 2, 0.5, low=False) == 25.0
    assert scoreboard._tail(3, 3, 0.5) == 100.0
    assert scoreboard._tail(1, 0, 0.5) is None and scoreboard._tail(1, 5, None) is None


def test_far_off_early_record_gets_a_warning_but_no_verdict():
    R = {r["key"]: r for r in scoreboard.build(_sig(19, 10.5), {}, {}, {})["rows"]}
    c = R["committee"]
    assert c["status"] == "early"                       # still too early: no verdict
    assert c["luck_pct"] < 1 and "إنذار مبكر" in c["warn_ar"] and "مش بتغيّر" in c["warn_ar"]
    assert "2 بس كسبوا من 19" in c["warn_ar"]


def test_ordinary_early_record_stays_quiet():
    R = {r["key"]: r for r in scoreboard.build(_sig(19, 42.0), {}, {}, {})["rows"]}
    assert "warn_ar" not in R["committee"]
    b = scoreboard.build(_sig(19, 42.0), {}, {}, {})
    assert "إنذار" not in b["head_ar"]


def test_judged_rows_never_get_an_early_warning():
    R = {r["key"]: r for r in scoreboard.build(_sig(40, 5.0), {}, {}, {})["rows"]}
    assert R["committee"]["status"] == "behind" and "warn_ar" not in R["committee"]


def test_jumpcast_warning_uses_its_own_luck_check_and_gate_uses_the_upper_tail():
    jc = {"live": {"days": 7, "hit_pct": 3.6, "expected_pct": 11.4, "hits": 2, "exp_hits": 6.4, "luck_n": 56, "p_low_pct": 3.8}}
    wi = [{"status": "win", "ret": 3.0}] * 12 + [{"status": "loss", "ret": -2.0}]
    b = scoreboard.build(_sig(0, None), {"whatif": wi}, jc, {})
    R = {r["key"]: r for r in b["rows"]}
    assert R["jumpcast"]["luck_pct"] == 3.8 and "56" in R["jumpcast"]["warn_ar"]
    assert "بيضيّع فرص" in R["gate"]["warn_ar"]
    assert "إنذار مبكر" in b["head_ar"]


def test_page_shows_the_warning_line():
    html = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
    assert "r.warn_ar?" in html and "sbwarn" in html
    assert len(re.findall(r'class="sbwarn', html)) == 1    # a fresh class name, no collision


def test_apk_emulator_steps_have_their_own_time_limits():
    wf = yaml.safe_load(open(os.path.join(ROOT, ".github", "workflows", "apk.yml")))
    job = wf["jobs"]["smoke"]
    emu = [s for s in job["steps"] if "android-emulator-runner" in str(s.get("uses"))]
    assert len(emu) == 2 and all(s.get("timeout-minutes") for s in emu)
    assert sum(s["timeout-minutes"] for s in emu) + 5 < job["timeout-minutes"]   # the retry and the commit still fit


def test_smoke_script_finishes_even_when_adb_hangs(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "adb").write_text('#!/bin/bash\ncase "$*" in\n *"am start -W"*) exec /usr/bin/sleep 600;;\n'
                              ' *install*) echo Success;;\n *) :;;\nesac\n')
    (fake / "sleep").write_text("#!/bin/bash\nexit 0\n")      # skip the script's long waits
    for f in fake.iterdir():
        f.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}", ADB_T="2")
    t0 = time.time()
    p = subprocess.run(["bash", os.path.join(ROOT, "android", "smoke.sh"), "x.apk"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 3 and time.time() - t0 < 30   # nothing answered: fail so the retry runs
    summary = (tmp_path / "smoke" / "summary.txt").read_text()
    assert "install=ok" in summary and "run_at=" in summary and "screen=empty" in summary


def test_smoke_script_passes_when_the_app_answers(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "adb").write_text('#!/bin/bash\ncase "$*" in\n *install*) echo Success;;\n *pidof*) echo 1234;;\n'
                              ' *"logcat -d"*) echo "12-22 I EGX : selftest rung=1 ok";;\n *) :;;\nesac\n')
    (fake / "sleep").write_text("#!/bin/bash\nexit 0\n")
    for f in fake.iterdir():
        f.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}", ADB_T="2")
    p = subprocess.run(["bash", os.path.join(ROOT, "android", "smoke.sh"), "x.apk"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout
    assert "running_pid=1234" in (tmp_path / "smoke" / "summary.txt").read_text()
