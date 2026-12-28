"""2.81.0 / APK 2.3.0 متابعة لايف and the full screen: LiveTrade.java runs here on its own cases; the wiring is read from the sources."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "android/app/src/main/java/app/egxsignals"
NOTIFIER = (SRC / "Notifier.java").read_text(encoding="utf-8")
ACTIVITY = (SRC / "MainActivity.java").read_text(encoding="utf-8")
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
needs_java = pytest.mark.skipif(shutil.which("javac") is None, reason="no JDK")
MON = "2026-12-28"


def _method(src, sig):
    i = src.index(sig)
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i:k + 1]
    raise AssertionError(sig)


MAIN = """import org.json.*;
public class M { public static void main(String[] z) throws Exception {
  JSONArray c=new JSONObject(new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(z[0])),"UTF-8")).optJSONArray("cases");
  java.io.PrintStream o=new java.io.PrintStream(System.out,true,"UTF-8");
  for(int i=0;i<c.length();i++) o.println(app.egxsignals.T.run(c.optJSONObject(i)).replace("\\n","~").replaceAll("[\\u2066\\u2069\\u200F]","")); } }
"""
GLUE = """package app.egxsignals; import org.json.*;
public class T {
  static long ms(String t){ return java.time.LocalDateTime.parse(t).atZone(DayResult.CAIRO).toInstant().toEpochMilli(); }
  public static String run(JSONObject x) throws Exception {
    if("next".equals(x.optString("k"))) return java.time.Instant.ofEpochMilli(LiveTrade.next(ms(x.optString("now")),x.optJSONObject("cal"))).atZone(DayResult.CAIRO).toLocalDateTime().toString();
    JSONObject r=LiveTrade.of(x.optJSONObject("d"),x.optJSONObject("day"),x.optJSONArray("plans"),ms(x.optString("now")));
    return r==null?"null":r.optString("title")+"|"+r.optString("tip")+"|"+r.optInt("bar",-9)+"|"+r.optString("body"); } }
"""


@pytest.fixture(scope="module")
def java(tmp_path_factory):
    d = tmp_path_factory.mktemp("live")
    (d / "org/json").mkdir(parents=True)
    (d / "app/egxsignals").mkdir(parents=True)
    for part in (ROOT / "tests/java/MiniJson.java.txt").read_text(encoding="utf-8").split("//FILE ")[1:]:
        name, body = part.split("\n", 1)
        (d / f"org/json/{name.strip()}.java").write_text(body, encoding="utf-8")
    for f in ("DayResult.java", "LiveTrade.java"):
        shutil.copy(SRC / f, d / "app/egxsignals" / f)
    (d / "app/egxsignals/Notifier.java").write_text("package app.egxsignals; import org.json.*; import java.util.Locale;\nfinal class Notifier {\n"
                                                   + _method(NOTIFIER, "static double corpFactor(") + "\n" + _method(NOTIFIER, "static String fmt(") + "\n}", encoding="utf-8")
    (d / "app/egxsignals/T.java").write_text(GLUE, encoding="utf-8")
    (d / "M.java").write_text(MAIN, encoding="utf-8")
    c = subprocess.run(["javac", "-encoding", "UTF-8", "-d", str(d / "out"), *map(str, d.rglob("*.java"))], capture_output=True, text=True, timeout=180)
    assert c.returncode == 0, c.stderr

    def run(cases):
        (d / "in.json").write_text(json.dumps({"cases": cases}), encoding="utf-8")
        o = subprocess.run(["java", "-Dfile.encoding=UTF-8", "-cp", str(d / "out"), "M", str(d / "in.json")], capture_output=True, timeout=60)
        assert o.returncode == 0, o.stderr.decode()
        return o.stdout.decode("utf-8").splitlines()
    return run


def _q(px, prev, day=MON):
    return {"price": px, "prev_close": prev, "low": min(px, prev), "high": max(px, prev), "day": day}


def _t(sym, q, buy, **k):
    return {"sym": sym, "q": q, "buy": buy, "start": "2026-12-20", "sell": 0, "sold": "", "adj": [], **k}


def _c(quotes, t, plans=(), now=f"{MON}T12:05:00", session="open", **k):
    return {"d": {"session": session, "quotes": quotes, **k}, "day": {"fee": {"fixed": 2, "varPct": 0.175}, "t": t}, "plans": list(plans), "now": now}


P = {"sym": "COMI", "stop": 120, "target": 132, "date": "2026-12-20", "adj": []}


@needs_java
def test_it_says_where_the_trades_stand(java):
    q = {"COMI.CA": _q(127.5, 125), "ACTF.CA": _q(1.95, 2.0)}
    r = java([_c(q, [_t("COMI", 10, 121)], [P]),
              _c(q, [_t("COMI", 10, 121), _t("ACTF", 1000, 1.9)], [P, {"sym": "ACTF", "stop": 1.94, "target": 2.4}]),
              _c({"COMI.CA": _q(133, 125)}, [_t("COMI", 10, 121)], [P]),
              _c({"COMI.CA": _q(119, 125)}, [_t("COMI", 10, 121)], [P]),
              _c(q, [_t("COMI", 10, 121)])])
    title, tip, bar, body = r[0].split("|")
    assert title == "📈 النهارده لحد دلوقتي: كسبان 25.0 ج (2.0%)" and tip == "+2.0%" and bar == "63"
    assert body.startswith("COMI 127.5") and "للهدف 3.5%" in body and "للوقف 5.9%" in body and "الشريط: COMI" in body and "متأخرة ربع ساعة" in body and "12:05" in body
    title, tip, bar, body = r[1].split("|")
    assert "خسران 25.0 ج" in title and tip.startswith("-") and "الشريط: ACTF" in body and bar == "2"      # the one closest to an end is on the bar
    assert "🎯 وصل الهدف" in r[2] and r[2].split("|")[2] == "100" and "🛑 ضرب الوقف" in r[3] and r[3].split("|")[2] == "0"
    assert r[4].split("|")[2] == "-1" and "الشريط" not in r[4]                                            # no plan: no bar


@needs_java
def test_it_is_not_there_when_there_is_nothing_to_follow(java):
    q, t = {"COMI.CA": _q(127.5, 125)}, [_t("COMI", 10, 121)]
    r = java([_c(q, []), _c(q, t, session="closed"), _c(q, t, now=f"{MON}T09:50:00"), _c(q, t, now=f"{MON}T14:55:00"),
              _c({"COMI.CA": _q(127.5, 125, day="2026-12-27")}, t),                                        # yesterday's prices
              _c(q, [_t("COMI", 10, 121, sell=126, sold=MON)]), _c(q, t, now="2026-12-25T12:00:00"),
              _c(q, t, calendar={"holidays": {MON: "x"}}), _c({}, t)])
    assert r == ["null"] * 9


@needs_java
def test_when_it_looks_next(java):
    def n(t, **c):
        return {"k": "next", "now": t, "cal": c}
    r = java([n(f"{MON}T08:00:00"), n(f"{MON}T10:17:00"), n(f"{MON}T12:05:00"), n(f"{MON}T14:48:00"), n(f"{MON}T15:30:00"), n("2026-12-31T16:00:00"),
              n(f"{MON}T08:00:00", holidays={MON: "x"})])
    assert r[:3] == [f"{MON}T10:17", f"{MON}T10:32", f"{MON}T12:17"] and r[3] == f"{MON}T15:02"          # one look after the end takes it down
    assert r[4] == "2026-12-29T10:17" and r[5] == "2027-01-03T10:17" and r[6] == "2026-12-29T10:17"


def test_wired_quietly():
    show = _method(NOTIFIER, "static void showLive(")
    assert "IMPORTANCE_LOW" in show and "setTimeoutAfter" in show and "setOnlyAlertOnce(true)" in show and "nm.cancel(LIVE_ID)" in show and "VISIBILITY_PRIVATE" in show
    assert 'optBoolean("k_live", true)' in NOTIFIER and "['live','📡'" in PAGE
    assert _method(NOTIFIER, "static synchronized void checkAndNotify(").count("arm") == 2 and '"app.egxsignals.LIVE"' in (SRC / "AlarmReceiver.java").read_text(encoding="utf-8")
    assert ACTIVITY.count("Notifier.armLive(ctx)") == 2


def test_the_full_screen_keeps_everything_reachable():
    e = _method(ACTIVITY, "private void edgeToEdge(")
    assert "setDecorFitsSystemWindows(false)" in e and "v.setPadding(l, 0, r, kb)" in e and "CONSUMED" in e
    assert PAGE.count("env(safe-area-inset-top") == PAGE.count("env(safe-area-inset-bottom") == 1                # one place knows, everybody asks it
    assert "--st:max(env(safe-area-inset-top,0px),var(--sat))" in PAGE and PAGE.count("var(--sb)") >= 8 and PAGE.count("var(--st)") >= 4
    assert "window.egxInsets=" in PAGE and "egxInsets(JSON.parse(APP.insets()))" in PAGE
    g = (ROOT / "android/app/build.gradle").read_text(encoding="utf-8")
    assert int(re.search(r"versionCode (\d+)", g).group(1)) >= 27


def test_an_apk_is_offered_only_after_the_emulators():
    y = (ROOT / ".github/workflows/apk.yml").read_text(encoding="utf-8")
    assert y.index("\n  smoke:") < y.index("\n  publish:") < y.index("Publish to Pages") and "needs: [build, smoke]" in y
