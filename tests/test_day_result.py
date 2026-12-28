"""2.72.0 / APK 2.2.0 نتيجة اليوم: after the session the phone app sends what your trades made or lost in it.

The app works it out by itself (DayResult.java, pure Java); the page shows the same number (dayResult() in index.html).
Both run here on the same cases, and the message, the time it is sent and the next look are checked."""
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "android/app/src/main/java/app/egxsignals"
NOTIFIER = (SRC / "Notifier.java").read_text(encoding="utf-8")
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
FEE = {"fixed": 2, "varPct": 0.175, "fraPct": 0.005, "fraMin": 1, "fraMax": 250}
DAY = "2026-12-27"

needs_java = pytest.mark.skipif(shutil.which("javac") is None, reason="no JDK")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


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
  String s=new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(z[0])),"UTF-8"); JSONArray c=new JSONObject(s).optJSONArray("cases");
  java.io.PrintStream o=new java.io.PrintStream(System.out,true,"UTF-8");
  for(int i=0;i<c.length();i++){ JSONObject x=c.optJSONObject(i); String k=x.optString("k");
    if(k.equals("due")){ o.println(app.egxsignals.T.due(x)); continue; }
    if(k.equals("msg")){ o.println(app.egxsignals.T.msg(x)); continue; }
    if(k.equals("next")){ o.println(app.egxsignals.T.next(x)); continue; }
    o.println(app.egxsignals.T.of(x)); } } }"""
GLUE = """package app.egxsignals; import org.json.*;
public class T {
  static long ms(String t){ return java.time.LocalDateTime.parse(t).atZone(DayResult.CAIRO).toInstant().toEpochMilli(); }
  public static String due(JSONObject x){ return ""+DayResult.due(x.optString("s"),x.optString("day"),ms(x.optString("now")),x.optJSONObject("cal")); }
  public static String msg(JSONObject x) throws Exception { JSONObject d=new JSONObject(new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(x.optString("file"))),"UTF-8"));
    if(x.has("s"))d.put("session",x.optString("s")); String[] m=DayResult.message(d,x.optJSONObject("book"),x.optString("told"),ms(x.optString("now"))); return m==null?"null":String.join("|",m).replace('\\n','~'); }
  public static String next(JSONObject x){ return java.time.Instant.ofEpochMilli(DayResult.next(ms(x.optString("now")),x.optJSONObject("cal"),x.optString("told"))).atZone(DayResult.CAIRO).toLocalDateTime().toString(); }
  public static String of(JSONObject x) throws Exception {
    JSONObject q=x.optJSONObject("quotes"); String day=DayResult.lastDay(q);
    JSONObject r=DayResult.of(x.optJSONObject("book"),q,x.optJSONObject("corp"),x.optJSONObject("divs"),day); if(r==null)return "null";
    String[] t=DayResult.text(r,day,x.optString("today")); StringBuilder st=new StringBuilder();
    for(int i=0;i<r.optJSONArray("rows").length();i++)st.append(r.optJSONArray("rows").optJSONObject(i).optString("st")).append(' ');
    return r.optDouble("v",0)+"|"+r.optDouble("pct",0)+"|"+r.optDouble("tot",0)+"|"+r.optInt("open")+"|"+r.optInt("priced")+"|"+st.toString().trim()+"|"+t[0]+"|"+t[1].replace('\\n','~'); } }"""


@pytest.fixture(scope="module")
def java(tmp_path_factory):
    d = tmp_path_factory.mktemp("dr")
    (d / "org/json").mkdir(parents=True)
    (d / "app/egxsignals").mkdir(parents=True)
    for part in (ROOT / "tests/java/MiniJson.java.txt").read_text(encoding="utf-8").split("//FILE ")[1:]:
        name, body = part.split("\n", 1)
        (d / f"org/json/{name.strip()}.java").write_text(body, encoding="utf-8")
    shutil.copy(SRC / "DayResult.java", d / "app/egxsignals/DayResult.java")
    (d / "app/egxsignals/Notifier.java").write_text("package app.egxsignals; import org.json.*;\nfinal class Notifier {\n"
                                                   + _method(NOTIFIER, "static double corpFactor(") + "\n}", encoding="utf-8")
    (d / "app/egxsignals/T.java").write_text(GLUE, encoding="utf-8")
    (d / "M.java").write_text(MAIN, encoding="utf-8")
    c = subprocess.run(["javac", "-encoding", "UTF-8", "-d", str(d / "out"), *map(str, d.rglob("*.java"))], capture_output=True, text=True, timeout=180)
    assert c.returncode == 0, c.stderr

    def run(cases):
        (d / "in.json").write_text(json.dumps({"cases": cases}), encoding="utf-8")
        o = subprocess.run(["java", "-Dfile.encoding=UTF-8", "-cp", str(d / "out"), "M", str(d / "in.json")], capture_output=True, timeout=60)
        assert o.returncode == 0, o.stderr.decode()
        out = o.stdout.decode("utf-8").splitlines()
        assert len(out) == len(cases)
        return out
    return run


def _case(t, quotes, today=DAY, **k):
    return {"k": "of", "book": {"fee": FEE, "t": t}, "quotes": quotes, "today": today, **k}


def _q(px, prev, lo=None, hi=None, day=DAY):
    return {"price": px, "prev_close": prev, "low": lo or min(px, prev), "high": hi or max(px, prev), "day": day}


def _t(sym, q, buy, start="2026-12-20", **k):
    return {"sym": sym, "q": q, "buy": buy, "start": start, "sell": 0, "sold": "", "adj": [], **k}


def _cost(v):
    return FEE["fixed"] + v * FEE["varPct"] / 100 + min(max(v * FEE["fraPct"] / 100, FEE["fraMin"]), FEE["fraMax"])


@needs_java
def test_the_message_says_what_the_day_did(java):
    r = java([
        _case([_t("COMI", 10, 120)], {"COMI.CA": _q(127.5, 125)}),
        _case([_t("COMI", 100, 120), _t("SWDY", 50, 90)], {"COMI.CA": _q(125, 127.5), "SWDY.CA": _q(92, 91)}),
        _case([], {"COMI.CA": _q(125, 127.5)}),
        _case([_t("COMI", 10, 120)], {"COMI.CA": _q(127.5, 125)}, today="2026-12-28"),
        _case([_t("COMI", 10, 125)], {"COMI.CA": _q(125, 125)}),
    ])
    v, pct, tot, n, pr, st, title, body = r[0].split("|")
    assert float(v) == 25 and float(pct) == 2 and st == "held"
    assert abs(float(tot) - (75 - _cost(1200) - _cost(1275))) < 1e-9
    assert title == "📈 النهارده كسبت 25.0 ج (2.0%)" and body.startswith("COMI: كسب 25.0 ج (2.0%)~من ساعة ما اشتريت: كسبان ")
    v, pct, tot, n, pr, st, title, body = r[1].split("|")
    assert float(v) == -200 and title.startswith("📉 النهارده خسرت 200 ج") and body.index("COMI: خسر 250 ج") < body.index("SWDY: كسب 50.0 ج")
    assert r[2] == "null"                                                 # nothing held: nothing is sent
    assert r[3].split("|")[6].startswith("📈 جلسة 27/12 كسبت")              # told the morning after
    assert r[4].split("|")[6] == "➖ النهارده: لا مكسب ولا خسارة"


@needs_java
def test_the_awkward_days(java):
    q = {"AA.CA": _q(11, 10, 10, 11.2)}
    r = java([
        _case([_t("AA", 100, 10.5, start=DAY)], q),                                                # bought today: from your price, its fee paid today
        _case([_t("AA", 100, 6, start=DAY)], q),                                                   # an old holding written down today: from yesterday's close
        _case([_t("AA", 100, 9, sell=10.8, sold=DAY)], q),                                         # sold today: up to your price, the sell fee paid today
        _case([_t("AA", 100, 9, sell=10.8, sold="2026-12-24")], q),                                # sold before: not today's business
        _case([_t("AA", 100, 9, start="2026-12-28")], q),                                          # starts in the next session
        _case([_t("AA", 100, 9)], {"AA.CA": _q(11, 10, day="2026-12-24"), "B.CA": _q(1, 1)}),       # did not trade today
        _case([_t("AA", 100, 9), _t("ZZ", 5, 3)], q),                                              # no quote for one of them
        _case([_t("AA", 100, 9)], {"AA.CA": _q(9.5, 10)}, divs={"AA.CA": [["2025-12-28", 1], [DAY, 0.5]]}),   # ex-dividend today: the cash counts
        _case([_t("AA", 100, 20)], {"AA.CA": _q(11, 10)}, corp={"AA.CA": [{"date": DAY, "ratio": 0.5}]}),      # a split the page has not seen
        _case([_t("AA", 200, 10, adj=[DAY])], {"AA.CA": _q(11, 10)}, corp={"AA.CA": [{"date": DAY, "ratio": 0.5}]}),
    ])
    f = [x.split("|") for x in r]
    assert abs(float(f[0][0]) - (50 - _cost(1050))) < 1e-9 and f[0][5] == "new" and "لسه شاريه" in f[0][7]
    assert float(f[1][0]) == 100 and f[1][5] == "held"
    assert abs(float(f[2][0]) - (80 - _cost(1080))) < 1e-9 and f[2][5] == "sold" and "بعته" in f[2][7] and "من ساعة" not in f[2][7]
    assert r[3] == "null" and r[4] == "null"
    assert float(f[5][0]) == 0 and f[5][5] == "quiet" and "ما اتداولش" in f[5][7]
    assert float(f[6][0]) == 100 and f[6][5] == "held none" and "ZZ: مفيش سعر" in f[6][7]
    assert abs(float(f[7][0]) - (-50 + 0.5 * 100 * 0.95)) < 1e-9
    assert float(f[8][0]) == 200 and float(f[9][0]) == 200                                        # 200 shares after the split, once


@needs_java
@needs_node
def test_the_page_and_the_phone_say_the_same_number(java, tmp_path):
    rnd = random.Random(7)
    cases = []
    for _ in range(200):
        quotes, divs, t = {}, {}, []
        for k in range(rnd.randint(1, 5)):
            s = f"S{k}"
            prev = round(rnd.uniform(0.5, 200), 3)
            px = round(prev * rnd.uniform(0.85, 1.15), 3)
            if rnd.random() < 0.93:
                quotes[s + ".CA"] = _q(px, prev, min(px, prev) * 0.99, max(px, prev) * 1.01, DAY if rnd.random() < 0.9 or not quotes else "2026-12-24")
            if rnd.random() < 0.25:
                divs[s + ".CA"] = [[rnd.choice(["2026-12-10", "2026-12-23", DAY]), round(prev * 0.03, 3)]]
            x = _t(s, rnd.randint(1, 900), round(prev * rnd.uniform(0.7, 1.2), 3), rnd.choice(["2026-12-15", "2026-12-24", DAY, DAY, "2026-12-28"]))
            if rnd.random() < 0.3:
                x.update(sell=round(px * 1.01, 3), sold=rnd.choice([DAY, "2026-12-24"]))
            t.append(x)
        quotes.setdefault("Z.CA", _q(1, 1))
        cases.append(_case(t, quotes, divs=divs))
    i = PAGE.index("function dayResult(ds,A)")
    src = PAGE[i:PAGE.index("const dayEgp=", i)] + "\n" + re.search(r"^function orderCost\(.*$", PAGE, re.M).group(0) + "\n" + re.search(r"^const FEE=.*$", PAGE, re.M).group(0)
    (tmp_path / "c.json").write_text(json.dumps(cases))
    js = "let DATA;const DIV_TAX=.05,fills=()=>[];" + src + f"""
for(const c of JSON.parse(require('fs').readFileSync({json.dumps(str(tmp_path / 'c.json'))},'utf8'))){{DATA={{quotes:c.quotes,dividends:c.divs}};
 const r=dayResult(null,c.book.t);console.log(r?[r.v,r.pct,r.tot,r.open,r.priced,r.rows.map(x=>x.st).join(' ')].join('|'):'null')}}"""
    o = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert o.returncode == 0, o.stderr
    said = 0
    for a, b in zip(java(cases), o.stdout.splitlines(), strict=True):
        if a == "null" or b == "null":
            assert a == b
            continue
        x, y = a.split("|"), b.split("|")
        assert all(abs(float(p) - float(q)) < 1e-6 for p, q in zip(x[:5], y[:5], strict=True)) and x[5] == y[5]
        said += 1
    assert said > 100


@needs_java
def test_from_the_real_data_file_to_the_message(java):
    """The file the phone really reads (docs/signals.json), a trade saved by the page, a quarter of an hour after the final prices."""
    f = ROOT / "docs" / "signals.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    day = max(q.get("day") or "" for q in d["quotes"].values())
    q = d["quotes"]["COMI.CA"]
    book = {"fee": FEE, "t": [_t("COMI", 40, round(q["prev_close"] * 0.97, 2), start="2026-01-04")]}

    def ask(now="T15:20:00", **k):
        return {"k": "msg", "file": str(f), "s": "closed", "book": book, "now": day + now, "told": "", **k}
    r = java([ask(), ask(told=day), ask(s="open"), ask("T12:00:00"), ask(book={"fee": FEE, "t": []}), ask(book={})])
    got, title, body = r[0].split("|")
    cash = sum(x[1] for x in (d.get("dividends") or {}).get("COMI.CA", []) if x[0] == day) * 0.95
    move = 40 * ((q["price"] - q["prev_close"] if q["day"] == day else 0) + cash)
    assert got == day and ("كسبت" in title) == (move > 0.005) and ("خسرت" in title) == (move < -0.005) and body.startswith("COMI: ")
    assert r[1:] == ["null"] * 5                                          # told already, still open, too early, nothing held, nothing saved


@needs_java
def test_when_it_is_sent(java):
    cal = {"holidays": {"2027-01-07": "عيد"}, "ramadan": [["2027-02-08", "2027-03-09"]]}

    def due(s, day, now):
        return {"k": "due", "s": s, "day": day, "now": now, "cal": cal}

    def nxt(now, told=""):
        return {"k": "next", "now": now, "told": told, "cal": cal}
    r = java([
        due("closed", DAY, "2026-12-27T15:05:00"), due("open", DAY, "2026-12-27T14:40:00"), due("closed", DAY, "2026-12-27T09:00:00"),
        due("closed", DAY, "2026-12-28T07:30:00"), due("closed", DAY, "2026-12-28T09:30:00"), due("closed", "", "2026-12-27T15:05:00"),
        nxt("2026-12-27T11:00:00"), nxt("2026-12-27T15:10:00"), nxt("2026-12-27T15:10:00", DAY), nxt("2026-12-27T20:00:00"),
        nxt("2026-12-31T18:00:00"), nxt("2027-01-06T18:00:00"), nxt("2027-02-08T10:00:00"),
    ])
    assert r[:6] == ["true", "false", "false", "true", "false", "false"]
    assert r[6] == "2026-12-27T15:06" and r[7] == "2026-12-27T15:15"      # 36 minutes after the close, then again while it has not been told
    assert r[8] == "2026-12-28T15:06" and r[9] == "2026-12-28T15:06"
    assert r[10] == "2027-01-03T15:06" and r[11] == "2027-01-10T15:06"    # over the weekend, and over a holiday
    assert r[12] == "2027-02-08T14:06"                                    # Ramadan closes an hour earlier


def test_the_app_is_wired_to_it():
    a = (SRC / "AlarmReceiver.java").read_text(encoding="utf-8")
    m = (SRC / "MainActivity.java").read_text(encoding="utf-8")
    assert "app.egxsignals.DAY" in a and "app.egxsignals.DAY" in NOTIFIER and "Notifier.checkAndNotify(app)" in a
    assert "public void setDay(String json)" in m and "APP.setDay(" in PAGE and "['day','💰','نتيجة اليوم'" in PAGE
    g = (ROOT / "android/app/build.gradle").read_text(encoding="utf-8")
    assert int(re.search(r"versionCode (\d+)", g).group(1)) >= 26 and "نسخة التطبيق 2.2.0" in PAGE + (ROOT / "docs/changes.json").read_text(encoding="utf-8")   # older notes move there
    # your trades stay on the phone: nothing in the new code sends them anywhere
    d = (SRC / "DayResult.java").read_text(encoding="utf-8")
    assert "http" not in d.lower() and "URL" not in d
