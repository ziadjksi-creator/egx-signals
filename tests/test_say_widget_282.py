"""2.82.0 / APK 2.4.0: a sentence becomes a prepared trade (never a sent order, never a guessed number), the widget's words, and the back gesture."""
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
MANIFEST = (ROOT / "android/app/src/main/AndroidManifest.xml").read_text(encoding="utf-8")
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
needs_java = pytest.mark.skipif(shutil.which("javac") is None, reason="no JDK")


def _node(js):
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


SAY = PAGE[PAGE.index("const SAYN={"):PAGE.index("const SAYGO=")]


@needs_node
def test_sentences_as_people_say_them():
    cases = {
        "اشتريت 20 سهم COMI بـ 125": ("buy", 20, 125, "COMI"),
        "اشتريت عشرين سهم التجاري الدولي بمية وخمسة وعشرين جنيه": ("buy", 20, 125, "التجاري الدولي"),
        "اشتريت عشرين سهم COMI بمية خمسة وعشرين ونص": ("buy", 20, 125.5, "COMI"),        # the «و» is often not said
        "شريت ٢٠ سهم COMI ب ١٢٥٫٥": ("buy", 20, 125.5, "COMI"),
        "خدت 1,000 سهم ACTF بسعر 1.95": ("buy", 1000, 1.95, "ACTF"),
        "اشتريت ACTF بـ 1.95 1000": ("buy", 1000, 1.95, "ACTF"),
        "اشتريت الف وخمسمية سهم بلتون باتنين جنيه وربع": ("buy", 1500, 2.25, "بلتون"),
        "اشتريت تلات تلاف سهم اوراسكوم بخمسة جنيه ونص": ("buy", 3000, 5.5, "اوراسكوم"),
        "اشتريت الف ميتين وخمسين سهم ACTF باتنين": ("buy", 1250, 2, "ACTF"),
        "اشتريت 50 سهم 6 اكتوبر بـ 5.2": ("buy", 50, 5.2, "6 اكتوبر"),                       # a number that belongs to the name
        "اشتريت سهمين COMI بـ 125": ("buy", 2, 125, "COMI"),
        "بعت كل اسهم ACTF ب2.1": ("sell", None, 2.1, "ACTF"),
        "بعت COMI بمية وتلاتين ونص": ("sell", None, 130.5, "COMI"),
        "نبهني لما COMI يوصل 130": ("bell", None, 130, "COMI"),
        "نبهني لو COMI نزل لـ 120": ("bell", None, 120, "COMI"),
        "رأيك في ENGC": ("ask", None, None, "ENGC"),
        "ENGC عامل ايه؟": ("ask", None, None, "ENGC"),
        "افتح صفقاتي": ("go", None, None, "صفقاتي"),
        "اشتري COMI": ("no", None, None, "COMI"),
        # not clear which is which, or not said at all: left empty
        "اشتريت ACTF 1000 1.95": ("buy", None, None, "ACTF"),
        "اشتريت 20 COMI": ("buy", None, None, "COMI"),
        "اشتريت COMI": ("buy", None, None, "COMI"),
    }
    out = _node(SAY + "console.log(JSON.stringify(" + json.dumps(list(cases), ensure_ascii=False) + ".map(sayParse)))")
    for (t, want), got in zip(cases.items(), out):
        assert (got["k"], got["q"], got["p"], got["name"]) == want, (t, got)
    assert _node(SAY + "console.log(JSON.stringify(['COMI','التجاري الدولي','','النهارده السوق عامل ازاي يعني'].map(sayParse)))")[:3] == [None, None, None]


@needs_node
def test_it_prepares_and_never_saves_or_sends():
    i = PAGE.index("const SAYGO=")
    do = PAGE[i:PAGE.index("function openSearch(){", i)]
    assert "saveFills" not in do and "fetch(" not in do and "askGemini" not in do                         # understood on the phone; saving is his own tap in the form
    js = ("const L=x=>String(x),f=x=>String(x),num=x=>String(x),esc=x=>String(x),tk=s=>s.replace('.CA',''),arName=()=>'',name=()=>'',S0={COMI:'COMI.CA',ACTF:'ACTF.CA'},resolveSym=q=>S0[q.toUpperCase()]||null,"
          "Q=()=>({price:125}),SK=()=>null,F=[{id:'1',sym:'ACTF',q:900,buy:1.9}],fills=()=>F,pAlerts=()=>[],savePAlerts=()=>{},toast=()=>{},got=[],fillForm=(a,b)=>got.push([a,b]),store={set(){}},go=()=>{},CURV='dash',renderDash=()=>{};"
          + SAY + do + """
const a=sayDo('اشتريت 20 سهم كومي بـ 125');a.run();const b=sayDo('بعت ACTF بـ 2.1');b.run();
const c=['اشتري COMI','بعت COMI بـ 130','اشتريت 10 سهم حاجة 25.5 غريبة بـ 90','نبهني لما COMI يوصل','نبهني لما COMI يوصل 120'].map(sayDo);
console.log(JSON.stringify({a:a.t,as:a.s,got,no:[c[0].run,c[0].t],none:[c[1].run,c[1].t],odd:[c[2].t,c[2].s],half:c[3].run,down:c[4].t}))""")
    o = _node(js)
    assert o["got"] == [[None, {"sym": "COMI", "buy": 125, "q": 20, "said": 1}], ["1", {"sell": 2.1}]] and "هتراجع وتدوس حفظ" in o["as"]
    assert o["no"][0] is None and "مش بشتري" in o["no"][1] and o["none"][0] is None and o["half"] is None and "ينزل" in o["down"]
    assert "السعر" in o["odd"][1] and "90" not in o["odd"][0]                                             # an odd number left in the name: no price is shown as if sure


@needs_node
def test_tiles_follow_what_is_opened():
    i = PAGE.index("function useGet(){")
    js = "const S={};const store={get:(k,d)=>k in S?S[k]:d,set:(k,v)=>{S[k]=v}};" + PAGE[i:PAGE.index("function bntGo(", i)] + """
const K=['me','mkt','ten','mf','book'],o=[useOrder(K)];for(let i=0;i<9;i++)useAdd('book');o.push(useOrder(K));useAdd('ten');o.push(useOrder(K));
const u=useGet();u._d-=30;S.use=JSON.stringify(u);useAdd('mkt');o.push(useGet());console.log(JSON.stringify(o))"""
    o = _node(js)
    assert o[0] == o[1] == ["me", "mkt", "ten", "mf", "book"] and o[2][:2] == ["book", "ten"]              # not before ten taps
    assert o[3]["book"] < 3 and o[3]["mkt"] == 1                                                          # a month later the old habit weighs a third


def _method(src, sig):
    i = src.index(sig)
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i:k + 1]
    raise AssertionError(sig)


@needs_java
def test_the_widget_says_what_the_page_says(tmp_path):
    d = tmp_path
    (d / "org/json").mkdir(parents=True)
    (d / "app/egxsignals").mkdir(parents=True)
    for part in (ROOT / "tests/java/MiniJson.java.txt").read_text(encoding="utf-8").split("//FILE ")[1:]:
        n, body = part.split("\n", 1)
        (d / f"org/json/{n.strip()}.java").write_text(body, encoding="utf-8")
    for x in ("DayResult.java", "WidgetText.java"):
        shutil.copy(SRC / x, d / "app/egxsignals" / x)
    (d / "app/egxsignals/Notifier.java").write_text("package app.egxsignals; import org.json.*; import java.util.Locale;\nfinal class Notifier {\n"
                                                   + _method(NOTIFIER, "static double corpFactor(") + "\n" + _method(NOTIFIER, "static String fmt(") + "\n}", encoding="utf-8")
    (d / "app/egxsignals/T.java").write_text("""package app.egxsignals; import org.json.*;
public class T { public static void main(String[] z) throws Exception { JSONArray c=new JSONObject(new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(z[0])),"UTF-8")).optJSONArray("c");
 java.io.PrintStream o=new java.io.PrintStream(System.out,true,"UTF-8"); for(int i=0;i<c.length();i++){ JSONObject x=c.optJSONObject(i),r=WidgetText.of(x.optJSONObject("cfg"),x.optJSONObject("d"),x.optJSONObject("mf"),x.optJSONObject("book"));
 o.println(r.optString("t")+"|"+r.optString("b")+"|"+r.optString("s")+"|"+r.optString("u")+"|"+r.optInt("c")); } } }""", encoding="utf-8")
    q = {"COMI.CA": {"price": 126.5, "prev_close": 127.61, "low": 126, "high": 128, "day": "2026-12-28"}}
    D = {"generated_at": "2026-12-28T12:45:00Z", "quotes": q, "market": {"index_change_pct": -0.09, "advancers": 64, "decliners": 96}}
    mf = {"date": "2026-12-28", "main": {"s": "ENGC.CA", "px": 33.97, "think": {"risk": "high"}, "con": ["السوق كله تحت متوسط 50 يوم"]}}
    book = {"fee": {}, "t": [{"sym": "COMI", "q": 20, "buy": 125.5, "start": "2026-12-20", "sell": 0, "sold": "", "adj": []}]}
    cs = [{"cfg": {"k": "stk", "s": "COMI"}, "d": D, "book": {}}, {"cfg": {"k": "mf"}, "d": D, "mf": mf, "book": {}}, {"cfg": {"k": "mkt"}, "d": D, "book": {}},
          {"cfg": {"k": "me"}, "d": D, "book": book}, {"cfg": {"k": "me"}, "d": D, "book": {}}, {"cfg": {"k": "stk", "s": "ZZZ"}, "d": D, "book": {}}, {"cfg": {"k": "mf"}, "d": D, "book": {}}, {"cfg": {"k": "mkt"}, "book": {}}]
    (d / "in.json").write_text(json.dumps({"c": cs}), encoding="utf-8")
    c = subprocess.run(["javac", "-encoding", "UTF-8", "-d", str(d / "out"), *map(str, d.rglob("*.java"))], capture_output=True, text=True, timeout=180)
    assert c.returncode == 0, c.stderr
    o = subprocess.run(["java", "-Dfile.encoding=UTF-8", "-cp", str(d / "out"), "app.egxsignals.T", str(d / "in.json")], capture_output=True, timeout=60)
    r = [re.sub("[\u2066\u2069]", "", x).split("|") for x in o.stdout.decode("utf-8").splitlines()]
    assert len(r) == 8, o.stderr.decode()
    assert r[0] == ["📈 COMI", "126.50", "−0.87% عن إقفال امبارح", "28/12 14:45", "-1"]
    assert r[1] == ["⭐ فيلدي الليلة", "ENGC", "33.97 • خطر عالي • للمتابعة بس", "2026-12-28", "0"]
    assert r[2][1:3] == ["−0.09%", "64 طالع و96 نازل"] and r[3][1] == "−22.2 ج" and r[3][2].endswith("في جلسة 28/12") and r[3][4] == "-1"
    assert r[4][1] == "مفيش مفتوح" and r[5][1] == "—" and r[6][2] == "لسه ما اختارش" and "افتح التطبيق" in r[7][2]


def test_the_app_side_is_wired():
    assert 'android:name=".Widget"' in MANIFEST and "@xml/widget_info" in MANIFEST and 'enableOnBackInvokedCallback="true"' in MANIFEST
    assert 'resizeableActivity="true"' in MANIFEST and "smallestScreenSize|screenLayout" in MANIFEST       # Android 17 bubbles: the page is not loaded again when the window changes size
    assert "RECORD_AUDIO" not in MANIFEST and "EXTRA_PREFER_OFFLINE" in ACTIVITY                           # the app itself never records
    for m in ("setBack", "listen", "pinWidget"):
        b = _method(ACTIVITY, f"public {'boolean' if m == 'pinWidget' else 'void'} {m}(")
        assert "onSite" in b, m
        assert f"APP.{m}" in PAGE
    assert "Widget.push(c, d);" in _method(NOTIFIER, "private static void check(")
    m = _method(NOTIFIER, "static boolean metrics(")
    assert "SDK_INT < 37" in m and "catch (Throwable" in m
    assert "window.egxBack=" in PAGE and "window.egxHeard=" in PAGE
    y = (ROOT / ".github/workflows/apk.yml").read_text(encoding="utf-8")
    assert "continue-on-error: ${{ matrix.early == true }}" in y
    assert int(re.search(r"versionCode (\d+)", (ROOT / "android/app/build.gradle").read_text(encoding="utf-8")).group(1)) >= 28
