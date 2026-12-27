"""2.34.0 / APK 2.1.0: how notifications reach you (alarm / sound / vibration / off, which kinds, quiet hours).

The routing logic is pure Java in Notifier.java (kind, inQuiet, route); it is compiled here against a tiny org.json
stand-in and run, so the rules the phone follows are the ones tested. The page side is checked in node."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
JAVA = (ROOT / "android/app/src/main/java/app/egxsignals/Notifier.java").read_text(encoding="utf-8")
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def _method(sig):
    i = JAVA.index(sig)
    j, depth = JAVA.index("{", i), 0
    for k in range(j, len(JAVA)):
        depth += {"{": 1, "}": -1}.get(JAVA[k], 0)
        if depth == 0:
            return JAVA[i:k + 1]
    raise AssertionError(sig)


@pytest.mark.skipif(shutil.which("javac") is None, reason="no JDK")
def test_routing_rules(tmp_path):
    stub = tmp_path / "org/json"
    stub.mkdir(parents=True)
    (stub / "JSONObject.java").write_text("""package org.json;
public class JSONObject { java.util.Map<String,Object> m=new java.util.HashMap<>();
 public JSONObject put(String k,Object v){m.put(k,v);return this;}
 public boolean optBoolean(String k,boolean d){Object v=m.get(k);return v instanceof Boolean?(Boolean)v:d;}
 public int optInt(String k,int d){Object v=m.get(k);return v instanceof Integer?(Integer)v:d;} }""")
    body = "\n".join(_method(s) for s in ("static String kind(String id)", "static boolean inQuiet(", "static String route("))
    (tmp_path / "H.java").write_text("""import org.json.JSONObject;
public class H {
""" + body + """
 public static void main(String[] a){ JSONObject p=new JSONObject(), q=new JSONObject().put("k_msg",false).put("k_px",false)
   .put("q_from",22*60).put("q_to",7*60).put("q_mine",true), q2=new JSONObject().put("q_from",22*60).put("q_to",7*60).put("q_mine",false);
  String[] r={ route("alarm",p,kind("mine:stop:1"),600), route("vibe",p,kind("exit:x"),600), route("off",p,kind("mine:stop:1"),600),
   route("off",p,kind("test:1"),600), route("sound",q,kind("brief:2026"),600), route("sound",q,kind("px:COMI:1:u"),600),
   route("alarm",q,kind("exit:x"),23*60), route("alarm",q,kind("mine:tgt:1"),23*60), route("alarm",q2,kind("mine:tgt:1"),3*60),
   route("alarm",q,kind("exit:x"),7*60), kind("shady:2026"), kind("strong:d:COMI"), kind("app:24"), String.valueOf(inQuiet(600,600,600)),
   String.valueOf(inQuiet(60,120,90)), String.valueOf(inQuiet(60,120,120)),
   route("alarm",p,kind("day:2026-12-27"),950), route("vibe",p,kind("day:2026-12-27"),950), route("sound",new JSONObject().put("k_day",false),kind("day:2026-12-27"),950),
   route("alarm",q,kind("day:2026-12-27"),23*60) };
  System.out.println(String.join(",", r)); } }""")
    files = [str(tmp_path / "H.java"), str(stub / "JSONObject.java")]
    c = subprocess.run(["javac", "-d", str(tmp_path / "out"), *files], capture_output=True, text=True, timeout=120)
    assert c.returncode == 0, c.stderr
    out = subprocess.run(["java", "-cp", str(tmp_path / "out"), "H"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    r = out.stdout.strip().split(",")
    assert r[0] == "alarm" and r[1] == "vibe"
    assert r[2] == "skip" and r[3] == "sound"        # off silences everything but a test / "data stopped" warning
    assert r[4] == "skip" and r[5] == "skip"         # kinds you turned off
    assert r[6] == "quiet" and r[7] == "alarm"       # 23:00 in 22:00-07:00: silent, but your trades still ring
    assert r[8] == "quiet"                           # unless you said your trades also stay quiet
    assert r[9] == "alarm"                           # 07:00 is outside the window
    assert r[10] == "msg" and r[11] == "sys" and r[12] == "always"   # a new app version is told even with messages off
    assert r[13:16] == ["false", "true", "false"]
    assert r[16:] == ["sound", "vibe", "skip", "quiet"]   # 2.72.0 the day's result: never an alarm that rings on, its own switch, silent in quiet hours


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_settings_roundtrip():
    i = PAGE.index("/* 2.34.0: how notifications reach you")
    src = PAGE[i:PAGE.index("/* end 2.34.0 notify */", i)]
    js = """const S={};const store={get:(k,d)=>k in S?S[k]:d,set:(k,v)=>{S[k]=String(v)}};let APP=null;
const L=v=>String(v),esc=s=>String(s);
""" + src + """
const a=nGet();nSet({mode:'vibe',k_msg:false,q_from:22*60,q_to:7*60,q_mine:true});const b=nGet();
const sent=[];APP={setNotify:(m,p)=>sent.push([m,JSON.parse(p)]),notifyMode:()=>'alarm',notifyPrefs:()=>'{"k_px":false}'};
const c=nGet();nSet(c);const html=notifyBox();
console.log(JSON.stringify({a,b,c,sent,hm:hhmm(22*60+5),mins:mins('07:30'),html:html.length,has:['nm_alarm','nm_vibe','nk_mine','nqf'].every(x=>html.includes(x))}));"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r["a"]["mode"] == "sound" and r["a"]["k_mine"] is True            # nothing saved yet: sound, all kinds
    assert r["b"]["mode"] == "vibe" and r["b"]["k_msg"] is False and r["b"]["q_from"] == 1320
    assert r["c"]["mode"] == "alarm" and r["c"]["k_px"] is False             # the phone app is the source of truth
    assert r["sent"][0][0] == "alarm" and r["sent"][0][1]["k_px"] is False and "mode" not in r["sent"][0][1]
    assert r["hm"] == "22:05" and r["mins"] == 450 and r["has"]
    assert "['off','🔕','مقفول'" in PAGE
