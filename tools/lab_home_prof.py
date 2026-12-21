"""2.36: where does the team screen spend its time? A phone-sized Chromium, CPU 6x slower, opens the team screen and
taps every team member card and tab, under the CPU profiler. Self time is added up by function, so the slow part is named."""
import functools
import json
import os
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "lab_out")
os.makedirs(OUT, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "playwright"], check=True)
subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True)
from playwright.sync_api import sync_playwright  # noqa: E402

h = functools.partial(SimpleHTTPRequestHandler, directory=os.path.join(ROOT, "docs"))
srv = ThreadingHTTPServer(("127.0.0.1", 8765), h)
threading.Thread(target=srv.serve_forever, daemon=True).start()
res = {"steps": [], "errors": []}


def agg(prof, top=25):
    nodes = {n["id"]: n for n in prof["nodes"]}
    dt = {}
    for sid, d in zip(prof.get("samples", []), prof.get("timeDeltas", [])):
        dt[sid] = dt.get(sid, 0) + d
    by = {}
    for sid, us in dt.items():
        cf = nodes[sid]["callFrame"]
        k = (cf.get("functionName") or "(anon)") + ":" + str(cf.get("lineNumber", 0) + 1)
        by[k] = by.get(k, 0) + us
    return [[k, round(v / 1000)] for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:top]]


with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, locale="ar-EG", has_touch=True, is_mobile=True)
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: res["errors"].append(str(e)[:200]))
    pg.add_init_script("try{localStorage.setItem('tour_done','1');localStorage.setItem('intro_done','1');localStorage.setItem('onb','1');localStorage.setItem('onb2','1')}catch(e){}")
    cdp = ctx.new_cdp_session(pg)
    cdp.send("Emulation.setCPUThrottlingRate", {"rate": 6})
    pg.goto("http://127.0.0.1:8765/index.html", wait_until="networkidle", timeout=120000)
    pg.wait_for_timeout(5000)
    cdp.send("Profiler.enable")
    cdp.send("Profiler.setSamplingInterval", {"interval": 200})

    def step(name, js, wait=1500):
        cdp.send("Profiler.start")
        t = pg.evaluate("performance.now()")
        try:
            pg.evaluate(js)
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"{name}: {str(e)[:150]}")
        pg.wait_for_timeout(wait)
        prof = cdp.send("Profiler.stop")["profile"]
        lt = pg.evaluate("t=>performance.getEntriesByType('longtask').filter(x=>x.startTime>=t).reduce((a,x)=>a+x.duration,0)", t)
        res["steps"].append({"step": name, "longtask_ms": round(lt), "top": agg(prof)})
        print(name, round(lt), agg(prof, 8), flush=True)

    pg.evaluate("()=>{window.__lt=[];new PerformanceObserver(()=>{}).observe({type:'longtask',buffered:true})}")
    step("open team", "go('home')", 2500)
    n = pg.evaluate("document.querySelectorAll('#house .ocard,#house [data-emp],#house .htab').length")
    res["targets"] = n
    for i in range(min(n, 14)):
        d = pg.evaluate("""i=>{const e=[...document.querySelectorAll('#house .ocard,#house [data-emp],#house .htab')][i];if(!e)return null;
          e.scrollIntoView({block:'center'});return (e.className+' '+(e.textContent||'').trim().slice(0,30)).replace(/\\s+/g,' ')}""", i)
        if not d:
            continue
        step("tap " + d, f"(()=>{{const e=[...document.querySelectorAll('#house .ocard,#house [data-emp],#house .htab')][{i}];e.click()}})()", 1500)
        pg.evaluate("()=>{try{closeSheet()}catch(e){}}")
        pg.wait_for_timeout(400)
    b.close()
srv.shutdown()
with open(os.path.join(OUT, "home_prof.json"), "w") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
