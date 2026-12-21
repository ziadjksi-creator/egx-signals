"""2.30.4: where does a tap freeze the page? A phone-sized Chromium, CPU slowed 4x like a mid-range phone, opens
every view, taps each visible button/card in it, and records how long the page was busy after each tap (Event
Timing + long tasks). The worst taps, with the element they were on, go to lab_out/jank.json."""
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
RATE = float(os.environ.get("CPU", "6"))
INIT = """try{localStorage.setItem('tour_done','1');localStorage.setItem('intro_done','1');localStorage.setItem('onb','1');localStorage.setItem('onb2','1')}catch(e){}
window.__lt=[];try{new PerformanceObserver(l=>l.getEntries().forEach(e=>__lt.push([Math.round(e.startTime),Math.round(e.duration)]))).observe({type:'longtask',buffered:true})}catch(e){}
window.__ev=[];try{new PerformanceObserver(l=>l.getEntries().forEach(e=>{if(e.duration>=40)__ev.push([e.name,Math.round(e.duration),Math.round(e.processingEnd-e.processingStart)])})).observe({type:'event',durationThreshold:16,buffered:true})}catch(e){}"""
SEL = ".view.on button:not([disabled]), .view.on [data-go], .view.on [data-q], .view.on summary, .view.on .ocard, .view.on [onclick], .view.on .fcr, .view.on .drow, .view.on [role=button], .view.on [data-s], .view.on [data-sym], .view.on .chip, .view.on .tab"
res = {"cpu": RATE, "views": {}, "errors": []}
with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, locale="ar-EG", has_touch=True, is_mobile=True)
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: res["errors"].append(str(e)[:300]))
    pg.add_init_script(INIT)
    cdp = ctx.new_cdp_session(pg)
    cdp.send("Emulation.setCPUThrottlingRate", {"rate": RATE})
    t = pg.evaluate("performance.now()")
    pg.goto("http://127.0.0.1:8765/index.html", wait_until="networkidle", timeout=120000)
    pg.wait_for_timeout(4000)
    res["boot_longtasks"] = pg.evaluate("__lt.slice(0,40)")
    views = pg.evaluate("VORD")
    for v in views:
        info = {"taps": []}
        try:
            pg.evaluate("()=>{try{closeSheet()}catch(e){}}")
            pg.evaluate("()=>{__lt.length=0}")
            t0 = pg.evaluate("performance.now()")
            pg.evaluate("v=>go(v)", v)
            pg.wait_for_timeout(2500)
            info["open_busy_ms"] = pg.evaluate("t=>__lt.filter(x=>x[0]>=t).reduce((a,x)=>a+x[1],0)", t0)
            info["open_worst_ms"] = pg.evaluate("t=>Math.max(0,...__lt.filter(x=>x[0]>=t).map(x=>x[1]))", t0)
            n = pg.evaluate(f"document.querySelectorAll({json.dumps(SEL)}).length")
            info["targets"] = n
            for i in range(min(n, 45)):
                try:
                    desc = pg.evaluate(f"""i=>{{const e=[...document.querySelectorAll({json.dumps(SEL)})][i];if(!e)return null;const r=e.getBoundingClientRect();
                      if(!r.width||!r.height)return null;if(/tel:|mailto:|apk|ntfy|github\\.com\\/.*\\/new/.test(e.getAttribute('href')||''))return null;
                      if(/حذف|امسح|شيل|ارجع|رجّع|بيع|سجّل|ابعت|إرسال|Reset/i.test(e.textContent||'')&&!/data-q/.test(e.outerHTML.slice(0,80)))return null;
                      e.scrollIntoView({{block:'center'}});e.setAttribute('data-jk',i);__lt.length=0;return (e.tagName+'.'+(e.className||'')+' '+(e.textContent||'').trim().slice(0,40)).replace(/\\s+/g,' ')}}""", i)
                    if not desc:
                        continue
                    t1 = pg.evaluate("performance.now()")
                    loc = pg.locator(f"[data-jk='{i}']").first
                    (loc.tap if os.environ.get("TOUCH", "1") == "1" else loc.click)(timeout=3000, force=True)
                    pg.wait_for_timeout(700)
                    busy = pg.evaluate("t=>__lt.filter(x=>x[0]>=t).reduce((a,x)=>a+x[1],0)", t1)
                    worst = pg.evaluate("t=>Math.max(0,...__lt.filter(x=>x[0]>=t).map(x=>x[1]))", t1)
                    info["taps"].append([desc, busy, worst])
                    # back to the view if the tap went somewhere else
                    pg.evaluate("v=>{try{closeSheet()}catch(e){};document.querySelectorAll('dialog[open]').forEach(d=>d.close());if(typeof CURV!=='undefined'&&CURV!==v)go(v)}", v)
                    pg.wait_for_timeout(150)
                except Exception as e:  # noqa: BLE001
                    info["taps"].append([f"tap {i} failed: {str(e)[:120]}", -1, -1])
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"{v}: {str(e)[:200]}")
        info["taps"].sort(key=lambda x: -x[1])
        info["worst_taps"] = info["taps"][:8]
        info["n_slow_taps"] = sum(1 for x in info["taps"] if x[1] >= 300)
        del info["taps"]
        res["views"][v] = info
    res["events_over_40ms"] = pg.evaluate("__ev.slice(-60)")
    res["memory_mb"] = pg.evaluate("performance.memory?Math.round(performance.memory.usedJSHeapSize/1e6):null")
    res["dom_nodes"] = pg.evaluate("document.getElementsByTagName('*').length")
    b.close()
srv.shutdown()
with open(os.path.join(OUT, "jank.json"), "w") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False)[:6000])
