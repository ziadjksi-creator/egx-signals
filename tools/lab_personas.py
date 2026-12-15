"""20 simulated users (personas) walk through docs/index.html in a real headless Chromium, each with their own screen,
settings and goal. Not real people: each is a scripted walk that records what a person like that would hit (page errors,
time to first content, text too small, buttons too small to tap, sideways scroll, English words on an Arabic-only screen,
searches that find nothing, forms that do not open). Screenshots (JPEG) and a JSON report go to lab_out/."""
import functools
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "lab_out")
os.makedirs(os.path.join(OUT, "shots"), exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "playwright"], check=True)
subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True)
from playwright.sync_api import sync_playwright  # noqa: E402


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


srv = ThreadingHTTPServer(("127.0.0.1", 8766), functools.partial(Quiet, directory=os.path.join(ROOT, "docs")))
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:8766/index.html"
SEEN = "try{['tour_done','intro_done','onb','onb2'].forEach(k=>localStorage.setItem(k,'1'))}catch(e){}"

P = [
    dict(id="p01", name="مبتدئ أول مرة يفتح", vp=(390, 844), first=True, steps=["load", "skip", "scroll", "tab:fc", "stock", "tab:mine"]),
    dict(id="p02", name="مضارب يومي", vp=(390, 844), steps=["load", "search:COMI", "search:comi", "tab:fc", "stock", "buy"]),
    dict(id="p03", name="مستثمر طويل المدى على الكمبيوتر", vp=(1280, 800), steps=["load", "view:mkt", "stock", "tab:fc"]),
    dict(id="p04", name="موبايل صغير قديم 320", vp=(320, 640), steps=["load", "tab:fc", "stock", "tab:mine", "tab:more"]),
    dict(id="p05", name="كبير في السن وبيكبّر الخط", vp=(390, 844), store={"zoom": "1.25"}, steps=["load", "tab:fc", "stock"]),
    dict(id="p06", name="بيقرا عربي بس", vp=(390, 844), steps=["load", "tab:fc", "stock", "tab:mine", "tab:more", "view:trust"]),
    dict(id="p07", name="نت ضعيف", vp=(390, 844), slow=450, steps=["load", "tab:fc"]),
    dict(id="p08", name="تابلت", vp=(768, 1024), steps=["load", "tab:fc", "stock", "tab:more"]),
    dict(id="p09", name="شاشة كبيرة", vp=(1920, 1080), steps=["load", "tab:fc", "view:mkt"]),
    dict(id="p10", name="بيستخدم الكيبورد بس", vp=(1280, 800), steps=["load", "keys", "ctrlk:طلعت"]),
    dict(id="p11", name="جهازه على الوضع الفاتح", vp=(390, 844), scheme="light", steps=["load", "tab:fc", "stock"]),
    dict(id="p12", name="بيقفل الحركة في الموبايل", vp=(390, 844), motion="reduce", steps=["load", "tab:fc", "tab:mine"]),
    dict(id="p13", name="محلل محترف عايز الأرقام", vp=(1280, 800), steps=["load", "tab:fc", "view:trust", "view:next", "view:cast"]),
    dict(id="p14", name="مدير مالي بيتابع محفظته", vp=(390, 844), trades=True, steps=["load", "tab:mine", "scroll"]),
    dict(id="p15", name="اللي صفقته خسرانة", vp=(390, 844), trades="loss", steps=["load", "tab:mine", "scroll"]),
    dict(id="p16", name="بيكتب أسماء بغلطات", vp=(390, 844), steps=["load", "search:طلعت مصطفي", "search:ابوقير", "search:cib",
                                                                 "search:التجارى الدولى", "search:فوري", "search:السويدي", "search:حديد عز"]),
    dict(id="p17", name="رجع بعد أسبوع ونت مقطوع", vp=(390, 844), steps=["load", "offline"]),
    dict(id="p18", name="موبايل بالعرض", vp=(844, 390), steps=["load", "tab:fc", "stock"]),
    dict(id="p19", name="آيفون كبير", vp=(430, 932), dpr=3, steps=["load", "tab:fc", "stock", "settings"]),
    dict(id="p20", name="فضولي بيستكشف الفريق", vp=(390, 844), steps=["load", "view:home", "chat", "view:ops"]),
]

CHECK = """()=>{const W=document.documentElement.clientWidth;const sc=document.querySelector('.sheet.on')?'#sheet ':'.view.on ';
 const vis=e=>{const r=e.getBoundingClientRect();return r.width>0&&r.height>0};
 const all=[...document.querySelectorAll(sc+'*')].filter(vis);
 const inScroll=e=>{for(let p=e.parentElement;p;p=p.parentElement){const o=getComputedStyle(p).overflowX;if(o==='auto'||o==='scroll')return true;if(o==='hidden'||o==='clip'){const r=p.getBoundingClientRect();if(r.right<=W+2&&r.left>=-2)return true}}return false};
 const over=all.filter(e=>(e.getBoundingClientRect().right>W+2||e.getBoundingClientRect().left<-2)&&!inScroll(e)).slice(0,6).map(e=>e.tagName+'.'+(e.className||'').toString().slice(0,30));
 const taps=[...document.querySelectorAll(sc+'button,'+sc+'a,'+sc+'input,'+sc+'select')].filter(vis);
 const small=taps.filter(e=>{const r=e.getBoundingClientRect();return r.height<30||r.width<30}).map(e=>(e.innerText||e.getAttribute('aria-label')||e.tagName).trim().slice(0,24));
 const tiny=[];for(const e of all){if(!e.childNodes.length)continue;const t=[...e.childNodes].filter(n=>n.nodeType===3).map(n=>n.textContent).join('').trim();
   if(t.length<2)continue;const fs=parseFloat(getComputedStyle(e).fontSize);if(fs<11.5)tiny.push(t.slice(0,24)+' ('+fs+'px)')}
 const clip=all.filter(e=>{const cs=getComputedStyle(e);return (cs.overflow==='hidden'||cs.textOverflow==='ellipsis')&&e.scrollWidth>e.clientWidth+2&&(e.innerText||'').trim().length>3}).length;
 const root=document.querySelector(sc.trim())||document.body;const txt=root.innerText||'';
 const eng=(txt.match(/\\b[A-Za-z][a-z]{3,}\\b/g)||[]).filter(w=>!/^(Thndr|Yahoo|Gemini|TradingView|Ctrl|GitHub|Express)$/.test(w));
 const boxes=root.querySelectorAll('.glass,.card,.box').length;
 return {overflow:over,small_taps:small.length,small_ex:small.slice(0,6),tiny_text:tiny.length,tiny_ex:tiny.slice(0,5),clipped:clip,
   english:eng.length,english_ex:[...new Set(eng)].slice(0,8),chars:txt.length,boxes:boxes,height:document.documentElement.scrollHeight,
   focus:(document.activeElement&&document.activeElement.tagName)||''}}"""


def shot(pg, pid, i, tag):
    name = f"{pid}_{i:02d}_{re.sub('[^A-Za-z0-9]+', '_', tag)[:20]}.jpg"
    try:
        pg.screenshot(path=os.path.join(OUT, "shots", name), type="jpeg", quality=55)
    except Exception:  # noqa: BLE001
        name = None
    return name


def trades_script(kind):
    loss = kind == "loss"
    return """()=>{const L=fcList(),a=L[0],b=L[1],c=L[L.length-1],t=new Date().toISOString().slice(0,10);
     const rows=[{id:'t1',sym:a.s.replace('.CA',''),buy:+(a.px*%s).toFixed(2),q:300,date:t},
                 {id:'t2',sym:b.s.replace('.CA',''),buy:+(b.px*0.97).toFixed(2),q:500,date:t},
                 {id:'t3',sym:c.s.replace('.CA',''),buy:+(c.px*1.1).toFixed(2),q:200,date:t,sell:c.px,sold:t}];
     store.set('fills',JSON.stringify(rows));return rows.length}""" % ("1.15" if loss else "0.95")


def walk(b, p):
    ctx = b.new_context(viewport={"width": p["vp"][0], "height": p["vp"][1]}, device_scale_factor=p.get("dpr", 2 if p["vp"][0] < 900 else 1),
                        locale="ar-EG", color_scheme=p.get("scheme", "dark"), reduced_motion=p.get("motion", "no-preference"),
                        is_mobile=p["vp"][0] < 900 and p["vp"][0] < p["vp"][1] + 500, has_touch=p["vp"][0] < 900)
    pg = ctx.new_page()
    pg.set_default_timeout(15000)
    errs, bytes_ = [], [0]
    pg.on("pageerror", lambda e: errs.append(str(e)[:200]))
    pg.on("console", lambda m: errs.append("console: " + m.text[:200]) if m.type == "error" else None)

    def on_resp(r):
        try:
            bytes_[0] += int(r.headers.get("content-length") or 0)
        except Exception:  # noqa: BLE001
            pass
    pg.on("response", on_resp)
    init = "" if p.get("first") else SEEN
    for k, v in (p.get("store") or {}).items():
        init += f";try{{localStorage.setItem({json.dumps(k)},{json.dumps(v)})}}catch(e){{}}"
    if init:
        pg.add_init_script(init)
    if p.get("slow"):
        def slow(route, request=None, ms=p["slow"]):   # playwright passes (route, request): ms must not take the request
            time.sleep(ms / 1000)
            route.continue_()
        pg.route("**/*", slow)
    out = {"id": p["id"], "name": p["name"], "vp": list(p["vp"]), "steps": []}
    for i, st in enumerate(p["steps"]):
        rec = {"step": st}
        t = time.time()
        try:
            if st == "load":
                pg.goto(URL, wait_until="domcontentloaded")
                pg.wait_for_function("()=>{const d=document.getElementById('dash');return d&&d.innerText.length>300}", timeout=60000)
                rec["first_content_ms"] = round((time.time() - t) * 1000)
                pg.wait_for_timeout(1500)
                if p.get("trades"):
                    pg.evaluate(trades_script(p["trades"]))
                rec["onboarding_shown"] = pg.evaluate("()=>!!document.querySelector('.sheet.on,.onb,.tour,.intro')")
            elif st == "skip":   # a first-time user who does not want the three-card intro
                b_ = pg.locator("#onskip")
                rec["skip_button"] = bool(b_.count())
                (b_.first.click() if b_.count() else pg.keyboard.press("Escape"))
                pg.wait_for_timeout(500)
                rec["intro_gone"] = pg.evaluate("()=>!document.querySelector('.onb')")
            elif st == "scroll":
                pg.evaluate("()=>window.scrollTo(0,document.body.scrollHeight)")
                pg.wait_for_timeout(600)
            elif st.startswith("tab:"):
                pg.evaluate("()=>{try{closeSheet()}catch(e){}}")
                v = st[4:]
                btn = pg.locator(f"nav button[data-v='{v}'], nav button[data-t='{v}']")
                if btn.count():
                    btn.first.click()
                else:
                    pg.evaluate("v=>go(v)", v)
                pg.wait_for_timeout(1200)
            elif st.startswith("view:"):
                pg.evaluate("()=>{try{closeSheet()}catch(e){}}")
                pg.evaluate("v=>go(v)", st[5:])
                pg.wait_for_timeout(1500)
            elif st == "stock":
                pg.evaluate("()=>{const x=(typeof fcList==='function'&&fcList()[0])||null;openStock(x?x.s:Object.keys(STK.stocks)[0])}")
                pg.wait_for_timeout(1200)
            elif st == "buy":
                pg.locator("#logBuy").first.click()
                pg.wait_for_timeout(800)
                rec["form_inputs"] = pg.evaluate("()=>[...document.querySelectorAll('#sheet input')].map(i=>(i.getAttribute('aria-label')||i.placeholder||i.id)+'='+i.value).slice(0,8)")
            elif st.startswith("search:") or st.startswith("ctrlk:"):
                q = st.split(":", 1)[1]
                pg.evaluate("()=>{try{closeSheet()}catch(e){}}")
                if st.startswith("ctrlk:"):
                    pg.keyboard.press("Control+k")
                else:
                    pg.locator("#srch").click()
                pg.wait_for_selector("#qsi", timeout=5000)
                pg.locator("#qsi").fill(q)
                pg.wait_for_timeout(500)
                rec["results"] = pg.evaluate("()=>[...document.querySelectorAll('#qsr .qr')].slice(0,3).map(b=>b.innerText.replace(/\\s+/g,' ').slice(0,50))")
                rec["n_results"] = pg.evaluate("()=>document.querySelectorAll('#qsr .qr').length")
            elif st == "keys":
                seq = []
                for _ in range(12):
                    pg.keyboard.press("Tab")
                    seq.append(pg.evaluate("""()=>{const e=document.activeElement;if(!e||e===document.body)return 'body';const cs=getComputedStyle(e);
                      return (e.innerText||e.getAttribute('aria-label')||e.tagName).trim().slice(0,18)+(cs.outlineStyle!=='none'||cs.boxShadow!=='none'?' [ring]':' [NO RING]')}"""))
                rec["tab_order"] = seq
            elif st == "settings":
                pg.evaluate("()=>{try{closeSheet()}catch(e){}}")
                pg.locator("#cfg").click()
                pg.wait_for_timeout(900)
            elif st == "chat":
                pg.evaluate("()=>{try{closeSheet()}catch(e){}}")
                pg.locator("#fab").click()
                pg.wait_for_timeout(900)
            elif st == "offline":
                # a real visitor's phone has the page's helper (service worker) ready by the time the network drops
                try:
                    rec["sw_ready"] = bool(pg.evaluate("()=>navigator.serviceWorker?Promise.race([navigator.serviceWorker.ready.then(()=>true),new Promise(r=>setTimeout(()=>r(false),8000))]):false"))
                    pg.wait_for_timeout(1500)
                except Exception:  # noqa: BLE001
                    rec["sw_ready"] = None
                ctx.set_offline(True)
                t2 = time.time()
                pg.reload(wait_until="domcontentloaded")
                try:
                    pg.wait_for_function("()=>{const d=document.getElementById('dash');return d&&d.innerText.length>300}", timeout=20000)
                    rec["offline_content_ms"] = round((time.time() - t2) * 1000)
                except Exception:  # noqa: BLE001
                    rec["offline_content_ms"] = None
                pg.wait_for_timeout(1200)
                try:
                    rec["offline_note"] = bool(pg.evaluate("()=>document.body.innerText.includes('مفيش نت')"))
                except Exception:  # noqa: BLE001
                    rec["offline_note"] = None
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        rec["ms"] = round((time.time() - t) * 1000)
        try:
            rec.update(pg.evaluate(CHECK))
        except Exception as e:  # noqa: BLE001
            rec["check_error"] = str(e)[:120]
        rec["shot"] = shot(pg, p["id"], i, st)
        out["steps"].append(rec)
    out["errors"] = errs[:15]
    out["kb"] = round(bytes_[0] / 1024)
    ctx.close()
    return out


res = {"made": time.strftime("%Y-%m-%d %H:%M"), "personas": []}
with sync_playwright() as pw:
    b = pw.chromium.launch()
    for p in P:
        t = time.time()
        try:
            r = walk(b, p)
        except Exception as e:  # noqa: BLE001
            r = {"id": p["id"], "name": p["name"], "fatal": str(e)[:300]}
        r["secs"] = round(time.time() - t)
        res["personas"].append(r)
        print(json.dumps(r, ensure_ascii=False)[:1500], flush=True)
        with open(os.path.join(OUT, "personas.json"), "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    b.close()
srv.shutdown()
print("done", flush=True)
