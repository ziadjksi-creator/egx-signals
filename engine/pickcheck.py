"""2.92.0 مراجعة نادر: the second job of the team, beside its usual one (زياد, 29 Dec 2026: «ادرس اختيار فيلدي ومقارناتي وشوف طلعوا صح ولا لأ»).

After every run it looks at the picks of فيلدي and مقارناتي in two ways:
  - the picks themselves: which came right, which came wrong, and which are too young to say. A pick is judged when the 5 sessions it was
    forecast for are over: right = it made money after costs and beat the market, wrong = it lost, half = it made money but the market made more.
    Each is also set beside what past picks showed at the same age (myfield_lab `age`), so a young red one is not called a failure.
  - the arithmetic: ten things that must be true whatever the market does. One that is not true is a fault of the program, and is named.
It reads and says. It never changes a pick, a sale or a rule. Claude reads this file every morning before 6, repairs what is broken and leaves his
own words in docs/pickcheck_review.json, which the page shows beside it."""
import numpy as np

from . import calendar_egx, duo, think

HORIZON = 5            # sessions the forecast speaks about
FEW = 20               # fewer judged picks than this is too early to speak of the method


def _usual(age, held):
    net = ((age or {}).get("sealed") or (age or {}).get("seen") or {}).get("net") or []
    return net[held] if held is not None and 0 <= held < len(net) else None


def grade(f):
    if f.get("act") not in ("hold", "sell", "done") or f.get("net") is None:
        return None
    if f["act"] != "done" and f["held"] + 1 < HORIZON:
        return "young"
    return "right" if f["net"] > 0 and f["net"] > f["mk"] else "half" if f["net"] > 0 else "wrong"


def trades(mf, dst):
    """Every pick once: فيلدي's two and the page's own two are mostly the same trade of the same night."""
    out = {}
    for d in (mf or {}).get("days") or []:
        for role in ("main", "backup"):
            p = d.get(role) or {}
            if p.get("s"):
                out[(d["date"], p["s"])] = {"d": d["date"], "s": p["s"], "in": ["فيلدي"], "f": p.get("f") or {}}
    for b in (dst or {}).get("book") or []:
        x = out.setdefault((b["d"], b["s"]), {"d": b["d"], "s": b["s"], "in": [], "f": b.get("f") or {}})
        x["in"].append("مقارناتي")
        x["f2"] = b.get("f") or {}
    return [out[k] for k in sorted(out)]


def _every(mf, dst):
    """The page's own book, and the picks only فيلدي has (a stock the page already holds is not bought there again)."""
    B = list((dst or {}).get("book") or [])
    have = {(b["d"], b["s"]) for b in B}
    for d in (mf or {}).get("days") or []:
        for role in ("main", "backup"):
            p = d.get(role) or {}
            if p.get("s") and (d["date"], p["s"]) not in have:
                B.append({"d": d["date"], "s": p["s"], "pc": p.get("pc"), "f": p.get("f")})
    return B


def picks(T, age):
    """What the picks did, and against what past picks of the same age did."""
    R = [dict({k: t[k] for k in ("d", "s", "in")}, g=grade(t["f"]), act=t["f"].get("act"), net=t["f"].get("net"), mk=t["f"].get("mk"), held=t["f"].get("held"),
              usual=_usual(age, t["f"].get("held")) if t["f"].get("act") != "done" else None) for t in T]
    J, Y = [r for r in R if r["g"] in ("right", "half", "wrong")], [r for r in R if r["g"] == "young"]
    A = [r for r in R if r["act"] in ("hold", "sell") and r["usual"] is not None]
    out = {"judged": len(J), "right": sum(r["g"] == "right" for r in J), "half": sum(r["g"] == "half" for r in J), "wrong": sum(r["g"] == "wrong" for r in J),
           "young": len(Y), "names": len({r["s"] for r in J}), "net": round(float(np.mean([r["net"] for r in J])), 2) if J else None,
           "mk": round(float(np.mean([r["mk"] for r in J])), 2) if J else None,
           "open": len(A), "open_net": round(float(np.mean([r["net"] for r in A])), 2) if A else None,
           "open_usual": round(float(np.mean([r["usual"] for r in A])), 2) if A else None}
    return out, [r for r in R if r["g"]][::-1][:24]


def checks(mf, dst, fst, frames, day, told):
    """Things that must be true. Each: what it is, how many were looked at, and the ones that are not so."""
    T, C = trades(mf, dst), []

    def add(k, t, n, bad):
        C.append({"k": k, "t": t, "n": int(n), "bad": [str(b)[:90] for b in bad][:6]})
    tk = lambda s: str(s).replace(".CA", "")
    cal = calendar_egx.Calendar()
    held = [t for t in T if t["f"].get("in")]
    # 1 the entry price is the average of the session after the night, and 2 the result follows from it after costs
    bad, bad2, n = [], [], 0
    for t in held:
        F, f = frames.get(t["s"]), t["f"]
        if F is None or not len(F):
            continue
        n += 1
        x = F[F.index.strftime("%Y-%m-%d") == f["din"]]
        a = float((x["high"].iloc[0] + x["low"].iloc[0] + x["close"].iloc[0]) / 3) if len(x) else None
        if a is None or abs(a / f["in"] - 1) > 0.005:
            bad.append(f"{tk(t['s'])} {t['d']}: مكتوب {f['in']}" + (f" والمتوسط {a:.3f}" if a else " ومفيش جلسة"))
        if abs((f["out"] / f["in"] - 1) * 100 - f["cost"] - f["net"]) > 0.12:
            bad2.append(f"{tk(t['s'])} {t['d']}: {f['net']:+.1f}%")
    add("price", "سعر الشراء هو متوسط الجلسة اللي بعد الاختيار", n, bad)
    add("net", "النسبة طالعة من سعر الشراء والبيع بعد العمولة", n, bad2)
    # 3 the same trade says the same thing on both pages
    both = [t for t in T if t.get("f2") and t["f"]]
    add("same", "نفس الصفقة مكتوبة زي بعض في فيلدي ومقارناتي", len(both),
        [f"{tk(t['s'])} {t['d']}" for t in both if t["d"] >= think.LONG_FROM and (t["f"].get("act") != t["f2"].get("act") or abs((t["f"].get("net") or 0) - (t["f2"].get("net") or 0)) > 0.05)])
    # 4 a sale is by the rule: after 5 sessions, out of the better half
    B = [b for b in _every(mf, dst) if (b.get("f") or {}).get("act") in ("hold", "sell", "done")]
    bad = []
    for b in B:
        f = b["f"]
        nights = sorted(x for x in b.get("pc") or {} if x >= f["din"] and (f["act"] != "done" or x < f["dout"]))
        low = [x for i, x in enumerate(nights) if i + 1 >= think.HMIN and b["pc"][x] < think.OUT]
        if (f["act"] == "hold" and low) or (f["act"] != "hold" and f.get("why") == "rank" and not low):
            bad.append(f"{tk(b['s'])} {b['d']}")
    add("rule", "كل بيع وإمساك ماشي على القاعدة", len(B), bad)
    # 5 the night's answer is the one that was told
    now = tell(mf, dst, day)
    old = (told or {}).get(day)
    add("told", "قرار الليلة ما اتغيرش بعد ما اتقال", 1 if old else 0, [f"{k}: كان {'، '.join(map(tk, old[k])) or 'مفيش'} وبقى {'، '.join(map(tk, now[k])) or 'مفيش'}" for k in now if old and old.get(k) != now[k]])
    # 6 both pages speak of the last finished session, and 7 the page's two are the first two of the forecast (a stock locked at its limit is passed over)
    add("fresh", "فيلدي ومقارناتي على آخر جلسة خلصت", 2, [f"{n_}: {((x or {}).get('today') or {}).get('date')}" for n_, x in (("فيلدي", mf), ("مقارناتي", dst)) if ((x or {}).get("today") or {}).get("date") != day])
    P = sorted(((fst or {}).get("tonight") or {}).get("preds") or [], key=lambda x: x.get("rank") or 9999)
    if P and ((fst or {}).get("tonight") or {}).get("date") == day:
        lock = {x["s"] for x in P if x.get("lock") == "up"} | duo._locked(frames, [x["s"] for x in P[:60]])
        top, two = [x["s"] for x in P if x["s"] in frames and x["s"] not in lock][:2], [c["s"] for c in ((dst or {}).get("today") or {}).get("two") or []]
        add("first", "السهمين هما أول اتنين في التوقع", 2, [] if two == top else [f"{' و'.join(map(tk, two))} والتوقع بيقول {' و'.join(map(tk, top))}"])
    # 8 bought and sold on real sessions, 9 sold trades keep their number
    D = [(t, k) for t in held for k in ("din", "dout") if t["f"].get(k)]
    add("days", "كل شراء وبيع في يوم تداول", len(D), [f"{tk(t['s'])} {t['f'][k]}" for t, k in D if not cal.is_trading_day(t["f"][k])])
    fin = (told or {}).get("done") or {}
    dn = {f"{t['d']}|{t['s']}": t["f"]["net"] for t in T if t["f"].get("act") == "done"}
    add("final", "الصفقة اللي خلصت رقمها ثابت", len(dn), [f"{tk(k.split('|')[1])}: كان {fin[k]:+.1f}% وبقى {v:+.1f}%" for k, v in dn.items() if k in fin and abs(fin[k] - v) > 0.3])
    # 10 the totals on the page are the sums of their rows
    r, bad = ((mf or {}).get("record") or {}).get("fair") or {}, []
    for role in ("main", "backup"):
        F = [(d.get(role) or {}).get("f") or {} for d in (mf or {}).get("days") or []]
        x = [f["net"] for f in F if f.get("act") == "done"]
        if x and (len(x) != (r.get(role) or {}).get("done") or abs(float(np.mean(x)) - r[role]["done_net"]) > 0.02):
            bad.append("الأساسي" if role == "main" else "الاحتياطي")
    add("sums", "المجاميع هي جمع الصفقات اللي تحتها", 2, bad)
    return C


def tell(mf, dst, day):
    """What the night said: the two of each page and what is to be sold."""
    t, m = (dst or {}).get("today") or {}, (mf or {}).get("today") or {}
    return {"فيلدي": [(m.get(r) or {}).get("s") for r in ("main", "backup") if m.get(r)] if m.get("date") == day else [],
            "مقارناتي": [c["s"] for c in t.get("two") or []] if t.get("date") == day else [],
            "البيع": sorted({b["s"] for b in _every(mf, dst) if (b.get("f") or {}).get("act") == "sell"})}


def notes(P, rows, on):
    """What a person should keep in mind while reading the numbers. Said only when it is so."""
    out = []
    if P["judged"] < FEW:
        out.append(f"اتحكم على {P['judged']} اختيار بس، ولسه بدري على حكم على الطريقة نفسها (محتاجين {FEW} على الأقل).")
    if P["judged"] >= 5 and P["names"] < P["judged"] * 0.8:
        out.append(f"الـ{P['judged']} دول {P['names']} أسهم بس، لأن السهم الواحد بيتكرر، فالنتيجة أضعف من شكلها.")
    if P["open"] >= 5 and P["open_net"] is not None and P["open_net"] < P["open_usual"] - 1:
        out.append(f"المفتوح متوسطه {P['open_net']:+.1f}%، وأقل من العادي لنفس العمر ({P['open_usual']:+.1f}%).")
    if on is False:
        out.append("السوق تحت متوسطه، فالاختيارات للمتابعة بس.")
    return out


def update(st, day, mf, dst, fst, frames, lab, at=None):
    """Once a run. told: what each night said when it became final (forecast.settled), kept for the last nights."""
    st = st or {}
    told = st.get("told") or {}
    P, rows = picks(trades(mf, dst), (lab or {}).get("age"))
    C = checks(mf, dst, fst, frames, day, told)
    t = (fst or {}).get("tonight") or {}
    if day not in told and t.get("date") == day and t.get("at") and (t["at"][:10] > day or int(t["at"][11:13]) >= 15):
        told[day] = tell(mf, dst, day)
    done = told.pop("done", None) or {}
    for x in trades(mf, dst):
        if x["f"].get("act") == "done":
            done.setdefault(f"{x['d']}|{x['s']}", x["f"]["net"])
    keep = sorted(told)[-10:]
    return {"date": day, "at": at, "picks": P, "rows": rows, "checks": C, "ok": sum(c["n"] > 0 and not c["bad"] for c in C), "bad": sum(bool(c["bad"]) for c in C),
            "notes": notes(P, rows, ((dst or {}).get("today") or {}).get("on")), "told": dict({k: told[k] for k in keep}, done=dict(list(done.items())[-80:]))}
