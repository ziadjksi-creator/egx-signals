"""2.39.0: each team member's own mind. Not a script that prints the same sentence: every night each member looks
at his own numbers, forms a belief with its uncertainty (a Beta posterior), says out loud what he expects next as a
number, and later grades himself against what really happened. His misses move his next guess (a learned bias),
and two of them act on what they believe:

- Shady picks what to study next by Thompson sampling over the indicator families (the one his posterior draws
  highest), so he keeps trying uncertain families instead of repeating the safe one.
- Shadia raises her own bar when the paper trades of the ideas she cleared lose as a group.

Everything here is computed from the record; nothing is written by a language model."""
import datetime as dt
import math
import random

from . import shadia

K_RESOLVE = {"شادي": 5, "شاديه": 5, "نادر": 3, "رشيد": 5, "يوسف": 5}
RECENT = 30          # outcomes the posterior looks at: a mind should weigh what it saw lately
HISTORY_MAX = 40
BIAS_RATE = 0.3      # how fast a member corrects himself after a miss (exponential average of actual - said)
RIGHT_TOL = 0.2      # a guess within 20 points of what happened counts as right


def _beta(succ, n, a=1.0, b=1.0):
    al, be = a + succ, b + (n - succ)
    mean = al / (al + be)
    sd = math.sqrt(al * be / ((al + be) ** 2 * (al + be + 1)))
    return mean, sd


# ---------- each member's outcome stream: (successes, trials) so far, and the recent 0/1 list ----------
def _checked(st, who=None):
    out = []
    for p in st.get("pipeline", []):
        if p.get("status") == "جديدة" or not p.get("check"):
            continue
        if who and p.get("found_by") != who:
            continue
        out.append((p.get("checked_at") or p.get("date") or "", p["key"], 1 if shadia.cleared(p) else 0))
    return [(k, o) for _, k, o in sorted(out)]


def _nader(st):
    out = []
    for p in st.get("pipeline", []):
        d = p.get("devil") or {}
        if d.get("ok") is not False:
            continue
        L = p.get("live") or {}
        if p.get("status") in ("مش ثابتة", "اتسحبت"):
            out.append((p.get("checked_at") or p.get("date") or "", p["key"], 1))
        elif L.get("n", 0) >= 8:
            out.append((p.get("checked_at") or p.get("date") or "", p["key"], 1 if L["avg"] <= 0 else 0))
    return [(k, o) for _, k, o in sorted(out)]


def _yousef(st):
    led = (st.get("inventor") or {}).get("ledger") or []
    return [(str(x.get("id")), 1 if any(w in str(x.get("fate")) for w in ("عدّت", "اتقبلت", "ثابتة")) else 0)
            for x in led if x.get("seeded") and x.get("fate") and x.get("fate") != "في البحث"]


def _shadia(st, positions):
    cl = sorted((q for q in positions or [] if q.get("status") in ("win", "loss") and q.get("ret") is not None),
                key=lambda q: (q.get("exit_date") or "", q.get("id") or ""))
    return [(str(q.get("id")), 1 if float(q["ret"]) > 0 else 0) for q in cl]


STREAMS = {
    "شادي": ("الأفكار الجاية اللي هبعتها، كام في المية منها هيعدّي فحص شاديه", lambda st, pos: _checked(st, "شادي")),
    "شاديه": ("الصفقات الورقية الجاية للأفكار اللي عدّت عندي، كام في المية منها هتكسب", lambda st, pos: _shadia(st, pos)),
    "نادر": ("الأفكار اللي لقيت فيها ثغرة، كام في المية منها هتقع في الآخر", lambda st, pos: _nader(st)),
    "رشيد": ("الأفكار اللي في الطابور، كام في المية منها هتعدّي الفحص", lambda st, pos: _checked(st)),
    "يوسف": ("اختراعاتي اللي دخلت البحث، كام في المية منها هيعدّي", lambda st, pos: _yousef(st)),
}


def _store(st):
    return st.setdefault("minds", {})


def think(st, today, now_iso, positions=None, act=None):
    """One night of thinking for every member: grade the guess that came due, learn from it, make the next one."""
    M = _store(st)
    out = {"graded": 0, "new": 0}
    for who, (claim, fn) in STREAMS.items():
        try:
            rows = list(fn(st, positions))
        except Exception:  # noqa: BLE001 - one member's bad record never stops the others
            continue
        m = M.setdefault(who, {"history": [], "bias": 0.0})
        seq = [o for _, o in rows]
        n, s = len(seq), sum(seq)
        op = m.get("open")
        k = K_RESOLVE.get(who, 5)
        seen = set((op or {}).get("seen_ids") or [])
        new = [o for i, o in rows if i not in seen] if op else []
        if op and len(new) >= k:
            a = sum(new) / len(new)
            p = op["p"]
            brier = p * p - 2 * p * a + a
            right = abs(p - a) <= RIGHT_TOL
            m["bias"] = round((1 - BIAS_RATE) * float(m.get("bias", 0.0)) + BIAS_RATE * (a - p), 4)
            note = ("كان تقديري مظبوط" if right else
                    ("كنت متفائل زيادة، فهقلل توقعي الجاي" if a < p else "كنت متشائم زيادة، فهرفع توقعي الجاي"))
            m["history"] = (m["history"] + [{"date": today, "said": round(p * 100), "got": round(a * 100), "n": len(new),
                                             "right": right, "brier": round(brier, 3), "note": note}])[-HISTORY_MAX:]
            m.pop("open", None)
            out["graded"] += 1
            if act:
                act("mind", f"{who} راجع نفسه: قال {round(p * 100)}% وطلع {round(a * 100)}%. {note}", 6, "board")
        if "open" not in m:
            recent = seq[-RECENT:]
            mean, sd = _beta(sum(recent), len(recent))
            p = min(0.97, max(0.03, mean + float(m.get("bias", 0.0))))
            m["open"] = {"date": today, "claim": claim, "p": round(p, 3), "sd": round(sd, 3), "n0": n, "k": k,
                         "seen": len(recent), "seen_ids": [i for i, _ in rows]}
        else:
            m["open"]["new"] = len(new)
            out["new"] += 1
        m["so_far"] = {"n": n, "s": s}
    shady_focus(st, today)
    shadia_bar(st, positions, today, now_iso)
    st["minds_at"] = now_iso
    return out


# ---------- Shady: what to study next, by Thompson sampling over the indicator families ----------
def _families(st):
    from . import team
    rows = []
    for b in team.beliefs_by_feat(st).values():
        succ = b["stable"] + 2 * b["live_good"]
        fail = b["killed"] + 2 * b["live_bad"]
        rows.append((b["f"], b["ar"], succ, fail))
    return rows


def shady_focus(st, today):
    rows = _families(st)
    if not rows:
        return None
    rng = random.Random(f"{today}:shady")
    draws = []
    for f, ar, succ, fail in rows:
        mean, sd = _beta(succ, succ + fail)
        draws.append({"f": f, "ar": ar, "draw": rng.betavariate(1 + succ, 1 + fail), "mean": mean, "sd": sd, "n": succ + fail})
    pick = max(draws, key=lambda x: x["draw"])
    doubt = max((x for x in draws if x["n"] >= 2), key=lambda x: x["sd"], default=None)
    best = max(draws, key=lambda x: x["mean"])
    m = _store(st).setdefault("شادي", {"history": [], "bias": 0.0})
    m["focus"] = {"date": today, "f": pick["f"], "ar": pick["ar"], "mean": round(pick["mean"] * 100), "n": pick["n"],
                  "why": ("سحبت من توقعاتي لكل عائلة مؤشرات رقم عشوائي على قد ثقتي فيها، والعائلة دي طلعت الأعلى الليلة: "
                          "كده بجرب اللي واعد واللي لسه مش متأكد منه، مش بكرر الآمن بس")}
    m["sure"] = {"ar": best["ar"], "mean": round(best["mean"] * 100), "n": best["n"]}
    if doubt:
        m["doubt"] = {"ar": doubt["ar"], "mean": round(doubt["mean"] * 100), "sd": round(doubt["sd"] * 100), "n": doubt["n"]}
    q = f"أفكار جديدة مبنية على «{pick['ar']}» في سياقات مختلفة"
    cur = st.setdefault("curiosity", [])
    if not any(x.get("q") == q for x in cur) and not any(x.get("topic") == q for x in st.get("library", [])[-60:]):
        cur.insert(0, {"q": q, "why": f"عقله اختارها الليلة (توقعه إنها تعدّي {round(pick['mean'] * 100)}%)", "from": "عقل شادي"})
    return pick


# ---------- Shadia: the whole forward book losing is evidence against her bar ----------
SHADIA_MIN_CLOSED = 12


def shadia_bar(st, positions, today, now_iso):
    from . import team
    rets = [float(q["ret"]) for q in positions or [] if q.get("status") in ("win", "loss") and q.get("ret") is not None]
    if len(rets) < SHADIA_MIN_CLOSED:
        return None
    avg = sum(rets) / len(rets)
    t = team._t(rets)
    m = _store(st).setdefault("شاديه", {"history": [], "bias": 0.0})
    m["book"] = {"n": len(rets), "avg": round(avg, 2), "t": round(t, 2) if t is not None else None,
                 "win": round(100 * sum(r > 0 for r in rets) / len(rets))}
    if avg < 0 and t is not None and t <= -1.0:
        b = team.cfg(st, "bar_bonus")
        top = team.SETTINGS["bar_bonus"][2]
        if b < top and not team._recent_change(st, "bar_bonus", today):
            team.set_cfg(st, "bar_bonus", min(top, b + team.SETTINGS["bar_bonus"][3]), team.SHADIA,
                         f"الصفقات الورقية لكل الأفكار اللي عدّت عندي: {len(rets)} صفقة بمتوسط {avg:+.2f}% (t={t:.1f}). "
                         "التاريخ بيقول نعم والواقع بيقول لأ، فهشدد عتبتي خطوة", today, now_iso)
            m["acted"] = {"date": today, "what": "شددت عتبة الفحص خطوة", "why": f"{len(rets)} صفقة ورقية بمتوسط {avg:+.2f}%"}
    return m["book"]


# ---------- what the app shows ----------
def view(st):
    out = {}
    for who, m in (st.get("minds") or {}).items():
        h = m.get("history") or []
        rec = {"n": len(h), "right": sum(1 for x in h if x["right"]),
               "brier": round(sum(x["brier"] for x in h) / len(h), 3) if h else None}
        op = m.get("open") or {}
        v = {"record": rec, "bias": round(100 * float(m.get("bias", 0.0))), "last": h[-1] if h else None}
        if op:
            left = max(0, op["k"] - int(op.get("new", 0)))
            v["thinking"] = {"claim": op["claim"], "p": round(op["p"] * 100), "sd": round(op["sd"] * 100),
                             "since": op["date"], "left": left, "seen": op.get("seen", 0)}
        for k in ("focus", "sure", "doubt", "book", "acted"):
            if m.get(k):
                v[k] = m[k]
        out[who] = v
    return out


def age_days(since, today):
    try:
        return (dt.date.fromisoformat(today) - dt.date.fromisoformat(since)).days
    except (TypeError, ValueError):
        return None
