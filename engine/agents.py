"""Three agents arranged as an executive pyramid. Only the top one can say "ادخل".

    Level 3  Executive (المدير التنفيذي)  market gate, vetoes, risk and capital -> final decision
    Level 2  Analyst   (المحلل)           evidence + pattern knowledge base -> ranked setups and entry points
    Level 1  Scout     (الكشاف)           every stock, every indicator and pattern, the market as a whole
"""
import math
from collections import Counter
import numpy as np
import pandas as pd
from . import strategy
from .features import NAMES, BULLISH, BEARISH, compute
from .chart import BEAR as CHART_BEAR

MAX_POS = 2
GATE_BREADTH = 35.0   # % of stocks above their 50-day average
MAX_RISK_PCT = 8.0
MIN_RR = 1.5


def _r(x, k=3):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), k)


def _trade_levels(entry, atr):
    """Same exit model as the backtest: stop 1.5 ATR, target min(2.5 ATR, 10%), hold up to 10 sessions."""
    stop = entry - 1.5 * atr
    t1 = entry + min(2.5 * atr, 0.10 * entry)
    risk, gain = (entry - stop) / entry * 100, (t1 - entry) / entry * 100
    return stop, t1, risk, gain


class Scout:
    """Level 1 — scans the whole market."""

    def run(self, dfs, liquid=None):
        stocks, errors = {}, []
        closes, above50, above200 = {}, {}, {}
        for sym, df in dfs.items():
            try:
                d, flags, pending, hits = compute(df)
            except Exception as e:
                errors.append(f"{sym}: {e!r}"[:120])
                continue
            i = len(d) - 1
            last, prev = d.iloc[-1], d.iloc[-2]
            stocks[sym] = {
                "d": d, "last": last, "prev": prev, "pending": pending, "hits": hits,
                "active": [k for k in BULLISH if flags[k][i]],
                "bear_recent": [k for k in BEARISH if flags[k][max(0, i - 2): i + 1].any()],
                "close": float(last["close"]), "atr": float(last["atr"]) if pd.notna(last["atr"]) else None,
                "value": float(last["value_avg20"]) if pd.notna(last["value_avg20"]) else 0.0,
                "change_pct": float((last["close"] / prev["close"] - 1) * 100),
            }
            closes[sym] = d["close"]
            if pd.notna(last["sma50"]):
                above50[sym] = bool(last["close"] > last["sma50"])
            if pd.notna(last["sma200"]):
                above200[sym] = bool(last["close"] > last["sma200"])
        if liquid is None:  # no list from the daily research: keep the 70% most traded
            vals = pd.Series({s: v["value"] for s, v in stocks.items()})
            liquid = set(vals[vals.rank(pct=True) >= 0.3].index)
        cl = pd.DataFrame(closes).sort_index()
        ew = pd.DataFrame({"close": 1000.0 * (1 + (cl / cl.shift(1) - 1).mean(axis=1, skipna=True).fillna(0)).cumprod()})
        regime = strategy.market_regime(ew)
        for sym, s in stocks.items():
            s["liquid"] = sym in liquid
            s["tech"] = strategy.score_row(sym, s["last"], s["prev"], strategy._rel_strength(s["d"]["close"], ew), regime)
        b50 = round(100 * np.mean(list(above50.values())), 1) if above50 else None
        b200 = round(100 * np.mean(list(above200.values())), 1) if above200 else None
        adv = sum(1 for s in stocks.values() if s["change_pct"] > 0)
        dec = sum(1 for s in stocks.values() if s["change_pct"] < 0)
        today = Counter(k for s in stocks.values() for k in s["active"])
        bear_today = Counter(k for s in stocks.values() for k in s["bear_recent"])
        market = {"stocks_scanned": len(stocks), "liquid": sum(1 for s in stocks.values() if s["liquid"]),
                  "regime": regime, "breadth50": b50, "breadth200": b200, "advancers": adv, "decliners": dec,
                  "index_change_pct": _r((ew["close"].iloc[-1] / ew["close"].iloc[-2] - 1) * 100, 2) if len(ew) > 1 else None}
        rg = {"bull": "صاعد", "bear": "هابط", "neutral": "محايد"}.get(regime, "غير معروف")
        summary = (f"فحصت {len(stocks)} سهم ({market['liquid']} سيولتهم كويسة). الاتجاه العام {rg}، "
                   f"و{b50 if b50 is not None else '-'}% من الأسهم فوق متوسط 50 يوم. صاعد {adv} / هابط {dec}.")
        return {"stocks": stocks, "market": market, "errors": errors, "summary_ar": summary,
                "patterns_today": [{"name": k, "ar": NAMES[k][0], "count": c} for k, c in today.most_common(12)],
                "bearish_today": [{"name": k, "ar": NAMES[k][0], "count": c} for k, c in bear_today.most_common(6)]}


class Analyst:
    """Level 2 — weighs each stock's evidence with what actually worked on EGX history."""

    def __init__(self, kb=None):
        pats = {p["name"]: p for p in (kb or {}).get("patterns", [])}
        self.pats = pats
        good = {n: p for n, p in pats.items() if p["direction"] > 0 and p.get("validated")}
        self.basis = "validated"
        if not good:
            good = {n: p for n, p in pats.items() if p["direction"] > 0 and p.get("is_selected")}
            self.basis = "in_sample_only" if good else ("none" if not pats else "no_edge")
        self.good = good

    def _edge(self, k):
        p = self.good.get(k)
        return (p["full"].get("edge_pct") or 0.0) if p else 0.0

    def run(self, scout):
        setups, pending = [], []
        for sym, s in scout["stocks"].items():
            if not s["liquid"] or not s["atr"] or s["close"] <= 0:
                continue
            tech = s["tech"].score if s["tech"] else 0.0
            use = [k for k in s["active"] if k in self.good]
            if self.basis == "none" and tech >= 60:  # no knowledge base yet: fall back to the technical score
                use = s["active"][:]
            if use:
                edges = sorted((self._edge(k) for k in use), reverse=True)
                exp_edge = edges[0] + 0.25 * sum(edges[1:])
                best = max(use, key=self._edge)
                entry = s["close"]
                stop, t1, risk, gain = _trade_levels(entry, s["atr"])
                t2 = max((h["target"] for k, h in s["hits"].items() if k in use and h.get("target")), default=None)
                bp = self.good.get(best, {})
                setups.append({
                    "symbol": sym, "entry": _r(entry), "entry_max": _r(entry * 1.015), "stop": _r(stop),
                    "target": _r(t1), "target2": _r(t2) if t2 and t2 > t1 else None,
                    "risk_pct": _r(risk, 2), "gain_pct": _r(gain, 2), "rr": _r(gain / risk, 2),
                    "patterns": use, "patterns_ar": [NAMES[k][0] for k in use],
                    "expected_edge": _r(exp_edge), "best_pattern": NAMES[best][0],
                    "hist_win_rate": bp.get("oos", {}).get("win_rate_pct"), "hist_trades": bp.get("full", {}).get("n"),
                    "score": _r(tech, 1), "bear_recent_ar": [NAMES[k][0] for k in s["bear_recent"]]})
            for p in s["pending"]:
                k = p["pattern"]
                trig = p["trigger"]
                stop, t1, risk, gain = _trade_levels(trig, s["atr"])
                kp = self.pats.get(k, {})
                pending.append({
                    "symbol": sym, "pattern": k, "pattern_ar": NAMES[k][0], "trigger": _r(trig),
                    "distance_pct": _r((trig / s["close"] - 1) * 100, 2), "stop": _r(stop), "target": _r(t1),
                    "target2": _r(p["target"]) if p.get("target") and p["target"] > t1 else None,
                    "validated": k in self.good, "hist_edge": kp.get("full", {}).get("edge_pct"),
                    "hist_win_rate": kp.get("oos", {}).get("win_rate_pct")})
        setups.sort(key=lambda x: (x["expected_edge"] or 0, x["score"] or 0), reverse=True)
        found = len(pending)
        # keep it actionable: proven patterns within 6%, unproven ones only when the trigger is within 3%
        pending = [p for p in pending if p["distance_pct"] is not None and 0 < p["distance_pct"] <= (6 if p["validated"] else 3)]
        pending.sort(key=lambda x: (not x["validated"], x["distance_pct"]))
        basis_ar = {"validated": "أنماط اتأكدت على فترة ما اتدربتش عليها",
                    "in_sample_only": "أنماط نجحت في الجزء الأول من التاريخ بس (غير مؤكدة)",
                    "no_edge": "مفيش نمط اتأكد إنه أحسن من السوق",
                    "none": "قاعدة المعرفة لسه ما اتبنتش (درجة فنية فقط)"}[self.basis]
        summary = (f"لقيت {len(setups)} فرصة اكتملت اليوم و{len(pending)} نقطة دخول قريبة (من {found} نموذج لسه بيتكوّن). "
                   f"الاعتماد على: {basis_ar} ({len(self.good)} نمط).")
        return {"setups": setups[:15], "pending": pending[:15], "basis": self.basis, "good_patterns": len(self.good),
                "summary_ar": summary}


class Executive:
    """Level 3 — final decision: market gate, vetoes, risk, capital."""

    RULES = ["لا دخول جديد لو الاتجاه العام هابط وأقل من 35% من الأسهم فوق متوسط 50",
             "رفض أي سهم ظهر عليه نموذج سلبي آخر 3 جلسات",
             "وقف الخسارة لا يزيد عن 8% من سعر الدخول",
             "العائد المتوقع ضعف المخاطرة تقريبًا (1.5 على الأقل)",
             "أقصى صفقتين في نفس الوقت، ورأس المال مقسوم عليهم",
             "متدخلش لو السهم فتح فوق حد الدخول بأكتر من 1.5%",
             "اخرج عند الهدف أو الوقف أو بعد 10 جلسات"]

    def __init__(self, kb=None):
        pats = (kb or {}).get("patterns", [])
        # veto with the same bearish patterns the backtest used (selected on in-sample data);
        # without a knowledge base yet, fall back to the bearish chart patterns
        self.bear_ok = ({p["name"] for p in pats if p["direction"] < 0 and p.get("is_selected")} if pats
                        else set(CHART_BEAR))

    def run(self, analyst, scout, capital, system_validated):
        m = scout["market"]
        gate = bool(m["regime"] == "bear" and (m["breadth50"] if m["breadth50"] is not None else 100) < GATE_BREADTH)
        decisions, eligible = [], []
        for s in analyst["setups"]:
            st = scout["stocks"][s["symbol"]]
            vetoes = [k for k in st["bear_recent"] if k in self.bear_ok]
            if gate:
                action, why = "راقب", "السوق هابط واتساعه ضعيف، مفيش دخول جديد"
            elif vetoes:
                action, why = "رفض", "ظهر نموذج سلبي مؤخرًا: " + "، ".join(NAMES[k][0] for k in vetoes)
            elif s["risk_pct"] > MAX_RISK_PCT:
                action, why = "رفض", f"وقف الخسارة بعيد ({s['risk_pct']}%)"
            elif s["rr"] < MIN_RR:
                action, why = "رفض", f"العائد/المخاطرة ضعيف ({s['rr']})"
            else:
                action, why = "مؤهل", ""
                eligible.append(s)
            decisions.append(dict(s, action=action, reason=why))
        # sizing for the default capital (the app re-sizes for the user's own capital with the same rule)
        left, chosen = capital, 0
        slots = max(1, min(MAX_POS, len(eligible)))
        for dsn in decisions:
            if dsn["action"] != "مؤهل":
                continue
            n = math.floor(min(capital / slots, left) / dsn["entry"]) if chosen < MAX_POS else 0
            if n >= 1:
                dsn.update(action="ادخل", shares=n, cost=round(n * dsn["entry"], 2))
                left -= n * dsn["entry"]
                chosen += 1
            else:
                dsn.update(action="راقب", reason="رأس المال لا يكفي" if chosen < MAX_POS else "تم استخدام الحد الأقصى (صفقتين)")
        mode = "live" if system_validated else "trial"
        n_in = sum(1 for d in decisions if d["action"] == "ادخل")
        if gate:
            summary = "القرار: انتظار. السوق هابط واتساعه ضعيف، فمفيش صفقات جديدة النهارده."
        elif n_in:
            summary = f"القرار: {n_in} صفقة مناسبة لرأس المال ({capital:g} جنيه)."
        elif eligible:
            summary = "فيه فرص مؤهلة لكن رأس المال الحالي مش كفاية لسهم واحد منها."
        else:
            summary = "القرار: انتظار. مفيش فرصة عدّت كل الشروط النهارده."
        if mode == "trial":
            summary += " (وضع تجريبي: النظام لسه ما أثبتش تفوقه على اختيار عشوائي.)"
        return {"mode": mode, "gate_closed": gate, "decisions": decisions, "eligible": eligible[:6],
                "rules": self.RULES, "summary_ar": summary}
