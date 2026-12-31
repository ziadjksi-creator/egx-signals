"""Three agents arranged as an executive pyramid. Only the top one can say "ادخل".

    Level 3  Executive (المدير التنفيذي)  market gate, vetoes, risk and capital -> final decision
    Level 2  Analyst   (المحلل)           evidence + pattern knowledge base -> ranked setups and entry points
    Level 1  Scout     (الكشاف)           every stock, every indicator and pattern, the market as a whole
"""
import re
import math
from collections import Counter
import numpy as np
import pandas as pd
from . import costs, money, strategy
from .features import NAMES, BULLISH, BEARISH, compute
from .chart import BEAR as CHART_BEAR

MAX_POS = 2
GATE_BREADTH = 35.0   # % of stocks above their 50-day average
GATE_AR_WEAK = "السوق هابط واتساعه ضعيف"
GATE_AR_200 = "مؤشر السوق تحت متوسط 200 يوم"
MAX_RISK_PCT = 8.0
MIN_RR = 1.5


def restate_breadth(summary, adv, dec):
    """2.99.3: run.py recounts up/down on the raw quotes (the numbers the page and Thndr show) after the scout wrote its
    sentence on the adjusted bars, so the sentence said «صاعد 113 / هابط 55» while the page said 108 up. Rewrite the
    counts in the sentence; a sentence without them is left as it is."""
    return re.sub(r"صاعد \d+ / هابط \d+", f"صاعد {adv} / هابط {dec}", str(summary or ""), count=1)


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
        sma_ew = ew["close"].rolling(200, min_periods=150).mean().iloc[-1]
        ew_above200 = None if pd.isna(sma_ew) else bool(ew["close"].iloc[-1] > sma_ew)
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
                  "regime": regime, "breadth50": b50, "breadth200": b200, "ew_above200": ew_above200, "advancers": adv, "decliners": dec,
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
        live = (kb or {}).get("live_selection")
        self.live_edges = None
        if live:  # the walk-forward rule applied today: patterns chosen on all history so far
            self.live_edges = {n: e for n, e in live.items() if n in pats}
            good = {n: pats[n] for n in self.live_edges}
            self.basis = "walk_forward"
        else:
            good = {n: p for n, p in pats.items() if p["direction"] > 0 and p.get("validated")}
            self.basis = "validated"
        if not good:
            good = {n: p for n, p in pats.items() if p["direction"] > 0 and p.get("is_selected")}
            self.basis = "in_sample_only" if good else ("none" if not pats else "no_edge")
        self.good = good

    def _edge(self, k):
        if self.live_edges is not None and k in self.live_edges:
            return self.live_edges[k] or 0.0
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
                # same score as the backtest: sum of the patterns' edges, +0.1 per extra pattern
                exp_edge = sum(edges) + 0.1 * (len(edges) - 1)
                best = max(use, key=self._edge)
                entry = s["close"]
                stop, t1, risk, gain = _trade_levels(entry, s["atr"])
                # the card shows prices rounded to 3 decimals (the EGX tick); state risk/gain from those
                # same prices, so a sub-1 EGP card never says 6.15% while its own stop says 5.99%
                if _r(entry) and _r(stop) and _r(t1):
                    risk, gain = (1 - _r(stop) / _r(entry)) * 100, (_r(t1) / _r(entry) - 1) * 100
                t2 = max((h["target"] for k, h in s["hits"].items() if k in use and h.get("target")), default=None)
                bp = self.good.get(best, {})
                setups.append({
                    "symbol": sym, "entry": _r(entry), "entry_max": _r(entry * 1.015), "stop": _r(stop),
                    "target": _r(t1), "target2": _r(t2) if t2 and t2 > t1 else None,
                    "risk_pct": _r(risk, 2), "gain_pct": _r(gain, 2), "rr": _r(gain / risk, 2),
                    "patterns": use, "patterns_ar": [NAMES[k][0] for k in use],
                    "expected_edge": _r(exp_edge), "best_pattern": NAMES[best][0],
                    "hist_win_rate": bp.get("oos", {}).get("win_rate_pct"), "hist_trades": bp.get("full", {}).get("n"),
                    "score": _r(tech, 1), "bear_recent_ar": [NAMES[k][0] for k in s["bear_recent"]],
                    "_value": s.get("value") or 0.0})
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
        # ties broken by liquidity, exactly like the backtest
        setups.sort(key=lambda x: (round(x["expected_edge"] or 0, 6), x.get("_value") or 0), reverse=True)
        for x in setups:
            x["adv"] = round(x.pop("_value", 0) or 0)  # avg daily traded value (EGP): liquidity cap on the order
        found = len(pending)
        # keep it actionable: proven patterns within 6%, unproven ones only when the trigger is within 3%
        pending = [p for p in pending if p["distance_pct"] is not None and 0 < p["distance_pct"] <= (6 if p["validated"] else 3)]
        pending.sort(key=lambda x: (not x["validated"], x["distance_pct"]))
        basis_ar = {"walk_forward": "أنماط اتختارت على كل التاريخ لحد النهارده بنفس قاعدة الاختبار سنة بسنة",
                    "validated": "أنماط اتأكدت على فترة ما اتدربتش عليها",
                    "in_sample_only": "أنماط نجحت في الجزء الأول من التاريخ بس (غير مؤكدة)",
                    "no_edge": "مفيش نمط اتأكد إنه أحسن من السوق",
                    "none": "قاعدة المعرفة لسه ما اتبنتش (درجة فنية فقط)"}[self.basis]
        summary = (f"لقيت {len(setups)} فرصة اكتملت اليوم و{len(pending)} نقطة دخول قريبة (من {found} نموذج لسه بيتكوّن). "
                   f"الاعتماد على: {basis_ar} ({len(self.good)} نمط).")
        return {"setups": setups[:15], "pending": pending[:15], "basis": self.basis, "good_patterns": len(self.good),
                "summary_ar": summary}


DEFAULT_MONEY = {"slots": MAX_POS, "risk_cap": money.RISK_CAP, "min_gain_cost": money.MIN_GAIN_COST,
                 "slippage_pct": costs.SLIPPAGE_PCT, "kill_dd": money.KILL_DD, "trend": None, "industry_guard": False}
TREND_AR = {"sma200": "200", "sma100": "100"}


def _warnings(prof, today):
    """Things an experienced trader checks before buying (shown on the card, not tested on history)."""
    out = []
    nxt = prof.get("earnings_release_next_date")
    if nxt and today:
        days = (pd.Timestamp(nxt) - pd.Timestamp(today)).days
        if 0 <= days <= 7:
            out.append(f"نتائج أعمال الشركة متوقعة يوم {nxt}: السهم ممكن يتحرك جامد في أي اتجاه")
    if isinstance(prof.get("net_income"), (int, float)) and prof["net_income"] < 0:
        out.append("الشركة خسرانة في آخر 12 شهر")
    ex = prof.get("ex_date")
    if ex and today:
        days = (pd.Timestamp(ex) - pd.Timestamp(today)).days
        if 0 <= days <= 21:  # inside a 15-session trade
            amt = prof.get("amount")
            out.append(f"توزيع أرباح: تاريخ الاستحقاق {ex}" + (f" ({amt:g} ج للسهم)" if isinstance(amt, (int, float)) and amt else "")
                       + ". السعر بينزل بقيمة التوزيع يومها، وده مش خسارة لأنك بتاخد التوزيع")
    return out


class Executive:
    """Level 3 — final decision: market gate, vetoes, risk, capital and real costs."""

    def __init__(self, kb=None):
        pats = (kb or {}).get("patterns", [])
        # veto with the same bearish patterns the backtest used (selected on in-sample data);
        # without a knowledge base yet, fall back to the bearish chart patterns
        live_veto = (kb or {}).get("live_veto")
        self.bear_ok = (set(live_veto) if live_veto is not None else
                        {p["name"] for p in pats if p["direction"] < 0 and p.get("is_selected")} if pats
                        else set(CHART_BEAR))

    @staticmethod
    def rules(cfg):
        slots = int(cfg["slots"])
        return ["لا دخول جديد لو الاتجاه العام هابط وأقل من 35% من الأسهم فوق متوسط 50",
                "لا دخول جديد لو مؤشر السوق (كل الأسهم بالتساوي) تحت متوسط 200 يوم",
                "رفض أي سهم ظهر عليه نموذج سلبي آخر 3 جلسات",
                "وقف الخسارة لا يزيد عن 8% من سعر الدخول",
                "العائد المتوقع ضعف المخاطرة تقريبًا (1.5 على الأقل)",
                ("صفقة واحدة في نفس الوقت بكل رأس المال" if slots == 1 else
                 "أقصى صفقتين في نفس الوقت، ورأس المال مقسوم عليهم" if slots == 2 else
                 f"أقصى {slots} صفقات في نفس الوقت، ورأس المال مقسوم عليهم"),
                f"أقصى خسارة لو الوقف اتضرب {cfg['risk_cap'] * 100:g}% من رأس المال",
                f"متدخلش لو هدف الصفقة أقل من {cfg['min_gain_cost']:g} أضعاف عمولتها (عمولات ثاندر الحقيقية)",
                f"إيقاف مؤقت للدخول بعد خسارة {cfg['kill_dd'] * 100:g}% من أعلى رصيد",
                *([f"السهم لازم يكون فوق متوسط {TREND_AR.get(cfg['trend'], cfg['trend'])} يوم (اتجاهه هو كمان طالع)"] if cfg.get("trend") else []),
                *(["صفقة واحدة بس في كل قطاع"] if cfg.get("industry_guard") else []),
                "متدخلش لو السهم فتح فوق حد الدخول بأكتر من 1.5%",
                "اخرج عند الهدف أو الوقف أو بعد 10 جلسات"]

    def run(self, analyst, scout, capital, system_validated, money_cfg=None, account=None, profiles=None):
        cfg = dict(DEFAULT_MONEY, **{k: v for k, v in (money_cfg or {}).items() if k in DEFAULT_MONEY and v is not None})
        slots = max(1, int(cfg["slots"]))
        account = account or {}
        free = max(0, slots - int(account.get("active", 0)))
        held = set(account.get("held", []))
        paused = account.get("paused_until")
        m = scout["market"]
        weak = bool(m["regime"] == "bear" and (m["breadth50"] if m["breadth50"] is not None else 100) < GATE_BREADTH)
        # 1.4.0: and no new longs while the market's equal-weight index is under its own 200-day average
        # (walk-forward, 10 luck seeds: median 3.6% -> 8.4% a year, median worst year -40.6% -> -29.4%)
        below200 = m.get("ew_above200") is False
        gate = weak or below200
        gate_reason = GATE_AR_WEAK if weak else GATE_AR_200 if below200 else None
        profiles = profiles or {}
        today = account.get("today")
        trend = cfg.get("trend")
        decisions, eligible = [], []
        for s in analyst["setups"]:
            st = scout["stocks"][s["symbol"]]
            vetoes = [k for k in st["bear_recent"] if k in self.bear_ok]
            last = st.get("last")
            below = bool(trend and last is not None and not (last.get("close", 0) > (last.get(trend) or float("inf"))))
            # the signal's own quality, before the market gate and the account: the all-signals paper book
            # follows these, so a weak market still produces forward evidence (and tests the gate itself)
            paper_ok = bool(not vetoes and s["risk_pct"] <= MAX_RISK_PCT and s["rr"] >= MIN_RR and not below)
            if gate:
                action, why = "راقب", f"{gate_reason}، مفيش دخول جديد"
            elif vetoes:
                action, why = "رفض", "ظهر نموذج سلبي مؤخرًا: " + "، ".join(NAMES[k][0] for k in vetoes)
            elif s["risk_pct"] > MAX_RISK_PCT:
                action, why = "رفض", f"وقف الخسارة بعيد ({s['risk_pct']}%)"
            elif s["rr"] < MIN_RR:
                action, why = "رفض", f"العائد/المخاطرة ضعيف ({s['rr']})"
            elif below:
                action, why = "رفض", f"السهم تحت متوسط {TREND_AR.get(trend, trend)} يوم (اتجاهه نازل)"
            else:
                action, why = "مؤهل", ""
                eligible.append(s)
            prof = profiles.get(s["symbol"], {})
            extra = {"warn": _warnings(prof, today)}
            if prof:
                extra["profile"] = {k: prof.get(k) for k in ("sector", "industry", "price_earnings_ttm", "return_on_equity",
                                                            "earnings_release_next_date") if prof.get(k) is not None}
            decisions.append(dict(s, action=action, reason=why, paper_ok=paper_ok, gated=gate, **extra))
        # sizing with the same money rules as the backtest: slot money, 2% risk cap, whole shares (bought up to
        # entry_max), real Thndr costs, and the fee filter. The app re-sizes for the user's own capital.
        chosen = 0
        ind = lambda sym: (profiles.get(sym) or {}).get("industry")
        used_ind = {ind(h) for h in held} - {None} if cfg.get("industry_guard") else set()
        for d in decisions:
            if d["action"] != "مؤهل":
                continue
            # the signal passed every quality filter here; what follows is about the ACCOUNT (slots, capital,
            # a sector already held, a pause). The shadow book follows the signal, so it is marked before that.
            d["shadow_ok"] = True
            if cfg.get("industry_guard") and ind(d["symbol"]) and ind(d["symbol"]) in used_ind:
                d.update(action="راقب", reason=f"عندك صفقة في نفس القطاع ({ind(d['symbol'])})")
                continue
            if paused:
                d.update(action="راقب", reason=account.get("pause_reason")
                         or f"إيقاف مؤقت للدخول لحد {paused} بعد خسارة {cfg['kill_dd'] * 100:g}%")
                continue
            if d["symbol"] in held:
                d.update(action="راقب", reason="عندك صفقة مفتوحة على نفس السهم")
                continue
            if chosen >= free:
                d.update(action="راقب", reason="مفيش مكان لصفقة جديدة (الحد الأقصى مستخدم)")
                continue
            pos = money.position(capital, capital / slots, d.get("entry_max") or d["entry"], d["risk_pct"],
                                 d["gain_pct"], cfg["risk_cap"], cfg["min_gain_cost"], cfg["slippage_pct"],
                                 adv=d.get("adv") or None)
            d.update(fee_pct=pos["cost_pct"], fee_egp=pos["cost_egp"], net_gain_pct=pos["net_gain_pct"],
                     risk_egp=pos["risk_egp"])
            if not pos["ok"]:
                why = ("رأس المال لا يكفي سهم واحد" if pos["why"] == "capital" else
                       f"العمولة ({pos['cost_pct']:g}%) كبيرة على المبلغ ده والهدف {d['gain_pct']:g}% بس")
                d.update(action="راقب", reason=why)
                continue
            d.update(action="ادخل", shares=pos["shares"], cost=pos["value"])
            chosen += 1
            if cfg.get("industry_guard") and ind(d["symbol"]):
                used_ind.add(ind(d["symbol"]))
        mode = "live" if system_validated else "trial"
        n_in = sum(1 for d in decisions if d["action"] == "ادخل")
        if gate:
            summary = f"القرار: انتظار. {gate_reason}، فمفيش صفقات جديدة النهارده."
        elif paused and eligible:
            summary = ("القرار: انتظار. " + account["pause_reason"]) if account.get("pause_reason") else \
                f"القرار: انتظار. إيقاف مؤقت للدخول لحد {paused} بعد خسارة {cfg['kill_dd'] * 100:g}% من أعلى رصيد."
        elif n_in:
            summary = f"القرار: {n_in} صفقة مناسبة لرأس المال ({capital:,.0f} جنيه) بعد حساب العمولات."
        elif eligible:
            summary = "فيه فرص مؤهلة، لكن رأس المال أو العمولات أو الأماكن المتاحة مش مسمحة بدخول جديد."
        else:
            summary = "القرار: انتظار. مفيش فرصة عدّت كل الشروط النهارده."
        if mode == "trial":
            summary += " (وضع تجريبي: النظام لسه ما أثبتش تفوقه على اختيار عشوائي.)"
        return {"mode": mode, "gate_closed": gate, "gate_reason_ar": gate_reason, "decisions": decisions, "eligible": eligible[:6],
                "rules": self.rules(cfg), "money": dict(cfg, capital=capital, free_slots=free), "summary_ar": summary}
