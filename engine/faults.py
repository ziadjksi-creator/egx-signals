"""خريطة أخطاء التوقع (2.70.0): where the forecast's best ten did well and where they fell, kind by kind. Rashid's work.

Every night, on the forecast's walk-forward scores (years the model did not train on), the ten best stocks of each day are cut
into kinds a person can recognise: a falling market, a thinly traded stock, one that already ran 10% this week ... For each kind,
before the seal and after it (engine/referee.py), at a price a buyer can get:
* the edge over the market of the same days, with its honest t;
* how many of 100 lost more than 5% in the five sessions.
A kind is called weak only when its picks did worse than the other picks of the same days on BOTH sides of the seal; a kind is
called rough when a 5% fall came at least 1.4 times as often as in the ten as a whole, on both sides. The kinds of tonight's ten are
written beside them, as information: nothing here removes a stock, moves its rank or changes a rule.
"""
import numpy as np
import pandas as pd

from . import referee

TOP, HOLD = 10, 5
ROUGH = 1.4
MIN_N = 150
KINDS = (
    ("mkt_down", "لما السوق يكون تحت متوسط 50 يوم"),
    ("busy", "سهم عليه تداول كبير (فوق 20 مليون في اليوم)"),
    ("thin", "سهم تداوله قليل (تحت 5 مليون في اليوم)"),
    ("calm", "سهم حركته هادية (أهدى تلت في السوق)"),
    ("wild", "سهم حركته عنيفة (أعنف تلت في السوق)"),
    ("ran", "طلع أكتر من 10% في آخر 5 جلسات"),
    ("fell", "نزل أكتر من 10% في آخر 5 جلسات"),
    ("near_high", "قريب من أعلى سعر في سنة (أقل من 5%)"),
    ("far_high", "بعيد عن أعلى سعر في سنة (أكتر من 40%)"),
    ("crowd", "حجم تداوله 3 أضعاف العادي"),
)
AR = dict(KINDS)


def _tables(frames, idx, syms):
    P = {k: pd.DataFrame({s: frames[s][k] for s in syms}).reindex(idx) for k in ("high", "low", "close", "volume")}
    c, v = P["close"], P["volume"]
    r1 = c.pct_change(fill_method=None)
    val = (c * v).rolling(20, min_periods=20).median()
    vol = r1.rolling(20, min_periods=15).std().rank(axis=1, pct=True)
    mk = (1 + r1.clip(-0.2, 0.2).mean(axis=1).fillna(0)).cumprod()
    down = (mk < mk.rolling(50, min_periods=50).mean()).to_numpy()
    r5, hi = c / c.shift(5) - 1, c / c.rolling(250, min_periods=60).max() - 1
    K = {"mkt_down": pd.DataFrame(np.repeat(down[:, None], len(syms), 1), idx, syms), "busy": val >= 20e6, "thin": val < 5e6,
         "calm": vol < 1 / 3, "wild": vol > 2 / 3, "ran": r5 > 0.10, "fell": r5 < -0.10, "near_high": hi > -0.05, "far_high": hi < -0.40,
         "crowd": v / v.rolling(20, min_periods=10).mean() > 3}
    return P, val, {k: x.to_numpy(bool) for k, x in K.items()}


def _day(x):
    """Each day's average of the rows that are there (NaN on a day with none)."""
    ok = np.isfinite(x)
    n = ok.sum(axis=1)
    return np.where(n > 0, np.where(ok, x, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)


def _edge(d, days):
    k = np.isfinite(d)
    if k.sum() < 40:
        return None
    m, t, _ = referee.block_t(d[k], days[k], HOLD, grid=days)
    return {"pct": round(100 * m, 2), "t": round(t, 1)}


def study(frames, score, top=TOP):
    S = score.unstack()
    idx, syms = S.index, [s for s in S.columns if s in frames]
    if len(idx) < 300 or len(syms) < top:
        return None
    P, val, K = _tables(frames, idx, syms)
    a = (P["high"] + P["low"] + P["close"]) / 3
    r = (a.shift(-1 - HOLD) / a.shift(-1) - 1).clip(*referee.CLIP)
    r = r.where((val >= referee.MIN_VALUE) & (P["volume"].shift(-1) > 0)).to_numpy(float)
    sc = S[syms].where(np.isfinite(r))
    pick = (sc.rank(axis=1, ascending=False, method="first") <= top).to_numpy()
    ex = np.where(pick, r - _day(r)[:, None], np.nan)
    days = idx.values.astype("datetime64[D]").astype(np.int64)
    parts = dict(zip(("seen", "sealed"), referee.parts(days)))

    def drop(m):
        x = r[m & np.isfinite(r)]
        return round(100 * float((x < -0.05).mean())) if len(x) else None
    out = {"top": top, "sealed_from": str(np.datetime64(referee.cut(days), "D")), "all": {}, "kinds": []}
    for p, m in parts.items():
        out["all"][p] = dict(_edge(_day(np.where(m[:, None], ex, np.nan)), days) or {}, drop=drop(pick & m[:, None]), n=int((pick & m[:, None]).sum()))
    for k, ar in KINDS:
        row = {"k": k, "ar": ar}
        for p, m in parts.items():
            here = K[k] & m[:, None]
            e = _edge(_day(np.where(here, ex, np.nan)), days)
            if not e or int((here & pick).sum()) < MIN_N:
                break
            din, dout = _day(np.where(here, ex, np.nan)), _day(np.where(~K[k] & m[:, None], ex, np.nan))
            row[p] = dict(e, drop=drop(here & pick), n=int((here & pick).sum()), diff=_edge(din - dout, days))
        else:
            d = [(row[p].get("diff") or {}) for p in parts]
            row["weak"] = all(x.get("t") is not None and x["t"] <= -2 and x["pct"] < 0 for x in d)
            row["rough"] = all(row[p]["drop"] and out["all"][p]["drop"] and row[p]["drop"] >= ROUGH * out["all"][p]["drop"] for p in parts)
            out["kinds"].append(row)
    return out


def tag(frames, syms):
    """The kinds each of tonight's stocks belongs to: {sym: [key, ...]}."""
    have = [s for s in frames if len(frames[s]) >= 60]
    if not have:
        return {}
    idx = sorted(set().union(*[frames[s].index[-260:] for s in have]))
    idx = pd.DatetimeIndex(idx)
    _, _, K = _tables(frames, idx, have)
    pos = {s: i for i, s in enumerate(have)}
    return {s: [k for k, _ in KINDS if K[k][-1, pos[s]]] for s in syms if s in pos}


def sentence(st):
    """Rashid's line for the room, from the numbers only."""
    if not st or not st.get("kinds"):
        return None
    weak = [x for x in st["kinds"] if x.get("weak")]
    rough = [x for x in st["kinds"] if x.get("rough")]
    good = sum(1 for x in st["kinds"] if x["seen"]["pct"] > 0 and x["sealed"]["pct"] > 0)
    s = f"قسّمت أحسن {st['top']} في التوقع على {len(st['kinds'])} أنواع: سبقوا السوق في {good} منهم قبل {st['sealed_from'][:4]} وبعدها"
    if weak:
        s += "، والأضعف: " + "، ".join(x["ar"] for x in weak[:2])
    if rough:
        a = st["all"]["sealed"]["drop"]
        s += "، والأخطر (بينزل 5% أو أكتر كتير): " + "، ".join(f"{x['ar']} ({x['sealed']['drop']} من 100 بدل {a})" for x in rough[:2])
    return s + "."
