"""تنبؤ: which liquid stocks are most likely to jump 5%+ in the next session.

A gradient-boosting classifier learns P(next close >= today's close +5%) from today's price and volume only:
the day's move and where it closed in its range, the gap, short and medium returns, volume against its average,
RSI, distance from the 20 and 250-session highs, volatility, the up-streak, how close the stock is to the daily
limit, and the whole market's move and breadth that day. Research shows "rose 5%+ yesterday" and "double volume"
already carry some foresight (docs/movers.json); this puts them together.

Honesty:
- trained only on the in-sample years, judged only on the out-of-sample ones (the research's split);
- the probability shown is the hit rate the model's score really had out of sample (calibration table), not the
  raw model output;
- a jump measured close to close partly happens at tomorrow's open. Someone who reads this in the evening buys at
  the open, so the report also shows the open-to-close return of the flagged stocks: what one could have caught;
- every evening's list is written down and judged the next session (docs/jumpcast.json), so the live record can
  confirm or contradict the backtest. Nothing here places or changes a trade.
"""
import math
import os
import pickle

import numpy as np
import pandas as pd

JUMP = 0.05
FEATS = ["r1", "r3", "r5", "r20", "gap", "cpos", "vol_r", "vol_r5", "rsi", "d_hi20", "d_hi250", "vola20",
         "streak", "near_lim", "mkt_r1", "mkt_breadth", "r1_rank", "liq"]
MIN_PRICE = 1.0
TOP = 8
MIN_POOL_SHARE = 0.6   # tonight's list only when at least this share of the universe has tonight's bar


def pool_ok(n_fresh, n_all, share=MIN_POOL_SHARE):
    """True when enough stocks have tonight's bar to rank them fairly. At night the main data source sometimes
    drops the day's bar and only the fallback source's ~25 stocks have it: a list ranked inside that small pool is
    not the model's real top, so it is neither booked nor shown (the page keeps the list booked after the close)."""
    return bool(n_all) and n_fresh >= share * n_all


def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def features(frames):
    """frames: {sym: OHLCV DataFrame}. Returns one long DataFrame (date, sym, FEATS..., nxt, oc_nxt)."""
    C = pd.DataFrame({s: f["close"] for s, f in frames.items()}).sort_index()
    O = pd.DataFrame({s: f["open"] for s, f in frames.items()}).reindex(C.index)
    H = pd.DataFrame({s: f["high"] for s, f in frames.items()}).reindex(C.index)
    L = pd.DataFrame({s: f["low"] for s, f in frames.items()}).reindex(C.index)
    V = pd.DataFrame({s: f["volume"] for s, f in frames.items()}).reindex(C.index)
    prev = C.shift(1)
    r1 = C / prev - 1
    val20 = (C * V).rolling(20, min_periods=10).mean()
    liq = val20.rank(axis=1, pct=True)
    ok = (liq >= 0.3) & (C >= MIN_PRICE)
    vol20 = V.rolling(20, min_periods=10).mean().shift(1)
    rng = (H - L).where(H > L)
    up = (r1 > 0).astype(float)
    streak = _streak(up)
    bc = lambda ser: pd.DataFrame(np.repeat(ser.to_numpy()[:, None], C.shape[1], axis=1), index=C.index, columns=C.columns)  # noqa: E731
    F = {
        "r1": r1, "r3": C / C.shift(3) - 1, "r5": C / C.shift(5) - 1, "r20": C / C.shift(20) - 1,
        "gap": O / prev - 1, "cpos": (C - L) / rng, "vol_r": np.log((V / vol20).replace(0, np.nan)),
        "vol_r5": np.log((V.rolling(5).mean() / vol20).replace(0, np.nan)),
        "rsi": pd.DataFrame({s: _rsi(C[s]) for s in C.columns}),
        "d_hi20": C / H.rolling(20, min_periods=10).max() - 1, "d_hi250": C / H.rolling(250, min_periods=60).max() - 1,
        "vola20": r1.rolling(20, min_periods=10).std(), "streak": streak,
        "near_lim": (r1 >= 0.09).astype(float),
        "mkt_r1": bc(r1.where(ok).mean(axis=1)),
        "mkt_breadth": bc((r1 > 0).astype(float).where(ok).mean(axis=1)),
        "r1_rank": r1.where(ok).rank(axis=1, pct=True), "liq": liq,
    }
    out = pd.concat({k: v.where(ok) for k, v in F.items()}, axis=1)
    out = out.stack(level=1, future_stack=True)
    out.index.names = ["date", "sym"]
    out["nxt"] = (C.shift(-1) / C - 1).stack(future_stack=True).reindex(out.index)
    # 2.62.0: bought at the session's average price, not at the feed's open (yesterday's close on most days)
    out["oc_nxt"] = (C.shift(-1) / ((H + L + C) / 3).shift(-1) - 1).stack(future_stack=True).reindex(out.index)
    out = out.dropna(subset=["r1", "r5", "vol_r", "liq"])
    return out.replace([np.inf, -np.inf], np.nan)


def _streak(up):
    a = up.to_numpy(float)
    out = np.zeros_like(a)
    for j in range(a.shape[1]):
        run = 0.0
        for i in range(a.shape[0]):
            run = run + 1 if a[i, j] == 1 else 0.0
            out[i, j] = run
    return pd.DataFrame(out, index=up.index, columns=up.columns)


def _model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                          l2_regularization=1.0, random_state=7)


def _auc(y, p):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if not n1 or not n0:
        return None
    r = pd.Series(p).rank().to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# 2.36.0: retrained every year. Until 2.35 the model was fitted once, on the years before the research split (Nov 2022),
# and live it hit 2 of its first 56 picks where its own table expected about 6. Judged year by year on 2023-2026, each
# year only by a model that never saw it (tools/lab_jump_wf.py, 21 Dec): a model refitted every January on all the
# years before it ranks better than the 2022 one in all 4 years (AUC 0.683 -> 0.691) and its top 8 a night really
# jumped more often in all 4 years (13.8% -> 14.6% of picks). So the record below is walk-forward from the split, one
# refit a year, and the model used tonight is fitted on everything up to the last judged session.
WALK = True
BANDS = [0, .5, .7, .8, .85, .9, .93, .95, .97, .98, .99, .995, 1]
EMBARGO_DAYS = 10


def _periods(dates, split):
    """[start, end) test periods: the split to the end of its year, then each calendar year."""
    last = dates.max() + pd.Timedelta(days=1)
    b = [pd.Timestamp(split)] + [pd.Timestamp(f"{y}-01-01") for y in range(pd.Timestamp(split).year + 1, last.year + 1)]
    b = [x for x in b if x < last] + [last]
    return list(zip(b[:-1], b[1:]))


def study(frames, split, fee_pct=1.2, walk=None):
    """Judge after `split`, each period by a model trained only on what came before it (walk-forward, one refit a
    year), or by one model trained before the split (walk=False, as until 2.35). Returns (tonight's model, report)."""
    walk = WALK if walk is None else walk
    X = features(frames)
    X = X[X["nxt"].notna()]
    dates = X.index.get_level_values("date")
    y = (X["nxt"] >= JUMP).astype(int)
    if walk:
        parts = []
        for a, b in _periods(dates, split):
            tm, sm = dates < a - pd.Timedelta(days=EMBARGO_DAYS), (dates >= a) & (dates < b)
            if not sm.any() or y[tm].nunique() < 2:
                continue
            mk = _model().fit(X.loc[tm, FEATS], y[tm])
            parts.append(X[sm].assign(p=mk.predict_proba(X.loc[sm, FEATS])[:, 1]))
        te = pd.concat(parts)
        m = _model().fit(X[FEATS], y)
    else:
        tr, te = X[dates < split], X[dates >= split]
        m = _model()
        m.fit(tr[FEATS], (tr["nxt"] >= JUMP).astype(int))
        te = te.assign(p=m.predict_proba(te[FEATS])[:, 1])
    te = te.assign(hit=(te["nxt"] >= JUMP))
    base = float(te["hit"].mean())
    # calibration: the real hit rate in each score band, used to turn tomorrow's score into an honest chance.
    # 2.37.0: 12 bands instead of 7, made non-decreasing by pooling neighbours that go down (pool-adjacent-violators).
    # Fitted on the walk-forward record to 2024 and judged on 2025-2026 (tools/lab_jump_bands.py, 21 Dec): the Brier
    # score 0.04335 -> 0.04332 and the night's top 8 show about 4 different chances instead of 3 (most showed 8.4%).
    qs = np.unique(np.quantile(te["p"], BANDS))
    te = te.assign(band=np.clip(np.searchsorted(qs, te["p"], side="right") - 1, 0, len(qs) - 2))
    gb = te.groupby("band")
    from .forecast import _pav
    hit = dict(zip(gb.size().index, _pav(gb["hit"].mean().tolist(), gb.size().tolist())))
    cal = []
    for b, g in gb:
        cal.append({"lo": round(float(qs[b]), 5), "hi": round(float(qs[b + 1]), 5), "n": int(len(g)),
                    "hit_pct": round(float(hit[b] * 100), 1), "raw_hit_pct": round(float(g["hit"].mean() * 100), 1),
                    "avg_next_pct": round(float(g["nxt"].mean() * 100), 2),
                    "avg_open_close_pct": round(float(g["oc_nxt"].mean() * 100), 2)})
    top = te.groupby(level="date", group_keys=False).apply(lambda g: g.nlargest(TOP, "p"))
    days = top.index.get_level_values("date")
    per_day = top.groupby(days)["oc_nxt"].mean()
    oc_net = per_day - fee_pct / 100
    n_eff = max(len(per_day), 1)
    rep = {
        "trained_until": str((dates.max() if walk else pd.Timestamp(split)).date()), "judged_from": str(pd.Timestamp(split).date()),
        "refit": "yearly" if walk else "once", "oos_days": int(te.index.get_level_values("date").nunique()),
        "oos_rows": int(len(te)), "base_rate_pct": round(base * 100, 2), "auc": round(_auc(te["hit"], te["p"]) or 0, 3),
        "top": {"n": int(len(top)), "hit_pct": round(float(top["hit"].mean() * 100), 1),
                "lift": round(float(top["hit"].mean() / base), 2) if base else None,
                "avg_next_pct": round(float(top["nxt"].mean() * 100), 2),
                "avg_open_close_pct": round(float(top["oc_nxt"].mean() * 100), 2),
                "net_open_close_pct": round(float(oc_net.mean() * 100), 2),
                "t_net": round(float(oc_net.mean() / (oc_net.std(ddof=1) / math.sqrt(n_eff))), 2) if n_eff > 2 and oc_net.std(ddof=1) > 0 else None,
                "gap_share_pct": round(float((top["nxt"].mean() - top["oc_nxt"].mean()) / top["nxt"].mean() * 100), 0) if top["nxt"].mean() > 0 else None},
        "calibration": cal, "jump_pct": JUMP * 100, "per_day": TOP, "fee_pct": fee_pct,
    }
    return m, rep


def chance(p, cal):
    """Model score -> the hit rate that score band really had out of sample."""
    for c in cal or []:
        if c["lo"] <= p <= c["hi"] + 1e-12:
            return c
    return (cal or [{}])[-1] if cal and p > cal[-1]["hi"] else ((cal or [{}])[0])


def save(model, path):
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)   # noqa: S301 - written only by this repo's own research job


DAY_LIMIT_PCT = 20.0   # EGX's normal daily price limit: a close-to-close move beyond it is almost never a real trading move


def odd_move(r1_pct, limit=DAY_LIMIT_PCT):
    """2.26.0 data-sanity voice (information only, never changes the list): a one-day move bigger than the exchange's
    daily limit is almost always a price adjustment from a corporate action (rights issue, stock dividend, split) that the
    data did not adjust, so the model may be reacting to a fake drop or jump. Returns a plain Arabic warning or None."""
    try:
        r = float(r1_pct)
    except (TypeError, ValueError):
        return None
    if r != r or abs(r) <= limit + 0.5:
        return None
    return (f"حركة النهارده ({r:+.1f}%) أكبر من الحد اليومي العادي للبورصة ({limit:.0f}%)، فغالبًا ده تعديل سعر بسبب إجراء "
            "على السهم (زي حق اكتتاب أو توزيع أسهم) مش حركة حقيقية، والنموذج ممكن يكون اتلخبط بيها.")


def today(model, frames, rep, day, only=None):
    """Tonight's list: the TOP stocks with the highest calibrated chance of a 5%+ jump next session. frames: the whole market, as the
    model was trained; only: the stocks the page follows."""
    X = features(frames)
    if X.empty:
        return []
    last = X.index.get_level_values("date").max()
    if str(pd.Timestamp(last).date()) != day:
        return []
    T = X.xs(last, level="date").dropna(subset=["r1"])
    if only is not None:
        T = T[T.index.isin(only)]
    if T.empty:
        return []
    p = model.predict_proba(T[FEATS])[:, 1]
    T = T.assign(p=p).sort_values("p", ascending=False).head(TOP)
    out = []
    for s, r in T.iterrows():
        c = chance(float(r["p"]), rep.get("calibration"))
        out.append({"s": s, "score": round(float(r["p"]), 4), "chance_pct": c.get("hit_pct"),
                    "base_pct": rep.get("base_rate_pct"), "avg_next_pct": c.get("avg_next_pct"),
                    "avg_open_close_pct": c.get("avg_open_close_pct"),
                    "why": {"r1": round(float(r["r1"]) * 100, 1), "vol_x": round(float(math.exp(r["vol_r"])), 1) if pd.notna(r["vol_r"]) else None,
                            "rsi": round(float(r["rsi"]), 0) if pd.notna(r["rsi"]) else None,
                            "d_hi20": round(float(r["d_hi20"]) * 100, 1) if pd.notna(r["d_hi20"]) else None}})
        odd = odd_move(out[-1]["why"]["r1"])
        if odd:
            out[-1]["odd_ar"] = odd
    return out


def log(st, day, picks, frames):
    """Write tonight's list and judge earlier lists whose next session has closed."""
    days = st.setdefault("days", [])
    # a day marked "void" (its list came from a wrong model) stays in the file for the record but is not judged,
    # and the same day may be booked again only while that session hasn't opened yet (run.py books after a close)
    if day and picks and not any(d["date"] == day and not d.get("void") for d in days):
        days.append({"date": day, "picks": [{"s": x["s"], "chance_pct": x["chance_pct"]} for x in picks]})
    for d in days:
        if d.get("done") or d.get("void"):
            continue
        res = []
        for x in d["picks"]:
            f = frames.get(x["s"])
            if f is None:
                continue
            idx = [str(t.date()) for t in f.index]
            if d["date"] not in idx:
                continue
            i = idx.index(d["date"])
            if i + 1 >= len(idx):
                continue
            c0, c1 = float(f["close"].iloc[i]), float(f["close"].iloc[i + 1])
            o1 = (float(f["high"].iloc[i + 1]) + float(f["low"].iloc[i + 1]) + c1) / 3   # the session's average price
            x["next_pct"] = round((c1 / c0 - 1) * 100, 2)
            x["open_close_pct"] = round((c1 / o1 - 1) * 100, 2) if o1 > 0 else None
            x["hit"] = c1 / c0 - 1 >= JUMP
            res.append(x)
        if len(res) == len(d["picks"]) and res:
            d["done"] = True
            d["hits"] = sum(1 for x in res if x["hit"])
    for d in days:   # 2.90.0: the same-day yardstick, added once per judged day (never re-judges the picks)
        if d.get("done") and not d.get("void") and "pool_n" not in d:
            pn = pool_day(frames, d["date"])
            if pn:
                d["pool_n"], d["pool_hits"] = pn
    st["days"] = days[-250:]
    done = [d for d in days if d.get("done") and not d.get("void")]
    n = sum(len(d["picks"]) for d in done)
    h = sum(d["hits"] for d in done)
    st["live"] = {"days": len(done), "picks": n, "hits": h, "hit_pct": round(h / n * 100, 1) if n else None,
                  "expected_pct": round(np.mean([x["chance_pct"] for d in done for x in d["picks"] if x.get("chance_pct") is not None]), 1) if n else None}
    st["live"].update(luck(done))
    st["live"].update(same_days(done))
    b = bands(done)
    if b:
        st["live"]["bands"] = b
    return st


def pool_day(frames, day):
    """How many stocks of the pool jumped 5%+ in the session after `day`, out of how many could be judged.
    Same price floor as the list (MIN_PRICE); a move past the daily limit is left out as a likely unadjusted price.
    Returns (n, hits) or None when the next session isn't in the data yet."""
    n = h = 0
    for f in (frames or {}).values():
        try:
            idx = [str(t.date()) for t in f.index]
            if day not in idx:
                continue
            i = idx.index(day)
            if i + 1 >= len(idx):
                continue
            c0, c1 = float(f["close"].iloc[i]), float(f["close"].iloc[i + 1])
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if not (c0 >= MIN_PRICE and c1 > 0) or odd_move((c1 / c0 - 1) * 100):
            continue
        n += 1
        h += c1 / c0 - 1 >= JUMP
    return (n, int(h)) if n else None


def same_days(done):
    """2.90.0 team capability: تنبؤ is graded against a fair yardstick, the same sessions. The study's base rate is
    an average over years; on a calm day almost nothing jumps and on a wild day many stocks do. So for the judged days
    the page also shows how often ANY stock of the pool jumped 5%+ in those very sessions. The list is only useful if
    its own hit rate is above that line. Information only: it changes no list, no chance and no rule, it is one more
    unproven idea for the multiple-testing bar, and under 20 judged days it says nothing yet."""
    xs = [d for d in done if d.get("pool_n")]
    if not xs:
        return {}
    n, h = sum(d["pool_n"] for d in xs), sum(d["pool_hits"] for d in xs)
    pk = sum(len(d.get("picks") or []) for d in xs)
    ph = sum(d.get("hits") or 0 for d in xs)
    return {"pool_days": len(xs), "pool_pct": round(h / n * 100, 1),
            "pool_picks_pct": round(ph / pk * 100, 1) if pk else None}


LIVE_BANDS = ((None, 8.0, "أقل من 8%"), (8.0, 12.0, "من 8% لـ 12%"), (12.0, None, "12% وأكتر"))
BAND_NEED = 30   # judged picks in a band before its own hit rate means anything


def bands(done):
    """2.52.3 team capability: تنبؤ grades its own promises by level. The judged picks are split by the chance that was
    booked for them (under 8%, 8-12%, 12%+), and each band shows how many really jumped against how many its own
    chances promised. If the model's ordering is real, the high band should jump more often than the low one. Information
    only: it changes no list, no chance and no rule, and a band with fewer than BAND_NEED picks is marked too early.
    Like any new idea it is unproven (one more trial for the multiple-testing bar)."""
    out = []
    for lo, hi, ar in LIVE_BANDS:
        xs = [x for d in done for x in d.get("picks") or [] if x.get("chance_pct") is not None and x.get("hit") is not None
              and (lo is None or float(x["chance_pct"]) >= lo) and (hi is None or float(x["chance_pct"]) < hi)]
        if not xs:
            continue
        n, h = len(xs), sum(1 for x in xs if x["hit"])
        exp = sum(float(x["chance_pct"]) for x in xs) / 100
        out.append({"band": ar, "n": n, "hits": h, "hit_pct": round(h / n * 100, 1), "exp_hits": round(exp, 1),
                    "exp_pct": round(exp / n * 100, 1), "early": n < BAND_NEED})
    return out


def luck(done):
    """2.21.0 team capability: تنبؤ checks its own record against its own promises. If every judged pick's chance
    were exactly right, how likely is a count of hits this low (or this high) by plain luck? Exact
    Poisson-binomial over the booked chances. Information only: it changes no list and no rule, and with few
    judged days almost any count is "luck"; a small p_low is a warning sign, not proof the model is broken."""
    ps = [min(max(float(x["chance_pct"]) / 100, 0.0), 1.0) for d in done for x in d.get("picks") or []
          if x.get("chance_pct") is not None and x.get("hit") is not None]
    if not ps:
        return {}
    h = sum(1 for d in done for x in d.get("picks") or [] if x.get("chance_pct") is not None and x.get("hit"))
    dist = [1.0]                      # dist[k] = P(k hits so far)
    for p in ps:
        nxt = [0.0] * (len(dist) + 1)
        for k, q in enumerate(dist):
            nxt[k] += q * (1 - p)
            nxt[k + 1] += q * p
        dist = nxt
    return {"exp_hits": round(sum(ps), 1), "luck_n": len(ps),
            "p_low_pct": round(min(sum(dist[:h + 1]), 1.0) * 100, 1),
            "p_high_pct": round(min(sum(dist[h:]), 1.0) * 100, 1)}


def tonight(st, day, picks, pool=None):
    """What the page shows for tonight. A list is booked once per day and never rewritten (forward test), so if
    the model was retrained after booking, tonight's fresh list can differ from the one that will be judged:
    then the page is told which list counts."""
    out = {"date": day, "picks": picks}
    if pool:
        out["pool"] = {"n": int(pool[0]), "of": int(pool[1])}
    booked = next((d for d in st.get("days") or [] if d.get("date") == day and not d.get("void")), None)
    if booked and {x["s"] for x in booked["picks"]} != {x["s"] for x in picks}:
        out["booked"] = [x["s"] for x in booked["picks"]]
    elif booked:   # 2.22.0: same list, but a retrain in between can move a chance (14.0% shown, 14.5% judged)
        bc = {x["s"]: x.get("chance_pct") for x in booked["picks"]}
        out["picks"] = [dict(x, booked_pct=bc[x["s"]]) if bc.get(x["s"]) is not None and bc[x["s"]] != x.get("chance_pct")
                        else x for x in picks]
    return out
