"""Swing pivots and chart patterns, computed in one causal forward pass.

A swing high/low at bar j needs K bars on each side, so it only becomes known at bar j + K.
At bar i the pass uses only pivots with j <= i - K, so every flag at i depends on data up to i.
A pattern "completes" on the day the close crosses its breakout level (that is the signal day).
"""
import bisect
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

K = 5           # pivot half-window (bars)
TOL = 0.03      # "equal" price levels
MAX_AGE = 40    # a formation's last pivot must be this recent
LIFE = 60       # bars a formation stays armed after its last pivot

BULL = ["double_bottom", "triple_bottom", "inv_head_shoulders", "asc_triangle", "sym_triangle", "falling_wedge",
        "desc_channel_breakout", "rectangle_breakout", "cup_handle", "resistance_breakout", "bull_flag",
        "asc_channel_bounce", "fib_bounce", "support_bounce", "rsi_bull_divergence"]
BEAR = ["double_top", "head_shoulders", "desc_triangle", "rising_wedge", "asc_channel_breakdown", "support_breakdown"]


def pivots(h, l, k=K):
    n = len(h)
    ph, pl = np.zeros(n, bool), np.zeros(n, bool)
    if n >= 2 * k + 1:
        ph[k:n - k] = sliding_window_view(h, 2 * k + 1).argmax(axis=1) == k
        pl[k:n - k] = sliding_window_view(l, 2 * k + 1).argmin(axis=1) == k
    return ph, pl


def _eq(a, b, tol=TOL):
    return abs(a - b) <= tol * max(abs(a), abs(b))


def _push(seq, j, price, typ):
    """Keep pivots alternating high/low; two in a row of the same type keep the more extreme one."""
    if seq and seq[-1][2] == typ:
        if (typ == "H" and price > seq[-1][1]) or (typ == "L" and price < seq[-1][1]):
            seq[-1] = (j, price, typ)
            return True
        return False
    seq.append((j, price, typ))
    return True


def _line(p, q, x):
    return p[1] + (q[1] - p[1]) * (x - p[0]) / (q[0] - p[0])


def _form(name, d, exp, level=None, line=None, stop=None, height=None):
    return {"name": name, "dir": d, "level": level, "line": line, "stop": stop, "height": height, "exp": exp,
            "done": False}


def _lvl(f, x):
    return f["level"] if f["line"] is None else _line(f["line"][0], f["line"][1], x)


def _levels(prices, tol=0.02, min_touch=2, top=8):
    """Price levels touched by >= min_touch pivots (within tol), deduplicated, highest `top` kept."""
    s, out = sorted(prices), []
    for x in s:
        cnt = bisect.bisect_right(s, x * (1 + tol)) - bisect.bisect_left(s, x * (1 - tol))
        if cnt >= min_touch and (not out or x > out[-1] * (1 + tol)):
            out.append(x)
    return out[-top:]


def _formations(seq, i):
    """Formations implied by the latest pivots. Returns (formations, resistances, supports, channel)."""
    F, chan = [], None
    hs_all, ls_all = [], []
    for p in reversed(seq):
        if i - p[0] > 250:
            break
        (hs_all if p[2] == "H" else ls_all).append(p[1])
    res, sup = _levels(hs_all), _levels(ls_all)
    if len(seq) < 3 or i - seq[-1][0] > MAX_AGE:
        return F, res, sup, chan
    exp = seq[-1][0] + LIFE

    # bottoms end at the most recent low (one lower high after it is allowed)
    base = seq if seq[-1][2] == "L" else (seq[:-1] if len(seq) >= 4 else None)
    after = None if base is seq else seq[-1]
    if base is not None and len(base) >= 3:
        L1, H, L2 = base[-3:]
        lo = min(L1[1], L2[1])
        if (_eq(L1[1], L2[1]) and H[1] >= 1.04 * max(L1[1], L2[1]) and 10 <= L2[0] - L1[0] <= 120
                and (after is None or after[1] < H[1])):
            F.append(_form("double_bottom", 1, exp, level=H[1], stop=lo, height=H[1] - lo))
        if len(base) >= 5:
            A, H1, B, H2, C = base[-5:]
            lows = (A[1], B[1], C[1])
            m, neck = sum(lows) / 3, max(H1[1], H2[1])
            if (all(abs(x - m) <= TOL * m for x in lows) and neck >= 1.04 * max(lows) and C[0] - A[0] <= 180
                    and (after is None or after[1] < neck)):
                F.append(_form("triple_bottom", 1, exp, level=neck, stop=min(lows), height=neck - min(lows)))
            if B[1] < 0.97 * min(A[1], C[1]) and _eq(A[1], C[1], 0.05) and C[0] - A[0] <= 180:
                F.append(_form("inv_head_shoulders", 1, exp, line=(H1, H2), stop=C[1],
                               height=_line(H1, H2, B[0]) - B[1]))

    # tops end at the most recent high
    tb = seq if seq[-1][2] == "H" else (seq[:-1] if len(seq) >= 4 else None)
    after = None if tb is seq else seq[-1]
    if tb is not None and len(tb) >= 3:
        H1, L, H2 = tb[-3:]
        hi = max(H1[1], H2[1])
        if (_eq(H1[1], H2[1]) and L[1] <= 0.96 * min(H1[1], H2[1]) and 10 <= H2[0] - H1[0] <= 120
                and (after is None or after[1] > L[1])):
            F.append(_form("double_top", -1, exp, level=L[1], stop=hi, height=hi - L[1]))
        if len(tb) >= 5:
            A, L1, B, L2, C = tb[-5:]
            if B[1] > 1.03 * max(A[1], C[1]) and _eq(A[1], C[1], 0.05) and C[0] - A[0] <= 180:
                F.append(_form("head_shoulders", -1, exp, line=(L1, L2), stop=C[1], height=B[1] - _line(L1, L2, B[0])))

    # two highs + two lows: triangles, wedges, channels, rectangles
    if len(seq) >= 4 and seq[-1][0] - seq[-4][0] <= 150:
        t4 = seq[-4:]
        hs, ls = [p for p in t4 if p[2] == "H"], [p for p in t4 if p[2] == "L"]
        if len(hs) == 2 and len(ls) == 2:
            (H1, H2), (L1, L2) = hs, ls
            top, bot = max(H1[1], H2[1]), min(L1[1], L2[1])
            flat_h, flat_l = _eq(H1[1], H2[1], 0.02), _eq(L1[1], L2[1], 0.02)
            rise_h, fall_h = H2[1] >= 1.02 * H1[1], H2[1] <= 0.98 * H1[1]
            rise_l, fall_l = L2[1] >= 1.02 * L1[1], L2[1] <= 0.98 * L1[1]
            sh = (H2[1] / H1[1] - 1) / (H2[0] - H1[0])
            sl = (L2[1] / L1[1] - 1) / (L2[0] - L1[0])
            if flat_h and rise_l:
                F.append(_form("asc_triangle", 1, exp, level=top, stop=L2[1], height=top - L1[1]))
            if flat_l and fall_h:
                F.append(_form("desc_triangle", -1, exp, level=bot, stop=H2[1], height=H1[1] - bot))
            if fall_h and rise_l:
                F.append(_form("sym_triangle", 1, exp, line=(H1, H2), stop=L2[1], height=H1[1] - L1[1]))
            if fall_h and fall_l:
                r = sh / sl
                if r > 1.3:
                    F.append(_form("falling_wedge", 1, exp, line=(H1, H2), stop=L2[1], height=H1[1] - L1[1]))
                elif 0.7 <= r <= 1.3:
                    F.append(_form("desc_channel_breakout", 1, exp, line=(H1, H2), stop=L2[1], height=H1[1] - L1[1]))
            if rise_h and rise_l:
                r = sl / sh
                if r > 1.3:
                    F.append(_form("rising_wedge", -1, exp, line=(L1, L2), stop=H2[1], height=H2[1] - L2[1]))
                elif 0.7 <= r <= 1.3:
                    F.append(_form("asc_channel_breakdown", -1, exp, line=(L1, L2), stop=H2[1], height=H2[1] - L2[1]))
                    chan = {"line": (L1, L2), "exp": exp, "height": H2[1] - L2[1]}
            if flat_h and flat_l and min(H1[1], H2[1]) - max(L1[1], L2[1]) >= 0.05 * max(L1[1], L2[1]):
                F.append(_form("rectangle_breakout", 1, exp, level=top, stop=bot, height=top - bot))

    # cup and handle: H1, L (cup bottom), H2 (rim), Lh (handle low)
    if len(seq) >= 4:
        H1, Lc, H2, Lh = seq[-4:]
        if (H1[2], Lc[2], H2[2], Lh[2]) == ("H", "L", "H", "L"):
            depth = (H1[1] - Lc[1]) / H1[1]
            if (0.12 <= depth <= 0.5 and _eq(H1[1], H2[1], 0.05) and Lc[0] - H1[0] >= 15 and H2[0] - Lc[0] >= 15
                    and Lh[1] >= H2[1] - 0.4 * (H2[1] - Lc[1]) and 3 <= Lh[0] - H2[0] <= 30):
                rim = max(H1[1], H2[1])
                F.append(_form("cup_handle", 1, exp, level=rim, stop=Lh[1], height=rim - Lc[1]))
    return F, res, sup, chan


def _flag_setup(seq, h, l, i, end):
    """Bull flag: >=15% pole into a pivot high, then a 5-25 bar pullback holding above half the pole.
    `end` is the last bar included in the flag body (i-1 for a breakout check at i, i for a pending check)."""
    hp = next((p for p in reversed(seq) if p[2] == "H"), None)
    if hp is None or hp[0] < 15 or not 5 <= i - hp[0] <= 25:
        return None
    pole_low = l[hp[0] - 15: hp[0] + 1].min()
    if hp[1] < 1.15 * pole_low or end < hp[0] + 1:
        return None
    seg_h, seg_l = h[hp[0] + 1: end + 1].max(), l[hp[0] + 1: end + 1].min()
    if seg_h <= hp[1] and seg_l >= hp[1] - 0.5 * (hp[1] - pole_low):
        return hp[1], seg_l, hp[1] - pole_low
    return None


def chart_flags(df, d):
    """Returns (flags, pending_setups_at_last_bar, levels_of_patterns_completed_at_last_bar)."""
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    rsi = d["rsi"].to_numpy(dtype=float)
    vr = d["vol_ratio"].to_numpy(dtype=float)
    n = len(c)
    flags = {k: np.zeros(n, bool) for k in BULL + BEAR}
    last_hits = {}
    ph, pl = pivots(h, l)
    seq, F, res, sup, chan = [], [], [], [], None

    def hit(name, i, level=None, stop=None, height=None):
        flags[name][i] = True
        if i == n - 1:
            last_hits[name] = {"level": level, "stop": stop, "target": (level + height) if level and height else None}

    for i in range(n):
        j = i - K
        changed, new_low_j = False, None
        if j >= 0 and (ph[j] or pl[j]):
            if ph[j] and pl[j]:
                order = ["L", "H"] if (not seq or seq[-1][2] == "H") else ["H", "L"]
            else:
                order = ["H"] if ph[j] else ["L"]
            for typ in order:
                if _push(seq, j, h[j] if typ == "H" else l[j], typ):
                    changed = True
                    if typ == "L":
                        new_low_j = j
        if changed:
            F, res, sup, chan = _formations(seq, i)
        if i == 0:
            continue
        ci, cp = c[i], c[i - 1]
        for f in F:
            if f["done"] or i > f["exp"]:
                continue
            lv, lp = _lvl(f, i), _lvl(f, i - 1)
            if (f["dir"] > 0 and ci > lv and cp <= lp) or (f["dir"] < 0 and ci < lv and cp >= lp):
                f["done"] = True
                hit(f["name"], i, lv, f["stop"], f["height"] if f["dir"] > 0 else None)
        for R in res:
            if ci > R >= cp and vr[i] >= 1.5:
                hit("resistance_breakout", i, R)
        for S in sup:
            if ci < S <= cp and vr[i] >= 1.5:
                hit("support_breakdown", i, S)
            if S * 0.985 <= l[i] <= S * 1.015 and ci > S and ci > o[i]:
                hit("support_bounce", i, S, min(l[i], S * 0.97))
        if chan is not None and i <= chan["exp"]:
            lo_line = _line(chan["line"][0], chan["line"][1], i)
            if l[i] <= lo_line * 1.01 and ci > lo_line and ci > o[i]:
                hit("asc_channel_bounce", i, lo_line, l[i], chan["height"])
        fs = _flag_setup(seq, h, l, i, i - 1)
        if fs and ci > fs[0] >= cp:
            hit("bull_flag", i, fs[0], fs[1], fs[2])
        if len(seq) >= 2 and seq[-1][2] == "H" and seq[-2][2] == "L":
            Lp, Hp = seq[-2], seq[-1]
            if Hp[1] >= 1.15 * Lp[1] and 1 <= i - Hp[0] <= 30:
                rng = Hp[1] - Lp[1]
                z_hi, z_lo = Hp[1] - 0.5 * rng, Hp[1] - 0.618 * rng
                seg_min = l[Hp[0] + 1: i].min() if i > Hp[0] + 1 else np.inf
                if seg_min >= z_lo * 0.98 and z_lo * 0.98 <= l[i] <= z_hi and ci > o[i] and ci > z_lo:
                    hit("fib_bounce", i, z_lo, z_lo * 0.97, Hp[1] - z_lo)
        if new_low_j is not None:
            prev = next((p for p in reversed(seq) if p[2] == "L" and p[0] < new_low_j), None)
            if (prev and new_low_j - prev[0] <= 60 and l[new_low_j] < prev[1]
                    and rsi[new_low_j] > rsi[prev[0]] + 3 and rsi[prev[0]] < 40):
                hit("rsi_bull_divergence", i, None, l[new_low_j])

    pending = []
    if n >= 2:
        i = n - 1
        for f in F:
            if f["dir"] > 0 and not f["done"] and i <= f["exp"]:
                lv = _lvl(f, i)
                if 0.9 * lv <= c[i] <= lv:
                    pending.append({"pattern": f["name"], "trigger": lv, "stop": f["stop"],
                                    "target": lv + f["height"] if f["height"] else None})
        for R in res:
            if 0.92 * R <= c[i] <= R:
                pending.append({"pattern": "resistance_breakout", "trigger": R, "stop": None, "target": None})
        fs = _flag_setup(seq, h, l, i, i)
        if fs and c[i] <= fs[0]:
            pending.append({"pattern": "bull_flag", "trigger": fs[0], "stop": fs[1], "target": fs[0] + fs[2]})
    return flags, pending, last_hits
