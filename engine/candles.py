"""Japanese candlestick patterns, vectorized. A flag at bar t uses bars t, t-1, t-2 and averages of earlier bars."""
import numpy as np
import pandas as pd


def _shift(a, k):
    out = np.full(len(a), np.nan)
    if k < len(a):
        out[k:] = a[: len(a) - k]
    return out


def candle_flags(df: pd.DataFrame) -> dict:
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-12)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    bull, bear = c > o, c < o
    o1, h1, l1, c1 = (_shift(x, 1) for x in (o, h, l, c))
    o2, c2 = _shift(o, 2), _shift(c, 2)
    body1, body2 = np.abs(c1 - o1), np.abs(c2 - o2)
    ab = pd.Series(body).rolling(20).mean().shift(1).to_numpy()  # typical body of the previous 20 bars
    ab1, ab2 = _shift(ab, 1), _shift(ab, 2)
    c6 = _shift(c, 6)
    down, up = c1 < c6, c1 > c6  # 5-day trend into yesterday
    doji = body <= 0.1 * rng
    with np.errstate(invalid="ignore"):
        f = {
            # bullish
            "hammer": down & ~doji & (lower >= 2 * body) & (upper <= 0.15 * rng),
            "inverted_hammer": down & ~doji & (upper >= 2 * body) & (lower <= 0.15 * rng),
            "dragonfly_doji": down & doji & (lower >= 0.6 * rng) & (upper <= 0.1 * rng),
            "bullish_engulfing": down & (c1 < o1) & bull & (o <= c1) & (c >= o1) & (body > body1),
            "piercing_line": down & (c1 < o1) & (body1 > ab1) & bull & (o < c1) & (c > (o1 + c1) / 2) & (c < o1),
            "morning_star": (c2 < o2) & (body2 > ab2) & (body1 <= 0.3 * body2) & bull & (c > (o2 + c2) / 2) & down,
            "three_white_soldiers": bull & (c1 > o1) & (c2 > o2) & (c > c1) & (c1 > c2) & (o > o1) & (o < c1)
            & (o1 > o2) & (o1 < c2) & (upper <= 0.3 * body) & (body > 0.5 * ab),
            "bullish_harami": down & (c1 < o1) & (body1 > ab1) & bull & (o > c1) & (c < o1) & (body <= 0.5 * body1),
            "tweezer_bottom": down & (c1 < o1) & bull & (np.abs(l - l1) <= 0.002 * c),
            "bullish_marubozu": bull & (body >= 0.9 * rng) & (body > ab),
            # neutral
            "doji": doji,
            # bearish
            "shooting_star": up & ~doji & (upper >= 2 * body) & (lower <= 0.15 * rng),
            "hanging_man": up & ~doji & (lower >= 2 * body) & (upper <= 0.15 * rng),
            "gravestone_doji": up & doji & (upper >= 0.6 * rng) & (lower <= 0.1 * rng),
            "bearish_engulfing": up & (c1 > o1) & bear & (o >= c1) & (c <= o1) & (body > body1),
            "dark_cloud_cover": up & (c1 > o1) & (body1 > ab1) & bear & (o > c1) & (c < (o1 + c1) / 2) & (c > o1),
            "evening_star": (c2 > o2) & (body2 > ab2) & (body1 <= 0.3 * body2) & bear & (c < (o2 + c2) / 2) & up,
            "three_black_crows": bear & (c1 < o1) & (c2 < o2) & (c < c1) & (c1 < c2) & (o < o1) & (o > c1)
            & (o1 < o2) & (o1 > c2) & (lower <= 0.3 * body) & (body > 0.5 * ab),
            "bearish_harami": up & (c1 > o1) & (body1 > ab1) & bear & (o < c1) & (c > o1) & (body <= 0.5 * body1),
            "tweezer_top": up & (c1 > o1) & bear & (np.abs(h - h1) <= 0.002 * c),
            "bearish_marubozu": bear & (body >= 0.9 * rng) & (body > ab),
        }
    return {k: np.asarray(v, dtype=bool) for k, v in f.items()}
