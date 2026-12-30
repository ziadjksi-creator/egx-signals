"""2.99.0: two questions from an outside review of the app (31 Dec 2026), answered on 2019-2026. Changes nothing.

    python3 tools/lab_stress.py frames.pkl scores.pkl

frames: {sym: ohlcv frame}; scores: the walk-forward 5-session score, a (date, sym) series or a frame with `s_h5`.
1. How much of فيلدي's record is left without its luck: engine/think.py `stress` (the research run repeats it every night).
2. Is a rise without volume a false one? Stocks in the best 10% of the forecast that rose 8% or more in 5 sessions, with the volume of those
   sessions under / over twice the 20 before, against the ones that did not rise. Over the market after costs, held by the page's rule."""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import referee, think  # noqa: E402


def rises(frames, score):
    P = think.panels(frames, score.unstack().index)
    pct, idx = think._pct(score, P), P["close"].index
    net = think.kept(P, pct)[0]
    net = net - np.nanmean(net, axis=1, keepdims=True)      # against the average ranked stock of the same night
    C, V = P["close"].ffill(), P["volume"]
    up = (C / C.shift(5) - 1).to_numpy(float)
    vol = (V.rolling(5).mean() / V.shift(5).rolling(20).mean()).to_numpy(float)
    late = np.asarray(idx >= "2019-01-01")
    out = {}
    for part, m in zip(("seen", "sealed"), referee.parts(idx.values.astype("datetime64[D]").astype(np.int64))):
        z = (m & late)[:, None] & np.isfinite(net) & (pct.to_numpy(float) >= 0.9)
        out[part] = {k: think._line(net[z & q]) for k, q in (("quiet", (up >= 0.08) & (vol < 1)), ("loud", (up >= 0.08) & (vol > 2)), ("none", up < 0.08))}
    return out


if __name__ == "__main__":
    fr, S = pickle.load(open(sys.argv[1], "rb")), pd.read_pickle(sys.argv[2])
    S = (S["s_h5"] if isinstance(S, pd.DataFrame) else S).dropna()
    for name, R in (("stress", think.stress(fr, S)), ("rises", rises(fr, S))):
        for part, z in R.items():
            for q, w in z.items():
                print(name, part, q, w)
