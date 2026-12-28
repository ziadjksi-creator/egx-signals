"""2.88.0 lab: further out than a month, and the stocks the forecast «is right about». Rules written before each result, 28 Dec 2026.

Further out. 60 and 120 sessions, the same measures, LightGBM (2 seeds), a year's model saw only what was over before it. Net of costs, against the average
stock of the same nights, one value a separate period. Shown only if the rank correlation is above zero with t > 2, and the ten best beat the market, in
2019-2023 and in 2024 on. 60: 0.129 (t 5.1) and 0.073 (4.7); +3.7 (t 4.4) and +3.0 (3.0); 8 of 8 years: shown. 120: 0.055 (t 1.4), +1.8 (t 1.0) before
2024: not shown. engine/longview.py repeats the 60 once a week.

Right about. A call = the first night of a stay in the first 20 places, right = it made money after costs by think.leave. 153 stocks, about 50 calls each.
Odd calls against even calls: rank correlation 0.02. First half against second half: 0.07; the fifteen best went from 68 to 51 of 100, everybody made 55.
Pairs chosen by it: u -1.17 and -1.12 against -0.38 on 2020-2023. By the highest confidence among the first ten: -0.47, 55 of 100 won against 53; after 2024
57 against 59 and +3.7 against +4.1% a trade. Not better; shown as a second opinion because the owner asked to see it. duo.study repeats it every night.

Run: python tools/lab_longview.py frames.pkl [sessions]
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import longview  # noqa: E402

if __name__ == "__main__":
    with open(sys.argv[1], "rb") as f:
        frames = pickle.load(f)
    longview.H = int(sys.argv[2]) if len(sys.argv) > 2 else longview.H
    rep = longview.study(frames)[1]
    print(rep["parts"])
    for b in rep["bands"]:
        print(b)
