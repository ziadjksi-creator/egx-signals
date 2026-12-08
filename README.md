# إشارات البورصة (EGX signals)

Automated technical-analysis signals for the Egyptian Exchange, delivered as a self-updating web app and an Android app.

- **App:** https://ziadjksi-creator.github.io/egx-signals/
- **Android APK:** https://ziadjksi-creator.github.io/egx-signals/egx-signals.apk

## How it works

| Part | File | What it does |
|---|---|---|
| Researcher | `engine/indicators.py` | SMA, RSI (Wilder), MACD, ATR, volume ratio |
| Analyst | `engine/strategy.py` | 0-100 score from 5 factors, relative strength vs EGX30, market-regime filter, entry/stop/target |
| Decider | `engine/strategy.py` `decide()` | ranks, filters and sizes up to 2 positions from the capital |
| Backtest | `engine/backtest.py`, `backtest_run.py` | replays the exact live rules on real history and compares them with entering every day |

GitHub Actions run `run.py` every 10 minutes during the EGX session and `backtest_run.py` daily, then commit `docs/signals.json` and `docs/backtest.json`. GitHub Pages serves `docs/`, so the app updates itself without reinstalling. The Android app (`android/`) shows the same page and checks for new signals every ~15 minutes in the background.

Fees assumed: 0.10% per side (0.05% stamp tax from law 153/2026 + 0.05% allowance for exchange/clearing fees).

**Not financial advice.** Signals are analytical; trades are placed manually in Thndr.
