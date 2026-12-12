# إشارات البورصة (EGX signals)

Automated technical-analysis signals for the Egyptian Exchange, delivered as a self-updating web app and an Android app.

- **App:** https://ziadjksi-creator.github.io/egx-signals/
- **Android APK:** https://ziadjksi-creator.github.io/egx-signals/egx-signals.apk

## How it works

Three agents arranged as an executive pyramid (`engine/agents.py`):

| Level | Agent | Job |
|---|---|---|
| 3 | Executive (المدير التنفيذي) | market gate, bearish-pattern veto, risk limits, capital sizing; the only one that says "enter" |
| 2 | Analyst (المحلل) | weighs each stock's evidence with the pattern knowledge base; entry point, stop, targets, pending breakout levels |
| 1 | Scout (الكشاف) | every EGX stock: indicators, 21 candlesticks, 21 indicator events, 21 chart patterns; market breadth and regime |

`research_run.py` (daily, all ~223 EGX stocks, 10 years) measures how every pattern actually performed against the
same-day market average, learns on the first 70% of history and judges on the last 30%, then runs the whole
3-agent system on that unseen period and compares it with random stock picks on the same days.
Every indicator and pattern is computed causally; a test proves results on a shortened history equal the full run.

`run.py` runs every 15 minutes in the session and writes `docs/signals.json`; GitHub Pages serves `docs/`.
The Android app (`android/`) shows the same page and checks for new decisions every ~15 minutes in the background.

Fees assumed: 0.10% per side (0.05% stamp tax from law 153/2026 + 0.05% allowance for exchange/clearing fees).

**Not financial advice.** Signals are analytical; trades are placed manually in Thndr.

## Shady and Shadia: a living search

Shady studies (web research through Gemini). Shadia works the night shift and, besides checking his ideas, runs a
model-free evolutionary search (`engine/evolution.py`): a population of 20 ideas (up to three conditions on the
same safe features, plus a holding period) is born, mutated, mated, culled and remembered, a few generations every
round. She keeps a graveyard of dead ends, gets bored when progress stalls (more new blood), and learns which kinds
of change and which features led to ideas that survived. Her web-found founders come from Shady's studies.

What keeps it honest (each has a test in `tests/test_evolution.py`):
- the search trains only on history before a frozen cutoff (+ an embargo); an idea is judged on history after it,
  which grows with every real day and which the search never optimises against;
- every idea evaluated counts as a test and raises the bar (`shadia.t_required`): evolution changes where she looks,
  never how strict the judge is; fitness uses effective n (overlapping windows and same-day hits count once) and costs;
- what she learns about herself comes from verdicts on unseen history, fades each round and keeps an exploration floor;
- on pure noise it finds nothing; on an edge that existed only in the past, the holdout kills it.
Nothing here changes a trading rule: an idea that survives is only followed on paper.

### Shady grows (`engine/shady_growth.py`)

Shady's interests are learned from outcomes: topics are grouped into tags, a tag whose ideas survived Shadia's strict
check gets more of his time (smoothed, with a novelty bonus and a date-seeded exploration slot). What he studied is
re-read after 3, 7, 21 and 60 days and the new reading replaces the old one (history kept). His mood is computed from
the last judged ideas, and he writes one diary line a day. All of it only changes what he studies next; it cannot
touch the trading rules.

### Outlook (`engine/outlook.py`)

A calibrated probability that each stock, and an equal-weight market index, is higher in 5, 10 and 20 sessions. Trained on
the early years with a gap, calibrated and scored on the last two years it never saw, with skill judged over independent
blocks of dates. If it does not beat the plain base rate, every stock shows the base rate and the page says "no proven
edge". Every issued number goes in `data/outlook_log.json` and is scored against what really happened. Written daily by
`research_run.py` to `docs/outlook.json`.

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 190+ tests, ~90 s, no network needed (providers are mocked)
ruff check .                 # rules live in ruff.toml and are the same ones CI runs
```

- Changing `docs/index.html`: bump `VERSION` and `UI_VERSION` together (CI checks they match) and add an entry to `CHANGES`.
- `tests/test_page_accessibility.py` fails if a form control has no accessible name.
- The boosted confidence model is stored as plain JSON trees, never pickle; loading a model file cannot run code.
