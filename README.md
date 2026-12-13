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

### One team (`engine/team.py`)

Each looks at an idea with a different lens, and every step is said in a shared room (tab "🤝 الفريق"):
- **Shadia, the validator** checks an idea on all of history (t bar, halves, years, costs, nudged numbers, unseen
  history). **Shady, the explorer** sends ideas from his studies with a predicted chance she clears them (his
  calibration is scored), then challenges every idea she clears with his own lens: the last two years, liquid
  stocks only, after costs, and not carried by its three best stocks. Only an idea both accept is followed on paper.
- When he fails one of hers she accepts, or disputes with her evidence and the paper record settles it (score kept).
  When she kills one of his he may appeal once, aimed at the check that failed; the appeal counts as one more test.
- Every followed idea is judged on its own paper trades (`idea_key` on the ideas book): a loser is retired and becomes
  a question for him; a winner over 20 trades (avg >= 0.40% net, t >= 1.65, the live-test bar) becomes a proposal for
  review only. Her precision on the forward record raises her own bar when it is poor. Claude's reviews of his drafts
  become lessons and go into his next drafts.
- The team may change only a whitelist of research settings within fixed bounds (`team.SETTINGS`), at most once a
  week each, every change logged with its reason and a version number and revertible (`team.revert`). No message is
  written by a model, and nothing in the team touches a trading rule, the account or money (`tests/test_team.py`).

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 360+ tests, ~90 s, no network needed (providers are mocked)
ruff check .                 # rules live in ruff.toml and are the same ones CI runs
python3 tools/selfcheck.py   # versions, strict JSON + sizes, stop < entry < target, no buy on a closed gate, no keys (CI runs it)
```

- Changing `docs/index.html`: bump `VERSION` and `UI_VERSION` together (CI checks they match) and add an entry to `CHANGES`.
- `tests/test_page_accessibility.py` fails if a form control has no accessible name.
- The boosted confidence model is stored as plain JSON trees, never pickle; loading a model file cannot run code.

**Understanding (`engine/understand.py`, 0.80.0).** For every idea that survived her check, Shadia works out at night from
five years of every stock's history (numbers only): which market it works in ("rising" = at least half the stocks above their
200-day average), whether a stronger signal is followed by a bigger move, and after how many days the effect shows.
She says it in the room; an odd answer goes to Shady's study queue as a question. From level 4 an
idea that only ever worked in one market state is not booked in the paper ideas book while the market is in the
other; from level 5 Shadia may check up to 6 ideas a round. His web study gets a short note of what the team has
learned (beliefs, lessons, understandings, today's market), so a new study builds on it. The room keeps 300
messages and 120 lessons. Nothing here touches a trading rule, the account or money.

**The council (`engine/council.py`, 0.85.0).** Two more colleagues, both plain numbers with no model and no extra Gemini
call. **Nader, the devil's advocate**, looks at night at every idea Shadia cleared and tries to break it three ways:
the edge must keep at least 40% after dropping its best 10% of months, it must still have t ≥ 2 when each calendar day
counts once (stocks move together), and it must still beat the baseline after costs when bought at the next open
(skipping a gap above 1.5%). A hole blocks the idea from ever becoming a rule proposal, joins Shady's review (so the
idea becomes disputed), and turns into a study question. Shady waits up to two days for Nader before he follows a fresh
idea. **Rashid, the strategist**, ranks the ideas by evidence, sets the order in which Shadia checks new ideas, puts the
team's own questions first in Shady's study queue and lists the open risks; he posts in the room only when the plan
changes. The owner can send a task to any of the four from the app ("مهمة جديدة"): a message that starts with
`[نادر @key]`, `[رشيد @key]` or `[شاديه @key]` on the same private ntfy topic goes to that member, at most two a
round; Rashid answers in the next round, Nader and Shadia at night. The home tab is now an isometric office that places
each of the four by what the files say they are doing. Nothing here touches a trading rule, the account or money.

**The designer (`engine/designer.py`, 0.86.0).** سليم audits the app itself (`docs/index.html`) every round, day and
night, from the page's own CSS against Apple's Human Interface Guidelines, Samsung One UI / Material and WCAG: touch
target height (44px), text contrast (4.5:1), the smallest font, how many font sizes, tabs in the bottom bar (5),
reduce-motion, physical vs logical left/right, and the gzip size the phone downloads. He may change only two design
settings himself, in `docs/design.json`: the smallest height of buttons and tabs (40-48px, off by default) and how much
lighter secondary text is (0-30%). A change is kept only if re-running the audit with it improves that check and
breaks no other, at most one a day; every change is logged and the owner can undo it ("[سليم] رجّع"), after which he
won't redo it on his own. Anything bigger is a proposal the owner approves or declines from the app; he never edits the
page's code, a trading rule or money. One grounded Gemini search a day in Shady's hours (two if the owner sent a topic)
for his design study, with sources.

**New tools, the inventor and projects (0.87.0).** Ideas could only describe one stock's own chart. `engine/context.py`
adds the market around it, built per day from all stocks with closes up to that day only (a test truncates the future):
`mkt_breadth` (share of stocks above their 50-day average), `mkt_ret5` (the median stock's 5-day move), `rel5` (the
stock against that median), `rank_ret20` and `rank_vol` (its rank among all stocks that day), plus `vol20` and `streak`
in `shady_mind.FEATURES`; every search (Shady's ideas, Shadia's evolution, Nader's checks) can use them. يوسف, the
inventor (`engine/inventor.py`), maps every pair of features the team ever combined and, once a night, invents at most
12 hypotheses where nobody looked: ideas that already work asked in a new market context, and untried pairs (the new
tools first). Each is scored on the training history only and counted in the team's tests (so the bar rises); the best
two join Shadia's population as founders, and nothing reaches the paper book without her strict check, the unseen
history and Nader. Projects (`engine/projects.py`): the owner sends "[مشروع] question"; Rashid splits it into study
(Shady, with sources), invention (Youssef: at most 6 hypotheses, the unseen-history verdict before anything is sent),
verdict (Shadia and Nader) and a conclusion with the next question. None of it calls a model or touches a trading rule
or money; the only model call is Shady's usual study of the question.

**The company (0.90.0).** `engine/company.py` turns the team into an org with a job card per member: title, department,
who they report to, a mission line, duties and two or three KPIs computed only from the team's own records against
fixed targets (too little data reads "لسه", never a guess), what they did today and what is next. Rashid reviews
everyone once a week on the night round (snapshot of every KPI, member of the week, a focus line for whoever missed a
target, 12 weeks kept) and screens Shady's own follow-up questions: one that cannot lead to an idea testable on EGX
prices and volumes leaves the queue, with the reason said in the room. Salim can now be told "keep working, show me
other ideas": the proposal waits a week and he brings another one, including ideas from his own design studies (one a
day, at most three waiting). No model call, trading rule, account or money is touched.

**The 1.0 redesign (1.0.0).** A new look for the whole app: five tabs at the bottom (Home, Opportunities with its trade
plan, My trades, Market, and System with the team house and the trust page), a large title per page that moves into the
bar on scroll, a segmented control for the two pages that share a tab, one type scale, 44 px touch targets, and a
desktop side rail. Speed: data files are no longer re-downloaded when they did not change (ETag revalidation in place
of `?t=` plus `no-store`), the research file is fetched only when the signals say it changed, the first open asks for
every file at once, the last data is kept in Cache Storage so the app opens on it at once (no more ~400 KB written to
localStorage each minute), only the tab on screen is drawn right away and the others when the phone is idle, and the
refresh is skipped while the app is in the background. No trading rule, account or money logic changed.
