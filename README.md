# Pro-Predict-bot

Football prediction bot with a real model — no random odds, no random
confidence, no invented form.

## Engine (`propredict_engine.py`)
- Expected goals from recency-weighted attack/defence rates (shrunk to
  league average on thin samples), home edge, Elo gap, and H2H scoring
  tendency when there are 3+ meetings.
- Poisson scoreline matrix with Dixon-Coles low-score correction.
- Markets derived from the matrix: 1X2, double chance, Over/Under
  0.5–4.5, BTTS, team totals, half-time 1X2/totals.
- Confidence 1–5 from model probability + sample size.
- Odds shown are **model fair odds** (1/probability), labelled as such —
  not bookmaker prices. `value()` compares against a real price.
- Corners are reported unavailable until a corner data source exists.
  The engine never invents a market it has no data for.

## Bot (`bot.py`)
Dry-run by default; posting needs `--post` and env credentials.

```bash
pip install -r requirements.txt
python bot.py preview          # dry-run previews (no secrets needed)
python bot.py preview --post   # publish, dedupe-protected
python bot.py recap            # recaps of real results (correct winner/draw)
python bot.py grade            # grade pending picks, print W/L record
```

Run from cron Mon/Wed/Fri instead of a 24/7 process, e.g.
`0 8 * * 1,3,5 cd /path && python bot.py preview --post`.

Dedupe + grading state lives in `.propredict_state.json` (gitignored):
the same fixture/market is never posted twice, and settled picks build
a public win/loss record.

## Data (freemium)
TheSportsDB free tier: recent results + next fixtures for EPL, La Liga,
Serie A, Bundesliga, Ligue 1, UCL. Free-tier limits mean form/H2H
samples are shallow; confidence is docked automatically when they are.
Optional OpenRouter key only rewrites model facts into prose — it never
supplies the prediction.

## Security
`.env` is gitignored; use `.env.example`. A real `.env` was committed
in this repo's history before this change: **rotate the site password
and API keys that were in it**, and purge history if the repo is/was
public. Deleting the file from the working tree does not un-leak it.

## Tests
```bash
python -m unittest discover -s tests -v
```
