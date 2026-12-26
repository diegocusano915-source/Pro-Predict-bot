"""ProPredict bot - real engine edition.

Default is DRY-RUN: prints predictions, posts nothing, needs no secrets.
Posting requires the explicit --post flag plus credentials in the
environment (never in the repo). Run it from cron (Mon/Wed/Fri) instead
of keeping a process alive 24/7.

  python bot.py preview            # dry-run weekend/midweek previews
  python bot.py preview --post     # actually post (dedupe-protected)
  python bot.py recap              # dry-run recaps of real results
  python bot.py grade              # grade pending picks, print record
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date, timedelta

import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv optional; real env vars work without it
    pass

from propredict_engine import (
    MatchResult, Prediction, PredictionStore, grade_market, predict,
    prediction_key,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("propredict")

SITE_URL = os.getenv("PROPREDICT_URL", "https://propredict-app.onrender.com")
EMAIL = os.getenv("PROPREDICT_EMAIL", "")
PASSWORD = os.getenv("PROPREDICT_PASSWORD", "")
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "")  # was misnamed GEMINI_API_KEY
SPORTSDB_KEY = os.getenv("THESPORTSDB_API_KEY", "123")  # free demo key
STATE_PATH = os.getenv("PROPREDICT_STATE", ".propredict_state.json")

LEAGUES = [
    ("English Premier League", "4328"),
    ("Spanish La Liga", "4335"),
    ("Italian Serie A", "4332"),
    ("German Bundesliga", "4331"),
    ("French Ligue 1", "4334"),
    ("UEFA Champions League", "4480"),
]


# ---------------- data (TheSportsDB free tier) ----------------

def _get_json(url: str) -> dict:
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                return resp.json()
            log.warning("GET %s -> %s", url.split("?")[0], resp.status_code)
        except requests.RequestException as exc:
            log.warning("GET failed (%s): %s", attempt + 1, exc)
    return {}


def _parse_result(event: dict, league: str) -> MatchResult | None:
    try:
        home_goals = int(event["intHomeScore"])
        away_goals = int(event["intAwayScore"])
    except (KeyError, TypeError, ValueError):
        return None
    played = None
    try:
        played = date.fromisoformat(event.get("dateEvent") or "")
    except ValueError:
        pass
    return MatchResult(event.get("strHomeTeam", "?"), event.get("strAwayTeam", "?"),
                       home_goals, away_goals, played, league)


def fetch_recent_results(days_back: int = 45) -> list[MatchResult]:
    cutoff = date.today() - timedelta(days=days_back)
    results: list[MatchResult] = []
    for league, league_id in LEAGUES:
        data = _get_json(
            f"https://www.thesportsdb.com/api/v1/json/{SPORTSDB_KEY}"
            f"/eventspastleague.php?id={league_id}")
        for event in data.get("events") or []:
            parsed = _parse_result(event, league)
            if parsed and (parsed.played_on is None or parsed.played_on >= cutoff):
                results.append(parsed)
    return results


def fetch_upcoming(days_ahead: int = 5) -> list[dict]:
    horizon = date.today() + timedelta(days=days_ahead)
    fixtures = []
    for league, league_id in LEAGUES:
        data = _get_json(
            f"https://www.thesportsdb.com/api/v1/json/{SPORTSDB_KEY}"
            f"/eventsnextleague.php?id={league_id}")
        for event in data.get("events") or []:
            try:
                when = date.fromisoformat(event.get("dateEvent") or "")
            except ValueError:
                continue
            if date.today() <= when <= horizon:
                fixtures.append({
                    "home": event.get("strHomeTeam", "?"),
                    "away": event.get("strAwayTeam", "?"),
                    "league": league,
                    "date": when.isoformat(),
                })
    return fixtures


# ---------------- optional AI wording (facts come from the model) ----------------

def ai_rewrite(facts: str) -> str | None:
    if not OPENROUTER_KEY:
        return None
    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENROUTER_KEY}",
                     "Content-Type": "application/json"},
            json={"model": os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001"),
                  "messages": [{"role": "user", "content":
                                "Rewrite as a short, direct football analyst note. "
                                "Use ONLY these facts, invent nothing, no markdown:\n" + facts}],
                  "max_tokens": 300},
            timeout=30)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
        log.warning("OpenRouter -> %s", resp.status_code)
    except (requests.RequestException, KeyError, IndexError) as exc:
        log.warning("AI rewrite failed, using model text: %s", exc)
    return None


# ---------------- posting ----------------

def login() -> str | None:
    if not EMAIL or not PASSWORD:
        log.error("PROPREDICT_EMAIL / PROPREDICT_PASSWORD not set")
        return None
    try:
        resp = requests.post(f"{SITE_URL}/api/auth/login",
                             json={"email": EMAIL, "password": PASSWORD}, timeout=15)
        if resp.status_code in (200, 201):
            return resp.json().get("token")
        log.error("Login failed: HTTP %s", resp.status_code)
    except requests.RequestException as exc:
        log.error("Login error: %s", exc)
    return None


def post_prediction(token: str, payload: dict) -> bool:
    try:
        resp = requests.post(f"{SITE_URL}/api/admin/predictions", json=payload,
                             headers={"Authorization": f"Bearer {token}"}, timeout=15)
        if resp.status_code in (200, 201):
            return True
        log.error("Post failed HTTP %s: %s", resp.status_code, resp.text[:200])
    except requests.RequestException as exc:
        log.error("Post error: %s", exc)
    return False


def build_payload(pred: Prediction) -> tuple[str, dict]:
    market, prob = pred.best_market
    text = ai_rewrite(pred.summary()) or pred.summary()
    payload = {
        "sport": "Football",
        "league": pred.league,
        "match_name": f"{pred.home} vs {pred.away}",
        "prediction": f"{text}\n\nPrediction: {market.replace('_', ' ').title()} "
                      f"({prob:.0%} model probability)",
        # Model fair odds, labelled as such - never presented as bookmaker odds.
        "odds": f"{pred.fair_odds(market):.2f} (model fair)",
        "confidence": pred.confidence,
        "match_date": pred.match_date,
    }
    return market, payload


# ---------------- commands ----------------

def cmd_preview(post: bool, limit: int) -> int:
    results = fetch_recent_results()
    fixtures = fetch_upcoming()
    if not fixtures:
        log.warning("No upcoming fixtures in window")
        return 1
    predictions = [predict(f["home"], f["away"], results, f["league"], f["date"])
                   for f in fixtures]
    # Strongest model angles first; thin-data picks sink via confidence.
    predictions.sort(key=lambda p: (p.confidence, p.best_market[1]), reverse=True)
    store = PredictionStore(STATE_PATH)
    token = login() if post else None
    if post and not token:
        return 1
    posted = 0
    for pred in predictions[:limit]:
        market, payload = build_payload(pred)
        key = prediction_key(pred.home, pred.away, pred.match_date, market)
        print(f"\n{pred.summary()}")
        print(f"  H2H: {pred.h2h}")
        if store.already_posted(key):
            print("  SKIP duplicate (already recorded)")
            continue
        if not post:
            print("  DRY-RUN: not posted (use --post to publish)")
            continue
        if post_prediction(token, payload):
            store.record(key, {"home": pred.home, "away": pred.away,
                               "league": pred.league, "match_date": pred.match_date,
                               "market": market,
                               "probability": round(pred.best_market[1], 4),
                               "confidence": pred.confidence})
            posted += 1
            print("  POSTED")
    print(f"\nDone. {'Posted ' + str(posted) if post else 'Dry-run only'}; "
          f"record: {store.record_summary()}")
    return 0


def recap_text(r: MatchResult) -> str:
    if r.home_goals > r.away_goals:
        outcome = f"{r.home} beat {r.away}"
    elif r.away_goals > r.home_goals:
        outcome = f"{r.away} beat {r.home} away from home"
    else:
        outcome = f"{r.home} and {r.away} drew"
    return f"{outcome} {r.home_goals}-{r.away_goals} in the {r.league}."


def cmd_recap(post: bool, limit: int) -> int:
    results = sorted(fetch_recent_results(days_back=4),
                     key=lambda r: r.played_on or date.min, reverse=True)[:limit]
    if not results:
        log.warning("No recent results")
        return 1
    store = PredictionStore(STATE_PATH)
    token = login() if post else None
    if post and not token:
        return 1
    for r in results:
        text = ai_rewrite(recap_text(r)) or recap_text(r)
        print(f"\nRecap: {r.home} {r.home_goals}-{r.away_goals} {r.away}\n  {text}")
        if not post:
            print("  DRY-RUN: not posted")
            continue
        key = prediction_key(r.home, r.away, str(r.played_on), "recap")
        if store.already_posted(key):
            print("  SKIP duplicate recap")
            continue
        payload = {"sport": "Football", "league": r.league,
                   "match_name": f"Recap: {r.home} vs {r.away}",
                   "prediction": text, "odds": "N/A", "confidence": 1,
                   "match_date": str(r.played_on)}
        if post_prediction(token, payload):
            store.record(key, {"home": r.home, "away": r.away, "market": "recap",
                               "match_date": str(r.played_on)})
            # Recaps are not picks; keep them out of the win/loss record.
            store.data["predictions"][key]["status"] = "recap"
            store.save()
            print("  POSTED")
    return 0


def cmd_grade() -> int:
    store = PredictionStore(STATE_PATH)
    graded = store.grade_pending(fetch_recent_results())
    for pick in graded:
        print(f"{pick['status'].upper()}: {pick['home']} vs {pick['away']} "
              f"{pick['market']} (FT {pick.get('final_score')})")
    print(f"Record: {store.record_summary()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preview", "recap", "grade"])
    parser.add_argument("--post", action="store_true",
                        help="actually publish (default: dry-run)")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args(argv)
    if args.command == "preview":
        return cmd_preview(args.post, args.limit)
    if args.command == "recap":
        return cmd_recap(args.post, args.limit)
    return cmd_grade()


if __name__ == "__main__":
    sys.exit(main())
