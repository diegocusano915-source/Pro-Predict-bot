"""ProPredict real prediction engine.

No random odds, no random confidence. Probabilities come from a
Poisson scoreline model whose expected goals are estimated from recent
results (attack/defence rates, recency-weighted), blended with an Elo
rating gap and head-to-head history. Markets are derived from the
scoreline matrix. Anything the data cannot support (e.g. corners
without corner data) is reported as unavailable instead of invented.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

MAX_GOALS = 10
LEAGUE_AVG_GOALS = 1.35  # per team per match, prior when sample is thin
HOME_EDGE = 1.12
HT_GOAL_SHARE = 0.45  # share of goals typically scored before half-time


@dataclass
class MatchResult:
    home: str
    away: str
    home_goals: int
    away_goals: int
    played_on: date | None = None
    league: str = ""


@dataclass
class TeamForm:
    team: str
    played: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    goals_for: float = 0.0      # recency-weighted
    goals_against: float = 0.0  # recency-weighted
    weight: float = 0.0
    elo: float = 1500.0
    last_results: list[str] = field(default_factory=list)

    @property
    def attack(self) -> float:
        """Goals scored per match, shrunk toward league average."""
        prior_w = 3.0
        return (self.goals_for + LEAGUE_AVG_GOALS * prior_w) / (self.weight + prior_w)

    @property
    def defence(self) -> float:
        """Goals conceded per match, shrunk toward league average."""
        prior_w = 3.0
        return (self.goals_against + LEAGUE_AVG_GOALS * prior_w) / (self.weight + prior_w)

    @property
    def form_string(self) -> str:
        return "".join(self.last_results[-5:]) or "no recent data"


def _recency_weight(played_on: date | None, today: date) -> float:
    if played_on is None:
        return 0.7
    age_days = max(0, (today - played_on).days)
    return 0.5 ** (age_days / 60.0)  # 60-day half-life


def build_form(results: list[MatchResult], today: date | None = None) -> dict[str, TeamForm]:
    """Aggregate form + Elo from real results, oldest first for Elo."""
    today = today or date.today()
    forms: dict[str, TeamForm] = {}

    def get(team: str) -> TeamForm:
        return forms.setdefault(team, TeamForm(team=team))

    for r in sorted(results, key=lambda x: x.played_on or date.min):
        home, away = get(r.home), get(r.away)
        w = _recency_weight(r.played_on, today)
        for team, gf, ga in ((home, r.home_goals, r.away_goals),
                             (away, r.away_goals, r.home_goals)):
            team.played += 1
            team.goals_for += gf * w
            team.goals_against += ga * w
            team.weight += w
            team.wins += gf > ga
            team.draws += gf == ga
            team.losses += gf < ga
            team.last_results.append("W" if gf > ga else "D" if gf == ga else "L")
        # Elo update with goal-difference multiplier
        expected_home = 1.0 / (1.0 + 10 ** (-(home.elo + 60 - away.elo) / 400.0))
        actual_home = 1.0 if r.home_goals > r.away_goals else 0.5 if r.home_goals == r.away_goals else 0.0
        gd = abs(r.home_goals - r.away_goals)
        k = 24.0 * (1.0 + 0.25 * max(0, gd - 1))
        delta = k * (actual_home - expected_home)
        home.elo += delta
        away.elo -= delta
    return forms


def head_to_head(results: list[MatchResult], home: str, away: str) -> dict:
    meetings = [r for r in results if {r.home, r.away} == {home, away}]
    home_wins = sum(1 for r in meetings
                    if (r.home == home and r.home_goals > r.away_goals)
                    or (r.away == home and r.away_goals > r.home_goals))
    draws = sum(1 for r in meetings if r.home_goals == r.away_goals)
    return {
        "meetings": len(meetings),
        "home_wins": home_wins,
        "draws": draws,
        "away_wins": len(meetings) - home_wins - draws,
        "avg_goals": (sum(r.home_goals + r.away_goals for r in meetings) / len(meetings)
                      if meetings else None),
    }


def expected_goals(home: TeamForm, away: TeamForm, h2h: dict | None = None) -> tuple[float, float]:
    lam_home = home.attack * (away.defence / LEAGUE_AVG_GOALS) * HOME_EDGE
    lam_away = away.attack * (home.defence / LEAGUE_AVG_GOALS) / HOME_EDGE
    # Elo gap nudges expected goals (capped, so it cannot dominate form)
    elo_gap = max(-200.0, min(200.0, home.elo + 60 - away.elo))
    lam_home *= 1.0 + elo_gap / 2000.0
    lam_away *= 1.0 - elo_gap / 2000.0
    # H2H scoring tendency, only with a real sample
    if h2h and h2h.get("meetings", 0) >= 3 and h2h.get("avg_goals"):
        total = lam_home + lam_away
        blended = 0.8 * total + 0.2 * h2h["avg_goals"]
        if total > 0:
            lam_home *= blended / total
            lam_away *= blended / total
    return (max(0.15, min(4.5, lam_home)), max(0.15, min(4.5, lam_away)))


def _poisson(k: int, lam: float) -> float:
    return math.exp(-lam) * lam ** k / math.factorial(k)


def scoreline_matrix(lam_home: float, lam_away: float, rho: float = -0.08) -> list[list[float]]:
    """Poisson matrix with Dixon-Coles low-score correction."""
    matrix = [[_poisson(i, lam_home) * _poisson(j, lam_away)
               for j in range(MAX_GOALS + 1)] for i in range(MAX_GOALS + 1)]
    # Dixon-Coles tau for 0-0, 1-0, 0-1, 1-1
    matrix[0][0] *= 1 - lam_home * lam_away * rho
    matrix[1][0] *= 1 + lam_away * rho
    matrix[0][1] *= 1 + lam_home * rho
    matrix[1][1] *= 1 - rho
    total = sum(sum(row) for row in matrix)
    return [[p / total for p in row] for row in matrix]


def markets_from_matrix(m: list[list[float]]) -> dict[str, float]:
    def total(pred) -> float:
        return sum(m[i][j] for i in range(MAX_GOALS + 1)
                   for j in range(MAX_GOALS + 1) if pred(i, j))

    home = total(lambda i, j: i > j)
    draw = total(lambda i, j: i == j)
    away = total(lambda i, j: i < j)
    markets = {
        "home_win": home, "draw": draw, "away_win": away,
        "home_or_draw": home + draw, "away_or_draw": away + draw,
        "home_or_away": home + away,
        "btts_yes": total(lambda i, j: i > 0 and j > 0),
    }
    markets["btts_no"] = 1 - markets["btts_yes"]
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        markets[f"over_{line}"] = total(lambda i, j, l=line: i + j > l)
        markets[f"under_{line}"] = 1 - markets[f"over_{line}"]
    for line in (0.5, 1.5, 2.5):
        markets[f"home_over_{line}"] = total(lambda i, j, l=line: i > l)
        markets[f"away_over_{line}"] = total(lambda i, j, l=line: j > l)
    return markets


def half_time_markets(lam_home: float, lam_away: float) -> dict[str, float]:
    m = scoreline_matrix(lam_home * HT_GOAL_SHARE, lam_away * HT_GOAL_SHARE)
    base = markets_from_matrix(m)
    return {f"ht_{k}": base[k] for k in
            ("home_win", "draw", "away_win", "over_0.5", "over_1.5", "under_1.5", "btts_yes")}


@dataclass
class Prediction:
    home: str
    away: str
    league: str
    match_date: str
    expected_home_goals: float
    expected_away_goals: float
    markets: dict[str, float]
    sample_size: int
    h2h: dict

    @property
    def best_market(self) -> tuple[str, float]:
        # Only meaningful pick markets; exclude near-certainties
        # (over 0.5, under 4.5...) - a pick must mean something.
        pickable = ("home_win", "draw", "away_win", "home_or_draw",
                    "away_or_draw", "btts_yes", "btts_no", "over_1.5",
                    "under_1.5", "over_2.5", "under_2.5", "over_3.5",
                    "home_over_1.5", "away_over_1.5", "ht_home_win", "ht_draw", "ht_away_win")
        candidates = {k: self.markets[k] for k in pickable
                      if self.markets.get(k) is not None and self.markets[k] <= 0.92}
        return max(candidates.items(), key=lambda kv: kv[1])

    @property
    def confidence(self) -> int:
        """1-5 from model probability and how much data backs it."""
        _, prob = self.best_market
        score = prob
        if self.sample_size < 6:
            score -= 0.12
        elif self.sample_size < 12:
            score -= 0.05
        if score >= 0.75:
            level = 5
        elif score >= 0.65:
            level = 4
        elif score >= 0.55:
            level = 3
        elif score >= 0.45:
            level = 2
        else:
            level = 1
        # Thin data caps confidence no matter what the model says.
        if self.sample_size < 6:
            level = min(level, 2)
        elif self.sample_size < 12:
            level = min(level, 3)
        return level

    def fair_odds(self, market: str) -> float:
        """Model fair price (1/probability). NOT a bookmaker price."""
        p = self.markets[market]
        return round(1.0 / p, 2) if p > 0 else float("inf")

    def value(self, market: str, bookmaker_odds: float) -> float:
        """Expected value per unit stake vs a real bookmaker price."""
        return self.markets[market] * bookmaker_odds - 1.0

    def summary(self) -> str:
        market, prob = self.best_market
        label = market.replace("_", " ").title()
        return (f"{self.home} vs {self.away}: model xG "
                f"{self.expected_home_goals:.2f}-{self.expected_away_goals:.2f}, "
                f"best angle {label} at {prob:.0%} "
                f"(fair odds {self.fair_odds(market):.2f}, confidence {self.confidence}/5, "
                f"based on {self.sample_size} recent results). "
                f"1X2: {self.markets['home_win']:.0%}/{self.markets['draw']:.0%}/"
                f"{self.markets['away_win']:.0%}, Over 2.5 {self.markets['over_2.5']:.0%}, "
                f"BTTS {self.markets['btts_yes']:.0%}.")


def predict(home: str, away: str, results: list[MatchResult],
            league: str = "", match_date: str = "",
            today: date | None = None) -> Prediction:
    forms = build_form(results, today=today)
    home_form = forms.get(home, TeamForm(team=home))
    away_form = forms.get(away, TeamForm(team=away))
    h2h = head_to_head(results, home, away)
    lam_home, lam_away = expected_goals(home_form, away_form, h2h)
    markets = markets_from_matrix(scoreline_matrix(lam_home, lam_away))
    markets.update(half_time_markets(lam_home, lam_away))
    # Corners need corner data; without it they stay unavailable, never invented.
    markets["corners"] = None  # type: ignore[assignment]
    sample = home_form.played + away_form.played
    return Prediction(home, away, league, match_date, lam_home, lam_away,
                      markets, sample, h2h)


# ---------------- dedupe + grading store ----------------

def prediction_key(home: str, away: str, match_date: str, market: str) -> str:
    raw = f"{home.strip().lower()}|{away.strip().lower()}|{match_date}|{market}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


class PredictionStore:
    """Local JSON store: prevents duplicate posts, grades picks, keeps record."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data = {"predictions": {}}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError):
                self.data = {"predictions": {}}

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)

    def already_posted(self, key: str) -> bool:
        return key in self.data["predictions"]

    def record(self, key: str, payload: dict) -> bool:
        """Returns False (and records nothing) if this pick already exists."""
        if key in self.data["predictions"]:
            return False
        self.data["predictions"][key] = {**payload, "status": "pending",
                                         "recorded_at": datetime.now().isoformat(timespec="seconds")}
        self.save()
        return True

    def grade_pending(self, results: list[MatchResult]) -> list[dict]:
        graded = []
        by_fixture = {(r.home.lower(), r.away.lower()): r for r in results}
        for key, pick in self.data["predictions"].items():
            if pick.get("status") != "pending":
                continue
            result = by_fixture.get((pick["home"].lower(), pick["away"].lower()))
            if result is None:
                continue
            won = grade_market(pick["market"], result.home_goals, result.away_goals,
                               ht_home=pick.get("_ht_home_goals"),
                               ht_away=pick.get("_ht_away_goals"))
            if won is None:
                continue
            pick["status"] = "won" if won else "lost"
            pick["final_score"] = f"{result.home_goals}-{result.away_goals}"
            graded.append({"key": key, **pick})
        if graded:
            self.save()
        return graded

    def record_summary(self) -> dict:
        picks = list(self.data["predictions"].values())
        won = sum(1 for p in picks if p.get("status") == "won")
        lost = sum(1 for p in picks if p.get("status") == "lost")
        pending = sum(1 for p in picks if p.get("status") == "pending")
        settled = won + lost
        return {"won": won, "lost": lost, "pending": pending,
                "hit_rate": (won / settled if settled else None)}


def grade_market(market: str, home_goals: int, away_goals: int,
                 ht_home: int | None = None, ht_away: int | None = None) -> bool | None:
    """True/False for a settled market, None if it cannot be graded."""
    if market.startswith("ht_"):
        if ht_home is None or ht_away is None:
            return None
        return grade_market(market[3:], ht_home, ht_away)
    total = home_goals + away_goals
    simple = {
        "home_win": home_goals > away_goals,
        "draw": home_goals == away_goals,
        "away_win": home_goals < away_goals,
        "home_or_draw": home_goals >= away_goals,
        "away_or_draw": away_goals >= home_goals,
        "home_or_away": home_goals != away_goals,
        "btts_yes": home_goals > 0 and away_goals > 0,
        "btts_no": home_goals == 0 or away_goals == 0,
    }
    if market in simple:
        return simple[market]
    for prefix, value in (("over_", total), ("home_over_", home_goals),
                          ("away_over_", away_goals)):
        if market.startswith(prefix):
            return value > float(market[len(prefix):])
    if market.startswith("under_"):
        return total < float(market[len("under_"):])
    return None  # e.g. corners without corner data: never guess
