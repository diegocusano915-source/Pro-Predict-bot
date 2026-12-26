import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from propredict_engine import (  # noqa: E402
    MatchResult, PredictionStore, build_form, grade_market,
    markets_from_matrix, predict, prediction_key, scoreline_matrix,
)

TODAY = date(2026, 12, 26)


def sample_results():
    results = []
    # Strong FC beats everyone; Weak FC loses to everyone.
    for i in range(6):
        d = TODAY - timedelta(days=7 * (i + 1))
        results.append(MatchResult("Strong FC", f"Mid {i}", 3, 0, d, "Test League"))
        results.append(MatchResult(f"Mid {i}", "Weak FC", 2, 0, d, "Test League"))
        results.append(MatchResult("Strong FC", "Weak FC", 4, 1, d, "Test League"))
    return results


class TestEngine(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        m = markets_from_matrix(scoreline_matrix(1.6, 1.1))
        self.assertAlmostEqual(m["home_win"] + m["draw"] + m["away_win"], 1.0, places=6)
        self.assertAlmostEqual(m["over_2.5"] + m["under_2.5"], 1.0, places=6)
        self.assertAlmostEqual(m["btts_yes"] + m["btts_no"], 1.0, places=6)

    def test_strong_team_favoured(self):
        pred = predict("Strong FC", "Weak FC", sample_results(), today=TODAY)
        self.assertGreater(pred.markets["home_win"], 0.6)
        self.assertGreater(pred.expected_home_goals, pred.expected_away_goals)
        self.assertGreaterEqual(pred.confidence, 4)

    def test_no_data_still_sane_and_low_confidence(self):
        pred = predict("Unknown A", "Unknown B", [], today=TODAY)
        self.assertAlmostEqual(
            pred.markets["home_win"] + pred.markets["draw"] + pred.markets["away_win"],
            1.0, places=6)
        self.assertLessEqual(pred.confidence, 2)
        self.assertIsNone(pred.markets["corners"])  # never invented

    def test_fair_odds_and_value(self):
        pred = predict("Strong FC", "Weak FC", sample_results(), today=TODAY)
        market, prob = pred.best_market
        self.assertAlmostEqual(pred.fair_odds(market), round(1 / prob, 2), places=2)
        self.assertGreater(pred.value(market, pred.fair_odds(market) * 1.2), 0)
        self.assertLess(pred.value(market, pred.fair_odds(market) * 0.8), 0)

    def test_elo_moves_with_results(self):
        forms = build_form(sample_results(), today=TODAY)
        self.assertGreater(forms["Strong FC"].elo, 1500)
        self.assertLess(forms["Weak FC"].elo, 1500)
        self.assertEqual(forms["Strong FC"].form_string, "WWWWW")

    def test_h2h_counted(self):
        pred = predict("Strong FC", "Weak FC", sample_results(), today=TODAY)
        self.assertEqual(pred.h2h["meetings"], 6)
        self.assertEqual(pred.h2h["home_wins"], 6)

    def test_ht_markets_present_and_lower_scoring(self):
        pred = predict("Strong FC", "Weak FC", sample_results(), today=TODAY)
        self.assertIn("ht_draw", pred.markets)
        self.assertLess(pred.markets["ht_over_1.5"], pred.markets["over_1.5"])


class TestGrading(unittest.TestCase):
    def test_grade_market(self):
        self.assertTrue(grade_market("home_win", 2, 1))
        self.assertFalse(grade_market("draw", 2, 1))
        self.assertTrue(grade_market("over_2.5", 2, 1))
        self.assertTrue(grade_market("under_3.5", 2, 1))
        self.assertTrue(grade_market("btts_yes", 1, 1))
        self.assertTrue(grade_market("home_over_1.5", 2, 0))
        self.assertTrue(grade_market("ht_draw", 2, 1, ht_home=1, ht_away=1))
        self.assertIsNone(grade_market("ht_draw", 2, 1))  # no HT score, no guess
        self.assertIsNone(grade_market("corners", 2, 1))


class TestStore(unittest.TestCase):
    def test_dedupe_and_grading(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PredictionStore(Path(tmp) / "state.json")
            key = prediction_key("Strong FC", "Weak FC", "2026-12-27", "home_win")
            pick = {"home": "Strong FC", "away": "Weak FC", "market": "home_win",
                    "match_date": "2026-12-27"}
            self.assertTrue(store.record(key, pick))
            self.assertFalse(store.record(key, pick))  # duplicate blocked
            self.assertTrue(store.already_posted(key))
            graded = store.grade_pending(
                [MatchResult("Strong FC", "Weak FC", 3, 0, TODAY)])
            self.assertEqual(len(graded), 1)
            self.assertEqual(graded[0]["status"], "won")
            summary = store.record_summary()
            self.assertEqual((summary["won"], summary["lost"], summary["pending"]), (1, 0, 0))
            self.assertEqual(summary["hit_rate"], 1.0)
            # Reload from disk keeps the record
            self.assertEqual(PredictionStore(Path(tmp) / "state.json")
                             .record_summary()["won"], 1)


if __name__ == "__main__":
    unittest.main()
