import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proposed_method.detectors import (
    canonicalize_answer,
    combine_weights,
    compute_bottom_penalized_confidence,
    compute_drift_weight,
    compute_novelty_weight,
    compute_oscillation_weight,
    compute_verbatim_loop_weight,
    extract_math_entities,
    normalize_trial_answer,
)


class VerbatimLoopTests(unittest.TestCase):
    def test_no_history_is_zero(self):
        chunk = " ".join(f"w{i}" for i in range(20))
        w, r = compute_verbatim_loop_weight(chunk, "", n=15)
        self.assertEqual(w, 0.0)
        self.assertEqual(r, 0.0)

    def test_repeated_block_is_one(self):
        words = [f"tok{i:02d}" for i in range(20)]
        block = " ".join(words)
        history = "lead in " + block
        w, r = compute_verbatim_loop_weight(block, history, n=15, threshold=0.60)
        self.assertGreaterEqual(r, 0.60)
        self.assertEqual(w, 1.0)

    def test_novel_chunk_is_zero(self):
        hist = " ".join(f"a{i}" for i in range(20))
        chunk = " ".join(f"b{i}" for i in range(20))
        w, r = compute_verbatim_loop_weight(chunk, hist, n=15)
        self.assertEqual(w, 0.0)
        self.assertLess(r, 0.60)


class NoveltyTests(unittest.TestCase):
    def test_extract_numbers_fracs_eq(self):
        text = r"We have 6 and 6.0 then \frac{12}{2} and 3 + 4 = 7."
        ents = extract_math_entities(text)
        self.assertIn("6", ents)
        self.assertIn("7", ents)
        self.assertTrue(any(e.startswith("3+4=") for e in ents) or "3+4=7" in ents)

    def test_no_new_entities_weights_one(self):
        chunk = "So the total is still 8 and 8 again."
        w, nu, seen, _ = compute_novelty_weight(chunk, seen_entities={"8"})
        self.assertEqual(nu, 0.0)
        self.assertEqual(w, 1.0)
        self.assertIn("8", seen)

    def test_new_entity_weights_zero(self):
        chunk = "Now add 15 more apples."
        w, nu, seen, _ = compute_novelty_weight(chunk, seen_entities={"8"})
        self.assertGreater(nu, 0.0)
        self.assertEqual(w, 0.0)
        self.assertIn("15", seen)

    def test_trigram_fallback_when_no_numbers(self):
        first = "the theory suggests a unique equilibrium concept"
        w1, nu1, _, tri = compute_novelty_weight(first, seen_entities=set())
        self.assertEqual(w1, 0.0)
        self.assertGreater(nu1, 0.0)
        repeat = first
        w2, nu2, _, _ = compute_novelty_weight(repeat, seen_entities=set(), seen_trigrams=tri)
        self.assertEqual(nu2, 0.0)
        self.assertEqual(w2, 1.0)

    def test_comma_numbers_and_multi_operand_eq(self):
        text = "Adding together: 50,000 + 7,500 = 57,500 and 20 - 4 - 4 = 12."
        ents = extract_math_entities(text)
        self.assertIn("50000", ents)
        self.assertIn("7500", ents)
        self.assertIn("57500", ents)
        self.assertNotIn("0", ents)
        self.assertIn("50000+7500=57500", ents)
        self.assertIn("20-4-4=12", ents)
        self.assertNotIn("4-4=12", ents)

    def test_currency_percent_and_unicode_latex_ops(self):
        text = r"Cost is $5 + $3 = $8, rate 60 ÷ 15 = 4, and 5 \times 9\% = 45\%."
        ents = extract_math_entities(text)
        self.assertIn("5+3=8", ents)
        self.assertIn("60/15=4", ents)
        self.assertIn("5*9=45", ents)

    def test_nested_and_dt_latex_fractions(self):
        text = r"We get \dfrac{12}{2} and \tfrac{1}{4} and \frac{\sqrt{2}}{2}."
        ents = extract_math_entities(text)
        self.assertIn("6", ents)
        self.assertIn("0.25", ents)
        self.assertIn(r"\sqrt{2}/2", ents)

    def test_symbolic_latex_and_algebraic_equations(self):
        text = r"Volume is \( V = \pi r^2 h \), subscript \( a_0 \), and 2x + 3 = 7 with 3^2 = 9."
        ents = extract_math_entities(text)
        self.assertIn(r"V=\pir^2h", ents)
        self.assertIn("a_0", ents)
        self.assertIn("2x+3=7", ents)
        self.assertIn("3^2=9", ents)

    def test_latex_single_number_deduplicates_with_plain_number(self):
        chunk = r"Still \( 6.0 \) and \( 6 \)."
        w, nu, _, _ = compute_novelty_weight(chunk, seen_entities={"6"})
        self.assertEqual(nu, 0.0)
        self.assertEqual(w, 1.0)
        ents = extract_math_entities(r"\( \dfrac{12}{2} \)")
        self.assertEqual(ents, {"6", "12", "2"})


class OscillationTests(unittest.TestCase):
    def test_canonical_six(self):
        a = canonicalize_answer(r"\boxed{6.0}")
        b = canonicalize_answer(r"\boxed{\frac{12}{2}}")
        c = canonicalize_answer(r"\boxed{6}")
        self.assertEqual(a, "6")
        self.assertEqual(b, "6")
        self.assertEqual(c, "6")

    def test_probe_brace_prefix(self):
        self.assertEqual(normalize_trial_answer("{6}"), "6")
        self.assertEqual(normalize_trial_answer("{6.0}"), "6")

    def test_ping_pong_detected(self):
        w, hit = compute_oscillation_weight("5", ["5", "6"])
        self.assertTrue(hit)
        self.assertEqual(w, 0.8)

    def test_new_answer_not_oscillation(self):
        w, hit = compute_oscillation_weight("7", ["5", "6"])
        self.assertFalse(hit)
        self.assertEqual(w, 0.0)

    def test_repeat_same_as_prev_not_oscillation(self):
        w, hit = compute_oscillation_weight("6", ["5", "6"])
        self.assertFalse(hit)
        self.assertEqual(w, 0.0)


class ConfidenceTests(unittest.TestCase):
    def test_geomean_min_mix(self):
        probs = [1.0, 1.0, 0.01]
        c = compute_bottom_penalized_confidence(probs=probs)
        geomean = math.exp((0 + 0 + math.log(0.01)) / 3)
        expected = 0.7 * geomean + 0.3 * 0.01
        self.assertAlmostEqual(c, expected, places=8)

    def test_drift_when_flat(self):
        w, delta = compute_drift_weight(0.4, 0.5)
        self.assertLessEqual(delta, 0)
        self.assertAlmostEqual(w, 0.5 * (1 - 0.4))

    def test_no_drift_when_rising(self):
        w, delta = compute_drift_weight(0.8, 0.5)
        self.assertGreater(delta, 0)
        self.assertEqual(w, 0.0)

    def test_first_step_no_drift(self):
        w, delta = compute_drift_weight(0.3, None)
        self.assertEqual(w, 0.0)
        self.assertIsNone(delta)


class CombineTests(unittest.TestCase):
    def test_max_over_active_only(self):
        weights = {"m1": 1.0, "m2": 0.0, "m3": 0.8, "m4": 0.2}
        self.assertEqual(combine_weights(weights, ["m2"]), 0.0)
        self.assertEqual(combine_weights(weights, ["m1", "m2"]), 1.0)
        self.assertEqual(combine_weights(weights, ["m3", "m4"]), 0.8)


if __name__ == "__main__":
    unittest.main()
