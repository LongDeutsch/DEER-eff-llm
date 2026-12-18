import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from types import SimpleNamespace

from proposed_method.detectors import (
    canonicalize_answer,
    combine_weights,
    compute_bottom_penalized_confidence,
    compute_drift_weight,
    compute_logprob_volatility,
    compute_novelty_weight,
    compute_oscillation_weight,
    compute_trial_stagnation,
    compute_tecd_information_value,
    compute_think_volatility,
    compute_verbatim_loop_weight,
    decide_tecd_exit,
    extract_math_entities,
    normalize_trial_answer,
    update_tecd_divergence,
)
from proposed_method.run_io import (
    ACTIVE_DETECTORS,
    build_metadata,
    needs_logprobs,
    needs_probe,
    needs_think_logprobs,
    uses_crc,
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
        w2, hit2 = compute_oscillation_weight("8", ["5", "6", "7"])
        self.assertFalse(hit2)
        self.assertEqual(w2, 0.0)

    def test_single_repeat_is_one_hit_and_stops_at_fourth_step(self):
        # [5, 6, 6, 6] with oscillation_hits_stop=2 -> 1st hit at step 3, 2nd hit (stop) at step 4
        hist = []
        hits = []
        for ans in ["5", "6", "6", "6"]:
            w, hit = compute_oscillation_weight(ans, hist)
            hits.append((w, hit))
            hist.append(ans)
        self.assertEqual(hits, [(0.0, False), (0.0, False), (0.8, True), (0.8, True)])
        self.assertEqual(sum(1 for _, h in hits if h), 2)

    def test_oscillation_sequence_stops_at_fourth_step(self):
        # [5, 6, 5, 6] with oscillation_hits_stop=2 -> 1st hit at step 3, 2nd hit (stop) at step 4
        hist = []
        hits = []
        for ans in ["5", "6", "5", "6"]:
            w, hit = compute_oscillation_weight(ans, hist)
            hits.append((w, hit))
            hist.append(ans)
        self.assertEqual(hits, [(0.0, False), (0.0, False), (0.8, True), (0.8, True)])
        self.assertEqual(sum(1 for _, h in hits if h), 2)

    def test_repeat_from_start_stops_at_third_step(self):
        # [6, 6, 6] with oscillation_hits_stop=2 -> hits at steps 2 and 3
        hist = []
        hits = []
        for ans in ["6", "6", "6"]:
            w, hit = compute_oscillation_weight(ans, hist)
            hits.append((w, hit))
            hist.append(ans)
        self.assertEqual(hits, [(0.0, False), (0.8, True), (0.8, True)])
        self.assertEqual(sum(1 for _, h in hits if h), 2)

    def test_trial_stagnation_separates_oscillation_and_repetition(self):
        # Ping-pong: 5 -> 6 -> 5 -> 6 classifies as oscillation
        self.assertEqual(compute_trial_stagnation("5", ["5", "6"]), (0.8, "oscillation"))
        self.assertEqual(compute_trial_stagnation("6", ["5", "6", "5"]), (0.8, "oscillation"))
        # Consecutive repeat: 6 -> 6 -> 6 classifies as repetition
        self.assertEqual(compute_trial_stagnation("6", ["6"]), (0.8, "repetition"))
        self.assertEqual(compute_trial_stagnation("6", ["5", "6"]), (0.8, "repetition"))
        # New answer: none
        self.assertEqual(compute_trial_stagnation("7", ["5", "6"]), (0.0, "none"))
        self.assertEqual(compute_trial_stagnation("", ["5", "6"]), (0.0, "none"))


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


class TECDTests(unittest.TestCase):
    def test_information_value_zero_volatility_equals_confidence(self):
        probs = [0.8, 0.8, 0.8]
        v_k, c_k, sigma_trial = compute_tecd_information_value(probs=probs, alpha=0.30, gamma=1.0)
        self.assertAlmostEqual(c_k, 0.8, places=8)
        self.assertAlmostEqual(sigma_trial, 0.0, places=8)
        self.assertAlmostEqual(v_k, c_k, places=8)

    def test_information_value_discounts_high_volatility(self):
        probs = [1.0, 1.0, 0.01]
        v_k, c_k, sigma_trial = compute_tecd_information_value(probs=probs, alpha=0.30, gamma=1.0)
        lps = [math.log(p) for p in probs]
        mean_lp = sum(lps) / len(lps)
        expected_c = 0.70 * math.exp(mean_lp) + 0.30 * 0.01
        expected_sigma = math.sqrt(sum((lp - mean_lp) ** 2 for lp in lps) / len(lps))
        expected_v = expected_c * math.exp(-1.0 * expected_sigma)
        self.assertAlmostEqual(c_k, expected_c, places=8)
        self.assertAlmostEqual(sigma_trial, expected_sigma, places=8)
        self.assertAlmostEqual(v_k, expected_v, places=8)
        self.assertLess(v_k, c_k)

    def test_vllm_logprobs_extraction_skips_opening_brace_for_trial(self):
        # Token 0 is '{' (skipped), tokens 1 and 2 are answer digits
        logprobs_list = [
            {10: SimpleNamespace(logprob=-0.001)},
            {20: SimpleNamespace(logprob=-0.10), 99: SimpleNamespace(logprob=-2.0)},
            {30: SimpleNamespace(logprob=-0.30), 98: SimpleNamespace(logprob=-0.01)},
        ]
        v_k, c_k, sigma = compute_tecd_information_value(
            logprobs_list=logprobs_list,
            token_ids=[10, 20, 30],
            alpha=0.30,
            gamma=1.0,
            skip_first=True,
        )
        expected_sigma = compute_logprob_volatility(logprobs=[-0.10, -0.30])
        self.assertAlmostEqual(sigma, expected_sigma, places=8)
        expected_c = 0.70 * math.exp(-0.20) + 0.30 * math.exp(-0.30)
        self.assertAlmostEqual(c_k, expected_c, places=8)
        self.assertAlmostEqual(v_k, expected_c * math.exp(-expected_sigma), places=8)

    def test_think_volatility_includes_first_token_and_guards_short_chunks(self):
        self.assertIsNone(compute_think_volatility(logprobs=[]))
        self.assertIsNone(compute_think_volatility(logprobs=[-0.05]))
        sigma_loop = compute_think_volatility(logprobs=[-0.01, -0.02, -0.01, -0.015])
        self.assertIsNotNone(sigma_loop)
        self.assertLess(sigma_loop, 0.08)
        sigma_normal = compute_think_volatility(logprobs=[-0.01, -0.80, -0.05, -0.60])
        self.assertIsNotNone(sigma_normal)
        self.assertGreater(sigma_normal, 0.08)

    def test_divergence_update_init_progress_and_stagnation(self):
        # k = 1 initialization: W_1 = 0, m_stag = 0
        w1, m1, dv1, eta1, weight1 = update_tecd_divergence(
            v_k=0.50, v_prev=None, delta_t=200, w_prev=0.0, m_stag_prev=0, delta_min=0.01
        )
        self.assertEqual((w1, m1, dv1, eta1, weight1), (0.0, 0, None, None, 0.0))

        # k = 2 stagnation (delta_V = 0.005 <= 0.01): W_2 = 0 + 250, m_stag = 1
        w2, m2, dv2, eta2, weight2 = update_tecd_divergence(
            v_k=0.505, v_prev=0.50, delta_t=250, w_prev=w1, m_stag_prev=m1, delta_min=0.01
        )
        self.assertAlmostEqual(w2, 250.0)
        self.assertEqual(m2, 1)
        self.assertAlmostEqual(dv2, 0.005)
        self.assertAlmostEqual(eta2, 0.005 / 250)
        self.assertEqual(weight2, 1.0)

        # k = 3 progress (delta_V = 0.15 > 0.01): m_stag resets to 0, W_3 stays 250
        w3, m3, dv3, eta3, weight3 = update_tecd_divergence(
            v_k=0.655, v_prev=0.505, delta_t=150, w_prev=w2, m_stag_prev=m2, delta_min=0.01
        )
        self.assertAlmostEqual(w3, 250.0)
        self.assertEqual(m3, 0)
        self.assertAlmostEqual(dv3, 0.15)
        self.assertAlmostEqual(eta3, 0.15 / 150)
        self.assertEqual(weight3, 0.0)

        # k = 4 drop with delta_t = 0 does not divide by zero
        w4, m4, dv4, eta4, weight4 = update_tecd_divergence(
            v_k=0.60, v_prev=0.655, delta_t=0, w_prev=w3, m_stag_prev=m3, delta_min=0.01
        )
        self.assertAlmostEqual(w4, 250.0)
        self.assertEqual(m4, 1)
        self.assertEqual(eta4, 0.0)
        self.assertEqual(weight4, 1.0)

    def test_decide_tecd_exit_rules(self):
        # Churning Stop requires ALL three: T_k >= T_min, W_k >= W_max, m_stag >= M
        self.assertIsNone(
            decide_tecd_exit(t_k=400, w_k=600, m_stag=3, sigma_think_k=0.3, sigma_think_prev=0.3, t_min=512, w_max=512, m_stag_stop=3)
        )
        self.assertIsNone(
            decide_tecd_exit(t_k=800, w_k=400, m_stag=3, sigma_think_k=0.3, sigma_think_prev=0.3, t_min=512, w_max=512, m_stag_stop=3)
        )
        self.assertIsNone(
            decide_tecd_exit(t_k=800, w_k=600, m_stag=2, sigma_think_k=0.3, sigma_think_prev=0.3, t_min=512, w_max=512, m_stag_stop=3)
        )
        self.assertEqual(
            decide_tecd_exit(t_k=800, w_k=600, m_stag=3, sigma_think_k=0.3, sigma_think_prev=0.3, t_min=512, w_max=512, m_stag_stop=3),
            "tecd_churning_exit",
        )

        # Loop Collapse requires two consecutive chunks < tau_vol
        self.assertIsNone(
            decide_tecd_exit(t_k=300, w_k=0, m_stag=0, sigma_think_k=0.04, sigma_think_prev=None, tau_vol=0.08)
        )
        self.assertIsNone(
            decide_tecd_exit(t_k=300, w_k=0, m_stag=0, sigma_think_k=0.04, sigma_think_prev=0.20, tau_vol=0.08)
        )
        self.assertEqual(
            decide_tecd_exit(t_k=300, w_k=0, m_stag=0, sigma_think_k=0.04, sigma_think_prev=0.05, tau_vol=0.08),
            "tecd_loop_collapse_exit",
        )

        # Hard Budget Cap: T_k >= B_max
        self.assertEqual(
            decide_tecd_exit(t_k=4096, w_k=0, m_stag=0, sigma_think_k=0.3, sigma_think_prev=0.3, b_max=4096),
            "tecd_budget_cap",
        )


class RunIOCompatibilityTests(unittest.TestCase):
    def test_m5_mode_capabilities_and_existing_modes_unchanged(self):
        self.assertEqual(ACTIVE_DETECTORS["m5"], {"m5"})
        self.assertEqual(ACTIVE_DETECTORS["full"], {"m1", "m2", "m3", "m4"})
        self.assertTrue(needs_probe("m5"))
        self.assertTrue(needs_logprobs("m5"))
        self.assertTrue(needs_think_logprobs("m5"))
        self.assertFalse(uses_crc("m5"))

        for existing in ("m0", "m0_af", "m1", "m2", "m3", "m4", "m1_m2", "m3_m4", "full"):
            self.assertFalse(needs_think_logprobs(existing))

    def test_existing_run_ids_are_preserved(self):
        m1_args = SimpleNamespace(
            mode="m1",
            model_name_or_path="./DeepSeek-R1-Distill-Qwen-1.5B",
            dataset="gsm8k",
            split="test",
            num_samples=0,
            seed=42,
            max_len=16000,
            temperature=0.0,
            top_p=1.0,
            think_ratio=0.9,
            max_judge_steps=10,
            block_tokens=512,
            af=1,
            w_ref=300.0,
            lambda_plus=0.95,
            lambda_low=0.0,
            ngram_n=15,
            ngram_overlap_thr=0.60,
            loop_cycles_stop=2,
            m1_action="direct_af",
            m1_nudge_str="\nStop circular thinking. Think differently.\n",
            oscillation_hits_stop=2,
        )
        meta_m1 = build_metadata(m1_args, "run_method.py")
        self.assertEqual(meta_m1["run_id"], "7440fc159c75")
        self.assertNotIn("tecd_alpha", meta_m1)

        m5_args = SimpleNamespace(**vars(m1_args))
        m5_args.mode = "m5"
        m5_args.tecd_b_max = 14400
        meta_m5 = build_metadata(m5_args, "run_method.py")
        self.assertEqual(meta_m5["tecd_alpha"], 0.30)
        self.assertEqual(meta_m5["tecd_gamma"], 1.0)
        self.assertNotIn("w_ref", meta_m5)
        self.assertNotIn("calibration", meta_m5)

        m5_args_alt = SimpleNamespace(**vars(m5_args))
        m5_args_alt.tecd_w_max = 1024.0
        meta_m5_alt = build_metadata(m5_args_alt, "run_method.py")
        self.assertNotEqual(meta_m5["run_id"], meta_m5_alt["run_id"])
        self.assertEqual(build_metadata(m5_args, "run_method.py")["run_id"], meta_m5["run_id"])

        m3_args = SimpleNamespace(**vars(m1_args))
        m3_args.mode = "m3"
        meta_m3 = build_metadata(m3_args, "run_method.py")
        self.assertEqual(meta_m3["repetition_hits_stop"], 3)
        self.assertEqual(meta_m3["m3_min_think_tokens"], 512)
        self.assertNotIn("tecd_alpha", meta_m3)
        self.assertNotIn("repetition_hits_stop", meta_m1)
        self.assertNotIn("m3_min_think_tokens", meta_m1)

        m3_args_alt = SimpleNamespace(**vars(m3_args))
        m3_args_alt.repetition_hits_stop = 4
        meta_m3_alt = build_metadata(m3_args_alt, "run_method.py")
        self.assertNotEqual(meta_m3["run_id"], meta_m3_alt["run_id"])


if __name__ == "__main__":
    unittest.main()
