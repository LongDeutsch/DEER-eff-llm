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
    compute_probe_geomean,
    decide_m3_osc_action,
    decide_pace_exit,
    decide_pace_opt_exit,
    decide_tecd_exit,
    pace_opt_confirmed,
    pace_opt_progressed,
    pace_progressed,
    update_pace_budget,
    extract_math_entities,
    leaky_accum,
    extract_token_prob_entries,
    format_m3_osc_nudge,
    format_m3_rep_confirm,
    probe_confidence_is_weak,
    repetition_lock_followed_switch,
    normalize_trial_answer,
    summarize_token_prob_entries,
    update_tecd_divergence,
)
from proposed_method.run_io import (
    ACTIVE_DETECTORS,
    BASELINE_MODES,
    build_metadata,
    dumps_token_probs,
    needs_logprobs,
    needs_probe,
    needs_think_logprobs,
    uses_crc,
)
from utils.exit_guards import close_open_think, has_complete_boxed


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

    def test_independent_oscillation_and_repetition_weights(self):
        w_osc, kind_osc = compute_trial_stagnation(
            "5", ["5", "6"], oscillation_weight=0.4, repetition_weight=0.9
        )
        self.assertEqual(kind_osc, "oscillation")
        self.assertEqual(w_osc, 0.4)
        w_rep, kind_rep = compute_trial_stagnation(
            "6", ["5", "6"], oscillation_weight=0.4, repetition_weight=0.9
        )
        self.assertEqual(kind_rep, "repetition")
        self.assertEqual(w_rep, 0.9)

    def test_legacy_shared_weight_wrapper_still_uses_one_value(self):
        w, hit = compute_oscillation_weight("5", ["5", "6"], weight=0.55)
        self.assertTrue(hit)
        self.assertEqual(w, 0.55)
        w2, hit2 = compute_oscillation_weight("6", ["5", "6"], weight=0.55)
        self.assertTrue(hit2)
        self.assertEqual(w2, 0.55)


class M3OscActionTests(unittest.TestCase):
    def test_format_nudge_inserts_both_answers(self):
        text = format_m3_osc_nudge("5", "6")
        self.assertIn("5", text)
        self.assertIn("6", text)
        self.assertIn("oscillating", text.lower())

    def test_format_confirm_names_the_locked_answer(self):
        text = format_m3_rep_confirm("12")
        self.assertIn("12", text)
        self.assertIn("confirm", text.lower())
        self.assertTrue(text.startswith("\n"))
        self.assertTrue(text.endswith("\n"))

    def test_recent_switch_and_weak_probe_proxies(self):
        self.assertTrue(repetition_lock_followed_switch(["5", "6", "6", "6"], "6"))
        self.assertFalse(repetition_lock_followed_switch(["6", "6", "6"], "6"))
        self.assertTrue(repetition_lock_followed_switch(["5", "6"], "6"))
        self.assertTrue(probe_confidence_is_weak(0.2, 0.5))
        self.assertFalse(probe_confidence_is_weak(0.8, 0.5))
        self.assertFalse(probe_confidence_is_weak(0.2, 0.0))
        self.assertFalse(probe_confidence_is_weak(None, 0.5))

    def test_progress_never_stops(self):
        self.assertIsNone(
            decide_m3_osc_action(
                thinking_tokens=2000,
                min_think_tokens=512,
                oscillation_hits=0,
                repetition_hits=0,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="none",
                nudges=0,
            )
        )

    def test_below_min_think_never_acts(self):
        self.assertIsNone(
            decide_m3_osc_action(
                thinking_tokens=400,
                min_think_tokens=512,
                oscillation_hits=5,
                repetition_hits=5,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="oscillation",
                nudges=0,
            )
        )

    def test_repetition_confirms_before_commit(self):
        self.assertEqual(
            decide_m3_osc_action(
                thinking_tokens=800,
                min_think_tokens=512,
                oscillation_hits=0,
                repetition_hits=3,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="repetition",
                nudges=0,
                rep_confirms=0,
            ),
            "repetition_confirm",
        )
        self.assertEqual(
            decide_m3_osc_action(
                thinking_tokens=800,
                min_think_tokens=512,
                oscillation_hits=0,
                repetition_hits=4,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="repetition",
                nudges=0,
                rep_confirms=1,
                suspicious_lock=False,
            ),
            "repetition_exit",
        )

    def test_suspicious_lock_extends_after_confirm(self):
        self.assertIsNone(
            decide_m3_osc_action(
                thinking_tokens=800,
                min_think_tokens=512,
                oscillation_hits=0,
                repetition_hits=4,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="repetition",
                nudges=0,
                rep_confirms=1,
                suspicious_lock=True,
                rep_extend=2,
            )
        )
        self.assertEqual(
            decide_m3_osc_action(
                thinking_tokens=800,
                min_think_tokens=512,
                oscillation_hits=0,
                repetition_hits=5,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="repetition",
                nudges=0,
                rep_confirms=1,
                suspicious_lock=True,
                rep_extend=2,
            ),
            "repetition_exit",
        )

    def test_oscillation_hit1_nudges_later_hits_keep_thinking(self):
        self.assertEqual(
            decide_m3_osc_action(
                thinking_tokens=800,
                min_think_tokens=512,
                oscillation_hits=1,
                repetition_hits=0,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="oscillation",
                nudges=0,
            ),
            "oscillation_nudge",
        )
        self.assertIsNone(
            decide_m3_osc_action(
                thinking_tokens=800,
                min_think_tokens=512,
                oscillation_hits=2,
                repetition_hits=0,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="oscillation",
                nudges=1,
                osc_hard_stop=4,
            )
        )
        self.assertEqual(
            decide_m3_osc_action(
                thinking_tokens=800,
                min_think_tokens=512,
                oscillation_hits=4,
                repetition_hits=0,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="oscillation",
                nudges=1,
                osc_hard_stop=4,
            ),
            "oscillation_exit",
        )

    def test_no_second_nudge_after_first(self):
        # After nudge, if somehow still below stop with another oscillation-looking
        # step, do not nudge again (stop threshold owns the next action).
        self.assertIsNone(
            decide_m3_osc_action(
                thinking_tokens=800,
                min_think_tokens=512,
                oscillation_hits=1,
                repetition_hits=0,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="oscillation",
                nudges=1,
            )
        )

    def test_repetition_priority_over_oscillation_nudge(self):
        self.assertEqual(
            decide_m3_osc_action(
                thinking_tokens=800,
                min_think_tokens=512,
                oscillation_hits=1,
                repetition_hits=3,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="repetition",
                nudges=0,
                rep_confirms=0,
            ),
            "repetition_confirm",
        )

    def test_high_w_budget_alone_does_not_stop_progress(self):
        # Controller contract: progress + large W_k still continues (no stagnation_fold).
        self.assertIsNone(
            decide_m3_osc_action(
                thinking_tokens=4000,
                min_think_tokens=512,
                oscillation_hits=0,
                repetition_hits=0,
                oscillation_hits_stop=2,
                repetition_hits_stop=3,
                last_kind="none",
                nudges=0,
            )
        )


class TokenProbDumpTests(unittest.TestCase):
    def test_extract_token_prob_entries_logprob_and_prob(self):
        class _LP:
            def __init__(self, logprob):
                self.logprob = logprob

        token_ids = [11, 22, 33]
        logprobs = [
            {11: _LP(-0.2)},
            {22: _LP(-1.0)},
            {99: _LP(-0.5)},  # wrong id -> still falls back to first entry
        ]
        rows = extract_token_prob_entries(token_ids, logprobs_list=logprobs, tokenizer=None)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["token_id"], 11)
        self.assertAlmostEqual(rows[0]["logprob"], -0.2)
        self.assertAlmostEqual(rows[0]["prob"], math.exp(-0.2))
        self.assertAlmostEqual(rows[1]["prob"], math.exp(-1.0))
        self.assertIsNone(rows[0]["token"])
        self.assertEqual(rows[2]["pos"], 2)

    def test_extract_handles_missing_logprobs(self):
        rows = extract_token_prob_entries([7, 8], logprobs_list=None, tokenizer=None)
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0]["logprob"])
        self.assertIsNone(rows[0]["prob"])

    def test_summarize_token_prob_entries_geomean(self):
        tokens = [
            {"logprob": -0.2, "prob": math.exp(-0.2)},
            {"logprob": -0.4, "prob": math.exp(-0.4)},
        ]
        summary = summarize_token_prob_entries(tokens)
        self.assertEqual(summary["n_tokens"], 2)
        self.assertAlmostEqual(summary["logprob"], -0.6)
        self.assertAlmostEqual(summary["logprob_mean"], -0.3)
        self.assertAlmostEqual(summary["prob"], math.exp(-0.3))

    def test_dumps_token_probs_only_for_standalone_m3(self):
        self.assertTrue(dumps_token_probs("m3", 1))
        self.assertTrue(dumps_token_probs("m3_osc_action", None))
        self.assertFalse(dumps_token_probs("m3", 0))
        self.assertFalse(dumps_token_probs("full", 1))
        self.assertFalse(dumps_token_probs("m1", 1))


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
        self.assertEqual(ACTIVE_DETECTORS["m3_osc_action"], {"m3"})
        self.assertTrue(needs_probe("m5"))
        self.assertTrue(needs_probe("m3_osc_action"))
        self.assertFalse(needs_logprobs("m3_osc_action"))
        self.assertFalse(uses_crc("m3_osc_action"))
        self.assertTrue(needs_logprobs("m5"))
        self.assertTrue(needs_think_logprobs("m5"))
        self.assertFalse(uses_crc("m5"))

        for existing in ("m0", "m0_af", "m1", "m2", "m3", "m3_osc_action", "m4", "m1_m2", "m3_m4", "full"):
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
        self.assertEqual(meta_m3["dump_token_probs"], 1)
        self.assertNotIn("tecd_alpha", meta_m3)
        self.assertNotIn("oscillation_weight", meta_m3)
        self.assertNotIn("repetition_weight", meta_m3)
        self.assertNotIn("m3_osc_nudge_str", meta_m3)
        self.assertNotIn("dump_token_probs", meta_m1)
        self.assertNotIn("repetition_hits_stop", meta_m1)
        self.assertNotIn("m3_min_think_tokens", meta_m1)

        m3_no_dump = SimpleNamespace(**vars(m3_args))
        m3_no_dump.dump_token_probs = 0
        meta_m3_no_dump = build_metadata(m3_no_dump, "run_method.py")
        self.assertEqual(meta_m3_no_dump["dump_token_probs"], 0)
        self.assertNotEqual(meta_m3["run_id"], meta_m3_no_dump["run_id"])

        m3_args_alt = SimpleNamespace(**vars(m3_args))
        m3_args_alt.repetition_hits_stop = 4
        meta_m3_alt = build_metadata(m3_args_alt, "run_method.py")
        self.assertNotEqual(meta_m3["run_id"], meta_m3_alt["run_id"])

        # New m3_osc_action knobs must not change legacy m3 run_id hashing.
        m3_args_extra = SimpleNamespace(**vars(m3_args))
        m3_args_extra.oscillation_weight = 0.1
        m3_args_extra.repetition_weight = 0.2
        m3_args_extra.m3_osc_nudge_str = "\ncustom {a}/{b}\n"
        m3_args_extra.m3_rep_extend = 9
        m3_args_extra.m3_osc_hard_stop = 9
        m3_args_extra.m3_rep_conf_min = 0.1
        meta_m3_extra = build_metadata(m3_args_extra, "run_method.py")
        self.assertEqual(meta_m3["run_id"], meta_m3_extra["run_id"])

        osc_args = SimpleNamespace(**vars(m3_args))
        osc_args.mode = "m3_osc_action"
        meta_osc = build_metadata(osc_args, "run_method.py")
        self.assertEqual(meta_osc["oscillation_weight"], 0.8)
        self.assertEqual(meta_osc["repetition_weight"], 0.8)
        self.assertIn("{a}", meta_osc["m3_osc_nudge_str"])
        self.assertIn("{b}", meta_osc["m3_osc_nudge_str"])

        osc_args_alt = SimpleNamespace(**vars(osc_args))
        osc_args_alt.oscillation_weight = 0.5
        meta_osc_alt = build_metadata(osc_args_alt, "run_method.py")
        self.assertNotEqual(meta_osc["run_id"], meta_osc_alt["run_id"])
        self.assertNotEqual(meta_osc["run_id"], meta_m3["run_id"])
        self.assertEqual(meta_osc["m3_rep_extend"], 2)
        self.assertEqual(meta_osc["m3_osc_hard_stop"], 4)
        self.assertIn("{a}", meta_osc["m3_rep_confirm_str"])

        osc_args_hard = SimpleNamespace(**vars(osc_args))
        osc_args_hard.m3_osc_hard_stop = 6
        meta_osc_hard = build_metadata(osc_args_hard, "run_method.py")
        self.assertNotEqual(meta_osc["run_id"], meta_osc_hard["run_id"])

    def test_m2_leaky_accum_budget_and_isolated_from_m2(self):
        self.assertEqual(ACTIVE_DETECTORS["m2_leaky_accum"], {"m2"})
        self.assertEqual(ACTIVE_DETECTORS["m2"], {"m2"})
        self.assertFalse(needs_probe("m2_leaky_accum"))
        self.assertFalse(uses_crc("m2_leaky_accum"))

        # Stalled 200, useful 200, stalled 200. Monotone sum would be 400.
        w = leaky_accum(0.0, 1.0, 200, 0.20)
        w = leaky_accum(w, 0.0, 200, 0.20)
        w = leaky_accum(w, 1.0, 200, 0.20)
        self.assertAlmostEqual(w, 280.0)
        self.assertEqual(leaky_accum(10.0, 0.0, 1000, 0.20), 0.0)

        m2_args = SimpleNamespace(
            mode="m2",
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
            leaky_lambda=0.25,
        )
        meta_m2 = build_metadata(m2_args, "run_method.py")
        self.assertNotIn("leaky_lambda", meta_m2)
        bare = SimpleNamespace(**vars(m2_args))
        del bare.leaky_lambda
        self.assertEqual(meta_m2["run_id"], build_metadata(bare, "run_method.py")["run_id"])

        leak = SimpleNamespace(**vars(m2_args))
        leak.mode = "m2_leaky_accum"
        leak.leaky_lambda = 0.20
        meta_leak = build_metadata(leak, "run_method.py")
        self.assertEqual(meta_leak["leaky_lambda"], 0.20)
        self.assertEqual(meta_leak["w_ref"], 300.0)
        leak_alt = SimpleNamespace(**vars(leak))
        leak_alt.leaky_lambda = 0.15
        self.assertNotEqual(meta_leak["run_id"], build_metadata(leak_alt, "run_method.py")["run_id"])
        self.assertNotEqual(meta_leak["run_id"], meta_m2["run_id"])


class PaceTests(unittest.TestCase):
    def test_progress_any_signal(self):
        self.assertTrue(pace_progressed(answer_changed=True, conf_increased=False, new_content=False))
        self.assertTrue(pace_progressed(answer_changed=False, conf_increased=True, new_content=False))
        self.assertTrue(pace_progressed(answer_changed=False, conf_increased=False, new_content=True))
        self.assertFalse(pace_progressed(answer_changed=False, conf_increased=False, new_content=False))

    def test_budget_adds_only_when_stalled(self):
        self.assertEqual(update_pace_budget(100.0, 40.0, True), 100.0)
        self.assertEqual(update_pace_budget(100.0, 40.0, False), 140.0)

    def test_geomean_skip_first(self):
        g = compute_probe_geomean(logprobs=[math.log(0.1), math.log(0.5), math.log(0.5)], skip_first=True)
        self.assertAlmostEqual(g, 0.5)

    def test_commit_repeat_high_conf(self):
        self.assertEqual(
            decide_pace_exit(
                thinking_tokens=600,
                t_min=512,
                w_k=0.0,
                w_max=512.0,
                kind="repetition",
                c_k=0.97,
                c_prev=0.96,
            ),
            "pace_commit_exit",
        )

    def test_low_conf_or_oscillation_continues_before_stall(self):
        self.assertIsNone(
            decide_pace_exit(
                thinking_tokens=600,
                t_min=512,
                w_k=100.0,
                w_max=512.0,
                kind="repetition",
                c_k=0.40,
                c_prev=0.40,
            )
        )
        self.assertIsNone(
            decide_pace_exit(
                thinking_tokens=600,
                t_min=512,
                w_k=100.0,
                w_max=512.0,
                kind="oscillation",
                c_k=0.80,
                c_prev=0.80,
            )
        )

    def test_stall_cap_after_budget(self):
        self.assertEqual(
            decide_pace_exit(
                thinking_tokens=800,
                t_min=512,
                w_k=512.0,
                w_max=512.0,
                kind="oscillation",
                c_k=0.40,
                c_prev=0.41,
            ),
            "pace_stall_exit",
        )

    def test_no_exit_before_t_min(self):
        self.assertIsNone(
            decide_pace_exit(
                thinking_tokens=200,
                t_min=512,
                w_k=800.0,
                w_max=512.0,
                kind="repetition",
                c_k=0.99,
                c_prev=0.99,
            )
        )

    def test_m_pace_mode_wiring(self):
        self.assertEqual(ACTIVE_DETECTORS["m_pace"], {"pace"})
        self.assertTrue(needs_probe("m_pace"))
        self.assertTrue(needs_logprobs("m_pace"))
        self.assertFalse(needs_think_logprobs("m_pace"))
        self.assertFalse(uses_crc("m_pace"))
        self.assertFalse(needs_probe("m2"))
        self.assertEqual(ACTIVE_DETECTORS["m_pace_opt"], {"pace_opt"})
        self.assertTrue(needs_probe("m_pace_opt"))
        self.assertTrue(needs_logprobs("m_pace_opt"))
        self.assertFalse(needs_think_logprobs("m_pace_opt"))
        self.assertFalse(uses_crc("m_pace_opt"))


class PaceOptTests(unittest.TestCase):
    def test_progress_ignores_oscillation_and_jitter(self):
        self.assertTrue(pace_opt_progressed(first_probe=True, new_answer=False, conf_new_peak=False))
        self.assertTrue(pace_opt_progressed(first_probe=False, new_answer=True, conf_new_peak=False))
        self.assertTrue(pace_opt_progressed(first_probe=False, new_answer=False, conf_new_peak=True))
        self.assertFalse(pace_opt_progressed(first_probe=False, new_answer=False, conf_new_peak=False))

    def test_first_repeat_is_not_yet_confirmed(self):
        confirmed, pending = pace_opt_confirmed(kind="repetition", answer="5", confirm_answer=None)
        self.assertFalse(confirmed)
        self.assertEqual(pending, "5")
        confirmed, pending = pace_opt_confirmed(kind="repetition", answer="5", confirm_answer="5")
        self.assertTrue(confirmed)
        self.assertEqual(pending, "5")
        confirmed, pending = pace_opt_confirmed(kind="oscillation", answer="6", confirm_answer="5")
        self.assertFalse(confirmed)
        self.assertIsNone(pending)

    def test_commit_only_after_confirm_at_risen_peak(self):
        self.assertIsNone(
            decide_pace_opt_exit(
                progressed=False,
                kind="repetition",
                confirmed=False,
                c_k=0.92,
                c_peak=0.92,
                c_first=0.70,
                w_k=0.0,
                w_max=512.0,
            )
        )
        self.assertIsNone(
            decide_pace_opt_exit(
                progressed=False,
                kind="repetition",
                confirmed=False,
                c_k=0.92,
                c_peak=0.92,
                c_first=0.70,
                w_k=512.0,
                w_max=512.0,
            )
        )
        self.assertEqual(
            decide_pace_opt_exit(
                progressed=False,
                kind="repetition",
                confirmed=True,
                c_k=0.92,
                c_peak=0.92,
                c_first=0.70,
                w_k=0.0,
                w_max=512.0,
            ),
            "pace_commit_exit",
        )
        self.assertEqual(
            decide_pace_opt_exit(
                progressed=True,
                kind="repetition",
                confirmed=True,
                c_k=0.95,
                c_peak=0.95,
                c_first=0.70,
                w_k=0.0,
                w_max=512.0,
            ),
            "pace_commit_exit",
        )

    def test_no_commit_while_progressing_or_peak_not_above_first(self):
        self.assertIsNone(
            decide_pace_opt_exit(
                progressed=True,
                kind="none",
                confirmed=False,
                c_k=0.95,
                c_peak=0.95,
                c_first=0.70,
                w_k=0.0,
                w_max=512.0,
            )
        )
        self.assertIsNone(
            decide_pace_opt_exit(
                progressed=False,
                kind="repetition",
                confirmed=True,
                c_k=0.70,
                c_peak=0.70,
                c_first=0.70,
                w_k=100.0,
                w_max=512.0,
            )
        )
        self.assertIsNone(
            decide_pace_opt_exit(
                progressed=False,
                kind="repetition",
                confirmed=True,
                c_k=0.80,
                c_peak=0.92,
                c_first=0.70,
                w_k=100.0,
                w_max=512.0,
            )
        )

    def test_stall_when_idle_budget_full(self):
        self.assertEqual(
            decide_pace_opt_exit(
                progressed=False,
                kind="oscillation",
                confirmed=False,
                c_k=0.60,
                c_peak=0.80,
                c_first=0.70,
                w_k=512.0,
                w_max=512.0,
            ),
            "pace_stall_exit",
        )

    def _replay(self, probes, delta_t=512.0, w_max=512.0):
        seen = set()
        history = []
        peak = None
        first = None
        confirm = None
        w_k = 0.0
        steps = []
        for answer, c_k in probes:
            prev = history[-1] if history else ""
            kind = "none"
            if answer and prev:
                _w3, kind = compute_trial_stagnation(answer, history)
            first_probe = first is None
            new_answer = bool(answer) and answer not in seen
            conf_new_peak = (not first_probe) and peak is not None and c_k > peak
            progressed = pace_opt_progressed(
                first_probe=first_probe,
                new_answer=new_answer,
                conf_new_peak=conf_new_peak,
            )
            confirmed, confirm = pace_opt_confirmed(
                kind=kind, answer=answer, confirm_answer=confirm
            )
            w_k = update_pace_budget(w_k, delta_t, progressed)
            if first_probe:
                first = c_k
                peak = c_k
            else:
                peak = max(peak, c_k)
            if answer:
                seen.add(answer)
                history.append(answer)
            decision = decide_pace_opt_exit(
                progressed=progressed,
                kind=kind,
                confirmed=confirmed,
                c_k=c_k,
                c_peak=peak,
                c_first=first,
                w_k=w_k,
                w_max=w_max,
            )
            steps.append(
                {
                    "kind": kind,
                    "progressed": progressed,
                    "confirmed": confirmed,
                    "W_k": w_k,
                    "decision": decision,
                }
            )
            if decision:
                break
        return steps

    def test_replay_confirm_then_commit(self):
        steps = self._replay([("4", 0.70), ("5", 0.80), ("5", 0.91), ("5", 0.91)])
        self.assertEqual([s["decision"] for s in steps], [None, None, None, "pace_commit_exit"])
        self.assertFalse(steps[2]["confirmed"])
        self.assertTrue(steps[3]["confirmed"])
        self.assertEqual(steps[2]["W_k"], 0.0)

    def test_replay_confirmed_new_peak_commits(self):
        steps = self._replay([("5", 0.70), ("5", 0.80), ("5", 0.91)])
        self.assertFalse(steps[1]["confirmed"])
        self.assertIsNone(steps[1]["decision"])
        self.assertTrue(steps[2]["confirmed"])
        self.assertTrue(steps[2]["progressed"])
        self.assertEqual(steps[2]["decision"], "pace_commit_exit")

    def test_replay_confirmed_but_confidence_left_peak_does_not_commit(self):
        steps = self._replay([("5", 0.70), ("5", 0.80), ("5", 0.74)])
        self.assertTrue(steps[2]["confirmed"])
        self.assertFalse(steps[2]["progressed"])
        self.assertEqual(steps[2]["decision"], "pace_stall_exit")

    def test_replay_oscillation_is_not_progress(self):
        steps = self._replay([("5", 0.70), ("6", 0.72), ("5", 0.71), ("6", 0.70)])
        self.assertEqual(steps[2]["kind"], "oscillation")
        self.assertFalse(steps[2]["progressed"])
        self.assertEqual(steps[2]["W_k"], 512.0)
        self.assertEqual(steps[2]["decision"], "pace_stall_exit")

    def test_replay_low_peak_repeat_stalls_instead_of_commit(self):
        steps = self._replay([("5", 0.80), ("5", 0.80), ("5", 0.79)])
        self.assertFalse(steps[1]["confirmed"])
        self.assertEqual(steps[1]["W_k"], 512.0)
        self.assertIsNone(steps[1]["decision"])
        self.assertTrue(steps[2]["confirmed"])
        self.assertEqual(steps[2]["decision"], "pace_stall_exit")

    def test_replay_confidence_jitter_does_not_reset_idle_budget(self):
        steps = self._replay([("5", 0.80), ("5", 0.81), ("5", 0.805), ("5", 0.80)])
        self.assertTrue(steps[1]["progressed"])
        self.assertFalse(steps[2]["progressed"])
        self.assertEqual(steps[2]["W_k"], 512.0)
        self.assertEqual(steps[2]["decision"], "pace_stall_exit")

    def test_m_pace_metadata_unchanged_by_opt_mode(self):
        pace_args = SimpleNamespace(
            mode="m_pace",
            model_name_or_path="./Qwen3-0.6B",
            dataset="math",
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
            pace_w_max=512.0,
        )
        opt_args = SimpleNamespace(**vars(pace_args))
        opt_args.mode = "m_pace_opt"
        meta_pace = build_metadata(pace_args, "run_method.py")
        meta_opt = build_metadata(opt_args, "run_method.py")
        self.assertEqual(meta_pace["mode"], "m_pace")
        self.assertIn("pace_conf_high", meta_pace)
        self.assertNotIn("pace_conf_high", meta_opt)
        self.assertEqual(meta_opt["pace_w_max"], 512.0)
        self.assertEqual(meta_opt["pace_opt_rule"], "confirm_peak")
        self.assertNotIn("pace_opt_rule", meta_pace)
        self.assertNotEqual(meta_pace["run_id"], meta_opt["run_id"])

    def test_fixed_token_af_isolated_from_other_modes(self):
        self.assertIn("fixed_token_af", BASELINE_MODES)
        self.assertEqual(ACTIVE_DETECTORS["fixed_token_af"], set())
        self.assertFalse(needs_probe("fixed_token_af"))
        self.assertEqual(close_open_think("still thinking"), "still thinking\n</think>\n\n")
        self.assertEqual(close_open_think("done</think>\n\\boxed{1}"), "done</think>\n\\boxed{1}")
        self.assertTrue(has_complete_boxed("\\boxed{1}"))

        m0_args = SimpleNamespace(
            mode="m0",
            model_name_or_path="./DeepSeek-R1-Distill-Qwen-1.5B",
            dataset="gsm8k",
            split="test",
            num_samples=0,
            seed=42,
            max_len=16000,
            temperature=0.0,
            top_p=1.0,
            think_ratio=1.0,
            max_judge_steps=0,
            block_tokens=0,
            af=0,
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
        meta_m0 = build_metadata(m0_args, "run_baseline.py")
        m0_with_cap = SimpleNamespace(**vars(m0_args))
        m0_with_cap.max_token_af = 1024
        self.assertEqual(build_metadata(m0_with_cap, "run_baseline.py")["run_id"], meta_m0["run_id"])
        self.assertNotIn("max_token_af", meta_m0)

        ft_args = SimpleNamespace(**vars(m0_args))
        ft_args.mode = "fixed_token_af"
        ft_args.af = 1
        ft_args.max_token_af = 1024
        meta_ft = build_metadata(ft_args, "run_baseline.py")
        self.assertEqual(meta_ft["max_token_af"], 1024)
        self.assertEqual(meta_ft["generation"]["max_token_af"], 1024)
        self.assertEqual(meta_ft["af"], 1)
        ft_alt = SimpleNamespace(**vars(ft_args))
        ft_alt.max_token_af = 2048
        self.assertNotEqual(meta_ft["run_id"], build_metadata(ft_alt, "run_baseline.py")["run_id"])
        self.assertNotEqual(meta_ft["run_id"], meta_m0["run_id"])


if __name__ == "__main__":
    unittest.main()
