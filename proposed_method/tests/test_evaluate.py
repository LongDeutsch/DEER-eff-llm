import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proposed_method.evaluate import mcnemar_p, pair_compare, summarize


def g(index, ok, total, **flags):
    row = {
        "index": index,
        "ok": ok,
        "boxed": True,
        "thinking_tokens": total,
        "answer_tokens": 0,
        "probe_tokens": 0,
        "total_tokens": total,
        "af_triggered": 0,
        "too_long": int(flags.get("too_long", 0)),
        "flags": {
            "regular_end": 0,
            "verbatim_loop_exit": int(flags.get("verbatim_loop_exit", 0)),
            "novelty_exit": 0,
            "oscillation_exit": 0,
            "repetition_exit": int(flags.get("repetition_exit", 0)),
            "high_prob": 0,
            "stagnation_fold": 0,
            "low_fold": 0,
            "too_long": int(flags.get("too_long", 0)),
            "af_triggered": 0,
        },
        "W_k": 0.0,
        "pred": flags.get("pred", "1"),
    }
    return row


class EvaluateTests(unittest.TestCase):
    def test_summarize_acc_and_tokens(self):
        rows = [g(0, True, 100), g(1, False, 300)]
        s = summarize(rows)
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["strict_acc"], 50.0)
        self.assertAlmostEqual(s["avg_total_tokens"], 200.0)

    def test_pair_regret_rescue_cr(self):
        method = [
            g(0, True, 50, verbatim_loop_exit=1, pred="1"),
            g(1, False, 80, pred="9"),
            g(2, True, 40, pred="3"),
        ]
        base = [
            g(0, True, 200, pred="1"),
            g(1, True, 200, pred="2"),
            g(2, False, 200, pred="0"),
        ]
        vs = pair_compare(method, base)
        self.assertEqual(vs["n_paired"], 3)
        self.assertEqual(vs["right_to_wrong"], 1)
        self.assertEqual(vs["wrong_to_right"], 1)
        self.assertGreater(vs["token_compression_ratio"], 0.5)
        self.assertAlmostEqual(vs["regret"], 0.5)
        self.assertAlmostEqual(vs["rescue"], 1.0)

    def test_mcnemar_symmetric(self):
        self.assertEqual(mcnemar_p(0, 0), 1.0)
        self.assertLess(mcnemar_p(10, 0), 0.05)

    def test_pair_counts_tecd_early_stops(self):
        m0 = g(0, True, 50, pred="1")
        m0["flags"]["tecd_churning_exit"] = 1
        m1 = g(1, True, 60, pred="2")
        m1["flags"]["tecd_loop_collapse_exit"] = 1
        base = [
            g(0, True, 200, pred="1"),
            g(1, False, 500, pred="9"),
        ]
        vs = pair_compare([m0, m1], base)
        self.assertEqual(vs["early_stop_n"], 2)
        self.assertAlmostEqual(vs["trigger_precision"], 1.0)

    def test_pair_counts_repetition_exit_as_early_stop(self):
        method = [g(0, True, 80, repetition_exit=1, pred="1")]
        base = [g(0, False, 400, pred="9")]
        vs = pair_compare(method, base)
        self.assertEqual(vs["early_stop_n"], 1)
        self.assertAlmostEqual(vs["trigger_precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
