import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proposed_method.calibration import (
    _assert_not_test,
    calibrate_conformal_thresholds,
    compute_lower_threshold,
    decide_corridor_exit,
    estimate_w_ref,
)


def _trace(y_full, steps):
    return {"y_full": y_full, "steps": steps}


class WRefTests(unittest.TestCase):
    def test_floor_when_small(self):
        traces = [
            _trace(1, [{"W_k": 10}, {"W_k": 40}]),
            _trace(1, [{"W_k": 20}]),
            _trace(0, [{"W_k": 9999}]),
        ]
        w_ref, p90, n = estimate_w_ref(traces, floor=300)
        self.assertEqual(n, 2)
        self.assertEqual(w_ref, 300)
        self.assertLess(p90, 300)

    def test_p90_when_large(self):
        traces = [_trace(1, [{"W_k": 1000 + 10 * i}]) for i in range(10)]
        w_ref, p90, n = estimate_w_ref(traces, floor=300)
        self.assertEqual(n, 10)
        self.assertGreaterEqual(w_ref, 300)
        self.assertAlmostEqual(w_ref, p90)


class CorridorTests(unittest.TestCase):
    def test_high_prob(self):
        d = decide_corridor_exit(1, 10, 0.95, None, 0.84, 0.64, 300, 1.5)
        self.assertEqual(d, "high_prob")

    def test_margin_clamp_in_calibrate(self):
        traces = []
        for i in range(20):
            traces.append(
                _trace(
                    1,
                    [
                        {"thinking_tokens": 100, "pred_prob": 0.4, "W_k": 0, "y_trial": 1},
                        {"thinking_tokens": 200, "pred_prob": 0.35, "W_k": 80, "y_trial": 1},
                    ],
                )
            )
        result = calibrate_conformal_thresholds(traces, delta_margin=0.20, w_ref=300)
        self.assertLessEqual(result["lambda_low"], result["lambda_plus"] - 0.20 + 1e-9)
        self.assertGreaterEqual(result["lambda_plus"], 0.5)

    def test_lower_uses_w_ratio_not_tokens(self):
        low_w = compute_lower_threshold(0.0, 0.3, 0.4, 0.64, 300, 1.5)
        high_w = compute_lower_threshold(300.0, 0.3, 0.4, 0.64, 300, 1.5)
        self.assertLess(low_w, high_w)
        self.assertAlmostEqual(high_w, 0.64 * min(1.0, 1.0 * (1.0 + 1.5 * 0.7)))


class LeakageGuardTests(unittest.TestCase):
    def test_refuse_test_split_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            traces = tmp_path / "results.jsonl"
            traces.write_text("{}\n", encoding="utf-8")
            (tmp_path / "metadata.json").write_text(json.dumps({"split": "test"}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                _assert_not_test(traces, [])

    def test_refuse_test_row(self):
        with self.assertRaises(SystemExit):
            _assert_not_test(Path("no-such.jsonl"), [{"split": "test"}])


if __name__ == "__main__":
    unittest.main()
