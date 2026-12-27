import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proposed_method.analysis_progress.labels import label_trace


class ProgressLabelTests(unittest.TestCase):
    def test_recover_then_leave_correct(self):
        lab = label_trace(["8", "27", "8", "8"], "27", "math")
        self.assertEqual(lab["pattern"], "left_correct")
        self.assertTrue(lab["has_recover"])
        self.assertTrue(lab["has_leave_correct"])
        self.assertTrue(lab["has_oscillation"])
        self.assertFalse(lab["progress"])

    def test_flip_wrong_never_hits_gold(self):
        lab = label_trace(["1234", "123", "1234", "123"], "2516", "math")
        self.assertEqual(lab["pattern"], "flip_wrong")
        self.assertTrue(lab["flip_only"])
        self.assertFalse(lab["ever_ok"])

    def test_lock_correct_is_progress(self):
        lab = label_trace(["10", "10", "10"], "10", "gsm8k")
        self.assertEqual(lab["pattern"], "lock_correct")
        self.assertTrue(lab["progress"])
        self.assertFalse(lab["flip_only"])


if __name__ == "__main__":
    unittest.main()
