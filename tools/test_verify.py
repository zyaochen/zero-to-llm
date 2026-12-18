"""Unit tests for tools/verify.py line and float-tolerance comparison."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify


class TestVerifyCompare(unittest.TestCase):
    def test_exact_match(self):
        ok, drift, msg = verify.compare_lines(["loss=0.1234"], ["loss=0.1234"])
        self.assertTrue(ok)
        self.assertEqual(drift, 0)
        self.assertIsNone(msg)

    def test_exact_mode_rejects_ulp_diff(self):
        ok, _, msg = verify.compare_lines(["loss=0.1234"], ["loss=0.1235"], float_tol=None)
        self.assertFalse(ok)
        self.assertIn("line 1", msg)

    def test_float_tol_accepts_small_drift(self):
        ok, drift, msg = verify.compare_lines(
            ["err=2.38e-07 loss=1.0001"],
            ["err=2.39e-07 loss=1.0002"],
            float_tol=1e-4,
        )
        self.assertTrue(ok)
        self.assertEqual(drift, 2)
        self.assertIsNone(msg)

    def test_float_tol_rejects_text_or_integer_diff(self):
        ok, _, _ = verify.compare_lines(["turns=4 loss=0.12"], ["turns=5 loss=0.12"], float_tol=1e-3)
        self.assertFalse(ok)
        ok2, _, _ = verify.compare_lines(["PASS: 0.12"], ["FAIL: 0.12"], float_tol=1e-3)
        self.assertFalse(ok2)

    def test_float_tol_rejects_large_numeric_drift(self):
        ok, _, msg = verify.compare_lines(["acc=0.8100"], ["acc=0.8900"], float_tol=1e-3)
        self.assertFalse(ok)
        self.assertIn("exceeds tol", msg)


if __name__ == "__main__":
    unittest.main()
