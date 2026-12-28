import unittest
from evaluate_checkpoint import Errors

class TestErrors(unittest.TestCase):
    def test_metrics(self):
        errors = Errors()
        errors.add([0, 0], [0, 0])
        errors.add([0.1, 0.2], [0, 0])
        report = errors.summary()
        self.assertEqual(report["frames"], 2)
        self.assertAlmostEqual(report["steering_mae_rad"], 0.05)
        self.assertAlmostEqual(report["speed_mae_mps"], 0.1)
        self.assertAlmostEqual(report["steering_rmse_rad"], 0.1 / 2**0.5)
        self.assertEqual(report["joint_within_tolerance_pct"], 50)
    def test_joint_requires_both(self):
        errors = Errors()
        errors.add([0, 0.2], [0, 0])
        errors.add([0.1, 0], [0, 0])
        self.assertEqual(errors.summary()["joint_within_tolerance_pct"], 0)
    def test_invalid(self):
        errors = Errors()
        with self.assertRaises(ValueError):
            errors.add([float("nan"), 0], [0, 0])
        with self.assertRaises(ValueError):
            errors.summary()

if __name__ == "__main__":
    unittest.main()
