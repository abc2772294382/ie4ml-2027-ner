"""Synthetic checks. Run in the CPU environment used by mix."""
import unittest
from guard import variant, SEVEN


class TestVariants(unittest.TestCase):
    def setUp(self):
        self.seven = dict(targets=SEVEN[:], architecture="seven_projections",
                          extra_seed=450708, selection="fixed_epoch_3")

    def test_both_original_export_forms(self):
        for old in ({}, dict(targets=["q_proj", "v_proj"])):
            variant(old, "qv")
            self.assertRaises(ValueError, variant, old, "seven")

    def test_reject_mixing(self):
        variant(self.seven, "seven")
        self.assertRaises(ValueError, variant, self.seven, "qv")
        for field in ("targets", "architecture", "extra_seed"):
            self.assertRaises(ValueError, variant, {k: v for k, v in self.seven.items() if k != field}, "seven")

    def test_fixed_protocol(self):
        for change in (dict(targets=SEVEN[::-1]), dict(extra_seed=45),
                       dict(context_variant="prefix"), dict(selection="best_raw_epoch_3")):
            self.assertRaises(ValueError, variant, dict(self.seven, **change), "seven")


if __name__ == "__main__":
    unittest.main()
