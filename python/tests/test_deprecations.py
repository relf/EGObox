"""Deprecated names keep working and emit a DeprecationWarning."""

import unittest
import warnings

import egobox as egx

XLIMITS = [[0.0, 25.0]]


class TestTregoSigma0(unittest.TestCase):
    """`TregoConfig.sigma0` is ignored: the initial trust region radius is 0.5 * 0.2^(1/nx)"""

    def test_constructor_warns(self):
        for args, kwargs in (
            ((), {"sigma0": 0.2}),
            (((1, 4), (1e-6, 1.0), 1.0, 0.9, 0.2), {}),
        ):
            with self.subTest(args=args, kwargs=kwargs):
                with self.assertWarnsRegex(DeprecationWarning, "sigma0"):
                    cfg = egx.TregoConfig(*args, **kwargs)
                self.assertEqual(cfg.beta, 0.9)

    def test_attribute_warns(self):
        cfg = egx.TregoConfig()
        with self.assertWarnsRegex(DeprecationWarning, "sigma0"):
            cfg.sigma0 = 0.2
        with self.assertWarnsRegex(DeprecationWarning, "sigma0"):
            self.assertEqual(cfg.sigma0, 0.2)

    def test_dict_key_warns(self):
        with self.assertWarnsRegex(DeprecationWarning, "sigma0"):
            egor = egx.Egor(XLIMITS, trego={"sigma0": 0.2, "alpha": 0.8})
        self.assertIsNotNone(egor)

    def test_no_warning_without_sigma0(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            egx.TregoConfig()
            egx.TregoConfig((1, 4), (1e-6, 1.0), 1.0, 0.9)
            egx.Egor(XLIMITS, trego=True)
            egx.Egor(XLIMITS, trego={"alpha": 0.8})


if __name__ == "__main__":
    unittest.main()
