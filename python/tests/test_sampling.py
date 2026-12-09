import unittest

import numpy as np

import egobox as egx


class TestSampling(unittest.TestCase):
    def test_arguments(self):
        xspecs = [[0.0, 1.0], [-1.0, 1.0]]
        expected = egx.sampling(xspecs, 5, method=egx.Sampling.RANDOM, seed=42)
        # positional, keywords only, method as int
        for args, kwargs in (
            ((xspecs, 5, egx.Sampling.RANDOM, 42), {}),
            (
                (),
                {
                    "method": egx.Sampling.RANDOM,
                    "xspecs": xspecs,
                    "n_samples": 5,
                    "seed": 42,
                },
            ),
            ((xspecs, 5), {"method": 3, "seed": 42}),
        ):
            with self.subTest(args=args, kwargs=kwargs):
                np.testing.assert_array_equal(egx.sampling(*args, **kwargs), expected)
        # LHS by default
        np.testing.assert_array_equal(
            egx.sampling(xspecs, 5, seed=42), egx.lhs(xspecs, 5, seed=42)
        )

    def test_lhs(self):
        xtypes = [
            egx.XSpec(egx.XType.FLOAT, [-5.0, 5.0]),
            egx.XSpec(egx.XType.ENUM, tags=["blue", "red", "green"]),
            egx.XSpec(egx.XType.ENUM, xlimits=[2]),
            egx.XSpec(egx.XType.ORD, [0, 2, 3]),
        ]

        actual = egx.lhs(xtypes, 10, seed=42)
        expected = np.array(
            [
                [0.30306531, 2.0, 1.0, 2.0],
                [1.08760961, 0.0, 1.0, 0.0],
                [-4.9142444, 2.0, 1.0, 2.0],
                [-3.6895886, 0.0, 1.0, 3.0],
                [-2.93743022, 1.0, 0.0, 0.0],
                [-0.99995704, 1.0, 0.0, 3.0],
                [2.22703374, 2.0, 0.0, 3.0],
                [3.86279547, 0.0, 0.0, 2.0],
                [4.52325395, 1.0, 1.0, 3.0],
                [-1.69353868, 1.0, 0.0, 0.0],
            ]
        )
        np.testing.assert_allclose(actual, expected)

    def test_ffact(self):
        xtypes = [
            egx.XSpec(egx.XType.FLOAT, [-5.0, 5.0]),
            egx.XSpec(egx.XType.INT, [-10, 10]),
        ]

        actual = egx.sampling(xtypes, 10, method=egx.Sampling.FULL_FACTORIAL, seed=42)

        expected = np.array(
            [
                [-5.0, -10.0],
                [-5.0, 0.0],
                [-5.0, 10.0],
                [-1.66666667, -10.0],
                [-1.66666667, 0.0],
                [-1.66666667, 10.0],
                [1.66666667, -10.0],
                [1.66666667, 0.0],
                [1.66666667, 10.0],
                [5.0, -10.0],
            ]
        )
        np.testing.assert_allclose(actual, expected)

    def test_random(self):
        xtypes = [
            egx.XSpec(egx.XType.FLOAT, [-5.0, 5.0]),
            egx.XSpec(egx.XType.ENUM, tags=["blue", "red", "green"]),
            egx.XSpec(egx.XType.ENUM, xlimits=[2]),
            egx.XSpec(egx.XType.ORD, [0, 2, 3]),
        ]

        actual = egx.sampling(xtypes, 10, method=egx.Sampling.RANDOM, seed=42)
        expected = np.array(
            [
                [-4.14244405, 0.0, 0.0, 0.0],
                [-2.72966261, 2.0, 1.0, 3.0],
                [-3.55769164, 1.0, 1.0, 0.0],
                [4.08641562, 0.0, 1.0, 3.0],
                [-2.5270829, 1.0, 1.0, 3.0],
                [0.45364361, 1.0, 0.0, 0.0],
                [0.14008757, 1.0, 1.0, 2.0],
                [-2.87309185, 2.0, 1.0, 0.0],
                [-2.83505015, 0.0, 1.0, 3.0],
                [2.84855288, 1.0, 1.0, 0.0],
            ]
        )
        np.testing.assert_allclose(actual, expected)

    def test_sobol(self):
        n = 256
        x = egx.sampling([[0.0, 1.0]] * 5, n, method=egx.Sampling.SOBOL, seed=42)
        self.assertEqual(x.shape, (n, 5))
        # balanced: one point in each interval [k/n, (k+1)/n) of each variable
        for col in x.T:
            np.testing.assert_array_equal(np.sort(np.floor(col * n)), np.arange(n))
        np.testing.assert_array_equal(
            x, egx.sampling([[0.0, 1.0]] * 5, n, method=8, seed=42)
        )
        self.assertFalse(
            np.array_equal(
                x, egx.sampling([[0.0, 1.0]] * 5, n, method=egx.Sampling.SOBOL, seed=43)
            )
        )

    def test_sobol_discrepancy(self):
        from scipy.stats import qmc

        n, nx = 256, 10
        sobol = egx.sampling([[0.0, 1.0]] * nx, n, method=egx.Sampling.SOBOL, seed=0)
        random = [
            egx.sampling([[0.0, 1.0]] * nx, n, method=egx.Sampling.RANDOM, seed=seed)
            for seed in range(5)
        ]
        self.assertLess(qmc.discrepancy(sobol), min(qmc.discrepancy(x) for x in random))

    def test_sobol_mixed(self):
        xtypes = [
            egx.XSpec(egx.XType.FLOAT, [-5.0, 5.0]),
            egx.XSpec(egx.XType.ENUM, tags=["blue", "red", "green"]),
            egx.XSpec(egx.XType.INT, [-10, 10]),
            egx.XSpec(egx.XType.ORD, [0, 2, 3]),
        ]
        x = egx.sampling(xtypes, 64, method=egx.Sampling.SOBOL, seed=42)
        self.assertEqual(x.shape, (64, 4))
        self.assertTrue(np.all((-5.0 <= x[:, 0]) & (x[:, 0] <= 5.0)))
        self.assertEqual(set(x[:, 1]), {0.0, 1.0, 2.0})
        np.testing.assert_array_equal(x[:, 2], np.round(x[:, 2]))
        self.assertTrue(np.all((-10.0 <= x[:, 2]) & (x[:, 2] <= 10.0)))
        self.assertEqual(set(x[:, 3]), {0.0, 2.0, 3.0})

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            egx.sampling([[0.0, 1.0]], 4, method=9)

    def test_sobol_too_many_dimensions(self):
        egx.sampling([[0.0, 1.0]] * 1111, 4, method=egx.Sampling.SOBOL)
        with self.assertRaisesRegex(ValueError, "limited to 1111 dimensions"):
            egx.sampling([[0.0, 1.0]] * 1112, 4, method=egx.Sampling.SOBOL)


if __name__ == "__main__":
    unittest.main()
