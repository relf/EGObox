"""Hierarchical design spaces: DesignSpace, sampling, Egor and Gpx"""

import os
import tempfile
import unittest

import numpy as np

import egobox as egx

ASGD, ADAM = 0, 1


def mlp_space() -> egx.DesignSpace:
    """MLP design space of Saves et al. (2026), Table 1 and Fig. 14"""
    flt = egx.XSpec(egx.XType.FLOAT, [0.0, 1.0])
    units = egx.XSpec(egx.XType.ORD, [25, 30, 35, 40, 45])
    names = [
        "learning_rate",
        "activation",
        "optimizer",
        "decay",
        "power_update",
        "average_start",
        "running_average_1",
        "running_average_2",
        "numerical_stability",
        "layers",
        "units_1",
        "units_2",
        "units_3",
    ]
    xspecs = [
        flt,
        egx.XSpec(egx.XType.ENUM, tags=["ReLU", "Sigmoid", "Tanh"]),
        egx.XSpec(egx.XType.ENUM, tags=["ASGD", "Adam"]),
        *[flt] * 6,
        egx.XSpec(egx.XType.INT, [1, 3]),
        units,
        units,
        units,
    ]
    ds = egx.DesignSpace(xspecs, names=names)
    for var in ["decay", "power_update", "average_start"]:
        ds.decreed_var(var, "optimizer", [ASGD])
    for var in ["running_average_1", "running_average_2", "numerical_stability"]:
        ds.decreed_var(var, "optimizer", [ADAM])
    (
        ds.decreed_var("units_1", "layers", [1, 2, 3])
        .decreed_var("units_2", "layers", [2, 3])
        .decreed_var("units_3", "layers", [3])
        .forbid("layers", [3], "optimizer", [ADAM])
    )
    for var in ["units_1", "units_2", "units_3"]:
        ds.forbid(var, [40, 45], "optimizer", [ASGD])
    return ds


def motors_space() -> egx.DesignSpace:
    """0, 1 or 2 motors with the radius of each motor's propeller"""
    radius = egx.XSpec(egx.XType.FLOAT, [0.5, 2.0])
    ds = egx.DesignSpace(
        [egx.XSpec(egx.XType.INT, [0, 2]), radius, radius],
        names=["m", "r_1", "r_2"],
    )
    return ds.decreed_var("r_1", "m", [1, 2]).decreed_var("r_2", "m", [2])


def motors(x: np.ndarray) -> np.ndarray:
    """Minimum 0 at one motor of radius 1.2"""
    m = x[:, 0].astype(int)
    y = (m - 1.0) ** 2
    y += np.where(m >= 1, (x[:, 1] - 1.2) ** 2, 0.0)
    y += np.where(m == 2, (x[:, 2] - 1.2) ** 2, 0.0)
    return y.reshape(-1, 1)


def is_valid(ds: egx.DesignSpace, x: np.ndarray) -> bool:
    return np.array_equal(ds.correct(x)[0], x)


class TestDesignSpace(unittest.TestCase):
    def test_names(self):
        ds = egx.DesignSpace([[0.0, 1.0], [0.0, 2.0]])
        self.assertEqual(ds.names, ["x0", "x1"])
        self.assertEqual(ds.nx, 2)
        ds = motors_space()
        self.assertEqual(ds.names, ["m", "r_1", "r_2"])
        self.assertIn("r_2: FLOAT [0.5, 2], included when m in [2]", repr(ds))

    def test_counts(self):
        # Table 6 of the reference
        ds = mlp_space()
        self.assertEqual(ds.n_valid(), 207)
        self.assertEqual(ds.n_declared(), 2250)
        self.assertEqual(motors_space().n_valid(), 3)

    def test_variables_by_index(self):
        radius = egx.XSpec(egx.XType.FLOAT, [0.5, 2.0])
        ds = egx.DesignSpace([egx.XSpec(egx.XType.INT, [0, 2]), radius, radius])
        ds.decreed_var(1, 0, [1, 2]).decreed_var("x2", 0, [2])
        self.assertIn("x1: FLOAT [0.5, 2], included when x0 in [1, 2]", repr(ds))
        self.assertIn("x2: FLOAT [0.5, 2], included when x0 in [2]", repr(ds))

    def test_errors(self):
        ds = motors_space()
        with self.assertRaises(ValueError):
            ds.decreed_var("unknown", "m", [1])
        with self.assertRaises(ValueError):
            ds.decreed_var("r_1", "m", [5])  # not a value of m
        with self.assertRaises(ValueError):
            ds.decreed_var("m", "r_1", [1])  # r_1 is not discrete
        flags = egx.XSpec(egx.XType.INT, [0, 1])
        cyclic = egx.DesignSpace([flags, flags])
        cyclic.decreed_var(0, 1, [1])
        with self.assertRaises(ValueError):
            cyclic.decreed_var(1, 0, [1])
        with self.assertRaises(ValueError):
            egx.DesignSpace([[0.0, 1.0]], names=["a", "b"])
        with self.assertRaises(ValueError):
            egx.DesignSpace([[0.0, 1.0], [0.0, 1.0]], names=["a", "a"])
        with self.assertRaises(ValueError):
            egx.DesignSpace(ds)

    def test_correct(self):
        ds = motors_space()
        x = np.array([[0.0, 1.5, 1.7], [1.0, 1.1, 1.7], [2.0, 1.1, 1.7]])
        xc, included = ds.correct(x)
        np.testing.assert_array_equal(
            xc, [[0.0, 0.5, 0.5], [1.0, 1.1, 0.5], [2.0, 1.1, 1.7]]
        )
        np.testing.assert_array_equal(
            included, [[True, False, False], [True, True, False], [True, True, True]]
        )
        # value constraints: no 40 or 45 units with ASGD
        ds = mlp_space()
        x = egx.lhs(ds, 10, seed=1)
        x[:, 2] = ASGD
        x[:, 9] = 1
        x[:, 10] = 45
        xc, _ = ds.correct(x)
        self.assertTrue(np.all(xc[:, 10] <= 35))

    def test_sampling(self):
        ds = mlp_space()
        x = egx.lhs(ds, 30, seed=0)
        self.assertEqual(x.shape, (30, 13))
        self.assertTrue(is_valid(ds, x))
        np.testing.assert_array_equal(x, egx.lhs(ds, 30, seed=0))
        # both optimizers
        self.assertEqual(set(x[:, 2]), {ASGD, ADAM})
        for method in [
            egx.Sampling.RANDOM,
            egx.Sampling.LHS_CLASSIC,
            egx.Sampling.SOBOL,
        ]:
            x = egx.sampling(ds, 20, method=method, seed=2)
            self.assertTrue(is_valid(ds, x))


def pressures_space() -> egx.DesignSpace:
    """p_min <= p_input <= p_max (Fig. 6 of the reference)"""
    p = egx.XSpec(egx.XType.FLOAT, [1.5, 5.0])
    ds = egx.DesignSpace([p, p, p], names=["p_min", "p_input", "p_max"])
    return ds.at_least("p_input", "p_min").at_least("p_max", "p_input")


def pressures(x: np.ndarray) -> np.ndarray:
    """Minimum 0.5 at (2.5, 2.5, 4) within the relations"""
    y = (x[:, 0] - 3.0) ** 2 + (x[:, 1] - 2.0) ** 2 + (x[:, 2] - 4.0) ** 2
    return y.reshape(-1, 1)


class TestOrderRelations(unittest.TestCase):
    def test_at_least(self):
        ds = pressures_space()
        self.assertIn("p_input >= p_min + 0", repr(ds))
        xc, _ = ds.correct(np.array([[3.0, 2.0, 2.5], [2.0, 3.0, 4.0]]))
        np.testing.assert_array_equal(xc, [[3.0, 3.0, 3.0], [2.0, 3.0, 4.0]])
        # l >= m + 1, by index
        ds = egx.DesignSpace(
            [egx.XSpec(egx.XType.INT, [0, 2]), egx.XSpec(egx.XType.FLOAT, [1.0, 4.0])]
        ).at_least(1, 0, offset=1.0)
        np.testing.assert_array_equal(ds.correct(np.array([[2.0, 1.5]]))[0], [[2, 3]])

    def test_sampling(self):
        ds = pressures_space()
        x = egx.lhs(ds, 50, seed=0)
        self.assertTrue(is_valid(ds, x))
        self.assertTrue(np.all(x[:, 0] <= x[:, 1]) and np.all(x[:, 1] <= x[:, 2]))
        # spread within the interval, not on the bound
        self.assertLess(np.sum(x[:, 1] == x[:, 0]), 3)

    def test_errors(self):
        ds = pressures_space()
        with self.assertRaises(ValueError):
            ds.at_least("p_min", "p_max")  # cycle
        with self.assertRaises(ValueError):
            ds.at_least("p_max", "p_min", offset=1.0)  # 5 + 1 > 5
        int_ds = egx.DesignSpace([egx.XSpec(egx.XType.INT, [0, 2])] * 2)
        with self.assertRaises(ValueError):
            int_ds.at_least(1, 0)  # bounded variable not FLOAT

    def test_minimize(self):
        ds = pressures_space()
        evaluated = []

        def fun(x):
            evaluated.append(x.copy())
            return pressures(x)

        res = egx.Egor(ds, n_doe=10, seed=42).minimize(fun, max_iters=15)
        for x in evaluated:
            self.assertTrue(is_valid(ds, x))
        self.assertLess(res.result.y_opt[0], 0.6)


def reserve_space() -> egx.DesignSpace:
    """Back-up battery included below a fuel reserve of 200 (Fig. 7, simplified)"""
    ds = egx.DesignSpace([[100.0, 300.0], [10.0, 50.0]], names=["reserve", "battery"])
    return ds.decreed_var_in_range("battery", "reserve", upper=200.0)


def reserve(x: np.ndarray) -> np.ndarray:
    """Minimum about -0.75 just below the threshold, with a battery of 30"""
    r = ((x[:, 0] - 250.0) / 100.0) ** 2
    battery = ((x[:, 1] - 30.0) / 20.0) ** 2 - 1.0
    return (r + np.where(x[:, 0] < 200.0, battery, 0.0)).reshape(-1, 1)


class TestThresholds(unittest.TestCase):
    def test_decreed_var_in_range(self):
        ds = reserve_space()
        self.assertIn("battery: FLOAT [10, 50], included when reserve < 200", repr(ds))
        xc, included = ds.correct(np.array([[150.0, 20.0], [200.0, 20.0]]))
        np.testing.assert_array_equal(xc, [[150.0, 20.0], [200.0, 10.0]])
        np.testing.assert_array_equal(included, [[True, True], [True, False]])
        self.assertEqual(ds.n_declared(), 2)
        self.assertEqual(ds.n_valid(), 2)
        # both bounds, by index
        ds = egx.DesignSpace([[0.0, 1.0], [0.0, 1.0]]).decreed_var_in_range(
            1, 0, lower=0.2, upper=0.6
        )
        self.assertIn("0.2 <= x0 < 0.6", repr(ds))
        _, included = ds.correct(np.array([[0.1, 0.5], [0.4, 0.5], [0.6, 0.5]]))
        np.testing.assert_array_equal(included[:, 1], [False, True, False])

    def test_sampling(self):
        ds = reserve_space()
        x = egx.lhs(ds, 40, seed=0)
        self.assertTrue(is_valid(ds, x))
        # spread over the two intervals of the reserve
        self.assertEqual(np.sum(x[:, 0] < 200.0), 20)

    def test_errors(self):
        ds = reserve_space()
        with self.assertRaises(ValueError):
            ds.decreed_var_in_range("battery", "reserve", lower=300.0)  # on the bound
        with self.assertRaises(ValueError):
            ds.decreed_var_in_range("battery", "reserve", lower=250.0, upper=150.0)
        with self.assertRaises(ValueError):
            ds.at_least("reserve", "battery")  # meta variable bounded
        int_ds = egx.DesignSpace(
            [egx.XSpec(egx.XType.INT, [0, 2]), egx.XSpec(egx.XType.FLOAT, [0.0, 1.0])]
        )
        with self.assertRaises(ValueError):
            int_ds.decreed_var_in_range(1, 0, lower=1.0)  # discrete meta

    def test_minimize(self):
        ds = reserve_space()
        evaluated = []

        def fun(x):
            evaluated.append(x.copy())
            return reserve(x)

        res = egx.Egor(ds, n_doe=10, seed=42).minimize(fun, max_iters=20)
        for x in evaluated:
            self.assertTrue(is_valid(ds, x))
        self.assertLess(res.result.x_opt[0], 200.0)
        self.assertLess(res.result.y_opt[0], -0.7)


class TestEgorDesignSpace(unittest.TestCase):
    def test_minimize(self):
        ds = motors_space()
        evaluated = []

        def fun(x):
            evaluated.append(x.copy())
            return motors(x)

        res = egx.Egor(ds, n_doe=8, seed=1).minimize(fun, max_iters=10)
        # only valid points are evaluated
        for x in evaluated:
            self.assertTrue(is_valid(ds, x))
        self.assertTrue(is_valid(ds, res.result.x_doe))
        self.assertEqual(res.result.x_opt[0], 1.0)
        self.assertLess(res.result.y_opt[0], 1e-2)

    def test_given_doe_is_corrected(self):
        ds = motors_space()
        x_doe = np.array(
            [[0.0, 1.5, 1.5], [1.0, 0.9, 1.8], [2.0, 0.7, 1.9], [1.0, 1.6, 0.6]]
        )
        res = egx.Egor(ds, x_doe=x_doe, seed=0).minimize(motors, max_iters=2)
        np.testing.assert_array_equal(res.result.x_doe[:4], ds.correct(x_doe)[0])

    def test_suggest(self):
        ds = mlp_space()
        x_doe = egx.lhs(ds, 20, seed=42)
        y_doe = np.sum(x_doe[:, [0, 3, 6]] ** 2, axis=1, keepdims=True)
        x = egx.Egor(ds, seed=42).suggest(x_doe, y_doe)
        self.assertEqual(x.shape, (1, 13))
        self.assertTrue(is_valid(ds, x))

    def test_coego_is_rejected(self):
        with self.assertRaises(ValueError):
            egx.Egor(motors_space(), coego_n_coop=2).minimize(motors, max_iters=1)

    def test_belfegor(self):
        ds = motors_space()

        def fun(x):
            y = motors(x)
            return np.hstack([y, (x[:, [1]] - 0.5) ** 2])

        res = egx.Belfegor(ds, n_obj=2, n_doe=8, seed=0).minimize(fun, max_iters=2)
        self.assertTrue(is_valid(ds, res.result.x_doe))


class TestGpxDesignSpace(unittest.TestCase):
    def setUp(self):
        self.ds = motors_space()
        self.xt = egx.lhs(self.ds, 12, seed=0)
        self.yt = motors(self.xt).ravel()

    def test_fit(self):
        gpx = egx.Gpx.builder(self.ds, seed=0).fit(self.xt, self.yt)
        self.assertTrue(str(gpx).startswith("HierarchicalMixture"))
        # one theta per variable
        self.assertEqual(gpx.thetas.shape, (1, 3))
        np.testing.assert_allclose(gpx.predict(self.xt), self.yt, atol=1e-6)
        # the values of excluded variables don't matter
        x = np.array([[0.0, 0.7, 1.9], [0.0, 1.9, 0.6]])
        pred = gpx.predict(x)
        self.assertAlmostEqual(pred[0], pred[1])
        self.assertEqual(gpx.predict_gradients(x).shape, (2, 3))

    def test_save_load_update(self):
        gpx = egx.Gpx.builder(self.ds, seed=0).fit(self.xt, self.yt)
        x = egx.lhs(self.ds, 5, seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            for name in ["gpx.json", "gpx.bin"]:
                path = os.path.join(tmp, name)
                self.assertTrue(gpx.save(path))
                loaded = egx.Gpx.load(path)
                self.assertTrue(str(loaded).startswith("HierarchicalMixture"))
                np.testing.assert_allclose(loaded.predict(x), gpx.predict(x), atol=1e-8)
        x_new = np.array([[2.0, 1.3, 1.1]])
        updated = gpx.update(x_new, motors(x_new).ravel())
        self.assertEqual(updated.training_data()[0].shape, (13, 3))
        np.testing.assert_allclose(
            updated.predict(x_new), motors(x_new).ravel(), atol=1e-6
        )

    def test_any_correlation(self):
        for corr_spec in [
            egx.CorrelationSpec.ABSOLUTE_EXPONENTIAL,
            egx.CorrelationSpec.MATERN32,
            egx.CorrelationSpec.MATERN52,
        ]:
            gpx = egx.Gpx.builder(self.ds, corr_spec=corr_spec, seed=0).fit(
                self.xt, self.yt
            )
            self.assertTrue(str(gpx).startswith("HierarchicalMixture"))
            self.assertEqual(gpx.thetas.shape, (1, 3))
            np.testing.assert_allclose(gpx.predict(self.xt), self.yt, atol=1e-6)

    def test_kpls(self):
        # PLS over the variables: one theta per PLS component
        gpx = egx.Gpx.builder(self.ds, kpls_dim=2, seed=0).fit(self.xt, self.yt)
        self.assertTrue(str(gpx).startswith("HierarchicalMixture"))
        self.assertEqual(gpx.thetas.shape, (1, 2))
        np.testing.assert_allclose(gpx.predict(self.xt), self.yt, atol=1e-6)
        # as many components as variables: no reduction
        gpx = egx.Gpx.builder(self.ds, kpls_dim=3, seed=0).fit(self.xt, self.yt)
        self.assertEqual(gpx.thetas.shape, (1, 3))

    def test_unsupported_options(self):
        with self.assertRaises(ValueError):
            egx.Gpx.builder(self.ds, n_clusters=2).fit(self.xt, self.yt)

    def test_without_decreed_variables(self):
        # value constraints only: a mixed-integer model, Matern allowed
        ds = egx.DesignSpace(
            [egx.XSpec(egx.XType.ENUM, [3]), egx.XSpec(egx.XType.INT, [0, 2])]
        ).forbid(0, [2], 1, [2])
        xt = egx.lhs(ds, 12, seed=0)
        yt = xt[:, 0] + xt[:, 1]
        for corr_spec in [
            egx.CorrelationSpec.SQUARED_EXPONENTIAL,
            egx.CorrelationSpec.MATERN52,
        ]:
            gpx = egx.Gpx.builder(ds, corr_spec=corr_spec, seed=0).fit(xt, yt)
            self.assertTrue(str(gpx).startswith("MixInt"))

    def test_mixint_unchanged(self):
        # without design space, a mixed-integer model as before
        xspecs = [
            egx.XSpec(egx.XType.INT, [0, 2]),
            egx.XSpec(egx.XType.FLOAT, [0.5, 2.0]),
        ]
        xt = egx.lhs(xspecs, 10, seed=0)
        gpx = egx.Gpx.builder(xspecs, seed=0).fit(xt, xt[:, 1] ** 2)
        self.assertTrue(str(gpx).startswith("MixInt"))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gpx.bin")
            gpx.save(path)
            self.assertTrue(str(egx.Gpx.load(path)).startswith("MixInt"))


if __name__ == "__main__":
    unittest.main()
