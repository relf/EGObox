"""DOT export of design spaces, and import from SMT and adsg-core"""

import importlib.util
import shutil
import subprocess
import unittest

import numpy as np

import egobox as egx

HAS_SMT = importlib.util.find_spec("smt") is not None
HAS_SMT_EXT = (
    importlib.util.find_spec("smt_design_space_ext") is not None
    and importlib.util.find_spec("ConfigSpace") is not None
)
HAS_ADSG = HAS_SMT_EXT and importlib.util.find_spec("adsg_core") is not None


def hybrid_electric() -> egx.DesignSpace:
    """Fuel reserve with 1 or 2 motors, back-up battery included below a
    reserve of 200, and pressures with p_min <= p_input"""
    ds = egx.DesignSpace(
        [
            egx.XSpec(egx.XType.INT, [0, 2]),
            egx.XSpec(egx.XType.FLOAT, [100.0, 300.0]),
            egx.XSpec(egx.XType.FLOAT, [10.0, 50.0]),
            egx.XSpec(egx.XType.FLOAT, [1.5, 5.0]),
            egx.XSpec(egx.XType.FLOAT, [1.5, 5.0]),
        ],
        names=["motors", "reserve", "battery", "p_min", "p_input"],
    )
    return (
        ds.decreed_var("reserve", "motors", [1, 2])
        .decreed_var_in_range("battery", "reserve", upper=200.0)
        .at_least("p_input", "p_min")
    )


class TestToDot(unittest.TestCase):
    def test_to_dot(self):
        dot = hybrid_electric().to_dot()
        self.assertTrue(dot.startswith("digraph design_space {"))
        for line in [
            'v0 [label="motors\\nINT [0, 2]", fillcolor=lightblue, peripheries=1];',
            'v0 -> v1 [label="in [1, 2]"];',
            'v1 -> v2 [label="< 200"];',
            'v3 -> v4 [style=dotted, label=">="];',
        ]:
            self.assertIn(line, dot)

    @unittest.skipUnless(shutil.which("dot"), "Graphviz dot not found")
    def test_rendering(self):
        svg = subprocess.run(
            ["dot", "-Tsvg"],
            input=hybrid_electric().to_dot(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertIn("<svg", svg)


def inclusion(ds: egx.DesignSpace, x: np.ndarray) -> np.ndarray:
    return ds.correct(x)[1]


@unittest.skipUnless(HAS_SMT, "smt not installed")
class TestFromSmt(unittest.TestCase):
    def test_decreed_variables(self):
        from smt.design_space import (
            CategoricalVariable,
            DesignSpace,
            FloatVariable,
            IntegerVariable,
        )

        # motors and radii, and a variable included with option B
        smt_ds = DesignSpace(
            [
                IntegerVariable(0, 2),
                FloatVariable(0.5, 2.0),
                FloatVariable(0.5, 2.0),
                CategoricalVariable(["A", "B"]),
                FloatVariable(0.0, 1.0),
            ]
        )
        smt_ds.declare_decreed_var(decreed_var=1, meta_var=0, meta_value=[1, 2])
        smt_ds.declare_decreed_var(decreed_var=2, meta_var=0, meta_value=2)
        smt_ds.declare_decreed_var(decreed_var=4, meta_var=3, meta_value="B")
        ds = egx.from_smt(smt_ds)
        self.assertEqual(ds.names, ["x0", "x1", "x2", "x3", "x4"])
        self.assertIn("x4: FLOAT [0, 1], included when x3 in [1]", repr(ds))
        self.assertEqual(ds.n_valid(), 6)
        # same inclusion as SMT on valid points
        x = egx.lhs(ds, 30, seed=0)
        np.testing.assert_array_equal(inclusion(ds, x), smt_ds.correct_get_acting(x)[1])

    def test_unsupported_object(self):
        with self.assertRaises(TypeError):
            egx.from_smt(object())


@unittest.skipUnless(HAS_SMT_EXT, "smt_design_space_ext not installed")
class TestFromConfigSpace(unittest.TestCase):
    def smt_space(self):
        from smt_design_space_ext import (
            CategoricalVariable,
            ConfigSpaceDesignSpaceImpl,
            FloatVariable,
            IntegerVariable,
            OrdinalVariable,
        )

        smt_ds = ConfigSpaceDesignSpaceImpl(
            [
                CategoricalVariable(["A", "B"]),
                OrdinalVariable(["2", "4", "8"]),
                IntegerVariable(0, 3),
                FloatVariable(0.0, 1.0),
                FloatVariable(0.0, 2.0),
            ]
        )
        smt_ds.declare_decreed_var(decreed_var=3, meta_var=0, meta_value="A")
        smt_ds.declare_decreed_var(decreed_var=2, meta_var=1, meta_value=["4", "8"])
        smt_ds.add_value_constraint(var1=0, value1="B", var2=2, value2=[0, 1])
        # x4 < x3 forbidden
        smt_ds.add_value_constraint(var1=4, value1="<", var2=3, value2=">")
        return smt_ds

    def test_declarations(self):
        smt_ds = self.smt_space()
        ds = egx.from_smt(smt_ds)
        text = repr(ds)
        for line in [
            "x1: ORD [2, 4, 8]",
            "x2: INT [0, 3], included when x1 in [4, 8]",
            "x3: FLOAT [0, 1], included when x0 in [0]",
            "forbid x0 in [1] with x2 in [0, 1]",
            "x4 >= x3 + 0",
        ]:
            self.assertIn(line, text)
        # A: 1 + 2 x 4 configurations, B: 1 + 2 x 2
        self.assertEqual(ds.n_valid(), 14)

        # same inclusion as SMT on valid points, SMT giving ordinals by index
        x = egx.lhs(ds, 30, seed=0)
        x_smt = x.copy()
        x_smt[:, 1] = np.searchsorted([2.0, 4.0, 8.0], x[:, 1])
        np.testing.assert_array_equal(
            inclusion(ds, x), smt_ds.correct_get_acting(x_smt)[1]
        )

    def test_ordinal_names(self):
        from smt_design_space_ext import (
            ConfigSpaceDesignSpaceImpl,
            FloatVariable,
            OrdinalVariable,
        )

        # non numeric ordinal values: levels are their indices
        smt_ds = ConfigSpaceDesignSpaceImpl(
            [OrdinalVariable(["low", "mid", "high"]), FloatVariable(0.0, 1.0)]
        )
        smt_ds.declare_decreed_var(decreed_var=1, meta_var=0, meta_value=["high"])
        ds = egx.from_smt(smt_ds)
        self.assertIn("x0: ORD [0, 1, 2]", repr(ds))
        self.assertIn("included when x0 in [2]", repr(ds))

    def test_unsupported_construct(self):
        from ConfigSpace import ForbiddenEqualsClause

        smt_ds = self.smt_space()
        smt_ds._cs.add(ForbiddenEqualsClause(smt_ds._cs["x0"], "A"))
        with self.assertRaises(ValueError):
            egx.from_smt(smt_ds)


@unittest.skipUnless(HAS_ADSG, "adsg_core not installed")
class TestFromAdsg(unittest.TestCase):
    def test_graph(self):
        from smt_design_space_ext import (
            AdsgDesignSpaceImpl,
            CategoricalVariable,
            FloatVariable,
        )

        smt_ds = AdsgDesignSpaceImpl(
            design_variables=[
                CategoricalVariable(["A", "B"]),
                CategoricalVariable(["u", "v", "w"]),
                FloatVariable(0.0, 1.0),
            ]
        )
        smt_ds.declare_decreed_var(decreed_var=2, meta_var=0, meta_value="A")
        smt_ds.add_value_constraint(var1=0, value1="B", var2=1, value2=["u"])
        # from the design space or from its graph
        for source in [smt_ds, smt_ds.adsg]:
            ds = egx.from_smt(source)
            self.assertEqual(ds.names, ["choice_x0", "choice_x1", "x2"])
            self.assertIn("x2: FLOAT [0, 1], included when choice_x0 in [0]", repr(ds))
            # A: 3 configurations, B: 2
            self.assertEqual(ds.n_valid(), 5)


if __name__ == "__main__":
    unittest.main()
