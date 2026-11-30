//! Hierarchical design spaces

use crate::domain;
use crate::errors::moe_err;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// Corrected points and inclusion mask returned by `DesignSpace.correct()`
type Corrected<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<bool>>);

/// A variable given by index or by name
#[derive(FromPyObject)]
pub(crate) enum VarArg {
    Index(usize),
    Name(String),
}

impl VarArg {
    fn as_var(&self) -> egobox_moe::Var<'_> {
        match self {
            VarArg::Index(i) => egobox_moe::Var::Index(*i),
            VarArg::Name(name) => egobox_moe::Var::Name(name),
        }
    }
}

/// Hierarchical design space
///
/// Some variables, said *decreed*, are only *included* for some values of
/// other variables, said *meta*, and *excluded* otherwise. A continuous meta
/// variable decrees through thresholds (`decreed_var_in_range()`). Value constraints
/// forbid combinations of values of two discrete variables, and order
/// relations bound a continuous variable from below by another variable
/// (`at_least()`).
///
/// A design space can be given as `xspecs` to `Egor`, `Belfegor`, `GpMix`
/// (`Gpx.builder()`), `sampling()` and `lhs()`. Points keep one column per
/// variable, an ENUM variable being given by its category index; excluded
/// variables are set to a default value (see `correct()`).
///
/// Parameters
/// ----------
/// xspecs : list of XSpec, list of [lower, upper] or array[nx, 2]
///     Specifications of the nx variables (see `Egor`).
/// names : list of str, optional
///     Names of the variables, unique and non empty.
///     When None, variables are named x0, x1, ... after their index.
///
/// Examples
/// --------
/// >>> import egobox as egx
/// >>> radius = egx.XSpec(egx.XType.FLOAT, [0.5, 2.0])
/// >>> ds = egx.DesignSpace(
/// ...     [egx.XSpec(egx.XType.INT, [0, 2]), radius, radius],
/// ...     names=["motors", "radius_1", "radius_2"],
/// ... )
/// >>> ds = ds.decreed_var("radius_1", "motors", [1, 2]).decreed_var("radius_2", "motors", [2])
/// >>> ds.n_valid()
/// 3
///
/// References
/// ----------
/// Saves, P., Hallé-Hannan, E., Bussemaker, J., Diouane, Y., & Bartoli, N. (2026).
/// Modeling hierarchical spaces: a review and unified framework for surrogate-based
/// architecture design. Structural and Multidisciplinary Optimization, 69, 65.
/// https://doi.org/10.1007/s00158-026-04249-2
///
#[gen_stub_pyclass]
#[pyclass(module = "egobox")]
#[derive(Clone)]
pub(crate) struct DesignSpace(pub(crate) egobox_moe::DesignSpace);

impl<'a, 'py> FromPyObject<'a, 'py> for DesignSpace {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        Ok(obj.extract::<PyRef<'py, Self>>()?.clone())
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl DesignSpace {
    #[new]
    #[pyo3(signature = (xspecs, names=None))]
    fn new(
        py: Python,
        #[gen_stub(override_type(type_repr = "typing.Sequence[XSpec] | typing.Sequence[typing.Sequence[builtins.float]] | numpy.typing.NDArray[numpy.float64]", imports = ("typing", "builtins", "numpy", "numpy.typing")))]
        xspecs: Py<PyAny>,
        names: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let (xtypes, design_space) = domain::parse(py, xspecs)?;
        if design_space.is_some() {
            return Err(PyValueError::new_err(
                "xspecs should be variable specifications, not a DesignSpace",
            ));
        }
        let design_space = match names {
            None => egobox_moe::DesignSpace::new(&xtypes),
            Some(names) => {
                if names.len() != xtypes.len() {
                    return Err(PyValueError::new_err(format!(
                        "names should give one name per variable ({}), got {}",
                        xtypes.len(),
                        names.len()
                    )));
                }
                let vars: Vec<_> = names.into_iter().zip(xtypes).collect();
                egobox_moe::DesignSpace::named(&vars).map_err(moe_err)?
            }
        };
        Ok(DesignSpace(design_space))
    }

    /// Declare that variable `decreed` is included only when variable `meta`
    /// is included and takes one of `values`.
    ///
    /// `meta` has to be discrete (INT, ORD or ENUM), and `values` are given as
    /// integers for INT, levels for ORD and category indices for ENUM.
    /// Several declarations for the same decreed variable are combined with AND.
    ///
    /// Parameters
    /// ----------
    /// decreed : int or str
    ///     the decreed variable, by index or by name
    /// meta : int or str
    ///     the meta variable, by index or by name
    /// values : list of float
    ///     values of `meta` for which `decreed` is included
    ///
    /// Returns
    /// -------
    /// DesignSpace
    ///     this design space, to chain declarations
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     when a variable is unknown, a value is invalid or the declaration
    ///     creates a cycle of decrees (the design space is then unchanged)
    ///
    fn decreed_var<'py>(
        mut slf: PyRefMut<'py, Self>,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str", imports = ("builtins",)))]
        decreed: VarArg,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str", imports = ("builtins",)))]
        meta: VarArg,
        values: Vec<f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.0
            .decreed_var(decreed.as_var(), meta.as_var(), &values)
            .map_err(moe_err)?;
        Ok(slf)
    }

    /// Declare that variable `decreed` is included only when the continuous
    /// variable `meta` is included and `lower <= meta < upper`.
    ///
    /// The interval is half-open; a missing bound leaves that side unbounded.
    /// The thresholds `lower` and `upper` have to lie strictly within the
    /// bounds of `meta`, which has to be continuous (FLOAT). The thresholds of
    /// all the declarations on `meta` split its bounds into intervals: the
    /// inclusion of the other variables only changes from one interval to the
    /// next, and sampling spreads the points over the intervals. Several
    /// declarations for the same decreed variable are combined with AND. A
    /// variable that decrees others cannot be bounded by another one
    /// (`at_least()`).
    ///
    /// Parameters
    /// ----------
    /// decreed : int or str
    ///     the decreed variable, by index or by name
    /// meta : int or str
    ///     the continuous meta variable, by index or by name
    /// lower : float, optional
    ///     lowest value of `meta` including `decreed`
    /// upper : float, optional
    ///     value of `meta` from which `decreed` is excluded
    ///
    /// Returns
    /// -------
    /// DesignSpace
    ///     this design space, to chain declarations
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     when a variable is unknown or has a wrong type, a threshold is
    ///     invalid or the declaration creates a cycle of decrees (the design
    ///     space is then unchanged)
    ///
    /// Examples
    /// --------
    /// >>> import numpy as np
    /// >>> import egobox as egx
    /// >>> ds = egx.DesignSpace([[100.0, 300.0], [10.0, 50.0]], names=["reserve", "battery"])
    /// >>> ds = ds.decreed_var_in_range("battery", "reserve", upper=200.0)
    /// >>> ds.correct(np.array([[150.0, 20.0], [250.0, 20.0]]))[1].tolist()
    /// [[True, True], [True, False]]
    ///
    #[pyo3(signature = (decreed, meta, lower=None, upper=None))]
    fn decreed_var_in_range<'py>(
        mut slf: PyRefMut<'py, Self>,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str", imports = ("builtins",)))]
        decreed: VarArg,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str", imports = ("builtins",)))]
        meta: VarArg,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let (decreed, meta) = (decreed.as_var(), meta.as_var());
        let ds = &mut slf.0;
        match (lower, upper) {
            (Some(a), Some(b)) => ds.decreed_var_in_range(decreed, meta, a..b),
            (Some(a), None) => ds.decreed_var_in_range(decreed, meta, a..),
            (None, Some(b)) => ds.decreed_var_in_range(decreed, meta, ..b),
            (None, None) => ds.decreed_var_in_range(decreed, meta, ..),
        }
        .map_err(moe_err)?;
        Ok(slf)
    }

    /// Forbid that variable `var1` takes one of `values1` while variable `var2`
    /// takes one of `values2`, when both are included.
    ///
    /// Both variables have to be discrete, with values given as for
    /// `decreed_var()`. The variable that comes later in the order of the
    /// decrees is the one restricted (partially decreed).
    ///
    /// Parameters
    /// ----------
    /// var1 : int or str
    ///     the first variable, by index or by name
    /// values1 : list of float
    ///     values of `var1`
    /// var2 : int or str
    ///     the second variable, by index or by name
    /// values2 : list of float
    ///     values of `var2`
    ///
    /// Returns
    /// -------
    /// DesignSpace
    ///     this design space, to chain declarations
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     when a variable is unknown, a value is invalid or no valid
    ///     configuration would be left (the design space is then unchanged)
    ///
    fn forbid<'py>(
        mut slf: PyRefMut<'py, Self>,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str", imports = ("builtins",)))]
        var1: VarArg,
        values1: Vec<f64>,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str", imports = ("builtins",)))]
        var2: VarArg,
        values2: Vec<f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.0
            .forbid(var1.as_var(), &values1, var2.as_var(), &values2)
            .map_err(moe_err)?;
        Ok(slf)
    }

    /// Declare that continuous variable `var` takes values at least
    /// `other + offset`, when both are included: an order relation such as
    /// `p_min <= p_input`, or a lower bound given by another variable such as
    /// `l >= m + 1`.
    ///
    /// `var` has to be continuous (FLOAT), `other` FLOAT, INT or ORD, and the
    /// upper bound of `other` plus `offset` must not exceed the upper bound of
    /// `var`. `var` is raised to `other + offset` by `correct()`, and sampled
    /// within its allowed interval. Bounds between discrete variables are
    /// declared with `forbid()`.
    ///
    /// Parameters
    /// ----------
    /// var : int or str
    ///     the bounded continuous variable, by index or by name
    /// other : int or str
    ///     the variable giving the lower bound, by index or by name
    /// offset : float
    ///     added to `other` (default 0.0)
    ///
    /// Returns
    /// -------
    /// DesignSpace
    ///     this design space, to chain declarations
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     when a variable is unknown or has a wrong type, the bounds leave no
    ///     room, or the relation creates a cycle with the decrees and the other
    ///     relations (the design space is then unchanged)
    ///
    #[pyo3(signature = (var, other, offset=0.0))]
    fn at_least<'py>(
        mut slf: PyRefMut<'py, Self>,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str", imports = ("builtins",)))]
        var: VarArg,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str", imports = ("builtins",)))]
        other: VarArg,
        offset: f64,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.0
            .at_least(var.as_var(), other.as_var(), offset)
            .map_err(moe_err)?;
        Ok(slf)
    }

    /// Names of the variables
    #[getter]
    fn names(&self) -> Vec<String> {
        self.0.names().to_vec()
    }

    /// Number of variables
    #[getter]
    fn nx(&self) -> usize {
        self.0.xtypes().len()
    }

    /// Number of combinations of values of the discrete variables, ignoring
    /// decrees and value constraints. Each interval of a continuous meta
    /// variable counts as one value.
    fn n_declared(&self) -> u128 {
        self.0.n_declared()
    }

    /// Number of valid configurations of the discrete variables, allowed by
    /// the decrees and the value constraints, excluded variables not being
    /// counted. Each interval of an included continuous meta variable counts
    /// as one value.
    fn n_valid(&self) -> u128 {
        self.0.n_valid()
    }

    /// Correct points to valid ones and tell which variables they include.
    ///
    /// Each included discrete variable is cast to the nearest value it can
    /// take, and each excluded variable is set to a default value: the lower
    /// bound for FLOAT and INT, the smallest level for ORD and the first
    /// category for ENUM.
    ///
    /// Parameters
    /// ----------
    /// x : array[n, nx]
    ///     points, one column per variable, an ENUM variable being given by
    ///     its category index
    ///
    /// Returns
    /// -------
    /// tuple[array[n, nx], array[n, nx] of bool]
    ///     the corrected points and, for each point and each variable,
    ///     whether the variable is included
    ///
    #[gen_stub(override_return_type(type_repr = "tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.bool_]]", imports = ("numpy", "numpy.typing")))]
    fn correct<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<f64>) -> PyResult<Corrected<'py>> {
        let (xcorr, included) = self
            .0
            .correct_get_included(&x.as_array())
            .map_err(moe_err)?;
        Ok((xcorr.into_pyarray(py), included.into_pyarray(py)))
    }

    /// Role graph of the design space in the Graphviz DOT language.
    ///
    /// Variables are boxes labelled with their name and type, filled by role:
    /// white when neutral, light blue when meta, light yellow when decreed, pale
    /// green when both, with a double border when partially decreed. Decrees
    /// are arcs from meta to decreed variables, labelled with the values or
    /// the interval of the condition, with intermediate `and`/`or` nodes.
    /// Value constraints are dashed lines, order relations (`at_least()`)
    /// dotted arcs.
    ///
    /// Render it with Graphviz, e.g. `dot -Tpng ds.dot -o ds.png`, or with the
    /// `graphviz` Python package (`graphviz.Source(ds.to_dot())`), neither being
    /// a dependency of egobox.
    ///
    /// Returns
    /// -------
    /// str
    ///     the graph in the DOT language
    ///
    fn to_dot(&self) -> String {
        self.0.to_dot()
    }

    fn __repr__(&self) -> String {
        let ds = &self.0;
        let mut lines: Vec<String> = ds
            .xtypes()
            .iter()
            .enumerate()
            .map(|(i, xtype)| {
                let mut line = format!("    {}: {}", ds.name(i), xtype_repr(xtype));
                if let Some(condition) = ds.condition(i) {
                    line += &format!(", included when {}", condition_repr(ds, condition));
                }
                line
            })
            .collect();
        lines.extend(ds.value_constraints().iter().map(|c| {
            format!(
                "    forbid {} in [{}] with {} in [{}]",
                ds.name(c.var1),
                values_repr(&c.values1),
                ds.name(c.var2),
                values_repr(&c.values2)
            )
        }));
        lines.extend(ds.order_relations().iter().map(|r| {
            format!(
                "    {} >= {} + {}",
                ds.name(r.var),
                ds.name(r.other),
                r.offset
            )
        }));
        format!("DesignSpace(\n{},\n)", lines.join(",\n"))
    }
}

fn values_repr(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn xtype_repr(xtype: &egobox_moe::XType) -> String {
    match xtype {
        egobox_moe::XType::Float(lower, upper) => format!("FLOAT [{lower}, {upper}]"),
        egobox_moe::XType::Int(lower, upper) => format!("INT [{lower}, {upper}]"),
        egobox_moe::XType::Ord(levels) => format!("ORD [{}]", values_repr(levels)),
        egobox_moe::XType::Enum(n) => format!("ENUM({n})"),
    }
}

fn condition_repr(ds: &egobox_moe::DesignSpace, condition: &egobox_moe::Condition) -> String {
    let join = |conditions: &[egobox_moe::Condition], op: &str| {
        let parts: Vec<_> = conditions.iter().map(|c| condition_repr(ds, c)).collect();
        format!("({})", parts.join(op))
    };
    match condition {
        egobox_moe::Condition::In { var, values } => {
            format!("{} in [{}]", ds.name(*var), values_repr(values))
        }
        egobox_moe::Condition::InRange { var, lower, upper } => {
            let name = ds.name(*var);
            match (lower, upper) {
                (Some(a), Some(b)) => format!("{a} <= {name} < {b}"),
                (Some(a), None) => format!("{name} >= {a}"),
                (None, Some(b)) => format!("{name} < {b}"),
                (None, None) => format!("{name} included"),
            }
        }
        egobox_moe::Condition::And(conditions) => join(conditions, " and "),
        egobox_moe::Condition::Or(conditions) => join(conditions, " or "),
        condition => format!("{condition:?}"),
    }
}
