//! Hierarchical design spaces
//!
//! In a hierarchical design space, some variables are *included* only for
//! some values of other variables, and *excluded* otherwise. For instance, the
//! radius of the second propeller of a motor only exists when that motor has
//! two propellers.
//!
//! A [`DesignSpace`] holds the type of each variable ([`XType`]) and, for each
//! *decreed* variable, the [`Condition`] under which it is included. Conditions
//! refer to *meta* variables, which may themselves be decreed: together they
//! form the role graph, which must be acyclic.
//!
//! [Value constraints](ValueConstraint) forbid combinations of values of two
//! discrete variables, such as no more than 35 units per layer with a given
//! optimizer. The variable that comes later in the topological order is then
//! *partially decreed*: it is always included, but the values it can take
//! depend on the other one. [Order relations](OrderRelation) bound a
//! continuous variable from below by another variable, such as
//! `p_min <= p_input` ([`DesignSpace::at_least`]): the bounded variable is
//! partially decreed as well.
//!
//! A continuous variable decrees others through thresholds
//! ([`DesignSpace::decreed_var_in_range`]), such as a battery included when
//! the fuel reserve is below 200. Its thresholds split its bounds into
//! *intervals* ([`DesignSpace::intervals`]), which play the role of the values
//! of a discrete meta variable in the configurations.
//!
//! Variables are given by name or by index ([`Var`]). Every variable has a
//! name: the one given to [`DesignSpace::named`], which is preferred, or
//! `x0`, `x1`, ... after its index with [`DesignSpace::new`]. Error messages
//! show the names.
//!
//! Points keep a fixed size, with one entry for every variable. The correction
//! ([`DesignSpace::correct_get_included`]) casts each variable to the nearest
//! value it can take, works out which variables are included, and sets
//! excluded variables to a fixed default value, so that points that only
//! differ in excluded variables become identical.
//!
//! # Reference
//!
//! Saves, P., Hallé-Hannan, E., Bussemaker, J., Diouane, Y., Bartoli, N.
//! (2026). Modeling hierarchical spaces: a review and unified framework for
//! surrogate-based architecture design. Structural and Multidisciplinary
//! Optimization, 69, 65. <https://doi.org/10.1007/s00158-026-04249-2>

mod correction;
mod dot;
mod embedding;
mod sampling;
mod surrogate;

pub use sampling::HierarchicalSampling;
pub use surrogate::{
    HierarchicalGpMixture, HierarchicalGpMixtureParams, HierarchicalGpMixtureValidParams,
    algebraic_kernel_unsupported_option,
};

use crate::errors::{MoeError, Result};
use crate::mixint::space::{
    check_enum_indices, fold_with_enum_index, unfold_with_enum_mask, unfolded_width,
};
use crate::xtypes::XType;
use bitflags::bitflags;
use ndarray::{Array1, Array2, ArrayBase, Data, Ix2};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::ops::{Bound, RangeBounds};

bitflags! {
    /// Roles of a variable in a [`DesignSpace`].
    ///
    /// Roles are flags that can be combined: a variable that decrees other
    /// variables while being decreed itself is both [`META`](Role::META) and
    /// [`DECREED`](Role::DECREED). A variable with no role
    /// ([`is_empty()`](Role::is_empty)) is *neutral*: it is always included,
    /// can take all the values of its type, and has no effect on other
    /// variables.
    #[derive(PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Clone, Copy)]
    pub struct Role: u8 {
        /// Decrees the inclusion of other variables, or restricts their values
        /// through value constraints
        const META = 1;
        /// Included only for some values of other variables
        const DECREED = 1 << 1;
        /// Values restricted by other variables through value constraints
        const PARTIALLY_DECREED = 1 << 2;
    }
}

/// A variable of a [`DesignSpace`], given by index or by name.
///
/// Methods that take a variable accept `impl Into<Var>`: an index (`usize`)
/// or a name (`&str` or `&String`), such as `x0`, `x1`, ... for a design space
/// built with [`DesignSpace::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Var<'a> {
    /// Index of the variable
    Index(usize),
    /// Name of the variable
    Name(&'a str),
}

impl From<usize> for Var<'_> {
    fn from(index: usize) -> Self {
        Var::Index(index)
    }
}

impl<'a> From<&'a str> for Var<'a> {
    fn from(name: &'a str) -> Self {
        Var::Name(name)
    }
}

impl<'a> From<&'a String> for Var<'a> {
    fn from(name: &'a String) -> Self {
        Var::Name(name)
    }
}

/// Condition under which a decreed variable is included.
///
/// A discrete variable is tested against values ([`In`](Condition::In)),
/// given in folded space: integers for `Int` variables, levels for `Ord`
/// variables, and level indices for `Enum` variables. A continuous variable
/// is tested against an interval ([`InRange`](Condition::InRange)), whose
/// bounds are *thresholds* of the variable.
///
/// [`And`](Condition::And) and [`Or`](Condition::Or) combine conditions:
/// they are the intermediate nodes of the role graph.
///
/// Conditions refer to variables by index. [`DesignSpace::is_in`] and
/// [`DesignSpace::in_range`] build a condition from a variable name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Condition {
    /// Holds when the variable `var` is included and takes one of `values`
    In {
        /// Index of the meta variable
        var: usize,
        /// Values of the meta variable for which the condition holds
        values: Vec<f64>,
    },
    /// Holds when all the conditions hold
    And(Vec<Condition>),
    /// Holds when at least one of the conditions holds
    Or(Vec<Condition>),
    // Last: postcard identifies variants by position
    /// Holds when the continuous variable `var` is included and
    /// `lower <= x[var] < upper`, a missing bound leaving that side unbounded
    InRange {
        /// Index of the continuous meta variable
        var: usize,
        /// Lowest value for which the condition holds, if any
        lower: Option<f64>,
        /// Value from which the condition no longer holds, if any
        upper: Option<f64>,
    },
}

impl Condition {
    /// Condition that holds when the variable of index `var` is included and
    /// takes one of `values`
    pub fn is_in(var: usize, values: &[f64]) -> Self {
        Condition::In {
            var,
            values: values.to_vec(),
        }
    }

    /// Condition that holds when the continuous variable of index `var` is
    /// included and its value lies in `range`, which is half-open: `a..b`,
    /// `a..`, `..b` or `..`.
    ///
    /// Fails for other kinds of ranges (`a..=b`, `..=b`). The thresholds are
    /// checked when the condition is declared.
    pub fn in_range(var: usize, range: impl RangeBounds<f64>) -> Result<Self> {
        let lower = match range.start_bound() {
            Bound::Included(&a) => Some(a),
            Bound::Unbounded => None,
            Bound::Excluded(_) => return Err(not_half_open()),
        };
        let upper = match range.end_bound() {
            Bound::Excluded(&b) => Some(b),
            Bound::Unbounded => None,
            Bound::Included(_) => return Err(not_half_open()),
        };
        Ok(Condition::InRange { var, lower, upper })
    }

    /// Sorted indices of the variables the condition depends on
    fn vars(&self) -> Vec<usize> {
        fn collect(c: &Condition, out: &mut Vec<usize>) {
            match c {
                Condition::In { var, .. } | Condition::InRange { var, .. } => out.push(*var),
                Condition::And(cs) | Condition::Or(cs) => cs.iter().for_each(|c| collect(c, out)),
            }
        }
        let mut vars = vec![];
        collect(self, &mut vars);
        vars.sort_unstable();
        vars.dedup();
        vars
    }

    /// Whether the condition holds for a point, given the folded values and
    /// the inclusion of the variables it depends on
    fn holds(&self, folded: &[f64], included: &[bool]) -> bool {
        match self {
            Condition::In { var, values } => included[*var] && values.contains(&folded[*var]),
            Condition::InRange { var, lower, upper } => {
                let v = folded[*var];
                included[*var] && lower.is_none_or(|a| a <= v) && upper.is_none_or(|b| v < b)
            }
            Condition::And(cs) => cs.iter().all(|c| c.holds(folded, included)),
            Condition::Or(cs) => cs.iter().any(|c| c.holds(folded, included)),
        }
    }

    /// Add the values the condition tests to `mentioned`, indexed by variable
    fn collect_values(&self, mentioned: &mut [Vec<f64>]) {
        match self {
            Condition::In { var, values } => mentioned[*var].extend(values),
            Condition::InRange { var, lower, upper } => {
                mentioned[*var].extend(lower.iter().chain(upper))
            }
            Condition::And(cs) | Condition::Or(cs) => {
                cs.iter().for_each(|c| c.collect_values(mentioned))
            }
        }
    }

    /// Check the condition against the variable types, for the variable `decreed`
    fn validate(&self, xtypes: &[XType], names: &[String], decreed: usize) -> Result<()> {
        let label = |i| label(names, i);
        match self {
            Condition::In { var, values } => {
                if *var == decreed {
                    return Err(invalid(format!(
                        "variable {} cannot decree itself",
                        label(*var)
                    )));
                }
                if values.is_empty() {
                    return Err(invalid(format!(
                        "no value given for meta variable {}: variable {} would never be included",
                        label(*var),
                        label(decreed)
                    )));
                }
                check_values(xtypes, names, *var, values)
            }
            Condition::InRange { var, lower, upper } => {
                if *var == decreed {
                    return Err(invalid(format!(
                        "variable {} cannot decree itself",
                        label(*var)
                    )));
                }
                let Some(xtype) = xtypes.get(*var) else {
                    return Err(invalid(format!(
                        "variable {var} out of range: the design space has {} variables",
                        xtypes.len()
                    )));
                };
                let XType::Float(lb, ub) = *xtype else {
                    return Err(invalid(format!(
                        "variable {} is discrete: interval conditions are for continuous \
                         variables, discrete ones decree through their values (is_in)",
                        label(*var)
                    )));
                };
                for t in lower.iter().chain(upper) {
                    if !(t.is_finite() && lb < *t && *t < ub) {
                        return Err(invalid(format!(
                            "threshold {t} of variable {} should lie strictly within its \
                             bounds [{lb}, {ub}]",
                            label(*var)
                        )));
                    }
                }
                if let (Some(a), Some(b)) = (lower, upper)
                    && a >= b
                {
                    return Err(invalid(format!(
                        "empty interval [{a}, {b}) of variable {}: variable {} would never be \
                         included",
                        label(*var),
                        label(decreed)
                    )));
                }
                Ok(())
            }
            Condition::And(cs) | Condition::Or(cs) => {
                if cs.is_empty() {
                    return Err(invalid(format!(
                        "empty And/Or condition for variable {}",
                        label(decreed)
                    )));
                }
                cs.iter()
                    .try_for_each(|c| c.validate(xtypes, names, decreed))
            }
        }
    }
}

/// A forbidden combination of values of two discrete variables: `var1` cannot
/// take one of `values1` while `var2` takes one of `values2`, when both are
/// included.
///
/// Values are given in folded space, as in [`Condition`]. Declared with
/// [`DesignSpace::forbid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ValueConstraint {
    /// Index of the first variable
    pub var1: usize,
    /// Values of the first variable
    pub values1: Vec<f64>,
    /// Index of the second variable
    pub var2: usize,
    /// Values of the second variable
    pub values2: Vec<f64>,
}

impl ValueConstraint {
    /// Check the constraint against the variable types
    fn validate(&self, xtypes: &[XType], names: &[String]) -> Result<()> {
        if self.var1 == self.var2 {
            return Err(invalid(format!(
                "a value constraint needs two different variables, got {} twice",
                label(names, self.var1)
            )));
        }
        for (var, values) in [(self.var1, &self.values1), (self.var2, &self.values2)] {
            if values.is_empty() {
                return Err(invalid(format!(
                    "no value given for variable {} in a value constraint",
                    label(names, var)
                )));
            }
            check_values(xtypes, names, var, values)?;
        }
        Ok(())
    }
}

/// A lower bound of a continuous variable given by another variable: `var`
/// takes values at least `other + offset` when both are included.
///
/// Declared with [`DesignSpace::at_least`]. `var` is continuous (Float),
/// `other` is Float, Int or Ord.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct OrderRelation {
    /// Index of the bounded continuous variable
    pub var: usize,
    /// Index of the variable giving the lower bound
    pub other: usize,
    /// Offset added to `other`
    pub offset: f64,
}

impl OrderRelation {
    /// Check the relation against the variable types and bounds
    fn validate(&self, xtypes: &[XType], names: &[String]) -> Result<()> {
        let label = |i| label(names, i);
        let n = xtypes.len();
        for i in [self.var, self.other] {
            if i >= n {
                return Err(invalid(format!(
                    "variable {i} out of range: the design space has {n} variables"
                )));
            }
        }
        if self.var == self.other {
            return Err(invalid(format!(
                "variable {} cannot be bounded by itself",
                label(self.var)
            )));
        }
        if !self.offset.is_finite() {
            return Err(invalid(format!(
                "the offset should be finite, got {}",
                self.offset
            )));
        }
        let XType::Float(_, var_ub) = xtypes[self.var] else {
            return Err(invalid(format!(
                "variable {} is not continuous: only Float variables can be bounded by another \
                 variable (use forbid() for discrete ones)",
                label(self.var)
            )));
        };
        let other_ub = match &xtypes[self.other] {
            XType::Float(_, ub) => *ub,
            XType::Int(_, ub) => *ub as f64,
            XType::Ord(levels) => levels.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            XType::Enum(_) => {
                return Err(invalid(format!(
                    "variable {} is an Enum: it cannot bound another variable",
                    label(self.other)
                )));
            }
        };
        if other_ub + self.offset > var_ub {
            return Err(invalid(format!(
                "variable {} cannot be at least {} + {}: the upper bound of {} plus the offset \
                 ({}) exceeds the upper bound of {} ({var_ub})",
                label(self.var),
                label(self.other),
                self.offset,
                label(self.other),
                other_ub + self.offset,
                label(self.var)
            )));
        }
        Ok(())
    }
}

/// A value constraint seen from the variable it restricts: when `source` is
/// included and takes one of `source_values`, the restricted variable cannot
/// take any of the `forbidden` values
#[derive(Clone, Debug)]
struct Restriction {
    source: usize,
    source_values: Vec<f64>,
    forbidden: Vec<f64>,
}

/// A hierarchical design space: variable types, variable names, the
/// conditions under which decreed variables are included, and the value
/// constraints between discrete variables.
///
/// # Example
///
/// A wing carries `m` motors, `m` in {0, 1, 2}. Motor `i` has `p_i`
/// propellers, `p_i` in {1, 2}, and propeller `j` of motor `i` has a radius
/// `r_ij`.
///
/// ```
/// use egobox_moe::{DesignSpace, Role, XType};
/// use ndarray::array;
///
/// let r = XType::Float(0.5, 2.);
/// let mut ds = DesignSpace::named(&[
///     ("m", XType::Int(0, 2)),
///     ("p_1", XType::Int(1, 2)),
///     ("p_2", XType::Int(1, 2)),
///     ("r_11", r.clone()),
///     ("r_12", r.clone()),
///     ("r_21", r.clone()),
///     ("r_22", r),
/// ])?;
/// ds.decreed_var("p_1", "m", &[1., 2.])?
///     .decreed_var("p_2", "m", &[2.])?
///     .decreed_var("r_11", "p_1", &[1., 2.])?
///     .decreed_var("r_12", "p_1", &[2.])?
///     .decreed_var("r_21", "p_2", &[1., 2.])?
///     .decreed_var("r_22", "p_2", &[2.])?;
/// assert_eq!(ds.role("p_1"), Role::META | Role::DECREED);
///
/// // One motor with two propellers: the second motor is excluded
/// let x = array![[1., 2., 2., 1.2, 1.3, 1.4, 1.5]];
/// let (x, included) = ds.correct_get_included(&x)?;
/// assert_eq!(x, array![[1., 2., 1., 1.2, 1.3, 0.5, 0.5]]);
/// assert_eq!(included, array![[true, true, false, true, true, false, false]]);
/// # Ok::<(), egobox_moe::MoeError>(())
/// ```
///
/// Variables can also be given by index, `ds.decreed_var(1, 0, &[1., 2.])`.
/// A design space built with [`DesignSpace::new`] names its variables `x0`,
/// `x1`, ... after their index, so the same declaration there reads
/// `ds.decreed_var("x1", "x0", &[1., 2.])`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "DesignSpaceSpec", into = "DesignSpaceSpec")]
pub struct DesignSpace {
    /// Type of each variable
    xtypes: Vec<XType>,
    /// Name of each variable, `x0`, `x1`, ... by default
    names: Vec<String>,
    /// Inclusion condition of each variable, `None` when always included
    conditions: Vec<Option<Condition>>,
    /// Value constraints, in declaration order
    constraints: Vec<ValueConstraint>,
    /// Lower bounds of continuous variables given by other variables, in
    /// declaration order
    orders: Vec<OrderRelation>,
    /// Variable indices in topological order of the decrees and the order
    /// relations
    order: Vec<usize>,
    /// For each variable, the value constraints that restrict it
    restrictions: Vec<Vec<Restriction>>,
    /// For each variable, the sorted values that conditions and value
    /// constraints test. The other values of a variable all have the same
    /// effect on the other variables.
    mentioned: Vec<Vec<f64>>,
}

/// Serialized form of a [`DesignSpace`], checked on deserialization
#[derive(Serialize, Deserialize)]
struct DesignSpaceSpec {
    xtypes: Vec<XType>,
    /// Always written; can be left out in JSON for the default names
    #[serde(default)]
    names: Option<Vec<String>>,
    conditions: Vec<Option<Condition>>,
    /// Can be left out in JSON when there is none
    #[serde(default)]
    constraints: Vec<ValueConstraint>,
    /// Can be left out in JSON when there is none
    #[serde(default)]
    orders: Vec<OrderRelation>,
}

impl From<DesignSpace> for DesignSpaceSpec {
    fn from(ds: DesignSpace) -> Self {
        DesignSpaceSpec {
            xtypes: ds.xtypes,
            names: Some(ds.names),
            conditions: ds.conditions,
            constraints: ds.constraints,
            orders: ds.orders,
        }
    }
}

impl TryFrom<DesignSpaceSpec> for DesignSpace {
    type Error = MoeError;

    fn try_from(spec: DesignSpaceSpec) -> Result<Self> {
        let names = match spec.names {
            Some(names) => {
                check_names(&names, spec.xtypes.len())?;
                names
            }
            None => default_names(spec.xtypes.len()),
        };
        if spec.conditions.len() != spec.xtypes.len() {
            return Err(invalid(format!(
                "{} conditions given for {} variables",
                spec.conditions.len(),
                spec.xtypes.len()
            )));
        }
        for (i, condition) in spec.conditions.iter().enumerate() {
            if let Some(condition) = condition {
                condition.validate(&spec.xtypes, &names, i)?;
            }
        }
        for constraint in &spec.constraints {
            constraint.validate(&spec.xtypes, &names)?;
        }
        for relation in &spec.orders {
            relation.validate(&spec.xtypes, &names)?;
        }
        DesignSpace::build(
            spec.xtypes,
            names,
            spec.conditions,
            spec.constraints,
            spec.orders,
        )
    }
}

impl DesignSpace {
    /// A design space with the given variable types, where all variables are
    /// included (no hierarchy yet). Variables are named `x0`, `x1`, ... after
    /// their index.
    pub fn new(xtypes: &[XType]) -> Self {
        let n = xtypes.len();
        DesignSpace {
            xtypes: xtypes.to_vec(),
            names: default_names(n),
            conditions: vec![None; n],
            constraints: vec![],
            orders: vec![],
            order: (0..n).collect(),
            restrictions: vec![vec![]; n],
            mentioned: vec![vec![]; n],
        }
    }

    /// A design space from checked parts. Orders the variables, orients the
    /// value constraints along that order, and checks that a valid
    /// configuration exists.
    fn build(
        xtypes: Vec<XType>,
        names: Vec<String>,
        conditions: Vec<Option<Condition>>,
        constraints: Vec<ValueConstraint>,
        orders: Vec<OrderRelation>,
    ) -> Result<Self> {
        let n = xtypes.len();
        for r in &orders {
            if conditions
                .iter()
                .flatten()
                .any(|c| c.vars().contains(&r.var))
            {
                return Err(invalid(format!(
                    "variable {} decrees other variables: it cannot be bounded by another \
                     variable (at_least)",
                    label(&names, r.var)
                )));
            }
        }
        let order = topological_order(&conditions, &orders, &names)?;
        let mut position = vec![0; n];
        for (k, &i) in order.iter().enumerate() {
            position[i] = k;
        }
        let mut restrictions = vec![vec![]; n];
        let mut mentioned = vec![vec![]; n];
        conditions
            .iter()
            .flatten()
            .for_each(|c| c.collect_values(&mut mentioned));
        for c in &constraints {
            let ((source, source_values), (target, forbidden)) =
                if position[c.var1] < position[c.var2] {
                    ((c.var1, &c.values1), (c.var2, &c.values2))
                } else {
                    ((c.var2, &c.values2), (c.var1, &c.values1))
                };
            restrictions[target].push(Restriction {
                source,
                source_values: source_values.clone(),
                forbidden: forbidden.clone(),
            });
            mentioned[c.var1].extend(&c.values1);
            mentioned[c.var2].extend(&c.values2);
        }
        for values in &mut mentioned {
            values.sort_by(f64::total_cmp);
            values.dedup();
        }
        let ds = DesignSpace {
            xtypes,
            names,
            conditions,
            constraints,
            orders,
            order,
            restrictions,
            mentioned,
        };
        if !ds.has_valid_configuration(&ds.no_pins()) {
            return Err(invalid(
                "the value constraints leave no valid configuration".to_string(),
            ));
        }
        Ok(ds)
    }

    /// A design space with the given variable names and types, where all
    /// variables are included (no hierarchy yet). Variables can be given by
    /// name or by index.
    ///
    /// Fails when a name is empty or used twice.
    pub fn named<S: AsRef<str>>(vars: &[(S, XType)]) -> Result<Self> {
        let names: Vec<String> = vars.iter().map(|(n, _)| n.as_ref().to_string()).collect();
        check_names(&names, vars.len())?;
        let xtypes: Vec<XType> = vars.iter().map(|(_, t)| t.clone()).collect();
        Ok(DesignSpace {
            names,
            ..DesignSpace::new(&xtypes)
        })
    }

    /// Declare that variable `decreed` is included only when variable `meta`
    /// takes one of `values`, and is itself included.
    ///
    /// Variables are given by name or by index (see [`Var`]). `meta` must be
    /// discrete (Int, Ord or Enum), and `values` are given in folded space
    /// (see [`Condition`]). Several declarations for the same decreed
    /// variable are combined with AND.
    ///
    /// Fails, leaving the design space unchanged, when a variable is unknown,
    /// when a value is invalid or when the declaration creates a cycle of
    /// decrees.
    pub fn decreed_var<'a>(
        &mut self,
        decreed: impl Into<Var<'a>>,
        meta: impl Into<Var<'a>>,
        values: &[f64],
    ) -> Result<&mut Self> {
        let condition = self.is_in(meta, values)?;
        self.decreed_var_when(decreed, condition)
    }

    /// Declare that variable `decreed` is included only when the continuous
    /// variable `meta` is included and takes a value in `range`, which is
    /// half-open: `a..b`, `a..` or `..b` (`..` for any value).
    ///
    /// Variables are given by name or by index (see [`Var`]). `meta` must be
    /// continuous (Float), and the thresholds `a` and `b` strictly within its
    /// bounds. Several declarations for the same decreed variable are combined
    /// with AND.
    ///
    /// The thresholds of all the conditions on `meta` split its bounds into
    /// [intervals](DesignSpace::intervals): the inclusion of the other
    /// variables only changes from one interval to the next. A variable that
    /// decrees others cannot be bounded by another one
    /// ([`at_least`](DesignSpace::at_least)).
    ///
    /// Fails, leaving the design space unchanged, when a variable is unknown,
    /// when the range is not half-open, when a threshold is invalid, or when
    /// the declaration creates a cycle of decrees.
    ///
    /// # Example
    ///
    /// A back-up battery included when the fuel reserve is below 200 (Fig. 7
    /// of the reference, simplified):
    ///
    /// ```
    /// use egobox_moe::{DesignSpace, XType};
    /// use ndarray::array;
    ///
    /// let mut ds = DesignSpace::named(&[
    ///     ("reserve", XType::Float(100., 300.)),
    ///     ("battery", XType::Float(10., 50.)),
    /// ])?;
    /// ds.decreed_var_in_range("battery", "reserve", ..200.)?;
    /// assert_eq!(ds.intervals("reserve"), vec![(100., 200.), (200., 300.)]);
    ///
    /// let (x, included) = ds.correct_get_included(&array![[150., 20.], [200., 20.]])?;
    /// assert_eq!(x, array![[150., 20.], [200., 10.]]);
    /// assert_eq!(included, array![[true, true], [true, false]]);
    /// # Ok::<(), egobox_moe::MoeError>(())
    /// ```
    pub fn decreed_var_in_range<'a>(
        &mut self,
        decreed: impl Into<Var<'a>>,
        meta: impl Into<Var<'a>>,
        range: impl RangeBounds<f64>,
    ) -> Result<&mut Self> {
        let condition = self.in_range(meta, range)?;
        self.decreed_var_when(decreed, condition)
    }

    /// Declare that variable `decreed` is included only when `condition` holds.
    ///
    /// `decreed` is given by name or by index (see [`Var`]); conditions on
    /// named variables are built with [`is_in`](DesignSpace::is_in). Several
    /// declarations for the same decreed variable are combined with AND.
    ///
    /// Fails, leaving the design space unchanged, when a variable is unknown,
    /// when a value is invalid, when the declaration creates a cycle of
    /// decrees, or when no valid configuration would be left.
    pub fn decreed_var_when<'a>(
        &mut self,
        decreed: impl Into<Var<'a>>,
        condition: Condition,
    ) -> Result<&mut Self> {
        let decreed = self.resolve(decreed.into())?;
        condition.validate(&self.xtypes, &self.names, decreed)?;
        let mut conditions = self.conditions.clone();
        conditions[decreed] = Some(match conditions[decreed].take() {
            None => condition,
            Some(Condition::And(mut cs)) => {
                cs.push(condition);
                Condition::And(cs)
            }
            Some(previous) => Condition::And(vec![previous, condition]),
        });
        *self = DesignSpace::build(
            self.xtypes.clone(),
            self.names.clone(),
            conditions,
            self.constraints.clone(),
            self.orders.clone(),
        )?;
        Ok(self)
    }

    /// Forbid variable `var1` to take one of `values1` while variable `var2`
    /// takes one of `values2`, when both are included. This declares a
    /// [`ValueConstraint`], as SMT's `add_value_constraint` does.
    ///
    /// Variables are given by name or by index (see [`Var`]). Both must be
    /// discrete, and values are given in folded space (see [`Condition`]).
    /// Several calls can forbid several combinations, for instance an order
    /// relation such as `l > m` between two integers.
    ///
    /// The correction adjusts the variable that comes later in the
    /// [topological order](DesignSpace::topological_order): it is *partially
    /// decreed* by the other one, whichever argument it is given as.
    ///
    /// Fails, leaving the design space unchanged, when a variable is unknown,
    /// when a value is invalid, or when no valid configuration would be left.
    pub fn forbid<'a>(
        &mut self,
        var1: impl Into<Var<'a>>,
        values1: &[f64],
        var2: impl Into<Var<'a>>,
        values2: &[f64],
    ) -> Result<&mut Self> {
        let constraint = ValueConstraint {
            var1: self.resolve(var1.into())?,
            values1: values1.to_vec(),
            var2: self.resolve(var2.into())?,
            values2: values2.to_vec(),
        };
        constraint.validate(&self.xtypes, &self.names)?;
        let mut constraints = self.constraints.clone();
        constraints.push(constraint);
        *self = DesignSpace::build(
            self.xtypes.clone(),
            self.names.clone(),
            self.conditions.clone(),
            constraints,
            self.orders.clone(),
        )?;
        Ok(self)
    }

    /// Declare that continuous variable `var` takes values at least
    /// `other + offset`, when both are included: an order relation such as
    /// `p_min <= p_input`, or a lower bound depending on another variable such
    /// as `l >= m + 1`.
    ///
    /// Variables are given by name or by index (see [`Var`]). `var` must be
    /// continuous (Float), `other` continuous or discrete but not an Enum, and
    /// the upper bound of `other` plus `offset` must not exceed the upper bound
    /// of `var`, so that every value of `other` leaves `var` some room. Bounds
    /// between discrete variables are declared with
    /// [`forbid`](DesignSpace::forbid).
    ///
    /// `other` comes before `var` in the [topological
    /// order](DesignSpace::topological_order), and the correction raises `var`
    /// to `other + offset` when it is below: `var` is *partially decreed* by
    /// `other`. Sampling draws `var` within its allowed interval.
    ///
    /// Fails, leaving the design space unchanged, when a variable is unknown,
    /// has a wrong type or bounds, or when the relation creates a cycle with
    /// the decrees and the other relations.
    ///
    /// # Example
    ///
    /// Three pressures with `p_min <= p_input <= p_max` (Fig. 6 of the
    /// reference):
    ///
    /// ```
    /// use egobox_moe::{DesignSpace, XType};
    /// use ndarray::array;
    ///
    /// let p = XType::Float(1.5, 5.);
    /// let mut ds = DesignSpace::named(&[("p_min", p.clone()), ("p_input", p.clone()), ("p_max", p)])?;
    /// ds.at_least("p_input", "p_min", 0.)?.at_least("p_max", "p_input", 0.)?;
    ///
    /// let (x, _) = ds.correct_get_included(&array![[3., 2., 4.]])?;
    /// assert_eq!(x, array![[3., 3., 4.]]);
    /// # Ok::<(), egobox_moe::MoeError>(())
    /// ```
    pub fn at_least<'a>(
        &mut self,
        var: impl Into<Var<'a>>,
        other: impl Into<Var<'a>>,
        offset: f64,
    ) -> Result<&mut Self> {
        let relation = OrderRelation {
            var: self.resolve(var.into())?,
            other: self.resolve(other.into())?,
            offset,
        };
        relation.validate(&self.xtypes, &self.names)?;
        let mut orders = self.orders.clone();
        orders.push(relation);
        *self = DesignSpace::build(
            self.xtypes.clone(),
            self.names.clone(),
            self.conditions.clone(),
            self.constraints.clone(),
            orders,
        )?;
        Ok(self)
    }

    /// Condition that holds when the variable `var` is included and takes one
    /// of `values`: [`Condition::is_in`] with the variable given by name or by
    /// index (see [`Var`]).
    ///
    /// Fails when the variable is unknown. The values are checked when the
    /// condition is declared.
    pub fn is_in<'a>(&self, var: impl Into<Var<'a>>, values: &[f64]) -> Result<Condition> {
        Ok(Condition::is_in(self.resolve(var.into())?, values))
    }

    /// Condition that holds when the continuous variable `var` is included and
    /// takes a value in the half-open `range`: [`Condition::in_range`] with
    /// the variable given by name or by index (see [`Var`]).
    ///
    /// Fails when the variable is unknown or the range is not half-open. The
    /// thresholds are checked when the condition is declared.
    pub fn in_range<'a>(
        &self,
        var: impl Into<Var<'a>>,
        range: impl RangeBounds<f64>,
    ) -> Result<Condition> {
        Condition::in_range(self.resolve(var.into())?, range)
    }

    /// Types of the variables
    pub fn xtypes(&self) -> &[XType] {
        &self.xtypes
    }

    /// Names of the variables
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Name of the variable of index `var`
    ///
    /// # Panics
    ///
    /// When `var` is out of range
    pub fn name(&self, var: usize) -> &str {
        &self.names[var]
    }

    /// Index of the variable called `name`, `None` when there is none
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Inclusion condition of variable `var`, `None` when it is always included
    ///
    /// # Panics
    ///
    /// When `var` is out of range or an unknown name
    pub fn condition<'a>(&self, var: impl Into<Var<'a>>) -> Option<&Condition> {
        self.conditions[self.index(var.into())].as_ref()
    }

    /// Value constraints, in declaration order
    pub fn value_constraints(&self) -> &[ValueConstraint] {
        &self.constraints
    }

    /// Order relations, in declaration order (see [`at_least`](DesignSpace::at_least))
    pub fn order_relations(&self) -> &[OrderRelation] {
        &self.orders
    }

    /// Intervals into which the thresholds of the conditions on the
    /// continuous variable `var` split its bounds `[lb, ub]` (see
    /// [`decreed_var_in_range`](DesignSpace::decreed_var_in_range)), as
    /// `(start, end)` pairs: `[start, end)`, except the last one which is
    /// `[start, ub]`. A single interval `(lb, ub)` without threshold; none for
    /// a discrete variable.
    ///
    /// # Panics
    ///
    /// When `var` is out of range or an unknown name
    pub fn intervals<'a>(&self, var: impl Into<Var<'a>>) -> Vec<(f64, f64)> {
        let var = self.index(var.into());
        match self.xtypes[var] {
            XType::Float(lb, ub) => {
                let thresholds = &self.mentioned[var];
                let starts = std::iter::once(lb).chain(thresholds.iter().copied());
                let ends = thresholds.iter().copied().chain(std::iter::once(ub));
                starts.zip(ends).collect()
            }
            _ => vec![],
        }
    }

    /// Sorted indices of the variables whose values decide whether `var` is
    /// included or which values it can take
    ///
    /// # Panics
    ///
    /// When `var` is out of range or an unknown name
    pub fn parents<'a>(&self, var: impl Into<Var<'a>>) -> Vec<usize> {
        let var = self.index(var.into());
        let mut parents = self.conditions[var]
            .as_ref()
            .map_or(vec![], Condition::vars);
        parents.extend(self.restrictions[var].iter().map(|r| r.source));
        parents.extend(self.orders.iter().filter(|r| r.var == var).map(|r| r.other));
        parents.sort_unstable();
        parents.dedup();
        parents
    }

    /// Roles of variable `var`
    ///
    /// # Panics
    ///
    /// When `var` is out of range or an unknown name
    pub fn role<'a>(&self, var: impl Into<Var<'a>>) -> Role {
        let var = self.index(var.into());
        let mut role = Role::empty();
        if self.conditions[var].is_some() {
            role |= Role::DECREED;
        }
        if !self.restrictions[var].is_empty() || self.orders.iter().any(|r| r.var == var) {
            role |= Role::PARTIALLY_DECREED;
        }
        let decrees = self
            .conditions
            .iter()
            .flatten()
            .any(|c| c.vars().contains(&var));
        let restricts = self.restrictions.iter().flatten().any(|r| r.source == var);
        if decrees || restricts {
            role |= Role::META;
        }
        role
    }

    /// Variable indices in topological order of the decrees and the order
    /// relations: each variable comes after the variables its inclusion
    /// depends on, and after the variables bounding it (see
    /// [`at_least`](DesignSpace::at_least)). Ties are broken by variable index.
    ///
    /// Value constraints don't change the order: each one restricts the
    /// variable that comes later.
    pub fn topological_order(&self) -> &[usize] {
        &self.order
    }

    /// Number of combinations of values of the discrete variables, ignoring
    /// decrees and value constraints (saturates at `u128::MAX`). Each
    /// [interval](DesignSpace::intervals) of a continuous variable with
    /// thresholds counts as one value.
    pub fn n_declared(&self) -> u128 {
        self.xtypes
            .iter()
            .zip(&self.mentioned)
            .map(|(xtype, mentioned)| domain_size(xtype).unwrap_or(mentioned.len() as u128 + 1))
            .fold(1, u128::saturating_mul)
    }

    /// Whether some variable is decreed ([`Role::DECREED`]), i.e. can be
    /// excluded. Without decreed variables, every variable is always included:
    /// value constraints only restrict the values of partially decreed
    /// variables.
    pub fn has_decreed(&self) -> bool {
        self.conditions.iter().any(Option::is_some)
    }

    /// Number of valid configurations of the discrete variables: combinations
    /// of values allowed by the decrees and the value constraints, where
    /// excluded variables are not counted (saturates at `u128::MAX`). Each
    /// [interval](DesignSpace::intervals) of an included continuous variable
    /// with thresholds counts as one value.
    pub fn n_valid(&self) -> u128 {
        self.count_valid()
    }

    /// Valid configurations of the meta variables (role [`Role::META`]), or
    /// `None` when there are more than `max`.
    ///
    /// Each configuration is a point in folded space where the meta variables
    /// take the configuration's values, excluded ones their default value, and
    /// the other variables their default value. A continuous meta variable
    /// takes the start of one of its [intervals](DesignSpace::intervals). The inclusion of every
    /// variable only depends on the meta variables, so
    /// [`correct_get_included`](DesignSpace::correct_get_included) on such a
    /// point gives which variables the configuration includes. A corrected
    /// point belongs to the configuration whose meta values it shares.
    pub fn meta_configurations(&self, max: usize) -> Option<Vec<Array1<f64>>> {
        let meta: Vec<bool> = (0..self.xtypes.len())
            .map(|i| self.role(i).contains(Role::META))
            .collect();
        let configurations = self.configurations(&meta, &self.no_pins(), max)?;
        Some(configurations.into_iter().map(Array1::from).collect())
    }

    /// Correct points given in folded space (one column per variable, enum
    /// variables given by their level index).
    ///
    /// Returns the corrected points and, for each point and each variable,
    /// whether the variable is included.
    ///
    /// The variables are corrected in topological order. Each included
    /// discrete variable is cast to the nearest value it can take, given the
    /// variables before it: the nearest allowed integer (within bounds) or
    /// level for Int and Ord variables, and the allowed level with the largest
    /// relaxed component for Enum variables. Ties are broken as
    /// [`to_discrete_space`](crate::to_discrete_space) does. When a variable
    /// has no value left, the search goes back to the variables before it and
    /// tries their next nearest values. An included continuous variable bounded
    /// by others ([`at_least`](DesignSpace::at_least)) is raised to its lower
    /// bound when it is below.
    ///
    /// Each excluded variable is set to a default value: the lower bound for
    /// Float and Int variables, the smallest level for Ord variables, and the
    /// first level for Enum variables.
    pub fn correct_get_included(
        &self,
        x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> Result<(Array2<f64>, Array2<bool>)> {
        check_enum_indices(&self.xtypes, x)?;
        let xunfold = unfold_with_enum_mask(&self.xtypes, x);
        let (xcorr, included) = self.correct_get_included_unfolded(&xunfold)?;
        Ok((fold_with_enum_index(&self.xtypes, &xcorr), included))
    }

    /// Correct points given in the continuously relaxed space, where each enum
    /// variable takes one column per level
    /// (see [`to_continuous_space`](crate::to_continuous_space)).
    ///
    /// Same as [`correct_get_included`](DesignSpace::correct_get_included),
    /// except that the corrected points stay in the relaxed space, with one-hot
    /// enum columns. The inclusion mask has one column per variable.
    pub fn correct_get_included_unfolded(
        &self,
        x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> Result<(Array2<f64>, Array2<bool>)> {
        self.correct_unfolded_pinned(x, &self.no_pins(), false)
    }

    /// [`correct_get_included_unfolded`](DesignSpace::correct_get_included_unfolded)
    /// with pinned variables taking their pinned value (see `correction`).
    /// Pins must leave a valid configuration. With `rescale` (sampling),
    /// continuous variables bounded by others are rescaled into their allowed
    /// interval rather than raised to their lower bound.
    fn correct_unfolded_pinned(
        &self,
        x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        pins: &[Option<f64>],
        rescale: bool,
    ) -> Result<(Array2<f64>, Array2<bool>)> {
        let starts = self.unfolded_starts();
        let dim: usize = self.xtypes.iter().map(unfolded_width).sum();
        if x.ncols() != dim {
            return Err(invalid(format!(
                "input should have {dim} columns in the relaxed space, got {}",
                x.ncols()
            )));
        }

        let nv = self.xtypes.len();
        let mut xcorr = Array2::zeros(x.raw_dim());
        let mut included = Array2::from_elem((x.nrows(), nv), true);
        for (r, row) in x.rows().into_iter().enumerate() {
            let relaxed = row.to_vec();
            // Unreachable: declarations and pins that leave no valid
            // configuration fail
            let (folded, inc) = self
                .correct_row(&relaxed, &starts, pins, rescale)
                .ok_or_else(|| invalid(format!("no valid configuration found for point {r}")))?;
            for (i, xtype) in self.xtypes.iter().enumerate() {
                match xtype {
                    XType::Enum(_) => xcorr[[r, starts[i] + folded[i] as usize]] = 1.,
                    _ => xcorr[[r, starts[i]]] = folded[i],
                }
                included[[r, i]] = inc[i];
            }
        }
        Ok((xcorr, included))
    }

    /// Pins leaving every variable free
    fn no_pins(&self) -> Vec<Option<f64>> {
        vec![None; self.xtypes.len()]
    }

    /// First column of each variable in the relaxed space
    fn unfolded_starts(&self) -> Vec<usize> {
        self.xtypes
            .iter()
            .scan(0, |next, xtype| {
                let start = *next;
                *next += unfolded_width(xtype);
                Some(start)
            })
            .collect()
    }

    /// Index of `var`. Fails when it is out of range or an unknown name.
    fn resolve(&self, var: Var) -> Result<usize> {
        let n = self.xtypes.len();
        match var {
            Var::Index(i) if i < n => Ok(i),
            Var::Index(i) => Err(invalid(format!(
                "variable {i} out of range: the design space has {n} variables"
            ))),
            Var::Name(name) => self
                .index_of(name)
                .ok_or_else(|| invalid(format!("unknown variable `{name}`"))),
        }
    }

    /// Index of `var`, for accessors that panic on an unknown variable
    fn index(&self, var: Var) -> usize {
        self.resolve(var).unwrap_or_else(|e| panic!("{e}"))
    }
}

/// Check that there is one name per variable, and that names are non-empty
/// and unique
fn check_names(names: &[String], nvars: usize) -> Result<()> {
    if names.len() != nvars {
        return Err(invalid(format!(
            "{} names given for {nvars} variables",
            names.len()
        )));
    }
    let mut seen = HashSet::new();
    for (i, name) in names.iter().enumerate() {
        if name.is_empty() {
            return Err(invalid(format!("variable {i} has an empty name")));
        }
        if !seen.insert(name.as_str()) {
            return Err(invalid(format!("variable name `{name}` is used twice")));
        }
    }
    Ok(())
}

/// Default variable names, `x0`, `x1`, ... after their index
fn default_names(nvars: usize) -> Vec<String> {
    (0..nvars).map(|i| format!("x{i}")).collect()
}

/// Variable label for messages: `x3` for a default name, which already
/// carries the index, and `3 (r_11)` otherwise
fn label(names: &[String], var: usize) -> String {
    match names.get(var) {
        Some(name) if *name == format!("x{var}") => name.clone(),
        Some(name) => format!("{var} ({name})"),
        None => var.to_string(),
    }
}

/// Check that variable `var` is in range, discrete, and can take each of `values`
fn check_values(xtypes: &[XType], names: &[String], var: usize, values: &[f64]) -> Result<()> {
    let xtype = xtypes.get(var).ok_or_else(|| {
        invalid(format!(
            "variable {var} out of range: the design space has {} variables",
            xtypes.len()
        ))
    })?;
    for &v in values {
        let valid = match xtype {
            XType::Float(_, _) => {
                return Err(invalid(format!(
                    "variable {} is continuous: only discrete variables (Int, Ord, Enum) can decree other variables through values or be in value constraints; continuous ones decree through thresholds (in_range)",
                    label(names, var)
                )));
            }
            XType::Int(lb, ub) => v.fract() == 0. && v >= *lb as f64 && v <= *ub as f64,
            XType::Ord(levels) => levels.contains(&v),
            XType::Enum(n) => v.fract() == 0. && v >= 0. && v < *n as f64,
        };
        if !valid {
            return Err(invalid(format!(
                "{v} is not a value of variable {}: {xtype:?}",
                label(names, var)
            )));
        }
    }
    Ok(())
}

/// Number of values of a discrete variable, `None` for a continuous one
fn domain_size(xtype: &XType) -> Option<u128> {
    match xtype {
        XType::Float(_, _) => None,
        XType::Int(lb, ub) => Some((*ub as i128 - *lb as i128 + 1).max(0) as u128),
        XType::Ord(levels) => Some(levels.len() as u128),
        XType::Enum(n) => Some(*n as u128),
    }
}

/// Topological order of the role graph (decrees and order relations) with
/// Kahn's algorithm, breaking ties by variable index. Fails when the graph has
/// a cycle.
///
/// The variable indices in `conditions` and `orders` must be in range.
fn topological_order(
    conditions: &[Option<Condition>],
    orders: &[OrderRelation],
    names: &[String],
) -> Result<Vec<usize>> {
    let n = conditions.len();
    let mut parents: Vec<Vec<usize>> = conditions
        .iter()
        .map(|c| c.as_ref().map_or(vec![], Condition::vars))
        .collect();
    for r in orders {
        parents[r.var].push(r.other);
    }
    let mut children = vec![vec![]; n];
    let mut in_degree = vec![0; n];
    for (i, ps) in parents.iter_mut().enumerate() {
        ps.sort_unstable();
        ps.dedup();
        in_degree[i] = ps.len();
        for &p in ps.iter() {
            children[p].push(i);
        }
    }
    let mut ready: BinaryHeap<Reverse<usize>> =
        (0..n).filter(|&i| in_degree[i] == 0).map(Reverse).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(i)) = ready.pop() {
        order.push(i);
        for &c in &children[i] {
            in_degree[c] -= 1;
            if in_degree[c] == 0 {
                ready.push(Reverse(c));
            }
        }
    }
    if order.len() < n {
        let blocked: Vec<String> = (0..n)
            .filter(|&i| in_degree[i] > 0)
            .map(|i| label(names, i))
            .collect();
        return Err(invalid(format!(
            "the decrees and order relations form a cycle: variables {} are in or depend on a cycle",
            blocked.join(", ")
        )));
    }
    Ok(order)
}

fn invalid(msg: String) -> MoeError {
    MoeError::InvalidValueError(msg)
}

fn not_half_open() -> MoeError {
    invalid("an interval condition takes a half-open range: a..b, a.., ..b or ..".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Motors and propellers (Fig. 1 of the reference): `m` motors on the wing,
    /// `p_i` propellers on motor `i`, radius `r_ij` of propeller `j` of motor `i`
    fn motors_and_propellers() -> DesignSpace {
        let r = XType::Float(0.5, 2.);
        let mut ds = DesignSpace::named(&[
            ("m", XType::Int(0, 2)),
            ("p_1", XType::Int(1, 2)),
            ("p_2", XType::Int(1, 2)),
            ("r_11", r.clone()),
            ("r_12", r.clone()),
            ("r_21", r.clone()),
            ("r_22", r),
        ])
        .unwrap();
        ds.decreed_var("p_1", "m", &[1., 2.])
            .unwrap()
            .decreed_var("p_2", "m", &[2.])
            .unwrap()
            .decreed_var("r_11", "p_1", &[1., 2.])
            .unwrap()
            .decreed_var("r_12", "p_1", &[2.])
            .unwrap()
            .decreed_var("r_21", "p_2", &[1., 2.])
            .unwrap()
            .decreed_var("r_22", "p_2", &[2.])
            .unwrap();
        ds
    }

    pub(super) const FUEL: f64 = 0.;
    pub(super) const ELECTRIC: f64 = 1.;
    pub(super) const HYBRID: f64 = 2.;

    /// Hybrid-electric technology choice of Fig. 7 of the reference, with its
    /// continuous fuel reserve: the back-up battery is included when the
    /// energy source is electric, or when it is hybrid and the reserve is
    /// below 200
    pub(super) fn hybrid_electric_threshold() -> DesignSpace {
        let mut ds = DesignSpace::named(&[
            ("source", XType::Enum(3)),
            ("reserve", XType::Float(100., 300.)),
            ("battery", XType::Float(10., 50.)),
        ])
        .unwrap();
        let battery = Condition::Or(vec![
            ds.is_in("source", &[ELECTRIC]).unwrap(),
            Condition::And(vec![
                ds.is_in("source", &[HYBRID]).unwrap(),
                ds.in_range("reserve", ..200.).unwrap(),
            ]),
        ]);
        ds.decreed_var("reserve", "source", &[FUEL, HYBRID])
            .unwrap()
            .decreed_var_when("battery", battery)
            .unwrap();
        ds
    }

    /// Hybrid-electric technology choice (Fig. 7 of the reference), with a
    /// discrete fuel reserve instead of the continuous threshold: the back-up
    /// battery is included when the energy source is electric, or when it is
    /// hybrid and the fuel reserve is small.
    fn hybrid_electric() -> DesignSpace {
        let mut ds = DesignSpace::named(&[
            ("source", XType::Enum(3)),
            ("reserve", XType::Ord(vec![100., 200., 300.])),
            ("battery", XType::Float(10., 50.)),
        ])
        .unwrap();
        let battery = Condition::Or(vec![
            ds.is_in("source", &[ELECTRIC]).unwrap(),
            Condition::And(vec![
                ds.is_in("source", &[HYBRID]).unwrap(),
                ds.is_in("reserve", &[100.]).unwrap(),
            ]),
        ]);
        ds.decreed_var("reserve", "source", &[FUEL, HYBRID])
            .unwrap()
            .decreed_var_when("battery", battery)
            .unwrap();
        ds
    }

    /// Pressures with `p_min <= p_input <= p_max` (Fig. 6 of the reference)
    fn pressures() -> DesignSpace {
        let p = XType::Float(1.5, 5.);
        let mut ds =
            DesignSpace::named(&[("p_min", p.clone()), ("p_input", p.clone()), ("p_max", p)])
                .unwrap();
        ds.at_least("p_input", "p_min", 0.)
            .unwrap()
            .at_least("p_max", "p_input", 0.)
            .unwrap();
        ds
    }

    #[test]
    fn test_at_least_order_and_roles() {
        let p = XType::Float(1.5, 5.);
        // declared in reverse index order: p_max >= p_input >= p_min
        let mut ds =
            DesignSpace::named(&[("p_max", p.clone()), ("p_input", p.clone()), ("p_min", p)])
                .unwrap();
        ds.at_least("p_max", "p_input", 0.)
            .unwrap()
            .at_least("p_input", "p_min", 0.)
            .unwrap();
        assert_eq!(ds.topological_order(), &[2, 1, 0]);
        assert_eq!(ds.role("p_min"), Role::empty());
        assert_eq!(ds.role("p_input"), Role::PARTIALLY_DECREED);
        assert_eq!(ds.parents("p_max"), vec![1]);
        assert!(!ds.has_decreed());
        assert_eq!(ds.n_valid(), 1);
        assert_eq!(ds.order_relations().len(), 2);
    }

    #[test]
    fn test_at_least_correction() {
        let ds = pressures();
        let (x, _) = ds
            .correct_get_included(&array![[3., 2., 2.5], [2., 3., 4.], [4.5, 1.6, 1.7]])
            .unwrap();
        assert_eq!(x, array![[3., 3., 3.], [2., 3., 4.], [4.5, 4.5, 4.5]]);

        // l >= m + 1 with an integer m, the length only with motors
        let mut ds = DesignSpace::named(&[
            ("m", XType::Int(0, 2)),
            ("l", XType::Float(1., 4.)),
            ("w", XType::Float(0., 4.)),
        ])
        .unwrap();
        ds.at_least("l", "m", 1.).unwrap();
        ds.decreed_var("w", "m", &[1., 2.]).unwrap();
        ds.at_least("w", "l", -1.).unwrap(); // w >= l - 1 when included
        let (x, inc) = ds
            .correct_get_included(&array![[2., 1.5, 0.5], [0., 1.5, 3.], [1., 3., 1.]])
            .unwrap();
        assert_eq!(x, array![[2., 3., 2.], [0., 1.5, 0.], [1., 3., 2.]]);
        assert_eq!(inc.column(2).to_vec(), vec![true, false, true]);
    }

    #[test]
    fn test_at_least_errors() {
        let mut ds = DesignSpace::named(&[
            ("e", XType::Enum(2)),
            ("i", XType::Int(0, 3)),
            ("a", XType::Float(0., 5.)),
            ("b", XType::Float(0., 2.)),
        ])
        .unwrap();
        let before = format!("{ds:?}");
        for (var, other, offset) in [
            ("i", "a", 0.),  // bounded variable not continuous
            ("a", "e", 0.),  // Enum bound
            ("a", "a", 0.),  // itself
            ("b", "a", 0.),  // ub(a) = 5 > ub(b) = 2
            ("a", "i", 2.5), // 3 + 2.5 > 5
            ("a", "z", 0.),  // unknown
            ("a", "b", f64::NAN),
        ] {
            assert!(ds.at_least(var, other, offset).is_err(), "{var} {other}");
        }
        assert_eq!(format!("{ds:?}"), before);
        // cycles, with relations and with decrees
        ds.at_least("a", "b", 0.).unwrap();
        let mut cyclic = ds.clone();
        assert!(cyclic.at_least("b", "a", -3.).is_err());
        let mut ds =
            DesignSpace::named(&[("m", XType::Int(0, 1)), ("a", XType::Float(0., 2.))]).unwrap();
        ds.decreed_var("a", "m", &[1.]).unwrap();
        assert!(ds.at_least("m", "a", 0.).is_err());
    }

    #[test]
    fn test_at_least_serde() {
        let ds = pressures();
        let json = serde_json::to_string(&ds).unwrap();
        let loaded: DesignSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(loaded.order_relations(), ds.order_relations());
        assert_eq!(loaded.topological_order(), ds.topological_order());
        // design spaces saved without relations
        let json = r#"{"xtypes":[{"Float":[0.0,1.0]}],"conditions":[null]}"#;
        let loaded: DesignSpace = serde_json::from_str(json).unwrap();
        assert!(loaded.order_relations().is_empty());
    }

    #[test]
    fn test_has_decreed() {
        assert!(motors_and_propellers().has_decreed());
        let flags = XType::Int(0, 1);
        let mut ds = DesignSpace::new(&[flags.clone(), flags]);
        assert!(!ds.has_decreed());
        ds.forbid(0, &[1.], 1, &[1.]).unwrap();
        assert!(!ds.has_decreed());
        ds.decreed_var(1, 0, &[1.]).unwrap();
        assert!(ds.has_decreed());
    }

    #[test]
    fn test_motors_and_propellers_roles() {
        let ds = motors_and_propellers();
        assert_eq!(ds.role(0), Role::META);
        assert_eq!(ds.role("p_1"), Role::META | Role::DECREED);
        assert_eq!(ds.role(2), Role::META | Role::DECREED);
        (3..7).for_each(|i| assert_eq!(ds.role(i), Role::DECREED));
        assert_eq!(ds.parents("r_12"), vec![1]);
        assert_eq!(ds.topological_order(), &[0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn test_motors_and_propellers_meta_configurations() {
        // m, p_1 and p_2 are meta: no motor (1), one motor with 1 or 2
        // propellers (2), two motors (4); excluded p_i at their default 1
        let ds = motors_and_propellers();
        let mut metas: Vec<Vec<f64>> = ds
            .meta_configurations(100)
            .unwrap()
            .iter()
            .map(|c| c.slice(ndarray::s![..3]).to_vec())
            .collect();
        metas.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(
            metas,
            vec![
                vec![0., 1., 1.],
                vec![1., 1., 1.],
                vec![1., 2., 1.],
                vec![2., 1., 1.],
                vec![2., 1., 2.],
                vec![2., 2., 1.],
                vec![2., 2., 2.],
            ]
        );
    }

    #[test]
    fn test_motors_and_propellers_correction() {
        let ds = motors_and_propellers();
        let x = array![
            [0.4, 2., 2., 1., 1., 1., 1.],
            [1., 1.7, 1., 1.2, 1.3, 1.4, 1.5],
            [1.6, 1., 2., 1.2, 1.3, 1.4, 1.5],
        ];
        let (xcorr, included) = ds.correct_get_included(&x).unwrap();
        assert_eq!(
            xcorr,
            array![
                [0., 1., 1., 0.5, 0.5, 0.5, 0.5],
                [1., 2., 1., 1.2, 1.3, 0.5, 0.5],
                [2., 1., 2., 1.2, 0.5, 1.4, 1.5],
            ]
        );
        assert_eq!(
            included,
            array![
                [true, false, false, false, false, false, false],
                [true, true, false, true, true, false, false],
                [true, true, true, true, false, true, true],
            ]
        );
    }

    #[test]
    fn test_hybrid_electric_correction() {
        let ds = hybrid_electric();
        assert_eq!(ds.role("source"), Role::META);
        assert_eq!(ds.role("reserve"), Role::META | Role::DECREED);
        assert_eq!(ds.role("battery"), Role::DECREED);
        assert_eq!(ds.parents("battery"), vec![0, 1]);

        let x = array![
            [ELECTRIC, 250., 30.],
            [FUEL, 120., 30.],
            [HYBRID, 120., 30.],
            [HYBRID, 280., 30.],
        ];
        let (xcorr, included) = ds.correct_get_included(&x).unwrap();
        // With an electric source, the excluded reserve gets its default 100,
        // the "small reserve" level, which must not include the battery by itself
        assert_eq!(
            xcorr,
            array![
                [ELECTRIC, 100., 30.],
                [FUEL, 100., 10.],
                [HYBRID, 100., 30.],
                [HYBRID, 300., 10.],
            ]
        );
        assert_eq!(
            included,
            array![
                [true, false, true],
                [true, true, false],
                [true, true, true],
                [true, true, false],
            ]
        );
    }

    #[test]
    fn test_threshold_correction() {
        let ds = hybrid_electric_threshold();
        assert_eq!(ds.role("source"), Role::META);
        assert_eq!(ds.role("reserve"), Role::META | Role::DECREED);
        assert_eq!(ds.role("battery"), Role::DECREED);
        assert_eq!(ds.parents("battery"), vec![0, 1]);
        assert_eq!(ds.intervals("reserve"), vec![(100., 200.), (200., 300.)]);
        assert_eq!(ds.intervals("battery"), vec![(10., 50.)]);
        assert!(ds.intervals("source").is_empty());

        let x = array![
            [ELECTRIC, 250., 30.],
            [FUEL, 120., 30.],
            [HYBRID, 120., 30.],
            [HYBRID, 199.5, 30.],
            [HYBRID, 200., 30.],
            [HYBRID, 280., 30.],
        ];
        let (xcorr, included) = ds.correct_get_included(&x).unwrap();
        // The interval is half-open: no battery from 200 on
        assert_eq!(
            xcorr,
            array![
                [ELECTRIC, 100., 30.],
                [FUEL, 120., 10.],
                [HYBRID, 120., 30.],
                [HYBRID, 199.5, 30.],
                [HYBRID, 200., 10.],
                [HYBRID, 280., 10.],
            ]
        );
        let (t, f) = (true, false);
        assert_eq!(
            included,
            array![
                [t, f, t],
                [t, t, f],
                [t, t, t],
                [t, t, t],
                [t, t, f],
                [t, t, f],
            ]
        );
    }

    #[test]
    fn test_threshold_counts_and_configurations() {
        let ds = hybrid_electric_threshold();
        // 3 sources times 2 reserve intervals
        assert_eq!(ds.n_declared(), 6);
        // Fuel and hybrid with either interval, electric without reserve
        assert_eq!(ds.n_valid(), 5);
        let mut configurations: Vec<(f64, f64)> = ds
            .meta_configurations(10)
            .unwrap()
            .iter()
            .map(|c| (c[0], c[1]))
            .collect();
        configurations.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(
            configurations,
            vec![
                (FUEL, 100.),
                (FUEL, 200.),
                (ELECTRIC, 100.),
                (HYBRID, 100.),
                (HYBRID, 200.)
            ]
        );
        // Several thresholds on the same variable
        let mut ds =
            DesignSpace::named(&[("x", XType::Float(0., 1.)), ("y", XType::Float(0., 1.))])
                .unwrap();
        ds.decreed_var_in_range("y", "x", 0.2..0.6)
            .unwrap()
            .decreed_var_in_range("y", "x", 0.4..)
            .unwrap();
        assert_eq!(
            ds.intervals("x"),
            vec![(0., 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 1.)]
        );
        assert_eq!(ds.n_valid(), 4);
        let (_, included) = ds
            .correct_get_included(&array![[0.1, 0.5], [0.3, 0.5], [0.5, 0.5], [0.7, 0.5]])
            .unwrap();
        assert_eq!(included.column(1).to_vec(), vec![false, false, true, false]);
    }

    #[test]
    fn test_threshold_backtracking() {
        // From x = 0.5 on, n is included and leaves no value to e: the search
        // goes back to x and takes the nearest value of its other interval
        let mut ds = DesignSpace::named(&[
            ("x", XType::Float(0., 1.)),
            ("n", XType::Int(0, 1)),
            ("e", XType::Enum(2)),
        ])
        .unwrap();
        ds.decreed_var_in_range("n", "x", 0.5..)
            .unwrap()
            .forbid("n", &[0., 1.], "e", &[0., 1.])
            .unwrap();
        let (xcorr, included) = ds.correct_get_included(&array![[0.8, 1., 1.]]).unwrap();
        assert_eq!(xcorr, array![[0.5f64.next_down(), 0., 1.]]);
        assert_eq!(included, array![[true, false, true]]);
        assert_eq!(ds.n_valid(), 2);
    }

    #[test]
    fn test_threshold_errors() {
        let mut ds = DesignSpace::named(&[
            ("i", XType::Int(0, 3)),
            ("x", XType::Float(0., 1.)),
            ("y", XType::Float(0., 1.)),
        ])
        .unwrap();
        let before = serde_json::to_string(&ds).unwrap();
        let err = ds.decreed_var_in_range("y", "i", 1.0..).unwrap_err();
        assert!(err.to_string().contains("0 (i) is discrete"), "{err}");
        let err = ds.decreed_var("y", "x", &[0.5]).unwrap_err();
        assert!(err.to_string().contains("thresholds"), "{err}");
        // Thresholds strictly within the bounds, non empty intervals
        for range in [0.0..0.5, 0.5..1.0, 0.5..0.5, 0.6..0.4, f64::NAN..0.5] {
            assert!(ds.decreed_var_in_range("y", "x", range).is_err());
        }
        assert!(ds.decreed_var_in_range("y", "x", ..1.5).is_err());
        let err = ds.decreed_var_in_range("y", "x", 0.2..=0.4).unwrap_err();
        assert!(err.to_string().contains("half-open"), "{err}");
        assert!(ds.decreed_var_in_range("x", "x", 0.5..).is_err());
        assert!(ds.decreed_var_in_range("y", "z", 0.5..).is_err());
        assert_eq!(serde_json::to_string(&ds).unwrap(), before);

        // A variable cannot both decree others and be bounded by another one,
        // whichever is declared first; bounding another one is fine
        let mut bounded = ds.clone();
        bounded.at_least("x", "y", 0.).unwrap();
        let err = bounded.decreed_var_in_range("i", "x", 0.5..).unwrap_err();
        assert!(err.to_string().contains("cannot be bounded"), "{err}");
        ds.decreed_var_in_range("i", "x", 0.5..).unwrap();
        let before = serde_json::to_string(&ds).unwrap();
        assert!(ds.at_least("x", "y", 0.).is_err());
        assert_eq!(serde_json::to_string(&ds).unwrap(), before);
        ds.at_least("y", "x", 0.).unwrap();
    }

    #[test]
    fn test_threshold_serde() {
        let ds = hybrid_electric_threshold();
        let json = serde_json::to_string(&ds).unwrap();
        let loaded: DesignSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(serde_json::to_string(&loaded).unwrap(), json);
        assert_eq!(loaded.intervals("reserve"), ds.intervals("reserve"));
        let bytes = postcard::to_allocvec(&ds).unwrap();
        let loaded: DesignSpace = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(serde_json::to_string(&loaded).unwrap(), json);

        // Binary files saved before InRange still load: variants keep their position
        let index = |c: &Condition| postcard::to_allocvec(c).unwrap()[0];
        assert_eq!(index(&Condition::is_in(0, &[1.])), 0);
        assert_eq!(index(&Condition::And(vec![])), 1);
        assert_eq!(index(&Condition::Or(vec![])), 2);

        // Loading checks the thresholds again
        let on_bound = r#"{"xtypes":[{"Float":[0,1]},{"Float":[0,1]}],
            "conditions":[null,{"InRange":{"var":0,"lower":1.0,"upper":null}}]}"#;
        assert!(serde_json::from_str::<DesignSpace>(on_bound).is_err());
        let discrete = r#"{"xtypes":[{"Int":[0,3]},{"Float":[0,1]}],
            "conditions":[null,{"InRange":{"var":0,"lower":1.0,"upper":null}}]}"#;
        assert!(serde_json::from_str::<DesignSpace>(discrete).is_err());
    }

    #[test]
    fn test_correction_in_relaxed_space() {
        let ds = hybrid_electric();
        // Relaxed one-hot energy source: hybrid has the largest component
        let x = array![[0.2, 0.1, 0.7, 120., 30.], [0.5, 0.4, 0.1, 280., 30.]];
        let (xcorr, included) = ds.correct_get_included_unfolded(&x).unwrap();
        assert_eq!(
            xcorr,
            array![[0., 0., 1., 100., 30.], [1., 0., 0., 300., 10.]]
        );
        assert_eq!(included, array![[true, true, true], [true, true, false]]);
    }

    #[test]
    fn test_excluded_enum_gets_first_level() {
        let mut ds = DesignSpace::new(&[XType::Int(0, 1), XType::Enum(3)]);
        ds.decreed_var(1, 0, &[1.]).unwrap();
        let x = array![[0.2, 0.1, 0.3, 0.6], [0.8, 0.1, 0.3, 0.6]];
        let (xcorr, included) = ds.correct_get_included_unfolded(&x).unwrap();
        assert_eq!(xcorr, array![[0., 1., 0., 0.], [1., 0., 0., 1.]]);
        assert_eq!(included, array![[true, false], [true, true]]);
    }

    #[test]
    fn test_order_with_meta_after_decreed() {
        // Variable 0 is decreed by variable 2, which comes later
        let mut ds = DesignSpace::new(&[XType::Float(0., 10.), XType::Int(0, 1), XType::Int(0, 1)]);
        ds.decreed_var(0, 2, &[1.]).unwrap();
        assert_eq!(ds.topological_order(), &[1, 2, 0]);
        let (xcorr, included) = ds
            .correct_get_included(&array![[5., 0.4, 0.2], [5., 0.4, 0.8]])
            .unwrap();
        assert_eq!(xcorr, array![[0., 0., 0.], [5., 0., 1.]]);
        assert_eq!(included, array![[false, true, true], [true, true, true]]);
    }

    #[test]
    fn test_declarations_combine_with_and() {
        let mut ds = DesignSpace::new(&[XType::Int(0, 1), XType::Int(0, 1), XType::Float(0., 1.)]);
        ds.decreed_var(2, 0, &[1.])
            .unwrap()
            .decreed_var(2, 1, &[1.])
            .unwrap();
        assert_eq!(
            ds.condition(2),
            Some(&Condition::And(vec![
                Condition::is_in(0, &[1.]),
                Condition::is_in(1, &[1.]),
            ]))
        );
        let x = array![[1., 0., 0.5], [0., 1., 0.5], [1., 1., 0.5]];
        let (_, included) = ds.correct_get_included(&x).unwrap();
        assert_eq!(included.column(2), array![false, false, true]);
    }

    #[test]
    fn test_cycle_is_rejected_and_space_unchanged() {
        let mut ds = DesignSpace::new(&[XType::Int(0, 1), XType::Int(0, 1), XType::Int(0, 1)]);
        ds.decreed_var(1, 0, &[1.])
            .unwrap()
            .decreed_var(2, 1, &[1.])
            .unwrap();
        assert!(ds.decreed_var(0, 2, &[1.]).is_err());
        assert_eq!(ds.condition(0), None);
        assert_eq!(ds.role(0), Role::META);
        assert_eq!(ds.topological_order(), &[0, 1, 2]);
    }

    #[test]
    fn test_invalid_declarations() {
        let mut ds = DesignSpace::new(&[
            XType::Float(0., 1.),
            XType::Int(0, 3),
            XType::Ord(vec![1., 2., 4.]),
            XType::Enum(2),
        ]);
        // Indices out of range or self decree
        assert!(ds.decreed_var(4, 1, &[1.]).is_err());
        assert!(ds.decreed_var(0, 4, &[1.]).is_err());
        assert!(ds.decreed_var(1, 1, &[1.]).is_err());
        // Continuous meta variable
        assert!(ds.decreed_var(1, 0, &[0.5]).is_err());
        // Values that the meta variable cannot take
        assert!(ds.decreed_var(0, 1, &[]).is_err());
        assert!(ds.decreed_var(0, 1, &[4.]).is_err());
        assert!(ds.decreed_var(0, 1, &[1.5]).is_err());
        assert!(ds.decreed_var(0, 2, &[3.]).is_err());
        assert!(ds.decreed_var(0, 3, &[2.]).is_err());
        assert!(ds.decreed_var(0, 3, &[f64::NAN]).is_err());
        // Empty combinations
        assert!(ds.decreed_var_when(0, Condition::Or(vec![])).is_err());
        assert!(
            ds.decreed_var_when(0, Condition::And(vec![Condition::Or(vec![])]))
                .is_err()
        );
        assert!((0..4).all(|i| ds.condition(i).is_none()));
        // Valid ones
        assert!(ds.decreed_var(0, 1, &[0., 3.]).is_ok());
        assert!(ds.decreed_var(0, 2, &[4.]).is_ok());
        assert!(ds.decreed_var(0, 3, &[1.]).is_ok());
    }

    #[test]
    fn test_names() {
        let ds = motors_and_propellers();
        assert_eq!(ds.name(3), "r_11");
        assert_eq!(ds.index_of("r_11"), Some(3));
        assert_eq!(ds.index_of("r_33"), None);
        assert_eq!(ds.condition("r_12"), ds.condition(4));
        assert_eq!(ds.parents(&String::from("p_2")), vec![0]);
    }

    #[test]
    fn test_default_names() {
        let mut ds = DesignSpace::new(&[XType::Int(0, 2), XType::Int(1, 2), XType::Float(0.5, 2.)]);
        assert_eq!(ds.names(), &["x0", "x1", "x2"]);
        assert_eq!(ds.name(2), "x2");
        assert_eq!(ds.index_of("x1"), Some(1));
        assert_eq!(ds.index_of("x3"), None);
        // Default names work wherever a variable is expected
        ds.decreed_var("x1", "x0", &[1., 2.])
            .unwrap()
            .decreed_var("x2", 1, &[2.])
            .unwrap();
        assert_eq!(ds.condition("x1"), Some(&Condition::is_in(0, &[1., 2.])));
        assert_eq!(ds.role("x1"), Role::META | Role::DECREED);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn test_name_panics_out_of_range() {
        motors_and_propellers().name(7);
    }

    #[test]
    fn test_invalid_names() {
        let int = XType::Int(0, 1);
        assert!(DesignSpace::named(&[("a", int.clone()), ("a", int.clone())]).is_err());
        assert!(DesignSpace::named(&[("", int.clone())]).is_err());
        // Owned names
        let names = [String::from("a"), String::from("b")];
        let ds = DesignSpace::named(&[(&names[0], int.clone()), (&names[1], int)]).unwrap();
        assert_eq!(ds.names(), &names[..]);
    }

    #[test]
    fn test_unknown_names_leave_space_unchanged() {
        let mut ds = motors_and_propellers();
        let before = serde_json::to_string(&ds).unwrap();
        assert!(ds.decreed_var("r_33", "m", &[1.]).is_err());
        assert!(ds.decreed_var("r_11", "q", &[1.]).is_err());
        assert!(
            ds.decreed_var_when("r_33", Condition::is_in(0, &[1.]))
                .is_err()
        );
        assert!(ds.is_in("q", &[1.]).is_err());
        assert_eq!(serde_json::to_string(&ds).unwrap(), before);

        let mut unnamed = DesignSpace::new(&[XType::Int(0, 1), XType::Float(0., 1.)]);
        let err = unnamed.decreed_var("x1", "y", &[1.]).unwrap_err();
        assert!(err.to_string().contains("unknown variable `y`"), "{err}");
        assert!(unnamed.condition(1).is_none());
    }

    #[test]
    #[should_panic(expected = "unknown variable `q`")]
    fn test_accessor_panics_on_unknown_name() {
        motors_and_propellers().role("q");
    }

    #[test]
    fn test_messages_show_names() {
        let mut ds = motors_and_propellers();
        let err = ds.decreed_var("m", "r_11", &[1.]).unwrap_err().to_string();
        assert!(err.contains("variable 3 (r_11) is continuous"), "{err}");
        // m -> p_2 -> m
        let err = ds.decreed_var("m", "p_2", &[1.]).unwrap_err().to_string();
        assert!(err.contains("0 (m), 1 (p_1), 2 (p_2)"), "{err}");

        // Default names already carry the index
        let mut ds = DesignSpace::new(&[XType::Int(0, 1), XType::Float(0., 1.)]);
        let err = ds.decreed_var(0, 1, &[0.5]).unwrap_err().to_string();
        assert!(err.contains("variable x1 is continuous"), "{err}");
    }

    #[test]
    fn test_serde_roundtrip() {
        for ds in [hybrid_electric(), {
            let mut ds = DesignSpace::new(&[XType::Int(0, 1), XType::Float(0., 1.)]);
            ds.decreed_var(1, 0, &[1.]).unwrap();
            ds
        }] {
            let json = serde_json::to_string(&ds).unwrap();
            let loaded: DesignSpace = serde_json::from_str(&json).unwrap();
            assert_eq!(serde_json::to_string(&loaded).unwrap(), json);
            assert_eq!(loaded.names(), ds.names());
            assert_eq!(loaded.topological_order(), ds.topological_order());
            assert_eq!(loaded.condition(1), ds.condition(1));

            let bytes = postcard::to_allocvec(&ds).unwrap();
            let loaded: DesignSpace = postcard::from_bytes(&bytes).unwrap();
            assert_eq!(serde_json::to_string(&loaded).unwrap(), json);
        }
    }

    #[test]
    fn test_deserialization_checks_the_graph() {
        // Names can be left out: the variables get the default names
        let unnamed = r#"{"xtypes":[{"Int":[0,1]},{"Float":[0,1]}],
            "conditions":[null,{"In":{"var":0,"values":[1.0]}}]}"#;
        let ds = serde_json::from_str::<DesignSpace>(unnamed).unwrap();
        assert_eq!(ds.names(), &["x0", "x1"]);
        assert_eq!(ds.role("x1"), Role::DECREED);

        let cyclic = r#"{"xtypes":[{"Int":[0,1]},{"Int":[0,1]}],
            "conditions":[{"In":{"var":1,"values":[1.0]}},{"In":{"var":0,"values":[1.0]}}]}"#;
        assert!(serde_json::from_str::<DesignSpace>(cyclic).is_err());
        let bad_value = r#"{"xtypes":[{"Int":[0,1]},{"Float":[0,1]}],
            "conditions":[null,{"In":{"var":0,"values":[2.0]}}]}"#;
        assert!(serde_json::from_str::<DesignSpace>(bad_value).is_err());
        let bad_len = r#"{"xtypes":[{"Int":[0,1]}],"conditions":[]}"#;
        assert!(serde_json::from_str::<DesignSpace>(bad_len).is_err());
        let twice = r#"{"xtypes":[{"Int":[0,1]},{"Int":[0,1]}],"names":["a","a"],
            "conditions":[null,null]}"#;
        assert!(serde_json::from_str::<DesignSpace>(twice).is_err());
        let missing = r#"{"xtypes":[{"Int":[0,1]},{"Int":[0,1]}],"names":["a"],
            "conditions":[null,null]}"#;
        assert!(serde_json::from_str::<DesignSpace>(missing).is_err());
    }
}
