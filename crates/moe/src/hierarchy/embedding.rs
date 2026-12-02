//! Embedding of hierarchical points for the algebraic kernel
//!
//! The algebraic kernel (Saves et al. 2026, Eqs. 6–8 and App. C) compares two
//! points variable by variable:
//! - a variable included in both points contributes the algebraic distance
//!   `2|u − u'| / √((1 + u²)(1 + u'²))` between its values scaled to [0, 1];
//! - a variable included in only one of them contributes 1;
//! - a variable excluded in both contributes 0.
//!
//! These distances are Euclidean distances between embedded points. The columns
//! of a variable form a theta group of the GP experts, which apply their
//! correlation model (squared exponential, absolute exponential or Matérn) to
//! the Euclidean norm of the differences of each group, with one theta per
//! variable: this is the algebraic kernel. The embedding:
//! - a decreed Float, Int or Ord variable takes two columns: the point of the
//!   unit circle `[(1 − u²)/(1 + u²), 2u/(1 + u²)]` when included, the centre
//!   `[0, 0]` when excluded;
//! - an Enum variable keeps its one-hot columns, all zeros when excluded: two
//!   levels are √2 apart, and both are at distance 1 from "excluded";
//! - other Float, Int and Ord variables, always included, keep their column.

use super::{DesignSpace, Role};
use crate::mixint::space::unfolded_width;
use crate::xtypes::XType;
use ndarray::{Array2, ArrayBase, Data, Ix2};
use serde::{Deserialize, Serialize};

/// How the columns of a variable are embedded
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum Kind {
    /// Always included Float, Int or Ord variable: its column as is
    Plain,
    /// Decreed Float, Int or Ord variable: the point of the unit circle at
    /// angle `2·atan(u)`, where `u` is the value scaled to [0, 1] by the
    /// variable bounds, or the centre when the variable is excluded
    Circle {
        /// Lower bound of the variable
        lower: f64,
        /// Upper bound of the variable
        upper: f64,
    },
    /// Enum variable: its one-hot columns, all zeros when excluded
    OneHot,
}

/// Columns of a variable in the relaxed space and in the embedding
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Layout {
    kind: Kind,
    /// First column in the relaxed space
    input: usize,
    /// Number of columns in the relaxed space
    width: usize,
    /// First column in the embedding
    output: usize,
}

impl Layout {
    /// Number of columns in the embedding
    fn output_width(&self) -> usize {
        match self.kind {
            Kind::Circle { .. } => 2,
            Kind::Plain | Kind::OneHot => self.width,
        }
    }
}

/// Embedding of the points of a hierarchical design space, given in the
/// relaxed space (one column per Enum level) after correction
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Embedding {
    /// One layout per variable
    vars: Vec<Layout>,
    /// Number of columns in the relaxed space
    n_input: usize,
    /// Number of columns in the embedding
    n_output: usize,
}

/// Point of the unit circle at angle `2·atan(u)`
fn circle(u: f64) -> (f64, f64) {
    let d = 1. + u * u;
    ((1. - u * u) / d, 2. * u / d)
}

/// Derivative of [`circle`] wrt `u`
fn circle_derivative(u: f64) -> (f64, f64) {
    let d = (1. + u * u) * (1. + u * u);
    (-4. * u / d, 2. * (1. - u * u) / d)
}

/// Bounds of a Float, Int or Ord variable
fn bounds(xtype: &XType) -> (f64, f64) {
    match xtype {
        XType::Float(lower, upper) => (*lower, *upper),
        XType::Int(lower, upper) => (*lower as f64, *upper as f64),
        XType::Ord(levels) => levels
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, up), &v| {
                (lo.min(v), up.max(v))
            }),
        XType::Enum(_) => unreachable!("Enum variables are embedded as one-hot"),
    }
}

impl Embedding {
    /// Embedding of the variables of `design_space`
    pub(crate) fn new(design_space: &DesignSpace) -> Self {
        let mut vars = Vec::with_capacity(design_space.xtypes().len());
        let (mut input, mut output) = (0, 0);
        for (i, xtype) in design_space.xtypes().iter().enumerate() {
            let kind = match xtype {
                XType::Enum(_) => Kind::OneHot,
                _ if design_space.role(i).contains(Role::DECREED) => {
                    let (lower, upper) = bounds(xtype);
                    Kind::Circle { lower, upper }
                }
                _ => Kind::Plain,
            };
            let layout = Layout {
                kind,
                input,
                width: unfolded_width(xtype),
                output,
            };
            input += layout.width;
            output += layout.output_width();
            vars.push(layout);
        }
        Embedding {
            vars,
            n_input: input,
            n_output: output,
        }
    }

    /// Number of columns in the relaxed space
    pub(crate) fn n_input(&self) -> usize {
        self.n_input
    }

    /// Theta group of each column of the relaxed space: its variable
    pub(crate) fn input_groups(&self) -> Vec<usize> {
        self.vars
            .iter()
            .enumerate()
            .flat_map(|(i, var)| std::iter::repeat_n(i, var.width))
            .collect()
    }

    /// Theta group of each column of the embedding: its variable, giving one
    /// theta per variable
    pub(crate) fn theta_groups(&self) -> Vec<usize> {
        self.vars
            .iter()
            .enumerate()
            .flat_map(|(i, var)| std::iter::repeat_n(i, var.output_width()))
            .collect()
    }

    /// Columns of the embedding which must not be scaled, as scaling them
    /// separately would change the distances between embedded values: the
    /// circle and one-hot columns
    pub(crate) fn unscaled_columns(&self) -> Vec<usize> {
        self.vars
            .iter()
            .filter(|var| var.kind != Kind::Plain)
            .flat_map(|var| var.output..var.output + var.output_width())
            .collect()
    }

    /// Embed points `x` of the relaxed space, corrected, given which variables
    /// they include
    pub(crate) fn embed(
        &self,
        x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        included: &Array2<bool>,
    ) -> Array2<f64> {
        let mut xemb = Array2::zeros((x.nrows(), self.n_output));
        for (r, row) in x.rows().into_iter().enumerate() {
            for (i, var) in self.vars.iter().enumerate() {
                if !included[[r, i]] {
                    continue; // zeros
                }
                match var.kind {
                    Kind::Plain | Kind::OneHot => {
                        for k in 0..var.width {
                            xemb[[r, var.output + k]] = row[var.input + k];
                        }
                    }
                    Kind::Circle { lower, upper } => {
                        let (c, s) = circle(scaled(row[var.input], lower, upper));
                        xemb[[r, var.output]] = c;
                        xemb[[r, var.output + 1]] = s;
                    }
                }
            }
        }
        xemb
    }

    /// Gradients wrt the relaxed space columns, at corrected points `x` which
    /// include the `included` variables, from the gradients `grads` wrt the
    /// embedding columns.
    ///
    /// Excluded variables get zero: their embedding doesn't change with their
    /// value.
    pub(crate) fn input_gradients(
        &self,
        x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        included: &Array2<bool>,
        grads: &Array2<f64>,
    ) -> Array2<f64> {
        let mut gin = Array2::zeros((x.nrows(), self.n_input));
        for r in 0..x.nrows() {
            for (i, var) in self.vars.iter().enumerate() {
                if !included[[r, i]] {
                    continue; // zeros
                }
                match var.kind {
                    Kind::Plain | Kind::OneHot => {
                        for k in 0..var.width {
                            gin[[r, var.input + k]] = grads[[r, var.output + k]];
                        }
                    }
                    Kind::Circle { lower, upper } => {
                        let u = scaled(x[[r, var.input]], lower, upper);
                        let (dc, ds) = circle_derivative(u);
                        let du = if upper > lower {
                            1. / (upper - lower)
                        } else {
                            0.
                        };
                        gin[[r, var.input]] =
                            (grads[[r, var.output]] * dc + grads[[r, var.output + 1]] * ds) * du;
                    }
                }
            }
        }
        gin
    }
}

/// Value `x` scaled to [0, 1] by the bounds
fn scaled(x: f64, lower: f64, upper: f64) -> f64 {
    if upper > lower {
        (x - lower) / (upper - lower)
    } else {
        0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{Array1, array};

    /// x0 meta Enum(2) decreeing x1 Float(0, 2) and x2 Enum(3) when 1,
    /// x3 neutral Int(1, 5)
    fn design_space() -> DesignSpace {
        let mut ds = DesignSpace::new(&[
            XType::Enum(2),
            XType::Float(0., 2.),
            XType::Enum(3),
            XType::Int(1, 5),
        ]);
        ds.decreed_var(1, 0, &[1.]).unwrap();
        ds.decreed_var(2, 0, &[1.]).unwrap();
        ds
    }

    /// Algebraic distance between two values scaled to [0, 1] (App. C, Case 3)
    fn algebraic(u: f64, v: f64) -> f64 {
        2. * (u - v).abs() / ((1. + u * u).sqrt() * (1. + v * v).sqrt())
    }

    fn distance(a: Array1<f64>, b: Array1<f64>) -> f64 {
        (a - b).mapv(|v| v * v).sum().sqrt()
    }

    #[test]
    fn test_layout() {
        let emb = Embedding::new(&design_space());
        // x0: 2 one-hot, x1: 2 circle, x2: 3 one-hot, x3: 1 plain
        assert_eq!((emb.n_input(), emb.n_output), (7, 8));
        assert_eq!(emb.theta_groups(), vec![0, 0, 1, 1, 2, 2, 2, 3]);
        assert_eq!(emb.unscaled_columns(), vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(emb.input_groups(), vec![0, 0, 1, 2, 2, 2, 3]);
    }

    #[test]
    fn test_algebraic_distances() {
        let ds = design_space();
        let emb = Embedding::new(&ds);
        // x1 = 0.5 and 1.5 (u = 0.25, 0.75), x2 at levels 0 and 2, then x0 = 0
        // (x1 and x2 excluded)
        let x = array![
            [0., 1., 0.5, 1., 0., 0., 3.],
            [0., 1., 1.5, 0., 0., 1., 3.],
            [1., 0., 0., 1., 0., 0., 3.],
        ];
        let (xc, inc) = ds.correct_get_included_unfolded(&x).unwrap();
        assert_eq!(inc.row(2).to_vec(), vec![true, false, false, true]);
        let e = emb.embed(&xc, &inc);
        let var =
            |r: usize, cols: std::ops::Range<usize>| e.row(r).slice(ndarray::s![cols]).to_owned();

        // circle: included values at the algebraic distance, at 1 from excluded
        assert_abs_diff_eq!(
            distance(var(0, 2..4), var(1, 2..4)),
            algebraic(0.25, 0.75),
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(distance(var(0, 2..4), var(2, 2..4)), 1., epsilon = 1e-12);
        assert_abs_diff_eq!(distance(var(1, 2..4), var(2, 2..4)), 1., epsilon = 1e-12);
        // one-hot: levels √2 apart, at 1 from excluded
        assert_abs_diff_eq!(
            distance(var(0, 4..7), var(1, 4..7)),
            2f64.sqrt(),
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(distance(var(0, 4..7), var(2, 4..7)), 1., epsilon = 1e-12);
        // plain column as is
        assert_eq!(e[[0, 7]], 3.);
    }

    #[test]
    fn test_input_gradients() {
        let ds = design_space();
        let emb = Embedding::new(&ds);
        let x = array![[0., 1., 0.5, 0., 1., 0., 2.], [1., 0., 0., 1., 0., 0., 2.]];
        let (xc, inc) = ds.correct_get_included_unfolded(&x).unwrap();
        // gradient of a linear function of the embedding
        let w = array![1., 2., 3., -1., 0.5, 0.25, -2., 4.];
        let f = |x: &Array2<f64>| -> f64 {
            let (xc, inc) = ds.correct_get_included_unfolded(x).unwrap();
            emb.embed(&xc, &inc).row(0).dot(&w)
        };
        let grads = Array2::from_shape_fn((2, 8), |(_, j)| w[j]);
        let g = emb.input_gradients(&xc, &inc, &grads);

        // x1 included in the first point: finite difference on its column
        let h = 1e-6;
        let mut xp = x.slice(ndarray::s![0..1, ..]).to_owned();
        let mut xm = xp.clone();
        xp[[0, 2]] += h;
        xm[[0, 2]] -= h;
        assert_abs_diff_eq!(g[[0, 2]], (f(&xp) - f(&xm)) / (2. * h), epsilon = 1e-6);
        // plain and one-hot columns pass through
        assert_eq!(g[[0, 6]], 4.);
        assert_eq!(g[[0, 3]], 0.5);
        // excluded variables get zero
        assert_eq!(g.row(1).slice(ndarray::s![2..6]).to_vec(), vec![0.; 4]);
    }
}
