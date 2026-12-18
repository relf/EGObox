//! Gradient-based refinement of the first front of NSGA-II, which makes it NSMA (Lapucci,
//! Mansueto and Schoen 2023, "A memetic procedure for global multi-objective optimization",
//! Mathematical Programming Computation), the solver of the STREGO global phase.
//!
//! Every [`Refinement::every`] generations, the points of the first front whose crowding
//! distance is at least the [`Refinement::crowding_quantile`] quantile of the finite ones (the
//! extreme points included) are improved by a few iterations of FMOPG, a front multi-objective
//! projected gradient method, for each subset of the objectives for which they are neither
//! stationary nor dominated. An iteration solves the search direction problem
//!
//! `θ = min_d max_{j∈I} ∇f_j·d  s.t.  ‖d‖∞ ≤ 1, x + d in the domain`
//!
//! (θ ≤ 0, zero at a Pareto-stationary point), then an Armijo-type line search accepts the
//! largest step `α ∈ {1, 1/2, 1/4, ...}` whose point is feasible and not sufficiently dominated
//! by the points of the population: no point `f` with `f_I ≤ f_I(x + α d) − β α θ`.
//!
//! As in the `nsma` package used by the STREGO reference implementation, with two changes:
//! * the search direction problem, an LP there, is solved exactly through its dual for one or
//!   two objectives (the refinement is not done with more objectives);
//! * the variables are normalized to the unit hypercube and each objective is divided by its
//!   range over the population, so that the tolerances on θ do not depend on the units.

use ndarray::{Array1, Array2, ArrayView1};

/// Jacobian of the objectives at a point of the internal space (one row per objective), `None`
/// when not available there
pub(crate) type JacobianFn<'a> = &'a dyn Fn(&ArrayView1<f64>) -> Option<Array2<f64>>;

/// Settings of the gradient-based refinement, defaults of the STREGO reference implementation
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Refinement {
    /// Refinement after generations 0, `every`, `2 every`, ...
    pub every: usize,
    /// Maximum number of FMOPG iterations from a point
    pub max_iter: usize,
    /// Quantile of the finite crowding distances of the first front above which points are
    /// refined
    pub crowding_quantile: f64,
    /// Initial tolerance on θ: no step from a point whose θ is not below it
    pub theta_tol: f64,
    /// Contraction of the tolerance after a productive refinement
    pub theta_dec_factor: f64,
    /// θ above which a point is considered stationary for a subset of the objectives
    pub theta_stationarity: f64,
    /// Initial step of the line search
    pub alpha0: f64,
    /// Step contraction of the line search
    pub delta: f64,
    /// Sufficient decrease coefficient of the line search
    pub beta: f64,
    /// Smallest step of the line search
    pub min_alpha: f64,
}

impl Default for Refinement {
    fn default() -> Self {
        Refinement {
            every: 5,
            max_iter: 5,
            crowding_quantile: 0.9,
            theta_tol: -1e-1,
            theta_dec_factor: 10f64.powf(-0.5),
            theta_stationarity: -1e-10,
            alpha0: 1.,
            delta: 0.5,
            beta: 1e-4,
            min_alpha: 1e-7,
        }
    }
}

/// Nonempty subsets of the indices of `m` objectives, the largest first (`nsma` order)
pub(crate) fn objective_subsets(m: usize) -> Vec<Vec<usize>> {
    match m {
        1 => vec![vec![0]],
        2 => vec![vec![0, 1], vec![0], vec![1]],
        _ => vec![],
    }
}

/// Search direction for the gradients `grads` (one row per objective, one or two rows) in the
/// box `lower ≤ d ≤ upper` (with `lower ≤ 0 ≤ upper`): `d` minimizing `max_j grads_j·d`, and
/// that value `θ ≤ 0`. With two gradients, `min_d max(g1·d, g2·d)` is the maximum over
/// `λ ∈ [0, 1]` of the concave piecewise linear `h(λ) = min_d (λ g1 + (1 − λ) g2)·d`, reached at
/// 0, 1 or a point where a component of the weighted gradient vanishes; the free components
/// of `d` there balance `g1·d` and `g2·d`.
pub(crate) fn descent_direction(
    grads: &Array2<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> (Array1<f64>, f64) {
    let n = lower.len();
    // minimizer of w·d over the box component i
    let argmin = |w: f64, i: usize| {
        if w > 0. {
            lower[i]
        } else if w < 0. {
            upper[i]
        } else {
            0.
        }
    };
    if grads.nrows() == 1 {
        let g = grads.row(0);
        let d = Array1::from_shape_fn(n, |i| argmin(g[i], i));
        let theta = g.dot(&d).min(0.);
        return (d, theta);
    }
    let (g1, g2) = (grads.row(0), grads.row(1));
    let h = |lambda: f64| -> f64 {
        (0..n)
            .map(|i| {
                let w = lambda * g1[i] + (1. - lambda) * g2[i];
                w * argmin(w, i)
            })
            .sum()
    };
    let mut candidates = vec![0., 1.];
    candidates.extend((0..n).filter_map(|i| {
        let den = g2[i] - g1[i];
        let lambda = g2[i] / den;
        (den != 0. && lambda > 0. && lambda < 1.).then_some(lambda)
    }));
    let (lambda, _) =
        candidates
            .into_iter()
            .map(|l| (l, h(l)))
            .fold(
                (0., f64::NEG_INFINITY),
                |best, c| if c.1 > best.1 { c } else { best },
            );

    // components whose weighted gradient vanishes at lambda are free, the others are set
    let scale = |i: usize| 1e-12 * (g1[i].abs() + g2[i].abs());
    let mut d = Array1::zeros(n);
    let mut free = vec![];
    for i in 0..n {
        let w = lambda * g1[i] + (1. - lambda) * g2[i];
        if w.abs() <= scale(i) {
            free.push(i);
        } else {
            d[i] = argmin(w, i);
        }
    }
    // (g1 - g2)·d: zero at an interior lambda, <= 0 at lambda = 0, >= 0 at lambda = 1
    let fixed: f64 = (0..n).map(|i| (g1[i] - g2[i]) * d[i]).sum();
    let a = |i: usize| g1[i] - g2[i];
    let (lo, hi): (Vec<f64>, Vec<f64>) = free
        .iter()
        .map(|&i| {
            let (x, y) = (lower[i], upper[i]);
            if a(i) >= 0. { (x, y) } else { (y, x) }
        })
        .unzip();
    let s_min: f64 = free.iter().zip(&lo).map(|(&i, &v)| a(i) * v).sum();
    let s_max: f64 = free.iter().zip(&hi).map(|(&i, &v)| a(i) * v).sum();
    let target = if lambda == 0. {
        s_min
    } else if lambda == 1. {
        s_max
    } else {
        (-fixed).clamp(s_min, s_max)
    };
    let tau = if s_max > s_min {
        (target - s_min) / (s_max - s_min)
    } else {
        0.
    };
    for (k, &i) in free.iter().enumerate() {
        d[i] = lo[k] + tau * (hi[k] - lo[k]);
    }
    let theta = g1.dot(&d).max(g2.dot(&d));
    if theta > 0. {
        (Array1::zeros(n), 0.)
    } else {
        (d, theta)
    }
}

/// Whether a row of `f` (restricted to the objectives `subset`) is not greater than `target`
/// on each of them (weak dominance)
pub(crate) fn weakly_dominated(target: &[f64], f: &Array2<f64>, subset: &[usize]) -> bool {
    f.rows()
        .into_iter()
        .any(|row| subset.iter().zip(target).all(|(&j, &t)| row[j] <= t))
}

/// Quantile `q` of `values` with linear interpolation (numpy's default), `+inf` when empty
pub(crate) fn quantile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return f64::INFINITY;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let pos = q * (v.len() - 1) as f64;
    let (i, frac) = (pos.floor() as usize, pos - pos.floor());
    if i + 1 < v.len() {
        v[i] + frac * (v[i + 1] - v[i])
    } else {
        v[i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;
    use ndarray_rand::RandomExt;
    use ndarray_rand::rand::SeedableRng;
    use ndarray_rand::rand_distr::Uniform;
    use rand_xoshiro::Xoshiro256Plus;

    fn max_value(grads: &Array2<f64>, d: &Array1<f64>) -> f64 {
        grads
            .rows()
            .into_iter()
            .map(|g| g.dot(d))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    #[test]
    fn test_descent_direction_one_objective() {
        let grads = array![[1., -2., 0.]];
        let (d, theta) = descent_direction(&grads, &array![-1., -0.5, -1.], &array![0.3, 1., 1.]);
        assert_abs_diff_eq!(d, array![-1., 1., 0.]);
        assert_abs_diff_eq!(theta, -3.);
    }

    #[test]
    fn test_descent_direction_opposite_gradients() {
        // no common descent direction: stationary
        let grads = array![[1., 2.], [-1., -2.]];
        let (_, theta) = descent_direction(&grads, &array![-1., -1.], &array![1., 1.]);
        assert_abs_diff_eq!(theta, 0.);
    }

    #[test]
    fn test_descent_direction_is_optimal() {
        // feasible, theta = max_j g_j·d, and no better feasible direction among random ones,
        // the box vertices of small dimensions included
        let mut rng = Xoshiro256Plus::seed_from_u64(0);
        for n in [1, 2, 3, 5, 20] {
            for _ in 0..50 {
                let grads = Array2::random_using((2, n), Uniform::new(-1., 1.), &mut rng);
                let lower = Array1::random_using(n, Uniform::new(-1., 0.), &mut rng);
                let upper = Array1::random_using(n, Uniform::new(0., 1.), &mut rng);
                let (d, theta) = descent_direction(&grads, &lower, &upper);
                assert!(theta <= 0.);
                for i in 0..n {
                    assert!(d[i] >= lower[i] - 1e-12 && d[i] <= upper[i] + 1e-12);
                }
                assert_abs_diff_eq!(theta, max_value(&grads, &d).min(0.), epsilon = 1e-12);
                for _ in 0..200 {
                    let t = Array1::random_using(n, Uniform::new(0., 1.), &mut rng);
                    let other = &lower + &(&t * &(&upper - &lower));
                    assert!(theta <= max_value(&grads, &other) + 1e-10);
                }
                if n <= 5 {
                    for mask in 0..(1 << n) {
                        let vertex = Array1::from_shape_fn(n, |i| {
                            if mask & (1 << i) != 0 {
                                upper[i]
                            } else {
                                lower[i]
                            }
                        });
                        assert!(theta <= max_value(&grads, &vertex) + 1e-10);
                    }
                }
            }
        }
    }

    #[test]
    fn test_quantile() {
        assert_abs_diff_eq!(quantile(&[3., 1., 2., 4.], 0.5), 2.5);
        assert_abs_diff_eq!(quantile(&[3., 1., 2., 4.], 0.9), 3.7);
        assert_eq!(quantile(&[], 0.9), f64::INFINITY);
        assert_abs_diff_eq!(quantile(&[2.], 0.9), 2.);
    }

    #[test]
    fn test_weakly_dominated() {
        let f = array![[1., 3.], [2., 2.]];
        assert!(weakly_dominated(&[2., 2.], &f, &[0, 1]));
        assert!(!weakly_dominated(&[1.5, 2.5], &f, &[0, 1]));
        assert!(weakly_dominated(&[1.5], &f, &[0]));
    }
}
