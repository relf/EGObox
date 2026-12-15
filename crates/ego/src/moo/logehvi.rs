//! Logarithm of the Expected Hypervolume Improvement infill criterion
//!
//! Ament, S., Daulton, S., Eriksson, D., Balandat, M., & Bakshy, E. (2023). Unexpected
//! improvements to expected improvement for Bayesian optimization. Advances in Neural
//! Information Processing Systems, 36.
//!
//! The closed form of EHVI (see [`super::ehvi`]) is a sum over boxes `[l, u]` of products of
//! factors `E[(u_j - max(Y_j, l_j))^+] = sigma_j (h(z_u) - h(z_l))` where `h(z) = phi(z) + z Phi(z)`
//! and `z_b = (b - mu_j) / sigma_j`. Like the expected improvement, it underflows to zero far from
//! the Pareto front, as well as its gradient, leaving the infill optimizer on flat plateaus.
//! Its logarithm is computed here without forming any factor: the log of each factor is
//! computed in log space and the boxes are summed with a logsumexp.

use super::criterion::{normalized_front, predict_normalized};
use super::ehvi::{BoxDecomposition, MAX_EVALUATION_WORK, bounded_front};
use super::scalarization::Normalization;
use crate::utils::{log_h_diff, log_norm_cdf};
use egobox_moe::MixtureGpSurrogate;
use ndarray::{Array1, ArrayBase, Data, Ix2};

/// Log of a factor `E[(u - max(Y, l))^+]` with `Y ~ N(mu, sigma^2)` and its derivatives
/// wrt `mu` and `sigma` (`l` may be -inf).
/// The derivatives are null when the factor vanishes (log -inf).
fn log_factor(l: f64, u: f64, mu: f64, sigma: f64) -> (f64, f64, f64) {
    if sigma < f64::EPSILON {
        // deterministic value: (u - max(mu, l))^+
        let low = mu.max(l);
        return if low < u {
            let dmu = if mu > l { -1. / (u - mu) } else { 0. };
            ((u - low).ln(), dmu, 0.)
        } else {
            (f64::NEG_INFINITY, 0., 0.)
        };
    }
    let zu = (u - mu) / sigma;
    let zl = (l - mu) / sigma;
    let log_h = log_h_diff(zl, zu);
    if log_h == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, 0., 0.);
    }
    // d log_h / d zu = Phi(zu) / H, d log_h / d zl = -Phi(zl) / H
    let du = (log_norm_cdf(zu) - log_h).exp();
    let (dl, zl_dl) = if l == f64::NEG_INFINITY {
        (0., 0.)
    } else {
        let dl = -(log_norm_cdf(zl) - log_h).exp();
        (dl, zl * dl)
    };
    (
        sigma.ln() + log_h,
        -(du + dl) / sigma,
        (1. - zu * du - zl_dl) / sigma,
    )
}

/// Logsumexp of `values` (-inf if empty or all -inf)
fn logsumexp(values: &[f64]) -> f64 {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + values.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
}

/// Logarithm of the Expected Hypervolume Improvement of the objective surrogates wrt a
/// Pareto front.
///
/// Objectives are normalized with their observed bounds, the criterion is to be maximized.
/// Where the improvement is null (e.g. deterministic predictions dominated by the front),
/// the value is `f64::MIN` with a null gradient, as with LogEI.
pub(crate) struct LogEhviCriterion<'a> {
    obj_models: &'a [Box<dyn MixtureGpSurrogate>],
    normalization: Normalization,
    decomposition: BoxDecomposition,
    front_size: usize,
}

impl<'a> LogEhviCriterion<'a> {
    /// LogEHVI criterion given the objective surrogates, the objective values `objs` of the data
    /// (used to normalize the objectives) and the rows of `objs` forming the Pareto front
    pub(crate) fn new(
        obj_models: &'a [Box<dyn MixtureGpSurrogate>],
        objs: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        front_rows: &[usize],
    ) -> Self {
        let (normalization, front, ref_point) = normalized_front(objs, front_rows);
        let front_size = front.nrows();
        let front = bounded_front(front, 1, MAX_EVALUATION_WORK, "LogEHVI");
        LogEhviCriterion {
            obj_models,
            normalization,
            decomposition: BoxDecomposition::new(&front, &ref_point),
            front_size,
        }
    }

    /// Criterion value at `x`
    pub(crate) fn value(&self, x: &[f64]) -> f64 {
        self.eval(x, false).0
    }

    /// Criterion value and gradient at `x`
    pub(crate) fn value_grad(&self, x: &[f64]) -> (f64, Array1<f64>) {
        self.eval(x, true)
    }

    /// Number of points of the Pareto front
    pub(crate) fn front_size(&self) -> usize {
        self.front_size
    }

    fn eval(&self, x: &[f64], with_grad: bool) -> (f64, Array1<f64>) {
        let nx = x.len();
        let null = (f64::MIN, Array1::zeros(nx));
        let Some(pred) = predict_normalized(self.obj_models, &self.normalization, x, with_grad)
        else {
            return null;
        };
        let n_obj = self.decomposition.n_obj();
        let last = n_obj - 1;

        // Log factors (and derivatives wrt mu and sigma) of every grid interval, per objective,
        // indexed as the box cells: by the lower grid index `k` of the interval
        // `[grid[k], grid[k + 1]]` for the first objectives, by the upper grid index `t`
        // of the interval `]-inf, grid[t]]` for the last one
        let mut factors: Vec<Vec<(f64, f64, f64)>> = Vec::with_capacity(n_obj);
        for j in 0..n_obj {
            let grid = self.decomposition.grid(j);
            let (mu, sigma) = (pred.mu[j], pred.sigma[j]);
            let factors_j = if j == last {
                // ]-inf, grid[t]], t >= 1
                (0..grid.len())
                    .map(|t| {
                        if t == 0 {
                            (f64::NEG_INFINITY, 0., 0.)
                        } else {
                            log_factor(f64::NEG_INFINITY, grid[t], mu, sigma)
                        }
                    })
                    .collect()
            } else {
                // [grid[k], grid[k + 1]]
                (0..grid.len() - 1)
                    .map(|k| log_factor(grid[k], grid[k + 1], mu, sigma))
                    .collect()
            };
            factors.push(factors_j);
        }

        // Log of the improvement expected in each box
        let log_boxes: Vec<f64> = self
            .decomposition
            .cells()
            .map(|cell| (0..n_obj).map(|j| factors[j][cell[j]].0).sum())
            .collect();
        let value = logsumexp(&log_boxes);
        if value == f64::NEG_INFINITY {
            return null;
        }
        if !with_grad {
            return (value, Array1::zeros(nx));
        }

        // Gradient: sum over boxes of their softmax weight times the gradient of their log,
        // accumulated per factor first
        let mut weights: Vec<Vec<f64>> = factors.iter().map(|f| vec![0.; f.len()]).collect();
        for (cell, log_box) in self.decomposition.cells().zip(&log_boxes) {
            let w = (log_box - value).exp();
            if w > 0. {
                for (j, weights_j) in weights.iter_mut().enumerate() {
                    weights_j[cell[j]] += w;
                }
            }
        }
        let mut grad = Array1::zeros(nx);
        for j in 0..n_obj {
            let (dmu, dsigma) = factors[j]
                .iter()
                .zip(&weights[j])
                .filter(|(_, w)| **w > 0.)
                .fold((0., 0.), |(dmu, dsigma), ((_, fmu, fsigma), w)| {
                    (dmu + w * fmu, dsigma + w * fsigma)
                });
            grad = grad + &pred.dmu.row(j) * dmu + &pred.dsigma.row(j) * dsigma;
        }
        (value, grad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moo::ehvi::EhviCriterion;
    use crate::moo::ehvi::tests::models;
    use crate::moo::pareto::non_dominated_indices;
    use crate::utils::{norm_cdf, norm_pdf};
    use approx::assert_abs_diff_eq;
    use ndarray::Axis;

    fn h(z: f64) -> f64 {
        norm_pdf(z) + z * norm_cdf(z)
    }

    #[test]
    fn test_log_factor_vs_direct() {
        for (l, u, mu, sigma) in [
            (f64::NEG_INFINITY, 0.5, 0.2, 0.3),
            (f64::NEG_INFINITY, 0.5, 1.2, 0.1),
            (0.1, 0.5, 0.2, 0.3),
            (0.1, 0.5, -3., 0.3),
            (0.1, 0.5, 0.8, 0.2),
            (0.1, 0.5, 0.3, 5.),
        ] {
            let (zl, zu) = ((l - mu) / sigma, (u - mu) / sigma);
            let hl = if l == f64::NEG_INFINITY { 0. } else { h(zl) };
            let expected = (sigma * (h(zu) - hl)).ln();
            let (value, dmu, dsigma) = log_factor(l, u, mu, sigma);
            assert_abs_diff_eq!(value, expected, epsilon = 1e-9 * (1. + expected.abs()));
            // finite differences
            let eps = 1e-6;
            let fd_mu = (log_factor(l, u, mu + eps, sigma).0 - log_factor(l, u, mu - eps, sigma).0)
                / (2. * eps);
            let fd_sigma = (log_factor(l, u, mu, sigma + eps).0
                - log_factor(l, u, mu, sigma - eps).0)
                / (2. * eps);
            assert_abs_diff_eq!(dmu, fd_mu, epsilon = 1e-5 * (1. + fd_mu.abs()));
            assert_abs_diff_eq!(dsigma, fd_sigma, epsilon = 1e-5 * (1. + fd_sigma.abs()));
        }
    }

    #[test]
    fn test_log_factor_tails() {
        // far above the box: the factor underflows, its log and derivatives remain finite
        for (l, u, mu, sigma) in [
            (f64::NEG_INFINITY, 0., 1., 1e-2),
            (0.1, 0.5, 30., 0.5),
            (0.1, 0.5, 300., 0.5),
        ] {
            let (value, dmu, dsigma) = log_factor(l, u, mu, sigma);
            assert!(value.is_finite() && value < -300., "{value}");
            assert!(dmu.is_finite() && dmu < 0., "{dmu}");
            assert!(dsigma.is_finite() && dsigma > 0., "{dsigma}");
            let eps = 1e-6 * mu;
            let fd_mu = (log_factor(l, u, mu + eps, sigma).0 - log_factor(l, u, mu - eps, sigma).0)
                / (2. * eps);
            assert_abs_diff_eq!(dmu, fd_mu, epsilon = 1e-5 * fd_mu.abs());
        }
        // far below the box: the factor tends to the box width
        let (value, dmu, dsigma) = log_factor(0.1, 0.5, -1e6, 1e-1);
        assert_abs_diff_eq!(value, 0.4f64.ln(), epsilon = 1e-12);
        assert_abs_diff_eq!(dmu, 0., epsilon = 1e-12);
        assert_abs_diff_eq!(dsigma, 0., epsilon = 1e-12);
    }

    #[test]
    fn test_log_factor_deterministic() {
        let (value, dmu, dsigma) = log_factor(0.1, 0.5, 0.2, 0.);
        assert_abs_diff_eq!(value, 0.3f64.ln(), epsilon = 1e-12);
        assert_abs_diff_eq!(dmu, -1. / 0.3, epsilon = 1e-12);
        assert_eq!(dsigma, 0.);
        let (value, dmu, _) = log_factor(0.1, 0.5, -1., 0.);
        assert_abs_diff_eq!(value, 0.4f64.ln(), epsilon = 1e-12);
        assert_eq!(dmu, 0.);
        let (value, dmu, _) = log_factor(f64::NEG_INFINITY, 0.5, 0.7, 0.);
        assert_eq!(value, f64::NEG_INFINITY);
        assert_eq!(dmu, 0.);
    }

    #[test]
    fn test_logsumexp() {
        assert_eq!(logsumexp(&[]), f64::NEG_INFINITY);
        assert_eq!(logsumexp(&[f64::NEG_INFINITY; 3]), f64::NEG_INFINITY);
        assert_abs_diff_eq!(
            logsumexp(&[1f64.ln(), 2f64.ln(), f64::NEG_INFINITY]),
            3f64.ln(),
            epsilon = 1e-15
        );
        assert_abs_diff_eq!(
            logsumexp(&[-1000., -1000.]),
            -1000. + 2f64.ln(),
            epsilon = 1e-12
        );
    }

    #[test]
    fn test_logehvi_vs_ehvi() {
        for n_obj in [2, 3] {
            let (models, objs) = models(n_obj);
            let front_rows = non_dominated_indices(&objs);
            let ehvi = EhviCriterion::new(&models, &objs, &front_rows);
            let logehvi = LogEhviCriterion::new(&models, &objs, &front_rows);
            assert_eq!(logehvi.front_size(), ehvi.front_size());
            for x in [0.1, 0.3, 0.4, 0.62, 0.9] {
                let v = ehvi.value(&[x]);
                let lv = logehvi.value(&[x]);
                assert!(v > 1e-10, "EHVI({x}) = {v}");
                assert_abs_diff_eq!(lv.exp(), v, epsilon = 1e-9 * v);
                // gradient of the log: grad EHVI / EHVI
                let (_, g) = ehvi.value_grad(&[x]);
                let (_, lg) = logehvi.value_grad(&[x]);
                assert_abs_diff_eq!(lg[0], g[0] / v, epsilon = 1e-7 * (1. + lg[0].abs()));
            }
        }
    }

    #[test]
    fn test_logehvi_gradients() {
        for n_obj in [2, 3] {
            let (models, objs) = models(n_obj);
            let front_rows = non_dominated_indices(&objs);
            let logehvi = LogEhviCriterion::new(&models, &objs, &front_rows);
            for x in [0.02, 0.1, 0.4, 0.62, 0.9, 0.97] {
                let (v, g) = logehvi.value_grad(&[x]);
                assert_abs_diff_eq!(v, logehvi.value(&[x]), epsilon = 1e-15);
                let h = 1e-6;
                let fd = (logehvi.value(&[x + h]) - logehvi.value(&[x - h])) / (2. * h);
                assert_abs_diff_eq!(g[0], fd, epsilon = 1e-4 * (1. + fd.abs()));
            }
        }
    }

    #[test]
    fn test_logehvi_where_ehvi_underflows() {
        // an artificial front far better than the surrogate predictions: EHVI underflows to 0
        // with a null gradient, LogEHVI stays finite with an accurate gradient
        for n_obj in [2, 3] {
            let (models, objs) = models(n_obj);
            let (min, max) = (
                objs.fold_axis(Axis(0), f64::INFINITY, |a, b| a.min(*b)),
                objs.fold_axis(Axis(0), f64::NEG_INFINITY, |a, b| a.max(*b)),
            );
            let range = &max - &min;
            let mut objs = objs.clone();
            for j in 0..n_obj {
                let mut row = &min - &(&range * 2.);
                row[j] -= range[j];
                objs.push_row(row.view()).unwrap();
            }
            let front_rows: Vec<usize> = (objs.nrows() - n_obj..objs.nrows()).collect();
            let ehvi = EhviCriterion::new(&models, &objs, &front_rows);
            let logehvi = LogEhviCriterion::new(&models, &objs, &front_rows);
            for x in [0.1, 0.4, 0.62, 0.9] {
                let (v, g) = ehvi.value_grad(&[x]);
                assert_eq!(v, 0., "EHVI({x})");
                assert_eq!(g[0], 0., "EHVI'({x})");
                let (lv, lg) = logehvi.value_grad(&[x]);
                assert!(
                    lv.is_finite() && lv > f64::MIN && lv < -745.,
                    "LogEHVI({x}) = {lv}"
                );
                let h = 1e-6;
                let fd = (logehvi.value(&[x + h]) - logehvi.value(&[x - h])) / (2. * h);
                assert!(fd != 0.);
                assert_abs_diff_eq!(lg[0], fd, epsilon = 1e-4 * (1. + fd.abs()));
            }
        }
    }
}
