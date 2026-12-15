//! Multi-objective infill criteria shared building blocks

use super::ehvi::EhviCriterion;
use super::eim::EimCriterion;
use super::hypervolume::ideal_and_reference_point;
use super::logehvi::LogEhviCriterion;
use super::qehvi::{QEHVI_SCALING_POINTS, QEhviCriterion};
use super::scalarization::Normalization;
use crate::criteria::InfillComposition;
use crate::utils::{norm_cdf, norm_pdf};
use egobox_moe::MixtureGpSurrogate;
use ndarray::{Array1, Array2, ArrayBase, Data, Ix2, s};

/// Expected improvement of a normal variable `N(mu, sigma^2)` below `fmin`
/// and its derivatives wrt `mu` and `sigma`
pub(crate) fn ei_and_derivatives(fmin: f64, mu: f64, sigma: f64) -> (f64, f64, f64) {
    if sigma < f64::EPSILON {
        let ei = (fmin - mu).max(0.);
        let dmu = if fmin > mu { -1. } else { 0. };
        (ei, dmu, 0.)
    } else {
        let u = (fmin - mu) / sigma;
        let (cdf, pdf) = (norm_cdf(u), norm_pdf(u));
        ((fmin - mu) * cdf + sigma * pdf, -cdf, pdf)
    }
}

/// Normalized predictions of the objective surrogates at a point and their gradients
pub(crate) struct Predictions {
    pub mu: Array1<f64>,
    pub sigma: Array1<f64>,
    /// Gradients of `mu` (one row per objective), zeros when not requested
    pub dmu: Array2<f64>,
    /// Gradients of `sigma` (one row per objective), zeros when not requested
    pub dsigma: Array2<f64>,
}

/// Predictions of the objective surrogates at `x` in the normalized objective space
pub(crate) fn predict_normalized(
    obj_models: &[Box<dyn MixtureGpSurrogate>],
    normalization: &Normalization,
    x: &[f64],
    with_grad: bool,
) -> Option<Predictions> {
    let nx = x.len();
    let n_obj = obj_models.len();
    let pt = crate::utils::as_row(x);
    let mut mu = Array1::zeros(n_obj);
    let mut sigma = Array1::zeros(n_obj);
    let mut dmu = Array2::zeros((n_obj, nx));
    let mut dsigma = Array2::zeros((n_obj, nx));
    for (j, model) in obj_models.iter().enumerate() {
        let range = normalization.range()[j];
        let (p, v, grads) = if with_grad {
            let (p, v, dp, dv) = model.predict_valvar_with_gradients(&pt).ok()?;
            (p, v, Some((dp, dv)))
        } else {
            let (p, v) = model.predict_valvar(&pt).ok()?;
            (p, v, None)
        };
        let std = v[0].max(0.).sqrt();
        mu[j] = p[0];
        sigma[j] = std / range;
        if let Some((dp, dv)) = grads {
            dmu.row_mut(j).assign(&(&dp.row(0) / range));
            if std > f64::EPSILON {
                dsigma.row_mut(j).assign(&(&dv.row(0) / (2. * std * range)));
            }
        }
    }
    Some(Predictions {
        mu: normalization.apply(&mu),
        sigma,
        dmu,
        dsigma,
    })
}

/// Normalization of the objectives with the bounds of the data `objs`, normalized Pareto front
/// (given rows of `objs`) and normalized reference point (front nadir + 10 % of its range)
pub(crate) fn normalized_front(
    objs: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    front_rows: &[usize],
) -> (Normalization, Array2<f64>, Array1<f64>) {
    let normalization = Normalization::from_finite_rows(objs);
    let front = normalization.apply_rows(objs, front_rows);
    let (_, ref_point) = ideal_and_reference_point(&front);
    (normalization, front, ref_point)
}

/// Multi-objective infill criterion (to be maximized) replacing the mono-objective
/// infill criterion when there is one surrogate per objective
pub(crate) enum MooCriterion<'a> {
    Eim(EimCriterion<'a>),
    Ehvi(EhviCriterion<'a>),
    QEhvi(QEhviCriterion<'a>),
    LogEhvi(LogEhviCriterion<'a>),
}

impl MooCriterion<'_> {
    /// Name used in logs
    pub(crate) fn name(&self) -> &'static str {
        match self {
            MooCriterion::Eim(_) => "EIM",
            MooCriterion::Ehvi(_) => "EHVI",
            MooCriterion::QEhvi(_) => "qEHVI",
            MooCriterion::LogEhvi(_) => "LogEHVI",
        }
    }

    /// How the criterion combines with the probability of feasibility: log criteria are
    /// added the log of the probability of feasibility and are not scaled
    pub(crate) fn composition(&self) -> InfillComposition {
        match self {
            MooCriterion::LogEhvi(_) => InfillComposition::Log,
            _ => InfillComposition::Linear,
        }
    }

    /// Criterion value at `x`
    pub(crate) fn value(&self, x: &[f64]) -> f64 {
        match self {
            MooCriterion::Eim(c) => c.value(x),
            MooCriterion::Ehvi(c) => c.value(x),
            MooCriterion::QEhvi(c) => c.value(x),
            MooCriterion::LogEhvi(c) => c.value(x),
        }
    }

    /// Criterion value and gradient at `x`
    pub(crate) fn value_grad(&self, x: &[f64]) -> (f64, Array1<f64>) {
        match self {
            MooCriterion::Eim(c) => c.value_grad(x),
            MooCriterion::Ehvi(c) => c.value_grad(x),
            MooCriterion::QEhvi(c) => c.value_grad(x),
            MooCriterion::LogEhvi(c) => c.value_grad(x),
        }
    }

    /// Number of points of the Pareto front
    pub(crate) fn front_size(&self) -> usize {
        match self {
            MooCriterion::Eim(c) => c.front_size(),
            MooCriterion::Ehvi(c) => c.front_size(),
            MooCriterion::QEhvi(c) => c.front_size(),
            MooCriterion::LogEhvi(c) => c.front_size(),
        }
    }

    /// The (at most) `n` points of `x` (one per row) with the largest criterion values,
    /// best first, points where the criterion is null excluded
    pub(crate) fn best_points(
        &self,
        x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        n: usize,
    ) -> Array2<f64> {
        let mut values: Vec<(f64, usize)> = x
            .rows()
            .into_iter()
            .enumerate()
            .map(|(i, xi)| (self.value(&xi.to_vec()), i))
            .filter(|(v, _)| v.is_finite() && *v > f64::MIN)
            .collect();
        // ties broken by sample order (deterministic)
        values.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let rows: Vec<usize> = values.iter().take(n).map(|(_, i)| *i).collect();
        x.select(ndarray::Axis(0), &rows)
    }

    /// Scaling factor of the criterion: max of the criterion over the given points
    /// (1 if the criterion vanishes), the first ones only for the Monte Carlo qEHVI.
    /// Log criteria are not scaled (1).
    pub(crate) fn scaling(&self, x: &ArrayBase<impl Data<Elem = f64>, Ix2>) -> f64 {
        if self.composition().is_log() {
            return 1.;
        }
        let n = match self {
            MooCriterion::QEhvi(_) => x.nrows().min(QEHVI_SCALING_POINTS),
            _ => x.nrows(),
        };
        let max = x
            .slice(s![..n, ..])
            .rows()
            .into_iter()
            .map(|xi| self.value(&xi.to_vec()))
            .filter(|v| v.is_finite())
            .fold(0., f64::max);
        if max < 100. * f64::EPSILON { 1. } else { max }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_ei_and_derivatives() {
        let (ei, dmu, dsigma) = ei_and_derivatives(0., 0., 1.);
        assert_abs_diff_eq!(ei, norm_pdf(0.), epsilon = 1e-12);
        assert_abs_diff_eq!(dmu, -0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(dsigma, norm_pdf(0.), epsilon = 1e-12);
        let (ei, _, _) = ei_and_derivatives(1., 0., 0.);
        assert_abs_diff_eq!(ei, 1., epsilon = 1e-12);
    }

    #[test]
    fn test_best_points() {
        let (models, objs) = crate::moo::ehvi::tests::models(2);
        let front_rows = crate::moo::pareto::non_dominated_indices(&objs);
        let criterion = MooCriterion::LogEhvi(LogEhviCriterion::new(&models, &objs, &front_rows));
        let x = Array2::from_shape_fn((21, 1), |(i, _)| i as f64 / 20.);
        let best = criterion.best_points(&x, 3);
        assert_eq!(best.dim(), (3, 1));
        let values: Vec<f64> = best
            .rows()
            .into_iter()
            .map(|r| criterion.value(&r.to_vec()))
            .collect();
        assert!(values.windows(2).all(|w| w[0] >= w[1]), "{values:?}");
        let max = x
            .rows()
            .into_iter()
            .map(|r| criterion.value(&r.to_vec()))
            .fold(f64::MIN, f64::max);
        assert_eq!(values[0], max);
        // fewer points than requested
        assert_eq!(
            criterion
                .best_points(&x.slice(ndarray::s![..2, ..]), 3)
                .nrows(),
            2
        );
    }
}
