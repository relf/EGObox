//! Integrated variance reduction (IVR), the exploration criterion of the global phase of STREGO
//! (Diouane et al. 2026, Eq. 21):
//!
//! `IVR(x) = ∫ [σ²_D(z) − σ²_{D∪{x}}(z)] dπ(z)`,
//!
//! the reduction of the posterior variance over the domain brought by an observation at `x`,
//! integrated over reference points `z`. It depends only on the design locations, not on the
//! observed values: with `τ²` the noise variance, the reduction at `z` is
//! `cov_D(z, x)² / (σ²_D(x) + τ²)`.
//!
//! Unlike the predictive variance, which is the largest at isolated points on the boundary of
//! the domain, IVR favors points whose observation informs a large part of the domain.

// Used by the STREGO global phase (doc/nsga-roadmap.md, PR 5)
#![cfg_attr(not(test), allow(dead_code))]

use egobox_doe::{SamplingMethod, Sobol};
use egobox_moe::{
    DesignSpace, HierarchicalSampling, MixintSampling, MixtureGpSurrogate, MoeError, XType,
    as_continuous_limits, discrete,
};
use ndarray::{Array1, Array2, ArrayBase, Axis, Data, Ix2, concatenate};
use ndarray_rand::rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;

/// Number of reference points of the integral, as in the STREGO paper
pub(crate) const IVR_REFERENCE_POINTS: usize = 64;

/// Relative threshold of the predictive variance (plus noise) below which an observation
/// brings no information (a point of the data without noise)
const IVR_VARIANCE_THRESHOLD: f64 = 1e-12;

/// Integrated variance reduction of candidate points, over fixed reference points
#[derive(Clone, Debug)]
pub(crate) struct IntegratedVarianceReduction {
    /// Reference points of the integral, in the internal space of the surrogates
    reference: Array2<f64>,
}

impl IntegratedVarianceReduction {
    /// IVR over the given `reference` points, in the internal (continuous, unfolded) space of
    /// the surrogates
    pub(crate) fn new(reference: Array2<f64>) -> Self {
        IntegratedVarianceReduction { reference }
    }

    /// Reference points of the integral
    pub(crate) fn reference(&self) -> &Array2<f64> {
        &self.reference
    }

    /// `n` reference points in the internal space of `xtypes`: a scrambled Sobol' sequence, its
    /// discrete values cast (each level with the same probability), or spread over the valid
    /// configurations of the `design_space` (whose types are `xtypes`). Drawn from `rng`.
    pub(crate) fn reference_points(
        xtypes: &[XType],
        design_space: Option<&DesignSpace>,
        n: usize,
        rng: &mut Xoshiro256Plus,
    ) -> Array2<f64> {
        let xlimits = as_continuous_limits::<f64>(xtypes);
        let sobol = Sobol::new_with_rng(&xlimits, Xoshiro256Plus::seed_from_u64(rng.r#gen()));
        match design_space {
            Some(ds) => HierarchicalSampling::new(sobol, ds.clone())
                .with_rng(Xoshiro256Plus::seed_from_u64(rng.r#gen()))
                .sample(n),
            None if discrete(xtypes) => MixintSampling::new(sobol, xtypes.to_vec()).sample(n),
            None => sobol.sample(n),
        }
    }

    /// IVR of the `model` at the points `x` (one value per row): the mean over the reference
    /// points of the variance reductions (see [`Self::reductions`]). The model must have a
    /// single cluster (posterior covariance).
    pub(crate) fn values(
        &self,
        model: &dyn MixtureGpSurrogate,
        x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> Result<Array1<f64>, MoeError> {
        Ok(self
            .reductions(model, x)?
            .mean_axis(Axis(1))
            .unwrap_or_else(|| Array1::zeros(x.nrows())))
    }

    /// Reduction of the posterior variance of the `model` at each reference point `z` (columns)
    /// brought by an observation at each point `x` (rows): `cov_D(z, x)² / (σ²_D(x) + τ²)`,
    /// computed from one posterior covariance of the stacked points `[Z; x]`. Zero where the
    /// predictive variance plus noise is negligible (a point of the data without noise).
    pub(crate) fn reductions(
        &self,
        model: &dyn MixtureGpSurrogate,
        x: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> Result<Array2<f64>, MoeError> {
        let m = self.reference.nrows();
        let points = concatenate![Axis(0), self.reference.view(), x.view()];
        let cov = model.predict_covariance(&points.view())?;
        let (tau2, sigma2) = model
            .experts()
            .first()
            .map_or((0., 1.), |gp| (gp.noise_variance(), gp.variance()));
        let threshold = IVR_VARIANCE_THRESHOLD * sigma2;
        Ok(Array2::from_shape_fn((x.nrows(), m), |(i, k)| {
            let denominator = cov[[m + i, m + i]] + tau2;
            if denominator <= threshold {
                0.
            } else {
                cov[[k, m + i]].powi(2) / denominator
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use egobox_gp::{ParamTuning, ThetaTuning};
    use egobox_moe::{GpMixture, GpMixtureParams};
    use linfa::prelude::{Dataset, Fit};
    use ndarray::{Array, array};

    /// 1D GP of `sin(6x)` at `xt` with fixed `theta` and noise-to-signal ratio `noise`
    fn gp(xt: &Array2<f64>, theta: f64, noise: Option<f64>) -> GpMixture {
        let yt = xt.column(0).mapv(|x| (6. * x).sin());
        let mut params: GpMixtureParams<f64> =
            GpMixture::params().theta_tunings(&[ThetaTuning::Fixed(array![theta])]);
        if let Some(noise) = noise {
            params = params.noise_ratio(ParamTuning::Fixed(noise));
        }
        params
            .fit(&Dataset::new(xt.clone(), yt))
            .expect("GP fitted")
    }

    fn grid(n: usize) -> Array2<f64> {
        Array::linspace(0., 1., n).insert_axis(Axis(1))
    }

    /// The closed form equals the variance reduction of the GP refitted with `x` added, with the
    /// same kernel and noise-to-signal ratio:
    /// * the GP normalizes its inputs with the standard deviation of the training points, to
    ///   which theta applies (as a scale of the distances): the refit theta is scaled with the
    ///   change of standard deviation,
    /// * the refit estimates the process variance again from the data: the variances are
    ///   compared relative to their process variance.
    fn check_refit(noise: Option<f64>) {
        let xt = array![[0.1], [0.3], [0.55], [0.9]];
        let theta = 5.;
        let model = gp(&xt, theta, noise);
        let ivr = IntegratedVarianceReduction::new(grid(21));
        let z = ivr.reference().clone();
        let candidates = array![[0.0], [0.2], [0.42], [0.7], [1.0]];
        let reductions = ivr.reductions(&model, &candidates).unwrap();
        let sigma2 = model.experts()[0].variance();
        let var_d = model.predict_var(&z.view()).unwrap();
        for (i, x) in candidates.rows().into_iter().enumerate() {
            let xt_new = concatenate![Axis(0), xt, x.insert_axis(Axis(0))];
            let std = |x: &Array2<f64>| x.std_axis(Axis(0), 1.)[0];
            let refit = gp(&xt_new, theta * std(&xt_new) / std(&xt), noise);
            let sigma2_new = refit.experts()[0].variance();
            let var_new = refit.predict_var(&z.view()).unwrap() * (sigma2 / sigma2_new);
            let expected = &var_d - &var_new;
            assert_abs_diff_eq!(reductions.row(i), expected.view(), epsilon = 1e-8 * sigma2);
        }
    }

    #[test]
    fn test_ivr_closed_form_matches_refit() {
        check_refit(None);
    }

    #[test]
    fn test_ivr_closed_form_matches_refit_with_noise() {
        check_refit(Some(0.1));
    }

    #[test]
    fn test_ivr_at_data_points() {
        let xt = array![[0.1], [0.3], [0.55], [0.9]];
        let ivr = IntegratedVarianceReduction::new(grid(21));
        // without noise, an observation at a data point brings nothing
        let values = ivr.values(&gp(&xt, 5., None), &xt).unwrap();
        assert_abs_diff_eq!(values, Array1::zeros(4), epsilon = 1e-10);
        // with noise, a repeated observation still reduces the variance
        let values = ivr.values(&gp(&xt, 5., Some(0.1)), &xt).unwrap();
        assert!(values.iter().all(|&v| v > 0.), "{values}");
    }

    // The predictive variance is the largest at an isolated point on the boundary, IVR prefers
    // an interior point near the same data, whose observation informs both sides
    #[test]
    fn test_ivr_boundary_vs_interior() {
        let model = gp(&array![[0.3], [0.7]], 5., None);
        let (boundary, interior) = (array![[0.0]], array![[0.5]]);
        let var = |x: &Array2<f64>| model.predict_var(&x.view()).unwrap()[0];
        assert!(var(&boundary) > var(&interior));
        let ivr = IntegratedVarianceReduction::new(grid(64));
        let value = |x: &Array2<f64>| ivr.values(&model, x).unwrap()[0];
        assert!(
            value(&interior) > value(&boundary),
            "IVR {} at the interior point, {} at the boundary",
            value(&interior),
            value(&boundary)
        );
    }

    #[test]
    fn test_ivr_reference_points() {
        let xtypes = [XType::Float(-1., 2.), XType::Int(0, 4)];
        let points = |seed| {
            IntegratedVarianceReduction::reference_points(
                &xtypes,
                None,
                IVR_REFERENCE_POINTS,
                &mut Xoshiro256Plus::seed_from_u64(seed),
            )
        };
        let z = points(42);
        assert_eq!(z.dim(), (IVR_REFERENCE_POINTS, 2));
        assert_eq!(z, points(42));
        assert_ne!(z, points(43));
        for row in z.rows() {
            assert!((-1. ..=2.).contains(&row[0]), "{row}");
            assert!(
                row[1] == row[1].round() && (0. ..=4.).contains(&row[1]),
                "{row}"
            );
        }

        // design space: x1 included only when the enum x0 is at level 1, points corrected
        let xtypes = [XType::Enum(2), XType::Float(0., 1.)];
        let mut ds = DesignSpace::new(&xtypes);
        ds.decreed_var(1, 0, &[1.]).unwrap();
        let z = IntegratedVarianceReduction::reference_points(
            &xtypes,
            Some(&ds),
            IVR_REFERENCE_POINTS,
            &mut Xoshiro256Plus::seed_from_u64(42),
        );
        assert_eq!(z.ncols(), 3);
        assert_eq!(crate::utils::projected(&xtypes, Some(&ds), &z), z);
    }
}
