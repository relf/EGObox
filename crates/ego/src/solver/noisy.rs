//! Noisy function values: estimated by the surrogate models posterior means, the best point
//! being selected from these estimates.

use crate::EgorSolver;
use crate::find_best_result_index;
use crate::solver::surrogate_set::{DataClustering, SurrogateSet};
use crate::utils::is_feasible_at;
use crate::{EgorState, types::*};

use egobox_gp::ParamTuning;

use egobox_moe::MixtureGpSurrogate;
use log::debug;
use ndarray::{Array1, Array2, ArrayBase, Data, Ix2, s};
use serde::{Serialize, de::DeserializeOwned};

impl<SB, C> EgorSolver<SB, C>
where
    SB: SurrogateBuilder + Serialize + DeserializeOwned,
    C: CstrFn,
{
    /// Whether GP models a noise on function values, in which case values are estimated
    /// by surrogate models posterior means (mono-objective optimization only)
    pub(crate) fn has_noisy_values(&self) -> bool {
        self.config.n_obj() == 1 && self.config.gp.noise_ratio != ParamTuning::Fixed(0.)
    }

    /// Value of the incumbent (best point) used by infill criteria: the observed objective value
    /// or its estimate by the objective model posterior mean when values are noisy
    pub(crate) fn incumbent_value(
        &self,
        obj_model: &dyn MixtureGpSurrogate,
        x_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        y_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        best_index: usize,
    ) -> f64 {
        let observed = y_data[[best_index, 0]];
        if self.has_noisy_values() {
            obj_model
                .predict(&x_data.slice(s![best_index..best_index + 1, ..]))
                .map_or(observed, |mu| mu[0])
        } else {
            observed
        }
    }

    /// When values are noisy, estimate objective and constraints values at data points
    /// with the surrogate models posterior means, and select the best point from these
    /// estimates (see [`crate::SurrogateState::y_estimate`]).
    /// Expects persisted models to be trained on the whole data, otherwise estimates are dropped.
    pub(crate) fn refresh_estimates(&self, state: &mut EgorState<f64>) {
        state.surrogate.y_estimate = None;
        if !self.has_noisy_values() {
            return;
        }
        let Some((x_data, y_data, c_data)) = state.surrogate.data.as_ref() else {
            return;
        };
        // Failed points with imputed values are never candidates for the best
        let excluded = self
            .config
            .imputed_rows(x_data, state.surrogate.x_fail.as_ref());
        let Some(y_est) = Self::estimate_values(&state.surrogate.models, x_data, y_data, &excluded)
        else {
            return;
        };

        let best_index = Self::estimated_best_index(&y_est, y_data, c_data, &state.doe.cstr_tol);
        state.surrogate.best_index = Some(best_index);
        state.surrogate.y_estimate = Some(y_est);
    }

    /// Estimate objective and constraints values at data points with the posterior means
    /// of the surrogate `models`. Rows which are not candidates for the best (`excluded` rows,
    /// rows with non finite values) are NaN.
    /// Returns `None` when models are not trained on the whole data or a prediction fails.
    fn estimate_values(
        models: &[Box<dyn MixtureGpSurrogate>],
        x_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        y_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        excluded: &[usize],
    ) -> Option<Array2<f64>> {
        if models.len() != y_data.ncols()
            || models
                .iter()
                .any(|m| m.training_data().0.nrows() != x_data.nrows())
        {
            return None;
        }

        let mut y_est = Array2::zeros(y_data.dim());
        for (mut col, model) in y_est.columns_mut().into_iter().zip(models) {
            match model.predict(&x_data.view()) {
                Ok(mu) => col.assign(&mu),
                Err(err) => {
                    log::warn!("Cannot estimate function values: {err:?}");
                    return None;
                }
            }
        }
        for (i, (mut row, y)) in y_est.rows_mut().into_iter().zip(y_data.rows()).enumerate() {
            if excluded.contains(&i) || y.iter().any(|v| !v.is_finite()) {
                row.fill(f64::NAN);
            }
        }
        Some(y_est)
    }

    /// Train surrogate `models` on the whole data as done for a first iteration, then return
    /// the index of the best point and its feasibility from the models estimated values.
    /// Returns `None` when values cannot be estimated.
    pub(crate) fn train_and_estimate_best(
        &self,
        surrogates: &mut SurrogateSet,
        activity: &Array2<usize>,
        x_data: &Array2<f64>,
        y_data: &Array2<f64>,
        c_data: &Array2<f64>,
        cstr_tol: &Array1<f64>,
    ) -> Option<(usize, bool)> {
        if let Err(err) = self.refresh_models(
            surrogates,
            x_data,
            y_data,
            activity,
            DataClustering::Regenerate,
            0,
        ) {
            log::warn!("GP training failure ({err:?}), observed values used instead of estimates");
            return None;
        }
        let y_est = Self::estimate_values(&surrogates.models, x_data, y_data, &[])?;
        let best_index = Self::estimated_best_index(&y_est, y_data, c_data, cstr_tol);
        let feasibility =
            is_feasible_at(&y_est.row(best_index), &c_data.row(best_index), 1, cstr_tol);
        Some((best_index, feasibility))
    }

    /// Index of the best point from the estimated values `y_est` of the observed `y_data`
    fn estimated_best_index(
        y_est: &Array2<f64>,
        y_data: &Array2<f64>,
        c_data: &Array2<f64>,
        cstr_tol: &Array1<f64>,
    ) -> usize {
        let best_index = find_best_result_index(y_est, c_data, cstr_tol);
        debug!(
            "Estimated best fun(x[{best_index}])={} (observed {})",
            y_est.row(best_index),
            y_data.row(best_index)
        );
        best_index
    }
}
