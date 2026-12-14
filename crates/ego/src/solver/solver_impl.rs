use std::marker::PhantomData;

use crate::errors::{EgoError, Result};
use crate::moo::scalarization::compromise_index;
use crate::solver::egor_solver::{exit_on_training_failure, on_training_error};
use crate::solver::point_selection::SelectionInputs;
use crate::solver::surrogate_set::SurrogateSet;
use crate::utils::{find_best_result_index_from, is_feasible_at, usable_data};
use crate::{ActivityStrategy, FullActivity, find_best_result_index};
use crate::{EgorSolver, ValidEgorConfig};
use crate::{EgorState, types::*};
use egobox_moe::as_continuous_limits;

use basin::{CostFunction, Problem};

use crate::PendingUpdate;
use egobox_doe::{Lhs, LhsKind};
use egobox_gp::Cancellation;

use egobox_moe::MixtureGpSurrogate;
use log::{debug, info};
use ndarray::{Array1, Array2, ArrayBase, Axis, Data, Ix2, concatenate, s};
use ndarray_rand::rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;
use serde::{Serialize, de::DeserializeOwned};

impl<SB: SurrogateBuilder + Serialize + DeserializeOwned, C: CstrFn> EgorSolver<SB, C> {
    /// Constructor of the optimization of the function `f` with specified random generator
    /// to get reproducibility.
    ///
    /// The function `f` should return an objective but also constraint values if any.
    /// Design space is specified by a list of types for input variables `x` of `f` (see [`XType`]).
    pub fn new(config: ValidEgorConfig) -> Self {
        crate::utils::logging::init_logger(None);
        let xtypes = config.xtypes.clone();
        let mut surrogate_builder = SB::new_with_xtypes(&xtypes);
        // Surrogate training randomness (e.g. clustering) follows the optimizer seed
        if let Some(seed) = config.seed {
            surrogate_builder.set_rng(Xoshiro256Plus::seed_from_u64(seed));
        }
        EgorSolver {
            config,
            xlimits: as_continuous_limits(&xtypes),
            surrogate_builder,
            cancellation: Cancellation::default(),
            phantom: PhantomData,
        }
    }

    /// [`EgoError::Interrupted`] when the optimization is interrupted
    pub(crate) fn check_interrupted(&self) -> Result<()> {
        if self.cancellation.is_cancelled() {
            Err(EgoError::Interrupted)
        } else {
            Ok(())
        }
    }

    /// Given an evaluated doe (x, y) data, return the next promising x point
    /// where optimum may occurs regarding the infill criterium.
    /// This function inverse the control of the optimization and can used
    /// ask-and-tell interface to the EGO optimizer.
    pub fn suggest(
        &self,
        x_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        y_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> Result<Array2<f64>> {
        let (y_data_owned, cstr_tol) = self.service_data(y_data);
        let y_data = &y_data_owned;
        let mut rng = self.config.rng();
        let mut surrogates = SurrogateSet::new(self.config.n_surrogates());

        // TODO: Manage fonction constraints
        let fcstrs = Vec::<Cstr>::new();
        let fcstr_specs = None;
        // TODO: c_data has to be passed as argument or better computed using fcstrs(x_data)
        let c_data = Array2::zeros((x_data.nrows(), 0));
        // TODO: Coego not implemented
        let activity = FullActivity.generate_activity(x_data.ncols(), &mut rng);

        // With ParEGO, surrogates are trained on the scalarized view [s | cstrs] of the data
        // (see `global_step`). Weights change from one call to the next as the number of data
        // points grows.
        let n_obj = self.config.n_obj();
        let y_view;
        let y_data: &ArrayBase<_, Ix2> = if self.config.is_scalarized() {
            let weights =
                crate::moo::parego::shuffled_weights(n_obj, self.config.moo.n_divisions, &mut rng);
            let weights = &weights[x_data.nrows() % weights.len()];
            y_view =
                crate::moo::parego::scalarized_view(y_data, n_obj, weights, self.config.moo.rho);
            &y_view
        } else {
            y_data
        };

        // With noisy values, models are trained first to select the best point from their
        // estimates, then reused as is to select next points
        let estimated_best = if self.has_noisy_values() {
            self.train_and_estimate_best(
                &mut surrogates,
                &activity,
                &x_data.to_owned(),
                y_data,
                &c_data,
                &cstr_tol,
            )
        } else {
            None
        };
        let (best_index, feasibility) = estimated_best.unwrap_or_else(|| {
            let best_index = if self.config.is_per_objective() {
                compromise_index(y_data, &c_data, n_obj, &cstr_tol, &[]).unwrap_or(0)
            } else {
                find_best_result_index(y_data, &c_data, &cstr_tol)
            };
            let n_train_obj = if self.config.is_per_objective() {
                n_obj
            } else {
                1
            };
            let feasibility = is_feasible_at(
                &y_data.row(best_index),
                &c_data.row(best_index),
                n_train_obj,
                &cstr_tol,
            );
            (best_index, feasibility)
        });

        let inputs = SelectionInputs {
            init: estimated_best.is_none(), // models already trained otherwise
            iter: 0,
            recluster: false, // done anyway
            activity: &activity,
            x_data: x_data.view(),
            y_data: y_data.view(),
            c_data: c_data.view(),
            x_fail: None,
            cstr_tol: &cstr_tol,
            best_index,
            feasibility,
            fcstrs: &fcstrs,
            fcstr_specs,
            // no state kept: initial trust regions of TS candidates
            ts_regions: &[],
        };
        let candidates = self
            .select_candidates(&inputs, &mut surrogates, &mut rng)
            .map_err(EgoError::or_interrupted)?;
        // interrupted while optimizing the infill criterion
        self.check_interrupted()?;
        Ok(candidates.x)
    }

    /// Given an evaluated doe (x, y) data, return the index of the best evaluated point,
    /// as reported by the optimizer: the minimum wrt constraints, or the compromise point of
    /// the Pareto front with several objectives.
    /// When GP models a noise on function values (mono-objective), the best point is selected
    /// from the surrogate models posterior means, which requires training the models.
    pub fn best_index(
        &self,
        x_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        y_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> usize {
        let (y_data, cstr_tol) = self.service_data(y_data);
        let c_data = Array2::zeros((x_data.nrows(), 0));
        if self.config.n_obj() == 1 && self.has_noisy_values() {
            let mut rng = self.config.rng();
            let activity = FullActivity.generate_activity(x_data.ncols(), &mut rng);
            if let Some((best_index, _)) = self.train_and_estimate_best(
                &mut SurrogateSet::new(self.config.n_surrogates()),
                &activity,
                &x_data.to_owned(),
                &y_data,
                &c_data,
                &cstr_tol,
            ) {
                return best_index;
            }
        }
        self.observed_best_index(&y_data, &c_data, &cstr_tol)
    }

    /// Index of the best point from observed values: the minimum wrt constraints, or the
    /// compromise point of the Pareto front with several objectives
    pub(crate) fn observed_best_index(
        &self,
        y_data: &Array2<f64>,
        c_data: &Array2<f64>,
        cstr_tol: &Array1<f64>,
    ) -> usize {
        let n_obj = self.config.n_obj();
        if n_obj > 1 {
            compromise_index(y_data, c_data, n_obj, cstr_tol, &[]).unwrap_or(0)
        } else {
            find_best_result_index(y_data, c_data, cstr_tol)
        }
    }

    /// Data given to the ask-and-tell interface: output values with constraints transformed
    /// with `cstr_specs` if set, and internal constraints tolerances
    fn service_data(
        &self,
        y_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> (Array2<f64>, Array1<f64>) {
        let y_data = self.config.to_internal_outputs(y_data.to_owned());
        let cstr_tol = self.config.cstr_tol_padded(self.config.n_internal_cstr());
        (y_data, cstr_tol)
    }
}

impl<SB, C> EgorSolver<SB, C>
where
    SB: SurrogateBuilder + Serialize + DeserializeOwned,
    C: CstrFn,
{
    /// Data of the infill criterion optimization shared by global and local steps:
    /// incumbent value and best point, scalings of the infill criterion and of the constraints
    /// laid out as surrogate constraints, function constraints then probability of viability.
    /// Scalings are computed on a LHS sample seeded from `rng`, also returned to scale other
    /// criteria.
    pub(crate) fn infill_obj_data(
        &self,
        inputs: &SelectionInputs<impl CstrFn>,
        obj_model: &dyn MixtureGpSurrogate,
        cstr_models: &[Box<dyn MixtureGpSurrogate>],
        sigma_weight: f64,
        rng: &mut Xoshiro256Plus,
    ) -> (InfillObjData<f64>, Lhs<f64, Xoshiro256Plus>) {
        let (x_data, y_data) = (&inputs.x_data, &inputs.y_data);
        let fmin = self.incumbent_value(obj_model, x_data, y_data, inputs.best_index);
        let xbest = x_data.row(inputs.best_index).to_vec();

        let sub_rng = Xoshiro256Plus::seed_from_u64(rng.r#gen());
        let sampling = Lhs::new(&self.xlimits)
            .kind(LhsKind::Maximin)
            .with_rng(sub_rng);
        let n_fcstr = function_cstr_affine_mapping(inputs.fcstrs.len(), inputs.fcstr_specs)
            .expect("validated function-constraint specs")
            .len();
        let (scale_infill_obj, scale_cstr, scale_fcstr, scale_wb2) = self.compute_scaling(
            &sampling,
            obj_model,
            cstr_models,
            inputs.cstr_tol,
            n_fcstr,
            fmin,
            sigma_weight,
        );
        let scale_pov_cstr = Array1::ones((1,)); // PoV cstr is normalized
        let all_scale_cstr = concatenate![Axis(0), scale_cstr, scale_fcstr, scale_pov_cstr];

        let infill_data = InfillObjData {
            fmin,
            xbest,
            scale_infill_obj,
            scale_cstr: Some(all_scale_cstr),
            scale_wb2,
            feasibility: inputs.feasibility,
            sigma_weight,
        };
        (infill_data, sampling)
    }

    /// This function is the main EGO algorithm iteration:
    /// * Train surrogates
    /// * Find next promising location(s) of optimum
    /// * Update state: Evaluate true function, update doe and optimum
    pub(crate) fn global_step<
        O: CostFunction<Param = Array2<f64>, Output = Array2<f64>, Error = crate::EgoError>
            + Constraints<C>,
    >(
        &mut self,
        problem: &mut Problem<O>,
        state: EgorState<f64>,
    ) -> Result<EgorState<f64>> {
        let mut new_state = state.clone();
        let mut surrogates = SurrogateSet::take(&mut new_state)?;

        let mut rng = new_state
            .take_rng()
            .ok_or_else(|| EgoError::InternalError("EgorSolver: No rng!".to_string()))?;
        let (mut x_data, mut y_data, mut c_data) = new_state
            .take_data()
            .ok_or_else(|| EgoError::InternalError("EgorSolver: No data!".to_string()))?;

        // Computed once and reused both for the batch (virtual points) search below
        // and, further down, to incorporate the actually evaluated point(s) into
        // the persisted models (neither `new_state.doe.{added,prev_added}` nor
        // `new_state.get_iter()` change until after this whole retry loop).
        let recluster = self.needs_reclustering(new_state.doe.added, new_state.doe.prev_added);
        if recluster {
            info!("Reclustering surrogates...");
        }
        let init = new_state.get_iter() == 0;

        // Thompson Sampling trust regions: updated from the progress of their best points
        let n_ts_regions = self.config.ts_trust_regions();
        if n_ts_regions > 0 {
            let merits = super::thompson::merits(
                &y_data.view(),
                &c_data.view(),
                self.config.n_obj(),
                &state.doe.cstr_tol,
            );
            super::thompson::update_regions(
                &mut new_state.ts_regions,
                n_ts_regions,
                &super::thompson::unit_coordinates(&self.xlimits, &x_data.view()),
                &merits,
                self.config.batch_size(),
            );
        }
        let ts_regions = new_state.ts_regions.clone();

        let n_obj = self.config.n_obj();
        // Multi-objective (ParEGO): weight vectors tried in a random order, a distinct one at each try
        let parego_weights = if self.config.is_scalarized() {
            crate::moo::parego::shuffled_weights(n_obj, self.config.moo.n_divisions, &mut rng)
        } else {
            vec![]
        };
        let mut n_tries = 0;

        let accepted = loop {
            // Multi-objective (ParEGO): surrogates are trained on a view of the data where the
            // objectives are scalarized with the weights of the try. As their training targets
            // change, the surrogates are retrained (never incrementally updated).
            let (scalarized_y, train_best_index) = if self.config.is_scalarized() {
                let weights = &parego_weights[n_tries % parego_weights.len()];
                n_tries += 1;
                info!("ParEGO weights = {weights}");
                let view = crate::moo::parego::scalarized_view(
                    &y_data,
                    n_obj,
                    weights,
                    self.config.moo.rho,
                );
                let best = find_best_result_index(&view, &c_data, &state.doe.cstr_tol);
                surrogates.models.clear();
                (Some(view), best)
            } else {
                (None, state.surrogate.best_index.unwrap())
            };
            let y_train = scalarized_y.as_ref().unwrap_or(&y_data);

            let pb = problem.inner();
            let fcstrs = pb.constraints();
            let fcstr_specs = pb.constraint_specs();

            // Batch (q-points > 1) selection picks points i=1..batch-1 using
            // Kriging-believer virtual y-values (predicted, not evaluated), which
            // must never pollute the persisted models (only the actually
            // evaluated point(s) get incorporated into them, further below):
            // they are restored after the search.
            // With batch == 1 there is only ever i == 0 (no virtual point is ever
            // constructed), so it's safe -- and avoids a needless clone -- to
            // search with the persisted models directly.
            let persisted_models =
                (self.config.qei_config.batch > 1).then(|| surrogates.models.clone());

            let inputs = SelectionInputs {
                init,
                recluster,
                ts_regions: &ts_regions,
                ..SelectionInputs::from_state(
                    &state,
                    (x_data.view(), y_train.view(), c_data.view()),
                    train_best_index,
                    (fcstrs, fcstr_specs),
                )
            };
            let mut candidates = self.select_candidates(&inputs, &mut surrogates, &mut rng)?;
            // interrupted while selecting (models training, infill optimization):
            // no point to evaluate, the iteration is dropped
            self.check_interrupted()?;

            if let Some(models) = persisted_models {
                surrogates.models = models;
            }
            // Mixed-integer: points projected on discrete values, as the objective sees them,
            // so that already evaluated configurations are not evaluated again
            candidates.x = self.projected(&candidates.x);
            debug!("Try adding {}", candidates.x);
            let usable_indices = usable_data(&self.projected(&x_data), &candidates.x);

            new_state = new_state
                .clusterings(surrogates.clusterings.clone())
                .theta_inits(surrogates.theta_inits.clone())
                .data((x_data.clone(), y_data.clone(), c_data.clone()))
                .infill_value(candidates.infill_value)
                .rng(rng.clone());

            self.log_infill_value(new_state.get_infill_value());

            Self::log_rejections(&candidates.x, &usable_indices);
            if usable_indices.is_empty() {
                new_state.doe.no_point_added_retries -= 1;
                if new_state.doe.no_point_added_retries == 0 {
                    info!(
                        "Max number of retries ({}) without adding point",
                        self.config.max_point_addition_retries()
                    );
                    info!("Consider solver has converged");
                    return Ok(new_state.terminate_with(crate::TerminationReason::SolverConverged));
                }
            } else {
                // ok point added we can go on
                break candidates.select(&usable_indices);
            }
        };

        // Penalized values are used in case of failed evaluation
        let evaluation = self.evaluate_and_append(
            problem,
            &accepted.x,
            Some(&accepted.y_penalized),
            (&mut x_data, &mut y_data, &mut c_data),
        )?;
        // Current param and cost are those of the first evaluated point (internal layout)
        new_state = new_state
            .param(accepted.x.row(0).to_owned())
            .cost(evaluation.y.row(0).to_owned());
        let new_fails = self.new_failed_points(
            state.get_iter(),
            evaluation.x_fail,
            new_state.surrogate.x_fail.as_ref(),
        );
        new_state = self.record_evaluation(
            &state,
            new_state,
            new_fails,
            (evaluation.add_count, evaluation.valid_count),
            (&x_data, &y_data, &c_data),
        );
        new_state.doe.no_point_added_retries = self.config.max_point_addition_retries();
        new_state = new_state.data((x_data.clone(), y_data.clone(), c_data.clone()));
        if self.hypervolume_converged(state.get_iter(), &new_state, (&x_data, &y_data, &c_data)) {
            new_state = new_state.terminate_with(crate::TerminationReason::SolverConverged);
        }
        // With ParEGO, surrogates are retrained on the next scalarized view at next iteration
        if !self.config.is_scalarized() {
            // Incorporate the actually evaluated point(s) into the persisted
            // models (never the virtual/Kriging-believer values used only for
            // the batch search above, see `persisted_models`): see
            // `must_optimize_theta` for the full-retrain-vs-fast-path decision.
            new_state = self.update_after_evaluation(
                &mut surrogates,
                (&x_data, &y_data),
                &state.coego.activity,
                init || recluster,
                self.point_index(state.get_iter()),
                new_state,
            );
        }
        Ok(surrogates.put(new_state))
    }

    /// Update the persisted models with the evaluated points (see [`Self::refresh_models`])
    /// and return the state of the iteration.
    ///
    /// When interrupted, the evaluated points are kept: the previous models are restored and
    /// the update is pending (done first at the next iteration, see [`PendingUpdate`]), so
    /// that the optimization goes on exactly as if not interrupted. With noisy values the
    /// update is not interrupted, as the best point of the iteration is estimated from the
    /// updated models.
    pub(crate) fn update_after_evaluation(
        &self,
        surrogates: &mut SurrogateSet,
        (x_data, y_data): (&Array2<f64>, &Array2<f64>),
        activity: &Array2<usize>,
        regenerate_clustering: bool,
        point_index: usize,
        mut new_state: EgorState<f64>,
    ) -> EgorState<f64> {
        let uninterruptible;
        let solver = if self.has_noisy_values() {
            uninterruptible = EgorSolver {
                cancellation: Cancellation::default(),
                ..self.clone()
            };
            &uninterruptible
        } else {
            self
        };
        let previous = (
            surrogates.clusterings.clone(),
            surrogates.theta_inits.clone(),
            surrogates.models.clone(),
        );
        match solver.refresh_models(
            surrogates,
            x_data,
            y_data,
            activity,
            regenerate_clustering.into(),
            point_index,
        ) {
            Ok(()) => new_state,
            Err(err) if err.is_interruption() => {
                info!(
                    "Interrupted while updating the models: update deferred to the next iteration"
                );
                (
                    surrogates.clusterings,
                    surrogates.theta_inits,
                    surrogates.models,
                ) = previous;
                new_state.surrogate.pending_update = Some(PendingUpdate {
                    regenerate_clustering,
                    point_index,
                    activity: activity.clone(),
                });
                new_state
            }
            Err(err) => exit_on_training_failure(err, new_state),
        }
    }

    /// Do the models update interrupted at the previous iteration, if any (see
    /// [`PendingUpdate`]). Interrupted again, the update stays pending and the iteration is
    /// dropped ([`EgoError::Interrupted`]).
    pub(crate) fn apply_pending_update(&self, mut state: EgorState<f64>) -> Result<EgorState<f64>> {
        let Some(pending) = state.surrogate.pending_update.take() else {
            return Ok(state);
        };
        let (x_data, y_data, _) = state
            .surrogate
            .data
            .clone()
            .ok_or_else(|| EgoError::InternalError("EgorSolver: No data!".to_string()))?;
        info!("Update the models interrupted at the previous iteration...");
        let mut surrogates = SurrogateSet::take(&mut state)?;
        match self.refresh_models(
            &mut surrogates,
            &x_data,
            &y_data,
            &pending.activity,
            pending.regenerate_clustering.into(),
            pending.point_index,
        ) {
            Ok(()) => Ok(surrogates.put(state)),
            Err(err) => on_training_error(err, surrogates.put(state)),
        }
    }

    /// Log accepted (`usable_indices`) and rejected points among selected ones `x_dat`
    fn log_rejections(x_dat: &Array2<f64>, usable_indices: &[usize]) {
        let rejected_count = x_dat.nrows() - usable_indices.len();
        for i in 0..x_dat.nrows() {
            let msg = format!(
                "  {} {}",
                if usable_indices.contains(&i) {
                    "A"
                } else {
                    "R"
                },
                x_dat.row(i)
            );
            if usable_indices.contains(&i) {
                debug!("{msg}");
            } else {
                info!("{msg}")
            }
        }
        if rejected_count > 0 {
            info!(
                "Reject {}/{} point{} too close to previous ones",
                rejected_count,
                x_dat.nrows(),
                if rejected_count > 1 { "s" } else { "" }
            );
        }
    }

    /// Failed points to store given failed points among evaluated ones `x_fail_points`.
    /// In first iteration with imputation, failed points of the initial DOE `x_fail_doe`,
    /// evaluated again with the selected points, are already stored: only new ones are kept.
    fn new_failed_points(
        &self,
        iter: u64,
        x_fail_points: Option<Array2<f64>>,
        x_fail_doe: Option<&Array2<f64>>,
    ) -> Option<Array2<f64>> {
        match (x_fail_points, x_fail_doe) {
            (Some(xfail), Some(xfail_doe))
                if iter == 0 && self.config.failsafe_strategy == FailsafeStrategy::Imputation =>
            {
                info!("Initial DOE had {} failed point(s)", xfail_doe.nrows());
                info!("Total failed points after eval: {}", xfail.nrows());
                info!("{} new failed point(s)", xfail.nrows() - xfail_doe.nrows());
                Some(xfail.slice(s![xfail_doe.nrows().., ..]).to_owned())
            }
            (x_fail_points, _) => x_fail_points,
        }
    }

    /// Log the infill criterion value found by this solver: the multi-objective
    /// criterion (scaled by its max over a sample) when there is one surrogate per
    /// objective, the mono-objective infill criterion otherwise
    pub(crate) fn log_infill_value(&self, value: f64) {
        let moo_name = if self.config.is_per_objective() {
            self.config.moo_strategy().criterion_name()
        } else {
            None
        };
        info!(
            "{} criterion {} max found{} = {value}",
            if self.config.cstr_infill {
                "Constrained infill"
            } else {
                "Infill"
            },
            moo_name.unwrap_or_else(|| self.config.infill_criterion.name()),
            if moo_name.is_some() { " (scaled)" } else { "" },
        );
    }

    /// Record in `new_state` the points evaluated by an iteration which started from
    /// `state`, given the evaluated points data `(x_data, y_data, c_data)`: the new failed
    /// points `new_fails`, the number of added points `add_count`, the index of the best
    /// point (the previous one or one of the last `valid_count` points of the data) and
    /// whether a feasible point is found.
    pub(crate) fn record_evaluation(
        &self,
        state: &EgorState<f64>,
        new_state: EgorState<f64>,
        new_fails: Option<Array2<f64>>,
        (add_count, valid_count): (usize, usize),
        (x_data, y_data, c_data): (&Array2<f64>, &Array2<f64>, &Array2<f64>),
    ) -> EgorState<f64> {
        let new_state = new_state
            .store_failed_points(new_fails)
            .count_added_points(add_count);
        info!(
            "+{} point(s), total: {} points",
            add_count, new_state.doe.added
        );
        let best_index = self.updated_best_index(
            &new_state,
            state.surrogate.best_index.unwrap(),
            (x_data, y_data, c_data),
            valid_count,
        );
        let mut new_state = new_state.best_index(best_index);
        new_state.feasibility = state.feasibility
            || is_feasible_at(
                &y_data.row(best_index),
                &c_data.row(best_index),
                self.config.n_obj(),
                &new_state.doe.cstr_tol,
            );
        new_state
    }

    /// Index of the best point once the last `n_valid` evaluated points are appended to the
    /// data, `prev_best` being the index of the best point before.
    fn updated_best_index(
        &self,
        new_state: &EgorState<f64>,
        prev_best: usize,
        (x_data, y_data, c_data): (&Array2<f64>, &Array2<f64>, &Array2<f64>),
        n_valid: usize,
    ) -> usize {
        let n_obj = self.config.n_obj();
        if n_obj > 1 {
            // Compromise point of the Pareto front (recomputed as normalization changes)
            // failed points with imputed values are never the compromise point
            let excluded = self
                .config
                .imputed_rows(x_data, new_state.surrogate.x_fail.as_ref());
            compromise_index(y_data, c_data, n_obj, &new_state.doe.cstr_tol, &excluded)
                .unwrap_or(prev_best)
        } else {
            // Only actually evaluated points (appended last) are candidates for the best,
            // failed points with imputed values are not.
            find_best_result_index_from(
                prev_best,
                y_data.nrows() - n_valid,
                y_data,
                c_data,
                &new_state.doe.cstr_tol,
            )
        }
    }

    /// Multi-objective optional stop on hypervolume progress over the last iterations
    fn hypervolume_converged(
        &self,
        iter: u64,
        new_state: &EgorState<f64>,
        (x_data, y_data, c_data): (&Array2<f64>, &Array2<f64>, &Array2<f64>),
    ) -> bool {
        let n_obj = self.config.n_obj();
        if n_obj > 1
            && let Some((tol, n_iters)) = self.config.moo.hv_stop
            && iter as usize + 1 >= n_iters
        {
            // Each iteration adds at most `batch` points: when points are rejected or fail,
            // this window covers more iterations, which only delays the stop
            // (iteration boundaries are not kept in the state)
            let n_prev_rows = y_data
                .nrows()
                .saturating_sub(n_iters * self.config.batch_size())
                .max(1);
            let (hv_prev, hv_now) = crate::moo::hypervolume::hypervolume_progress(
                y_data,
                c_data,
                n_obj,
                &new_state.doe.cstr_tol,
                n_prev_rows,
                &self
                    .config
                    .imputed_rows(x_data, new_state.surrogate.x_fail.as_ref()),
            );
            info!("Hypervolume over the last {n_iters} iteration(s): {hv_prev} -> {hv_now}");
            if hv_now > 0. && hv_now - hv_prev <= tol * hv_now {
                info!("Hypervolume improvement below {tol}: consider solver has converged");
                return true;
            }
        }
        false
    }

    /// Global index of the first point of iteration `iter` (`iter * batch`)
    pub(crate) fn point_index(&self, iter: u64) -> usize {
        iter as usize * self.config.batch_size()
    }
}
