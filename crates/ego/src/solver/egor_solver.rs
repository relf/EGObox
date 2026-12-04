//! Egor implementation of the EGO algorithm as a [basin] solver.
//!
//! The [`EgorSolver`] is run by the basin executor wrapped in the [`crate::Egor`]
//! optimizer which provides hot start checkpointing, interruption and
//! observation (history saving) features. Use [`crate::EgorBuilder`] to build it:
//!
//! ```no_run
//! use ndarray::{array, Array2, ArrayView2, Zip};
//! use egobox_ego::EgorBuilder;
//! use argmin_testfunctions::rosenbrock;
//!
//! // Rosenbrock test function: minimum y_opt = 0 at x_opt = (1, 1)
//! fn rosenb(x: &ArrayView2<f64>) -> Array2<f64> {
//!     let mut y: Array2<f64> = Array2::zeros((x.nrows(), 1));
//!     Zip::from(y.rows_mut())
//!         .and(x.rows())
//!         .par_for_each(|mut yi, xi| yi.assign(&array![rosenbrock(&xi.to_vec())]));
//!     y
//! }
//! let res = EgorBuilder::optimize(rosenb)
//!             .configure(|config| config.seed(42).max_iters(20))
//!             .min_within(&array![[-2., 2.], [-2., 2.]])
//!             .expect("optimizer configured")
//!             .run()
//!             .expect("Rosenbrock minimization");
//! println!("Rosenbrock min result = {:?}", res.state);
//! ```
//!
//! Constraints are expected to be evaluated with the objective function
//! meaning that the function passed to the optimizer has to return
//! a vector consisting of [obj, cstr_1, ..., cstr_n] (or [obj_1, ..., obj_n_obj, cstr_1, ...]
//! with several objectives, see `EgorConfig::n_obj`) and the cstr values
//! are intended to be negative at the end of the optimization.
//! Constraint number should be declared with `n_cstr` setter.
//! A tolerance can be adjust with `cstr_tol` setter for relaxing constraint violation
//! if specified cstr values should be < `cstr_tol` (instead of < 0)
//!
//! ```no_run
//! use ndarray::{array, Array2, ArrayView1, ArrayView2, Zip};
//! use egobox_doe::{Lhs, SamplingMethod};
//! use egobox_ego::{EgorBuilder, InfillStrategy, InfillOptimizer};
//!
//! // Function G24: 1 global optimum y_opt = -5.5080 at x_opt =(2.3295, 3.1785)
//! fn g24(x: &ArrayView1<f64>) -> f64 {
//!    -x[0] - x[1]
//! }
//!
//! // Constraints < 0
//! fn g24_c1(x: &ArrayView1<f64>) -> f64 {
//!     -2.0 * x[0].powf(4.0) + 8.0 * x[0].powf(3.0) - 8.0 * x[0].powf(2.0) + x[1] - 2.0
//! }
//!
//! fn g24_c2(x: &ArrayView1<f64>) -> f64 {
//!     -4.0 * x[0].powf(4.0) + 32.0 * x[0].powf(3.0)
//!     - 88.0 * x[0].powf(2.0) + 96.0 * x[0] + x[1]
//!     - 36.0
//! }
//!
//! // Gouped function : objective + constraints
//! fn f_g24(x: &ArrayView2<f64>) -> Array2<f64> {
//!     let mut y = Array2::zeros((x.nrows(), 3));
//!     Zip::from(y.rows_mut())
//!         .and(x.rows())
//!         .for_each(|mut yi, xi| {
//!             yi.assign(&array![g24(&xi), g24_c1(&xi), g24_c2(&xi)]);
//!         });
//!     y
//! }
//!
//! let xlimits = array![[0., 3.], [0., 4.]];
//! let doe = Lhs::new(&xlimits).sample(10);
//!
//! let res = EgorBuilder::optimize(f_g24)
//!             .configure(|config| {
//!                 config
//!                     .n_cstr(2)
//!                     .infill_strategy(InfillStrategy::EI)
//!                     .infill_optimizer(InfillOptimizer::Cobyla)
//!                     .doe(&doe)
//!                     .seed(42)
//!                     .target(-5.5080)
//!                     .max_iters(40)
//!             })
//!             .min_within(&xlimits)
//!             .expect("optimizer configured")
//!             .run()
//!             .expect("g24 minimized");
//! println!("G24 min result = {:?}", res.state);
//! ```
//!
//! Alternatively, [`crate::EgorServiceBuilder`] provides an ask-and-tell interface
//! when the optimization loop has to be controlled externally.
//!
use crate::outputs::{DOE_FILE, DOE_INITIAL_FILE};
use crate::solver::iteration_strategy::IterationMode;
use crate::solver::surrogate_set::{DataClustering, SurrogateSet};
use crate::solver::trego::{LocalSearch, local_training_rows};
use crate::utils::{
    EGOR_USE_GP_VAR_PORTFOLIO, EGOR_USE_STATE_RECORDING, filter_nans, is_feasible_at,
};
use crate::{EgoError, EgorState, ValidEgorConfig};

use crate::types::*;

use egobox_doe::{Lhs, SamplingMethod};
use egobox_gp::Cancellation;
use egobox_moe::{HierarchicalSampling, MixintSampling};
use log::{debug, info};
use ndarray::{Array1, Array2, ArrayBase, Axis, Data, Ix2, Zip, concatenate, s};
use ndarray_npy::read_npy;
use rand_xoshiro::Xoshiro256Plus;

use crate::{TerminationReason, errors::Result};
use basin::{CostFunction, Problem};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::marker::PhantomData;
use std::time::Instant;

/// Default tolerance value for constraints to be satisfied (ie cstr < tol)
pub const DEFAULT_CSTR_TOL: f64 = 1e-4;
/// Termination reason when the objective function returns an error.
pub const OBJECTIVE_FUNCTION_ERROR: &str = "Objective function error";
/// Termination reason when a surrogate model cannot be trained (e.g. numerically singular
/// GP correlation matrix once infill points pile up next to the found optimum).
pub const GP_TRAINING_ERROR: &str = "GP training error";

/// EGO solver implementing the `basin::Solver` trait used by [`crate::Egor`]
/// to benefit from basin executor features (checkpointing, observers, interruption).
#[derive(Clone, Serialize, Deserialize)]
pub struct EgorSolver<SB: SurrogateBuilder, C: CstrFn = Cstr> {
    pub(crate) config: ValidEgorConfig,
    /// Matrix (nx, 2) of [lower bound, upper bound] of the nx components of x
    /// Note: used for continuous variables handling, the optimizer base.
    pub(crate) xlimits: Array2<f64>,
    /// An optional surrogate builder used to model objective and constraint
    /// functions, otherwise [mixture of expert](egobox_moe) is used
    /// Note: if specified takes precedence over individual settings
    pub(crate) surrogate_builder: SB,
    /// Request to stop long computations early (run-time hook set by the executor, not saved
    /// in checkpoints), see [`Egor::interrupt_check`](crate::Egor::interrupt_check)
    #[serde(skip)]
    pub(crate) cancellation: Cancellation,
    /// Phantom data for constraint function type
    pub phantom: PhantomData<C>,
}

/// Build `xtypes` from simple float bounds of `x` input components when x belongs to R^n.
/// xlimits are bounds of the x components expressed a matrix (dim, 2) where dim is the dimension of x
/// the ith row is the bounds interval [lower, upper] of the ith comonent of `x`.  
pub fn to_xtypes(xlimits: &ArrayBase<impl Data<Elem = f64>, Ix2>) -> Vec<XType> {
    let mut xtypes: Vec<XType> = vec![];
    Zip::from(xlimits.rows()).for_each(|limits| xtypes.push(XType::Float(limits[0], limits[1])));
    xtypes
}

/// Terminate `state` after a GP training failure: typically, once the optimum is found,
/// infill points accumulate next to it until the GP correlation matrix is singular
pub(crate) fn exit_on_training_failure(err: EgoError, state: EgorState<f64>) -> EgorState<f64> {
    log::warn!("GP training failure ({err:?}): optimization stopped with the best point found");
    state.terminate_with(TerminationReason::SolverExit(GP_TRAINING_ERROR.to_string()))
}

/// Outcome of a models training error before any new point is evaluated: the iteration is
/// dropped when interrupted, otherwise the optimization terminates with `state`
pub(crate) fn on_training_error(err: EgoError, state: EgorState<f64>) -> Result<EgorState<f64>> {
    match err.or_interrupted() {
        EgoError::Interrupted => Err(EgoError::Interrupted),
        err => Ok(exit_on_training_failure(err, state)),
    }
}

/// Terminate with the `fallback` state when the objective function failed
fn exit_on_objective_error(
    result: Result<EgorState<f64>>,
    fallback: EgorState<f64>,
) -> Result<EgorState<f64>> {
    match result {
        Err(EgoError::ObjectiveFunctionError(_)) => Ok(fallback.terminate_with(
            TerminationReason::SolverExit(OBJECTIVE_FUNCTION_ERROR.to_string()),
        )),
        result => result,
    }
}

/// Split evaluated points `(x, y, c)` into valid points and failed points (NaN values).
/// Fails when all points failed.
#[allow(clippy::type_complexity)]
fn split_failed_points(
    x_data: Array2<f64>,
    y_data: Array2<f64>,
    c_data: Array2<f64>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>, Array2<f64>)> {
    let (valid_idx, invalid_idx) = filter_nans(&y_data);
    if valid_idx.is_empty() {
        return Err(EgoError::ObjectiveFunctionError(format!(
            "Objective evaluation failed (NaN) at all {} initial DOE points",
            invalid_idx.len()
        )));
    }
    let x_fail = x_data.select(Axis(0), &invalid_idx).clone();
    let x_data = x_data.select(Axis(0), &valid_idx);
    let y_data = y_data.select(Axis(0), &valid_idx);
    let c_data = c_data.select(Axis(0), &valid_idx);
    if !invalid_idx.is_empty() {
        log::warn!(
            "{} failed points out of {} points in initial DOE ",
            x_fail.nrows(),
            x_data.nrows() + x_fail.nrows()
        );
    }
    Ok((x_data, y_data, c_data, x_fail))
}

impl<SB, C> EgorSolver<SB, C>
where
    C: CstrFn,
    SB: SurrogateBuilder + Serialize + DeserializeOwned,
{
    /// Initialize the optimization: evaluate the initial DOE and set up the state
    pub(crate) fn init_state<
        O: CostFunction<Param = Array2<f64>, Output = Array2<f64>, Error = EgoError> + Constraints<C>,
    >(
        &mut self,
        problem: &mut Problem<O>,
        state: EgorState<f64>,
    ) -> Result<EgorState<f64>> {
        let mut rng = self.config.rng();

        let warm_start_doe = self.load_warm_start_doe()?;
        let (x_data, y_data) = self.initial_doe(problem, warm_start_doe.as_ref(), &rng)?;
        let doe = concatenate![Axis(1), x_data, y_data];
        self.save_initial_doe(&doe)?;

        let n_int_cstr = self.config.n_internal_cstr();
        let clusterings = vec![None; self.config.n_surrogates()];
        let theta_inits = vec![None; self.config.n_surrogates()];

        let c_data = self.evaluate_problem_fcstrs(problem, &x_data);

        let activity = self
            .config
            .activity_strategy
            .generate_activity(self.xlimits.nrows(), &mut rng);
        debug!("Component activity = {activity:?}");

        let (x_data, y_data, c_data, x_fail) = split_failed_points(x_data, y_data, c_data)?;
        let n_valid = x_data.nrows();
        let mut initial_state = state
            .data((x_data.clone(), y_data.clone(), c_data.clone()))
            .x_fail(x_fail)
            .count_added_points(n_valid)
            .clusterings(clusterings)
            .theta_inits(theta_inits)
            .rng(rng);

        initial_state.doe.doe_size = doe.nrows();
        initial_state.max_iters = self.config.max_iters as u64;
        initial_state.doe.no_point_added_retries = self.config.max_point_addition_retries();
        initial_state.doe.cstr_tol = self.internal_cstr_tol(n_int_cstr + c_data.ncols())?;
        initial_state.target_cost = self.config.target;

        let best_index = self.observed_best_index(&y_data, &c_data, &initial_state.doe.cstr_tol);
        initial_state.surrogate.best_index = Some(best_index);
        initial_state.surrogate.prev_best_index = initial_state.surrogate.best_index;
        initial_state.last_best_iter = 0;
        // A feasible point may already be in the initial DOE
        initial_state.feasibility = is_feasible_at(
            &y_data.row(best_index),
            &c_data.row(best_index),
            self.config.n_obj(),
            &initial_state.doe.cstr_tol,
        );

        // Initialize iteration strategy state (e.g., TREGO sigma)
        self.config
            .iteration_strategy
            .init_state(&mut initial_state, &self.xlimits);

        initial_state.coego.activity = activity;
        debug!("Initial State = {initial_state:?}");
        info!(
            "{} setting: {}",
            EGOR_USE_GP_VAR_PORTFOLIO, self.config.runtime_flags.use_gp_var_portfolio
        );
        info!(
            "{} setting: {}",
            EGOR_USE_STATE_RECORDING, self.config.runtime_flags.use_state_recording
        );

        info!(
            "********* Initialization: Best fun(x[{}])={} at x={}",
            best_index,
            y_data.row(best_index),
            x_data.row(best_index)
        );

        Ok(initial_state)
    }

    /// DOE saved in the output directory by a previous run, when warm start is enabled:
    /// the DOE of its last iteration if any, its initial DOE otherwise
    fn load_warm_start_doe(&self) -> Result<Option<Array2<f64>>> {
        if self.config.warm_start
            && let Some(path) = self.config.outdir.as_ref()
        {
            let filepath = std::path::Path::new(&path).join(DOE_FILE);
            if filepath.is_file() {
                info!("Reading DOE from {filepath:?}");
                Ok(Some(read_npy(filepath)?))
            } else if std::path::Path::new(&path).join(DOE_INITIAL_FILE).is_file() {
                let filepath = std::path::Path::new(&path).join(DOE_INITIAL_FILE);
                info!("Reading DOE from {filepath:?}");
                Ok(Some(read_npy(filepath)?))
            } else {
                Ok(None)
            }
        } else {
            Ok(None)
        }
    }

    /// Initial DOE `(x, y)`, with `y` in internal layout: from the warm start DOE if any,
    /// otherwise from the configured DOE (evaluated when only x is given) or from a LHS
    fn initial_doe<
        O: CostFunction<Param = Array2<f64>, Output = Array2<f64>, Error = EgoError> + Constraints<C>,
    >(
        &self,
        problem: &mut Problem<O>,
        warm_start_doe: Option<&Array2<f64>>,
        rng: &Xoshiro256Plus,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let doe = warm_start_doe.or(self.config.doe.as_ref());

        let (y_data, x_data) = if let Some(doe) = doe {
            if doe.ncols() == self.xlimits.nrows() {
                // only x are specified
                info!("Compute initial DOE on specified {} points", doe.nrows());
                // Hierarchical design space: given points are corrected
                let x = if self.config.design_space.is_some() {
                    self.projected(doe)
                } else {
                    doe.to_owned()
                };
                (self.evaluate_obj(problem, &x)?, x)
            } else {
                // split doe in x and y
                info!("Use specified DOE {} samples", doe.nrows());
                let nx = self.xlimits.nrows();
                // Warm-start DOE is either [x, y] or [x, y, c] with y in internal layout
                // (objectives + internal constraints): saved function constraint values c
                // are dropped as they are re-evaluated below
                let ny_end = if warm_start_doe.is_some() {
                    nx + self.config.ny_internal()
                } else {
                    doe.ncols()
                };
                if ny_end > doe.ncols() {
                    return Err(EgoError::InvalidConfigError(format!(
                        "Warm-start DOE has {} columns, expected at least {} (x, objective and internal constraints)",
                        doe.ncols(),
                        ny_end
                    )));
                }
                let x = doe.slice(s![.., ..nx]);
                // Hierarchical design space: given points are corrected, so that
                // points differing only in excluded variables are seen as the same
                let x = if self.config.design_space.is_some() {
                    self.projected(&x)
                } else {
                    x.to_owned()
                };
                (doe.slice(s![.., nx..ny_end]).to_owned(), x)
            }
        } else {
            let n_doe = if self.config.n_doe == 0 {
                (self.xlimits.nrows() + 1).max(5)
            } else {
                self.config.n_doe
            };
            info!("Compute initial LHS with {n_doe} points");
            let lhs = Lhs::new(&self.xlimits).with_rng(rng.clone());
            let x = if let Some(ds) = &self.config.design_space {
                // points spread over the valid configurations
                let mut configurations_rng = rng.clone();
                configurations_rng.jump();
                HierarchicalSampling::new(lhs, ds.clone())
                    .with_rng(configurations_rng)
                    .sample(n_doe)
            } else if self.config.discrete() {
                // each discrete level has the same probability to be sampled
                MixintSampling::new(lhs, self.config.xtypes.clone()).sample(n_doe)
            } else {
                lhs.sample(n_doe)
            };
            (self.evaluate_obj(problem, &x)?, x)
        };
        // Warm-start DOE constraint columns are already in canonical form.
        // otherwise transform constraints to canonical form (ie. cstr < 0)
        let y_data = if warm_start_doe.is_none() {
            self.config.to_internal_outputs(y_data)
        } else {
            y_data
        };
        Ok((x_data, y_data))
    }

    /// Save the initial `doe` `[x, y]` in the output directory, if any
    fn save_initial_doe(&self, doe: &Array2<f64>) -> Result<()> {
        if let Some(path) = self.config.outdir.as_ref() {
            std::fs::create_dir_all(path)?;
            let filepath = std::path::Path::new(path).join(DOE_INITIAL_FILE);
            info!("Save initial doe shape {:?} in {:?}", doe.shape(), filepath);
            crate::outputs::save_npy(filepath, doe)?;
        }
        Ok(())
    }

    /// Tolerances of the `n_cstr` internal constraints (surrogated then function constraints):
    /// the configured ones padded with default tolerance
    fn internal_cstr_tol(&self, n_cstr: usize) -> Result<Array1<f64>> {
        if let Some(cstr_tol) = self.config.cstr_tol.as_ref()
            && cstr_tol.len() > n_cstr
        {
            return Err(EgoError::InvalidConfigError(format!(
                "cstr_tol length ({}) is larger than total internal constraint count ({})",
                cstr_tol.len(),
                n_cstr
            )));
        }
        Ok(self.config.cstr_tol_padded(n_cstr))
    }

    /// Run one iteration of the EGO algorithm
    pub(crate) fn next_state<
        O: CostFunction<Param = Array2<f64>, Output = Array2<f64>, Error = EgoError> + Constraints<C>,
    >(
        &mut self,
        problem: &mut Problem<O>,
        state: EgorState<f64>,
    ) -> Result<EgorState<f64>> {
        debug!(
            "********* Start iteration {}/{}",
            state.get_iter() + 1,
            state.get_max_iters()
        );
        let now = Instant::now();

        // Models update interrupted at the previous iteration, done first
        let mut state = self.apply_pending_update(state)?;
        if state.terminated() {
            return Ok(state);
        }
        // Use iteration strategy to determine global vs local step
        let mode = self
            .config
            .iteration_strategy
            .prepare(&mut state, &self.xlimits);
        let mut new_state = match mode {
            IterationMode::Global => self.ego_iteration(problem, state)?,
            IterationMode::Local { .. } if self.config.n_obj() > 1 => {
                return Err(EgoError::InvalidConfigError(format!(
                    "{} local steps are not supported with several objectives",
                    self.config.iteration_strategy.name()
                )));
            }
            IterationMode::Local {
                max_dist,
                min_acceptance_distance,
            } => self.local_iteration(problem, state, max_dist, min_acceptance_distance)?,
        };
        // With noisy values, the best point is selected from estimated values
        self.refresh_estimates(&mut new_state);
        let (x_data, y_data, _c_data) = new_state.surrogate.data.clone().unwrap();

        // Post-iteration hook
        self.config.iteration_strategy.finalize(&mut new_state);

        // Update cooperative activity for next iteration
        let new_state = {
            let nx = self.xlimits.nrows();
            let mut rng = new_state.take_rng().unwrap();
            let activity = self
                .config
                .activity_strategy
                .generate_activity(nx, &mut rng);
            debug!("Component activity = {activity:?}");
            new_state.rng(rng).activity(activity)
        };

        info!(
            "********* End iteration {}/{} in {:.3}s: Best fun(x[{}])={} at x={}",
            new_state.get_iter() + 1,
            new_state.get_max_iters(),
            now.elapsed().as_secs_f64(),
            new_state.surrogate.best_index.unwrap(),
            y_data.row(new_state.surrogate.best_index.unwrap()),
            x_data.row(new_state.surrogate.best_index.unwrap())
        );
        debug!("Current Cost {:?}", new_state.get_cost());
        debug!("Best cost {:?}", new_state.get_best_cost());
        debug!("Best index {:?}", new_state.surrogate.best_index);
        debug!("Data {:?}", new_state.surrogate.data.as_ref().unwrap());

        Ok(new_state)
    }

    /// Iteration of EGO algorithm
    fn ego_iteration<
        O: CostFunction<Param = Array2<f64>, Output = Array2<f64>, Error = EgoError> + Constraints<C>,
    >(
        &mut self,
        problem: &mut Problem<O>,
        state: EgorState<f64>,
    ) -> Result<EgorState<f64>> {
        match self.global_step(problem, state.clone()) {
            // interrupted before evaluating any new point: the iteration is dropped
            Err(err) if err.is_interruption() => Err(EgoError::Interrupted),
            Err(EgoError::NoMorePointToAddError(state)) => {
                Ok(state.terminate_with(TerminationReason::SolverConverged))
            }
            // models trained before evaluating any new point
            Err(err @ EgoError::MoeError(_)) => Ok(exit_on_training_failure(err, state)),
            result => exit_on_objective_error(result, state),
        }
    }

    /// Iteration of TREGO/local algorithm using trust region bounds.
    ///
    /// Performs a local search within the trust region defined by `max_dist`
    /// around the current best point. Uses `min_acceptance_distance` to
    /// decide whether a candidate point is sufficiently far from the best.
    fn local_iteration<
        O: CostFunction<Param = Array2<f64>, Output = Array2<f64>, Error = EgoError> + Constraints<C>,
    >(
        &mut self,
        problem: &mut Problem<O>,
        state: EgorState<f64>,
        max_dist: f64,
        min_acceptance_distance: f64,
    ) -> Result<EgorState<f64>> {
        // Local step
        let mut local_state = state;
        // Persisted models are usually up to date (or lag by the point added
        // by a previous local step), hence reused as-is or incrementally updated.
        let mut surrogates = SurrogateSet::take(&mut local_state)?;
        {
            let (x_data, y_data, _) = local_state
                .surrogate
                .data
                .as_ref()
                .ok_or_else(|| EgoError::InternalError("EgorSolver: No data!".to_string()))?;
            if let Err(err) = self.refresh_models(
                &mut surrogates,
                x_data,
                y_data,
                &local_state.coego.activity,
                DataClustering::Fixed,
                self.point_index(local_state.get_iter()),
            ) {
                return on_training_error(err, surrogates.put(local_state));
            }
        }
        // Models are moved along the local step, kept out of the state meanwhile
        let models = std::mem::take(&mut surrogates.models);
        let mut local_state = surrogates.put(local_state);

        // Optional local objective model trained around the best point
        let local_step = self.config.iteration_strategy.local_step_config();
        let local_obj_model = local_step.local_gp_min_points.and_then(|n_min| {
            let (x_data, y_data, _) = local_state.surrogate.data.as_ref()?;
            let xbest = x_data.row(local_state.surrogate.best_index?);
            let rows = local_training_rows(x_data, &xbest, max_dist, n_min);
            info!("Local GP training with {} points...", rows.len());
            self.train_local_obj_model(
                &x_data.select(Axis(0), &rows),
                &y_data.column(0).select(Axis(0), &rows),
            )
        });
        // interrupted while training the local model: the iteration is dropped
        self.check_interrupted()?;
        // Optional posterior mean minimization instead of the infill criterion
        let mean_solver = local_step.local_mean.then(|| self.with_mean_criterion());

        let search_models_with_local;
        let search_models = match &local_obj_model {
            Some(local_model) => {
                search_models_with_local = std::iter::once(local_model.clone())
                    .chain(models[1..].iter().cloned())
                    .collect::<Vec<_>>();
                &search_models_with_local
            }
            None => &models,
        };
        let infill_data = mean_solver.as_ref().unwrap_or(self).local_infill_data(
            problem,
            &mut local_state,
            search_models,
        );
        let fallback_state = local_state.clone();
        let search = LocalSearch {
            max_dist,
            min_acceptance_distance,
            infill_data: &infill_data,
            obj_model: local_obj_model.as_deref(),
            solver: mean_solver.as_ref(),
        };
        let result = self.trego_step_with(problem, local_state, models, search);
        exit_on_objective_error(result, fallback_state)
    }
}
