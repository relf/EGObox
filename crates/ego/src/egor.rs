//! Egor optimizer implements EGO algorithm with basic handling of constraints
//! with the following features:
//!
//! * Mixture of Gaussian processes
//! * Mixed-integer variables handling through continuous relaxation
//! * Trust-region EGO optional activation
//! * Infill criteria: EI, LogEI, WB2, WB2S, CEI
//! * Multi-point infill strategy (aka qEI)
//! * Warm/hot start
//!
//! See refences below.
//!
//! ```no_run
//! # use ndarray::{array, Array2, ArrayView1, ArrayView2, Zip};
//! # use egobox_doe::{Lhs, SamplingMethod};
//! # use egobox_ego::{EgorBuilder, InfillStrategy, InfillOptimizer};
//!
//! # use rand_xoshiro::Xoshiro256Plus;
//! # use ndarray_rand::rand::SeedableRng;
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
//!
//! let xlimits = array![[-2., 2.], [-2., 2.]];
//! let res = EgorBuilder::optimize(rosenb).configure(|config|
//!         config
//!             .infill_strategy(InfillStrategy::EI)
//!             .n_doe(10)
//!             .target(1e-1)
//!             .max_iters(30))
//!     .min_within(&xlimits)
//!     .expect("optimizer configured")
//!     .run()
//!     .expect("Rosenbrock minimization");
//! println!("Rosenbrock min result = {:?}", res);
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
//! # use ndarray::{array, Array2, ArrayView1, ArrayView2, Zip};
//! # use egobox_doe::{Lhs, SamplingMethod};
//! # use egobox_ego::{EgorBuilder, InfillStrategy, InfillOptimizer};
//! # use rand_xoshiro::Xoshiro256Plus;
//! # use ndarray_rand::rand::SeedableRng;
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
//! let res = EgorBuilder::optimize(f_g24).configure(|config|
//!             config
//!                 .n_cstr(2)
//!                 .infill_strategy(InfillStrategy::EI)
//!                 .infill_optimizer(InfillOptimizer::Cobyla)
//!                 .doe(&doe)
//!                 .max_iters(40)
//!                 .target(-5.5080))
//!            .min_within(&xlimits)
//!            .expect("optimizer configured")
//!            .run()
//!            .expect("g24 minimized");
//! println!("G24 min result = {:?}", res);
//! ```
//!
//! ## Using constraint specifications
//!
//! Instead of requiring constraints to be formulated as `c <= 0`, you can specify
//! constraint bounds directly using [`CstrSpec`]:
//!
//! ```no_run
//! # use ndarray::{array, Array2, ArrayView1, ArrayView2, Zip};
//! # use egobox_doe::{Lhs, SamplingMethod};
//! # use egobox_ego::{EgorBuilder, InfillStrategy, InfillOptimizer, CstrSpec};
//! # fn g24(x: &ArrayView1<f64>) -> f64 { -x[0] - x[1] }
//!
//! // Constraints now return raw values (not necessarily <= 0)
//! fn g24_c1(x: &ArrayView1<f64>) -> f64 {
//!     -2.0 * x[0].powf(4.0) + 8.0 * x[0].powf(3.0)
//!     - 8.0 * x[0].powf(2.0) + x[1]
//! }
//!
//! fn g24_c2(x: &ArrayView1<f64>) -> f64 {
//!     -4.0 * x[0].powf(4.0) + 32.0 * x[0].powf(3.0)
//!     - 88.0 * x[0].powf(2.0) + 96.0 * x[0] + x[1]
//! }
//!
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
//! let res = EgorBuilder::optimize(f_g24).configure(|config|
//!             config
//!                 .cstr_specs(vec![CstrSpec::Leq(2.0), CstrSpec::Leq(36.0)])
//!                 .infill_strategy(InfillStrategy::EI)
//!                 .infill_optimizer(InfillOptimizer::Cobyla)
//!                 .doe(&doe)
//!                 .max_iters(40)
//!                 .target(-5.5080))
//!            .min_within(&xlimits)
//!            .expect("optimizer configured")
//!            .run()
//!            .expect("g24 minimized");
//! ```
//!
use crate::EgoError;
use crate::EgorConfig;
use crate::ParetoResult;
use crate::errors::Result;
use crate::moo::pareto::pareto_front_indices;
use crate::outputs::CONFIG_FILE;
use crate::types::*;
use crate::{EgorSolver, to_xtypes};
use egobox_moe::{DesignSpace, MixintGpMixtureParams};

use egobox_moe::GpMixtureParams;
use log::info;
use ndarray::{ArrayBase, Axis, Data, Ix2, concatenate};

use serde::{Serialize, de::DeserializeOwned};

/// Egor run metadata
#[derive(Clone)]
pub struct RunInfo {
    /// The objective function name
    pub fname: String,
    /// A number of replication
    pub num: usize,
}

impl Default for RunInfo {
    fn default() -> Self {
        RunInfo {
            fname: "objective_function".to_string(),
            num: 1,
        }
    }
}

/// EGO optimizer builder allowing to specify function to be minimized
/// subject to constraints intended to be negative.
///
pub struct EgorFactory<O: ObjFn, C: CstrFn = Cstr> {
    fobj: O,
    fcstrs: Vec<C>,
    fcstr_specs: Option<Vec<CstrSpec>>,
    config: EgorConfig,
    run_info: RunInfo,
    verbose: Option<log::LevelFilter>,
}

impl<O: ObjFn, C: CstrFn> EgorFactory<O, C> {
    /// Function to be minimized domain should be basically R^nx -> R^ny
    /// where nx is the dimension of input x and ny the output dimension
    /// equal to `n_obj` (objectives, 1 by default) + `n_cstr` (constraints).
    /// But function has to be able to evaluate several points in one go
    /// hence take an (p, nx) matrix and return an (p, ny) matrix
    pub fn optimize(fobj: O) -> Self {
        EgorFactory {
            fobj,
            fcstrs: vec![],
            fcstr_specs: None,
            config: EgorConfig::default(),
            run_info: RunInfo::default(),
            verbose: None,
        }
    }

    /// Set configuration of the optimizer
    pub fn configure<F: FnOnce(EgorConfig) -> EgorConfig>(mut self, init: F) -> Self {
        self.config = init(self.config);
        self
    }

    /// This function allows to define complex constraints on inputs using functions [CstrFn] trait.
    /// Bounds constraints are better specified using `min_within()` or `min_within_mixint_space()`
    /// arguments.
    pub fn subject_to(mut self, fcstrs: Vec<C>) -> Self {
        self.fcstrs = fcstrs;
        self.fcstr_specs = None;
        self
    }

    /// Define function constraints and how each should be interpreted.
    ///
    /// `fcstr_specs` must contain one specification per function constraint.
    /// Each specification can expand internally (e.g. `Eq` and `Btw`).
    pub fn subject_to_with_specs(mut self, fcstrs: Vec<C>, fcstr_specs: Vec<CstrSpec>) -> Self {
        self.fcstrs = fcstrs;
        self.fcstr_specs = Some(fcstr_specs);
        self
    }

    fn validate_fcstr_specs(&self) -> Result<()> {
        if let Some(specs) = self.fcstr_specs.as_ref()
            && specs.len() != self.fcstrs.len()
        {
            return Err(EgoError::InvalidConfigError(format!(
                "fcstr_specs length ({}) does not match fcstrs length ({})",
                specs.len(),
                self.fcstrs.len()
            )));
        }
        Ok(())
    }

    /// Set execution metadata used to qualify optimization run
    pub fn run_info(mut self, info: RunInfo) -> Self {
        self.run_info = info;
        self
    }

    /// Set log level filter (see `log::LevelFilter`) for the optimization run.
    /// If not set, log level will be determined by `EGOBOX_LOG` env variable
    /// or default to "error" level.
    ///
    pub fn verbose(mut self, verbose: log::LevelFilter) -> Self {
        self.verbose = Some(verbose);
        self
    }

    /// Build an Egor optimizer to minimize the function within
    /// the continuous `xlimits` specified as [[lower, upper], ...] array where the
    /// number of rows gives the dimension of the inputs (continuous optimization)
    /// and the ith row is the interval of the ith component of the input x.
    pub fn min_within(
        self,
        xlimits: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> Result<Egor<O, C, GpMixtureParams<f64>>> {
        self.build(&to_xtypes(xlimits))
    }

    /// Build an Egor optimizer to minimize the function R^n -> R^p taking
    /// inputs specified with given xtypes where some of components may be
    /// discrete variables (mixed-integer optimization).
    pub fn min_within_mixint_space(
        self,
        xtypes: &[XType],
    ) -> Result<Egor<O, C, MixintGpMixtureParams>> {
        self.build(xtypes)
    }

    /// Build an Egor optimizer to minimize the function R^n -> R^p within a
    /// hierarchical design space, where some variables are only included for
    /// some values of others (see [`DesignSpace`]).
    ///
    /// The objective and constraint functions get valid points only, in
    /// folded space (one column per variable): excluded variables at their
    /// default value and value constraints satisfied. The result is given in
    /// the same way; [`DesignSpace::correct_get_included`] gives which
    /// variables are included at `x_opt`.
    ///
    /// CoEGO ([`EgorConfig::activity_strategy`]) is not supported.
    pub fn min_within_design_space(
        self,
        design_space: &DesignSpace,
    ) -> Result<Egor<O, C, MixintGpMixtureParams>> {
        self.build_within(design_space.xtypes(), Some(design_space.clone()))
    }

    /// Build an Egor optimizer within the design space given by `xtypes`
    /// with the surrogate builder `SB`
    fn build<SB: SurrogateBuilder + Serialize + DeserializeOwned>(
        self,
        xtypes: &[XType],
    ) -> Result<Egor<O, C, SB>> {
        self.build_within(xtypes, None)
    }

    /// Build an Egor optimizer within the design space given by `xtypes`
    /// and an optional hierarchical design space, with the surrogate builder `SB`
    fn build_within<SB: SurrogateBuilder + Serialize + DeserializeOwned>(
        self,
        xtypes: &[XType],
        design_space: Option<DesignSpace>,
    ) -> Result<Egor<O, C, SB>> {
        crate::utils::logging::init_logger(self.verbose);
        self.validate_fcstr_specs()?;
        let config = self
            .config
            .xtypes(xtypes)
            .design_space(design_space)
            .check()?;
        if config.infill_optimizer == InfillOptimizer::Lbfgsb && !self.fcstrs.is_empty() {
            return Err(EgoError::InvalidConfigError(
                "L-BFGS-B infill optimizer cannot handle function constraints, use SLSQP or COBYLA"
                    .to_string(),
            ));
        }
        Ok(Egor {
            fobj: match self.fcstr_specs {
                Some(specs) => {
                    ProblemFunc::new(self.fobj).subject_to_with_specs(self.fcstrs, specs)
                }
                None => ProblemFunc::new(self.fobj).subject_to(self.fcstrs),
            },
            solver: EgorSolver::new(config),
            run_info: self.run_info,
            interrupt_check: None,
        })
    }
}

/// Egor optimizer wrapping the EGO solver and its execution policy.
/// Uses the basin executor to run the solver.
#[derive(Clone)]
pub struct Egor<
    O: ObjFn,
    C: CstrFn = Cstr,
    SB: SurrogateBuilder + Serialize + DeserializeOwned = GpMixtureParams<f64>,
> {
    fobj: ProblemFunc<O, C>,
    solver: EgorSolver<SB, C>,
    run_info: RunInfo,
    interrupt_check: Option<crate::executor::InterruptCheck>,
}

impl<O: ObjFn, C: CstrFn, SB: SurrogateBuilder + Serialize + DeserializeOwned> Egor<O, C, SB> {
    /// Runs the (constrained) optimization of the objective function.
    pub fn run(&self) -> Result<OptimResult<f64>> {
        info!("{:?}", self.solver.config);
        if let Some(outdir) = self.solver.config.outdir.as_ref() {
            std::fs::create_dir_all(outdir)?;
            let filepath = std::path::Path::new(outdir).join(CONFIG_FILE);
            let json = serde_json::to_string(&self.solver.config)?;
            crate::outputs::save_text(filepath, &json)?;
        }

        let state = crate::executor::run(
            self.fobj.clone(),
            self.solver.clone(),
            self.interrupt_check.clone(),
        )?;
        info!(
            "Optimization Result:\n    \
             param (best):  {}\n    \
             cost (best):   {}\n    \
             iters (best):  {}\n    \
             iters (total): {}\n    \
             termination:   {}\n    \
             time:          {}",
            state
                .get_best_param()
                .map_or("None".to_string(), |p| format!("{p}")),
            state.get_best_cost(),
            state.get_last_best_iter(),
            state.get_iter(),
            state.get_termination_status(),
            state
                .get_time()
                .map_or("None".to_string(), |t| format!("{t:?}")),
        );
        let (x_data, y_data, c_data) = state.clone().take_data().unwrap();
        let y_opt = state.get_full_best_cost().unwrap().to_owned();
        // Results are given back in the raw constraint layout (as returned by the objective function)
        // while the state keeps the internal one
        let (y_data, y_opt) = if let Some(specs) = self.solver.config.cstr_specs.as_ref() {
            let n_obj = self.solver.config.n_obj();
            let y_opt = untransform_constraints_at(&y_opt.insert_axis(Axis(0)), n_obj, specs);
            (
                untransform_constraints_at(&y_data, n_obj, specs),
                y_opt.row(0).to_owned(),
            )
        } else {
            (y_data, y_opt)
        };

        let res = if !self.solver.config.discrete() {
            info!("Data: \n{}", concatenate![Axis(1), x_data, y_data, c_data]);
            OptimResult {
                x_opt: state.get_best_param().unwrap().to_owned(),
                y_opt,
                x_doe: x_data,
                y_doe: y_data,
                state,
            }
        } else {
            let config = &self.solver.config;
            let x_data = config.to_user_space(&x_data);
            info!("Data: \n{}", concatenate![Axis(1), x_data, y_data, c_data]);

            let x_opt = state
                .get_best_param()
                .unwrap()
                .to_owned()
                .insert_axis(Axis(0));
            let x_opt = config.to_user_space(&x_opt);
            OptimResult {
                x_opt: x_opt.row(0).to_owned(),
                y_opt,
                x_doe: x_data,
                y_doe: y_data,
                state,
            }
        };

        info!("Optim Result: min f(x)={} at x={}", res.y_opt, res.x_opt);

        Ok(res)
    }

    /// Runs the (constrained) optimization of the objective(s) and returns the
    /// (constrained) Pareto front approximation (experimental).
    ///
    /// With one objective, the Pareto set reduces to the optimum found by [`Egor::run`].
    ///
    /// ```no_run
    /// # use ndarray::{array, Array2, ArrayView2, Axis, concatenate};
    /// # use egobox_ego::EgorBuilder;
    /// // ZDT1 test function with x in [0, 1]^2
    /// fn zdt1(x: &ArrayView2<f64>) -> Array2<f64> {
    ///     let f1 = x.column(0).to_owned();
    ///     let g = x.column(1).mapv(|v| 1. + 9. * v);
    ///     let f2 = &g * (1. - (&f1 / &g).mapv(f64::sqrt));
    ///     concatenate![Axis(1), f1.insert_axis(Axis(1)), f2.insert_axis(Axis(1))]
    /// }
    ///
    /// let res = EgorBuilder::optimize(zdt1)
    ///     .configure(|config| config.n_obj(2).max_iters(30).seed(42))
    ///     .min_within(&array![[0., 1.], [0., 1.]])
    ///     .expect("optimizer configured")
    ///     .run_pareto()
    ///     .expect("ZDT1 optimized");
    /// println!("Pareto front: {}", res.y_pareto);
    /// ```
    pub fn run_pareto(&self) -> Result<ParetoResult<f64>> {
        let res = self.run()?;
        let n_obj = self.solver.config.n_obj();
        let indices = match (n_obj > 1, res.state.surrogate.data.as_ref()) {
            (true, Some((x_data, y_data, c_data))) => {
                // failed points with imputed values are never part of the front
                let excluded = self
                    .solver
                    .config
                    .imputed_rows(x_data, res.state.surrogate.x_fail.as_ref());
                pareto_front_indices(y_data, c_data, n_obj, &res.state.doe.cstr_tol, &excluded)
            }
            _ => res.state.surrogate.best_index.into_iter().collect(),
        };
        // Result DOE rows are in the same order as the internal data rows
        Ok(ParetoResult {
            x_pareto: res.x_doe.select(Axis(0), &indices),
            y_pareto: res.y_doe.select(Axis(0), &indices),
            x_opt: res.x_opt,
            y_opt: res.y_opt,
            x_doe: res.x_doe,
            y_doe: res.y_doe,
            state: res.state,
        })
    }

    /// Set execution metadata used to qualify optimization run
    pub fn run_info(mut self, info: RunInfo) -> Self {
        self.run_info = info;
        self
    }

    /// Interrupt the optimization when the given `check` returns true,
    /// instead of on Ctrl-C and termination signals.
    ///
    /// By default, signal handlers are installed while a run executes and the previous ones are
    /// restored when it returns. Ctrl-C (SIGINT), SIGTERM, SIGHUP, SIGUSR1 or SIGUSR2 (Ctrl-C or
    /// Ctrl-Break on Windows) then interrupts the optimization, and a further signal terminates
    /// the process at once. For instance, SLURM `--signal=B:USR1@120` stops a run two minutes
    /// before the job time limit, its hot start checkpoint being saved. A signal which already
    /// has a handler, or is ignored (e.g. SIGHUP under `nohup`), is left alone.
    ///
    /// When a check is given, no handler is installed and the optimization is interrupted when
    /// `check` returns true. This lets an embedding application (e.g. a Python interpreter) keep
    /// its own signal handling. `check` is called after initialization and after each iteration,
    /// and also often during long computations (surrogate training, infill optimization),
    /// possibly from several threads at once: it has to be cheap and thread-safe, typically a
    /// load of an atomic flag, and to keep returning true once it did.
    ///
    /// The optimization stops with [TerminationReason::Interrupt](crate::TerminationReason)
    /// and the result of the last completed iteration:
    /// * interrupted before the evaluation of the new point(s) (training, infill optimization),
    ///   the current iteration is dropped;
    /// * interrupted while updating the models with the evaluated point(s), the iteration is
    ///   completed but the update is deferred (see [`PendingUpdate`](crate::PendingUpdate)).
    ///
    /// In both cases, a hot start goes on exactly as if the optimization had not been interrupted.
    pub fn interrupt_check(mut self, check: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        self.interrupt_check = Some(std::sync::Arc::new(check));
        self
    }
}

/// Type alias for Egor optimizer with default constraint function type [Cstr]
pub type EgorBuilder<O> = EgorFactory<O, Cstr>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TerminationReason, TerminationStatus};
    use approx::assert_abs_diff_eq;
    use egobox_doe::{Lhs, SamplingMethod};
    use egobox_moe::{MixtureGpSurrogate, NbClusters, as_continuous_limits};
    use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Ix1, Zip, array, s};
    use ndarray_rand::rand::SeedableRng;
    use rand_xoshiro::Xoshiro256Plus;

    use ndarray_npy::read_npy;

    use serial_test::serial;

    use crate::{CoegoStatus, DOE_FILE, DOE_INITIAL_FILE, HISTORY_FILE, OBJECTIVE_FUNCTION_ERROR};
    use egobox_moe::{CorrelationSpec, RegressionSpec};

    use linfa_linalg::norm::*;

    use std::path::PathBuf;

    fn xsinx(x: &ArrayView2<f64>) -> Array2<f64> {
        (x - 3.5) * ((x - 3.5) / std::f64::consts::PI).mapv(|v| v.sin())
    }

    /// Number of trainings done by [`FailingBuilder`]
    static TRAININGS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    /// Trainings of [`FailingBuilder`] fail from this one on
    const FAILING_TRAINING: usize = 4;

    /// GP mixture builder whose trainings fail from the `FAILING_TRAINING`-th one on,
    /// as when the GP correlation matrix is numerically singular
    #[derive(Clone, serde::Serialize, serde::Deserialize)]
    struct FailingBuilder(GpMixtureParams<f64>);

    impl FailingBuilder {
        fn check_training() -> std::result::Result<(), egobox_moe::MoeError> {
            if TRAININGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < FAILING_TRAINING {
                Ok(())
            } else {
                Err(egobox_moe::MoeError::GpError(
                    egobox_gp::GpError::LinalgError(linfa_linalg::LinalgError::NotPositiveDefinite),
                ))
            }
        }
    }

    impl SurrogateBuilder for FailingBuilder {
        fn new_with_xtypes(xtypes: &[XType]) -> Self {
            FailingBuilder(GpMixtureParams::new_with_xtypes(xtypes))
        }
        fn set_regression_spec(&mut self, spec: RegressionSpec) {
            self.0.set_regression_spec(spec)
        }
        fn set_correlation_spec(&mut self, spec: CorrelationSpec) {
            self.0.set_correlation_spec(spec)
        }
        fn set_kpls_dim(&mut self, kpls_dim: Option<usize>) {
            self.0.set_kpls_dim(kpls_dim)
        }
        fn set_n_clusters(&mut self, n_clusters: NbClusters) {
            self.0.set_n_clusters(n_clusters)
        }
        fn set_recombination(&mut self, recombination: egobox_moe::Recombination<f64>) {
            self.0.set_recombination(recombination)
        }
        fn set_theta_tunings(&mut self, theta_tunings: &[egobox_gp::ThetaTuning<f64>]) {
            self.0.set_theta_tunings(theta_tunings)
        }
        fn set_optim_params(&mut self, n_start: usize, max_eval: usize) {
            self.0.set_optim_params(n_start, max_eval)
        }
        fn set_noise_ratio(&mut self, noise_ratio: egobox_gp::ParamTuning<f64>) {
            self.0.set_noise_ratio(noise_ratio)
        }
        fn set_theta_optimizer(&mut self, theta_optimizer: egobox_gp::ThetaOptimizer) {
            self.0.set_theta_optimizer(theta_optimizer)
        }
        fn set_rng(&mut self, rng: Xoshiro256Plus) {
            self.0.set_rng(rng)
        }
        fn train(
            &self,
            xt: ArrayView2<f64>,
            yt: ArrayView1<f64>,
        ) -> std::result::Result<Box<dyn MixtureGpSurrogate>, egobox_moe::MoeError> {
            Self::check_training()?;
            self.0.train(xt, yt)
        }
        fn train_on_clusters(
            &self,
            xt: ArrayView2<f64>,
            yt: ArrayView1<f64>,
            clustering: &egobox_moe::Clustering,
        ) -> std::result::Result<Box<dyn MixtureGpSurrogate>, egobox_moe::MoeError> {
            Self::check_training()?;
            self.0.train_on_clusters(xt, yt, clustering)
        }
    }

    #[test]
    #[serial]
    fn test_gp_training_failure_exits_with_best_point() {
        // A GP training failure (e.g. once the optimum is found, infill points pile up
        // next to it until the correlation matrix is numerically singular) stops the run
        // with the evaluated points and the best one found
        for trego in [false, true] {
            TRAININGS.store(0, std::sync::atomic::Ordering::Relaxed);
            let res = EgorBuilder::optimize(xsinx)
                .configure(|cfg| cfg.seed(42).max_iters(20).trego(trego))
                .build::<FailingBuilder>(&to_xtypes(&array![[0., 25.]]))
                .unwrap()
                .run()
                .unwrap();
            println!(
                "trego={trego}: iterations={}, observations={}, best={} ({:?})",
                res.state.iter,
                res.x_doe.nrows(),
                res.y_opt[0],
                res.state.termination_status
            );
            assert_eq!(
                res.state.termination_status,
                TerminationStatus::Terminated(TerminationReason::SolverExit(
                    crate::GP_TRAINING_ERROR.to_string()
                ))
            );
            assert!(res.state.iter < 20);
            assert_eq!(
                res.y_opt[0],
                res.y_doe.column(0).fold(f64::INFINITY, |a, &b| a.min(b))
            );
            // evaluated points kept: initial DOE (5 points), then one point per iteration
            assert_eq!(res.x_doe.nrows(), 5 + res.state.iter as usize);
            assert_eq!(res.y_doe.nrows(), res.x_doe.nrows());
        }
    }

    #[test]
    #[serial]
    fn test_xsinx_ei_quadratic_egor_builder() {
        let outdir = "target/test_egor_builder_01";
        let outfile = format!("{outdir}/{DOE_INITIAL_FILE}");
        let _ = std::fs::remove_file(&outfile);
        let initial_doe = array![[0.], [7.], [25.]];
        let res = EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                cfg.infill_strategy(InfillStrategy::EI)
                    .configure_gp(|gp| {
                        gp.regression_spec(RegressionSpec::QUADRATIC)
                            .correlation_spec(CorrelationSpec::ALL)
                    })
                    .max_iters(30)
                    .doe(&initial_doe)
                    .target(-15.1)
                    .outdir(outdir)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize xsinx");
        let expected = array![-15.1];
        assert_abs_diff_eq!(expected, res.y_opt, epsilon = 0.5);
        let saved_doe: Array2<f64> = read_npy(&outfile).unwrap();
        assert_abs_diff_eq!(initial_doe, saved_doe.slice(s![..3, ..1]), epsilon = 1e-6);
    }

    #[test]
    #[serial]
    fn test_gp_config() {
        let initial_doe = array![[0.], [7.], [25.]];
        const LOWER_BOUND: f64 = 3.0;
        let egor = EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                cfg.infill_strategy(InfillStrategy::EI)
                    .configure_gp(|gp| {
                        gp.theta_tuning(egobox_gp::ThetaTuning::Full {
                            init: array![4.0],
                            bounds: array![(LOWER_BOUND, 20.)],
                        })
                        .recombination(egobox_moe::Recombination::Hard)
                        .n_start(7)
                        .max_eval(100)
                    })
                    .max_iters(1)
                    .doe(&initial_doe)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured");
        let res = egor.run().expect("Egor should minimize xsinx");
        // Inspect internal state: theta init should be equal to
        // lower bound of theta interval as with a smaller bound
        // it would be around 2.78 after first iteration
        dbg!(res.state.clone());
        assert_abs_diff_eq!(
            res.state.surrogate.theta_inits.unwrap()[0]
                .as_ref()
                .unwrap(),
            &array![[LOWER_BOUND]],
            epsilon = 1e-12
        );
        assert_eq!(
            res.state.surrogate.clusterings.unwrap()[0]
                .as_ref()
                .unwrap()
                .recombination(),
            egobox_moe::Recombination::Hard
        );
    }

    #[test]
    #[serial]
    fn test_gp_config_with_auto_clustering() {
        // Same as test_gp_config: theta bounds have to be used
        // when the number of clusters is automatically determined
        let initial_doe = array![[0.], [7.], [25.]];
        const LOWER_BOUND: f64 = 3.0;
        let egor = EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                cfg.infill_strategy(InfillStrategy::EI)
                    .configure_gp(|gp| {
                        gp.theta_tuning(egobox_gp::ThetaTuning::Full {
                            init: array![4.0],
                            bounds: array![(LOWER_BOUND, 20.)],
                        })
                        .n_clusters(egobox_moe::NbClusters::Auto { max: Some(1) })
                    })
                    .max_iters(1)
                    .doe(&initial_doe)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured");
        let res = egor.run().expect("Egor should minimize xsinx");
        assert_abs_diff_eq!(
            res.state.surrogate.theta_inits.unwrap()[0]
                .as_ref()
                .unwrap(),
            &array![[LOWER_BOUND]],
            epsilon = 1e-12
        );
    }

    #[test]
    #[serial]
    fn test_xsinx_with_noise_ratio() {
        use ndarray_stats::QuantileExt;

        // xsinx with a deterministic pseudo-noise of amplitude 0.5
        let noisy_xsinx =
            |x: &ArrayView2<f64>| -> Array2<f64> { xsinx(x) + x.mapv(|v| 0.5 * (1000. * v).sin()) };
        let initial_doe = Lhs::new(&array![[0.0, 25.0]])
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(8);
        for trego in [false, true] {
            let res = EgorBuilder::optimize(noisy_xsinx)
                .configure(|cfg| {
                    cfg.configure_gp(|gp| {
                        gp.noise_ratio(crate::ParamTuning::Optimized {
                            init: 1e-2,
                            bounds: (1e-10, 10.),
                        })
                    })
                    .trego(trego)
                    .max_iters(15)
                    .doe(&initial_doe)
                    .seed(42)
                })
                .min_within(&array![[0.0, 25.0]])
                .expect("Egor should be configured")
                .run()
                .expect("Egor should minimize noisy xsinx");
            println!("trego={trego}: x_opt={} y_opt={}", res.x_opt, res.y_opt);
            assert_abs_diff_eq!(array![18.9], res.x_opt, epsilon = 0.5);

            let obj_model = &res.state.surrogate.models[0];
            let noise_variance = obj_model.experts()[0].noise_variance();
            println!("Estimated noise variance = {noise_variance}");
            assert!(noise_variance > 0.);

            // Best point is the evaluated point with the lowest estimated value
            let y_est = obj_model.predict(&res.x_doe.view()).unwrap();
            let best = y_est.argmin().unwrap();
            assert_eq!(res.state.surrogate.best_index, Some(best));
            assert_abs_diff_eq!(
                res.state.surrogate.y_estimate.as_ref().unwrap().column(0),
                y_est.view(),
                epsilon = 1e-12
            );
            // Reported values are the evaluated ones at that point
            assert_eq!(res.x_opt, res.x_doe.row(best));
            assert_eq!(res.y_opt, res.y_doe.row(best));
            if trego {
                assert!(res.state.trego.sigma > 1e-3);
            }
        }
    }

    #[test]
    #[serial]
    fn test_outdir_write_failures_are_errors() {
        // A directory in place of an output file makes its write fail:
        // the optimization returns an error instead of panicking
        for file in [DOE_INITIAL_FILE, DOE_FILE, HISTORY_FILE] {
            let outdir = format!("target/test_outdir_write_failure_{file}");
            let _ = std::fs::remove_dir_all(&outdir);
            std::fs::create_dir_all(format!("{outdir}/{file}")).unwrap();
            let res = EgorBuilder::optimize(xsinx)
                .configure(|cfg| cfg.max_iters(2).outdir(&outdir).seed(42))
                .min_within(&array![[0.0, 25.0]])
                .expect("Egor should be configured")
                .run();
            let _ = std::fs::remove_dir_all(&outdir);
            assert!(res.is_err(), "{file}: write error expected");
        }
    }

    #[test]
    #[serial]
    fn test_xsinx_gp_var_portfolio_is_reproducible() {
        // GP variance portfolio and several clusters: runs with the same seed are identical
        let run = || {
            EgorBuilder::optimize(xsinx)
                .configure(|cfg| {
                    cfg.configure_runtime_flags(|flags| flags.use_gp_var_portfolio(true))
                        .configure_gp(|gp| gp.n_clusters(egobox_moe::NbClusters::fixed(2)))
                        .n_doe(10)
                        .max_iters(4)
                        .seed(42)
                })
                .min_within(&array![[0.0, 25.0]])
                .expect("Egor should be configured")
                .run()
                .expect("Egor should minimize xsinx")
        };
        let (res1, res2) = (run(), run());
        assert_eq!(res1.x_doe, res2.x_doe);
    }

    fn run_xsinx_ts(max_iters: usize, batch: usize) -> OptimResult<f64> {
        EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                cfg.infill_strategy(InfillStrategy::TS)
                    .configure_qei(|qei| qei.batch(batch))
                    .doe(&array![[0.], [7.], [25.]])
                    .max_iters(max_iters)
                    .seed(42)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize xsinx")
    }

    #[test]
    #[serial]
    fn test_xsinx_ts_egor_builder() {
        // TS follows the GP belief: from 3 points [0, 7, 25], the posterior is confident
        // that the 7-25 region is high and the samples stay in the x = 3.5 basin, while
        // from a DOE spread over the domain the global optimum is found
        let res = EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                cfg.infill_strategy(InfillStrategy::TS)
                    .doe(&array![[0.], [6.], [12.], [18.], [25.]])
                    .max_iters(10)
                    .seed(42)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize xsinx");
        assert_abs_diff_eq!(array![-15.125], res.y_opt, epsilon = 1e-2);
    }

    #[test]
    #[serial]
    fn test_egor_g24_ts() {
        // constraint surrogates sampled with the objective one (SCBO rule)
        let xlimits = array![[0., 3.], [0., 4.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(5);
        let res = EgorBuilder::optimize(f_g24)
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::TS)
                    .n_cstr(2)
                    .doe(&doe)
                    .max_iters(30)
                    .cstr_tol(array![2e-3, 1e-3])
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");
        let expected = array![2.3295, 3.1785];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 5e-2);
    }

    #[test]
    #[serial]
    fn test_egor_g24_ts_with_specs() {
        // the second constraint of a `Btw` specification is sampled as the affine transform
        // of the first one
        let xlimits = array![[0., 3.], [0., 4.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(5);
        let res = EgorBuilder::optimize(f_g24)
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::TS)
                    .cstr_specs(vec![CstrSpec::Btw(-100., 0.), CstrSpec::Leq(0.)])
                    .doe(&doe)
                    .max_iters(30)
                    .cstr_tol(array![2e-3, 2e-3, 1e-3])
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");
        let expected = array![2.3295, 3.1785];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 5e-2);
    }

    #[test]
    #[serial]
    fn test_xsinx_ts_function_constraint_without_feasible_candidate() {
        // feasible only within 1e-4 of 5.3: no candidate satisfies the function constraint,
        // the least violating one is selected
        let res = EgorBuilder::optimize(xsinx)
            .subject_to(vec![|x: &[f64], g: Option<&mut [f64]>, _u| {
                if let Some(g) = g {
                    g[0] = 2e4 * (x[0] - 5.3)
                }
                1e4 * (x[0] - 5.3).powi(2) - 1e-6
            }])
            .configure(|cfg| {
                cfg.infill_strategy(InfillStrategy::TS)
                    .doe(&array![[0.], [7.], [25.]])
                    .max_iters(1)
                    .seed(42)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize xsinx");
        assert_eq!(res.x_doe.nrows(), 4);
        let x_new = res.x_doe[[3, 0]];
        assert!((x_new - 5.3).abs() < 0.25, "x_new = {x_new}");
    }

    #[test]
    #[serial]
    fn test_xsinx_ts_is_reproducible() {
        let (res1, res2) = (run_xsinx_ts(4, 1), run_xsinx_ts(4, 1));
        assert_eq!(res1.x_doe, res2.x_doe);
    }

    #[test]
    #[serial]
    fn test_xsinx_ts_hot_start() {
        // TS samples are drawn from the solver random generator saved in checkpoints, and
        // non-default TS settings are saved with the criterion:
        // a resumed run gives the same points as an uninterrupted one
        let outdir = "target/test_xsinx_ts_hot_start";
        let _ = std::fs::remove_dir_all(outdir);
        let run = |hot_start: crate::HotStartMode, max_iters: usize| {
            EgorBuilder::optimize(xsinx)
                .configure(|cfg| {
                    cfg.infill_criterion(Box::new(
                        crate::criteria::ThompsonSampling::default()
                            .draws(5)
                            .candidates(80),
                    ))
                    .doe(&array![[0.], [7.], [25.]])
                    .max_iters(max_iters)
                    .hot_start(hot_start)
                    .outdir(outdir)
                    .seed(42)
                })
                .min_within(&array![[0.0, 25.0]])
                .expect("Egor should be configured")
                .run()
                .expect("Egor should minimize xsinx")
        };
        let full = run(crate::HotStartMode::Disabled, 6);
        let _ = run(crate::HotStartMode::Enabled, 3);
        let resumed = run(crate::HotStartMode::ExtendedIters(3), 3);
        let _ = std::fs::remove_dir_all(outdir);
        assert_eq!(resumed.state.iter, 6);
        assert_eq!(full.x_doe, resumed.x_doe);
    }

    #[test]
    #[serial]
    fn test_xsinx_ts_batch() {
        // batches are full: samples are drawn without replacement
        let res = run_xsinx_ts(1, 3);
        assert_eq!(res.x_doe.nrows() - 3, 3);

        // even with as many draws as batch points
        let n_added = |ts_draws: Option<usize>| {
            EgorBuilder::optimize(xsinx)
                .configure(|cfg| {
                    let cfg = cfg
                        .infill_strategy(InfillStrategy::TS)
                        .configure_qei(|qei| qei.batch(3))
                        .doe(&array![[0.], [7.], [25.]])
                        .max_iters(3)
                        .seed(42);
                    match ts_draws {
                        Some(n) => cfg.infill_criterion(Box::new(
                            crate::criteria::ThompsonSampling::default().draws(n),
                        )),
                        None => cfg,
                    }
                })
                .min_within(&array![[0.0, 25.0]])
                .expect("Egor should be configured")
                .run()
                .expect("Egor should minimize xsinx")
                .x_doe
                .nrows()
                - 3
        };
        assert_eq!(n_added(None), 9);
        assert_eq!(n_added(Some(3)), 9);
    }

    #[test]
    fn test_ts_batch_with_concentrated_posterior() {
        // smooth function well modeled by the initial DOE: all samples have the same minimizer,
        // the next samples take the next minimizers
        let quadratic = |x: &ArrayView2<f64>| -> Array2<f64> {
            x.map_axis(Axis(1), |xi| (xi[0] - 1.).powi(2) + (xi[1] - 2.).powi(2))
                .insert_axis(Axis(1))
        };
        let res = EgorBuilder::optimize(quadratic)
            .configure(|cfg| {
                cfg.infill_strategy(InfillStrategy::TS)
                    .configure_qei(|qei| qei.batch(4))
                    .n_doe(10)
                    .max_iters(2)
                    .seed(42)
            })
            .min_within(&array![[-3.0, 3.0], [-3.0, 3.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize");
        assert_eq!(res.x_doe.nrows(), 10 + 2 * 4);
    }

    #[test]
    fn test_invalid_ts_configs() {
        let invalid = |configure: fn(EgorConfig) -> EgorConfig| {
            let res = EgorBuilder::optimize(xsinx)
                .configure(|cfg| configure(cfg.infill_strategy(InfillStrategy::TS)))
                .min_within(&array![[0.0, 25.0]]);
            matches!(res, Err(crate::EgoError::InvalidConfigError(msg)) if msg.contains("Thompson Sampling"))
        };
        assert!(invalid(|cfg| cfg.cstr_infill(true)));
        assert!(invalid(|cfg| {
            cfg.configure_gp(|gp| gp.n_clusters(NbClusters::fixed(2)))
        }));
        assert!(invalid(|cfg| cfg.trego(true)));
        assert!(invalid(|cfg| cfg.coego(CoegoStatus::Enabled(2))));
        assert!(invalid(
            |cfg| cfg.failsafe_strategy(FailsafeStrategy::Viability)
        ));
        assert!(invalid(
            |cfg| cfg.feasible_infill_strategy(FeasibleInfillStrategy::EfiP)
        ));
        assert!(invalid(|cfg| cfg.n_obj(2)));
        assert!(invalid(|cfg| {
            cfg.configure_runtime_flags(|flags| flags.use_gp_var_portfolio(true))
        }));
        assert!(invalid(|cfg| {
            cfg.infill_criterion(Box::new(
                crate::criteria::ThompsonSampling::default().draws(2),
            ))
            .configure_qei(|qei| qei.batch(3))
        }));
        assert!(!invalid(|cfg| {
            cfg.infill_criterion(Box::new(
                crate::criteria::ThompsonSampling::default().draws(3),
            ))
            .configure_qei(|qei| qei.batch(3))
        }));
        assert!(!invalid(|cfg| cfg
            .n_obj(2)
            .configure_moo(|moo| moo.strategy(crate::MooStrategy::ParEgo))));
    }

    #[test]
    #[serial]
    fn test_xsinx_without_noise_ratio_has_no_estimates() {
        let res = EgorBuilder::optimize(xsinx)
            .configure(|cfg| cfg.max_iters(2).seed(42))
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize xsinx");
        assert!(res.state.surrogate.y_estimate.is_none());
    }

    #[test]
    fn test_theta_tuning_lengths() {
        // Initial theta and bounds: one value, or one per input of the GP models
        // (the 4 columns of the relaxed Float and Enum(3) variables) or per PLS
        // component
        let xtypes = [XType::Float(0., 25.), XType::Enum(3)];
        use egobox_gp::ThetaTuning;
        let config = |tuning: ThetaTuning<f64>, kpls_dim: Option<usize>| {
            EgorBuilder::optimize(xsinx)
                .configure(|cfg| cfg.configure_gp(|gp| gp.theta_tuning(tuning).kpls_dim(kpls_dim)))
                .min_within_mixint_space(&xtypes)
                .map(|_| ())
        };
        let full =
            |init: Array1<f64>, bounds: Array1<(f64, f64)>| ThetaTuning::Full { init, bounds };
        for (tuning, kpls_dim) in [
            (full(array![0.1, 0.1], array![(1e-2, 10.)]), None),
            (full(array![0.1], Array1::from_elem(2, (1e-2, 10.))), None),
            (
                full(Array1::from_elem(4, 0.1), array![(1e-2, 10.)]),
                Some(2),
            ),
        ] {
            let err = config(tuning, kpls_dim).expect_err("invalid theta tuning");
            assert!(matches!(err, EgoError::InvalidConfigError(_)), "{err}");
        }
        for (tuning, kpls_dim) in [
            (full(array![0.1], array![(1e-2, 10.)]), None),
            (
                full(Array1::from_elem(4, 0.1), Array1::from_elem(4, (1e-2, 10.))),
                None,
            ),
            (full(array![0.1, 0.1], array![(1e-2, 10.)]), Some(2)),
        ] {
            assert!(config(tuning, kpls_dim).is_ok());
        }
    }

    #[test]
    fn test_invalid_trego_config() {
        let res = EgorBuilder::optimize(xsinx)
            .configure(|cfg| cfg.configure_trego(|trego| trego.beta_uncertain(0.5)))
            .min_within(&array![[0.0, 25.0]]);
        assert!(matches!(res, Err(crate::EgoError::InvalidConfigError(_))));
    }

    /// Values of the `theta_optimizer` fields of the GP models saved in `outdir`
    /// (mixture and expert parameters)
    fn saved_theta_optimizers(outdir: &str) -> Vec<String> {
        fn collect(value: &serde_json::Value, found: &mut Vec<String>) {
            match value {
                serde_json::Value::Object(map) => {
                    for (key, v) in map {
                        if key == "theta_optimizer" {
                            found.push(v.as_str().unwrap_or_default().to_string());
                        }
                        collect(v, found);
                    }
                }
                serde_json::Value::Array(values) => values.iter().for_each(|v| collect(v, found)),
                _ => (),
            }
        }
        let models =
            crate::load_gp_models(std::path::Path::new(outdir).join(crate::EGOR_GP_FILENAME))
                .expect("GP models saved");
        let mut found = vec![];
        for model in models.iter() {
            collect(&serde_json::to_value(model).unwrap(), &mut found);
        }
        found
    }

    #[test]
    #[serial]
    fn test_xsinx_with_lbfgsb_theta_optimizer() {
        let outdir = "target/test_xsinx_lbfgsb_theta_optimizer";
        let _ = std::fs::remove_dir_all(outdir);
        let initial_doe = array![[0.], [7.], [25.]];
        let res = EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                cfg.configure_gp(|gp| gp.theta_optimizer(crate::ThetaOptimizer::Lbfgsb))
                    .max_iters(20)
                    .doe(&initial_doe)
                    .outdir(outdir)
                    .seed(42)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize xsinx");
        println!("x_opt={} y_opt={}", res.x_opt, res.y_opt);
        assert_abs_diff_eq!(array![18.9], res.x_opt, epsilon = 1e-1);

        // the saved GP models record the hyperparameters optimizer they were trained with
        let found = saved_theta_optimizers(outdir);
        assert!(
            !found.is_empty() && found.iter().all(|v| v == "Lbfgsb"),
            "{found:?}"
        );
    }

    #[test]
    #[serial]
    fn test_hot_start_keeps_saved_configuration() {
        let outdir = "target/test_hot_start_saved_configuration";
        let _ = std::fs::remove_dir_all(outdir);
        let xlimits = array![[0.0, 25.0]];
        EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                cfg.configure_gp(|gp| gp.theta_optimizer(crate::ThetaOptimizer::Lbfgsb))
                    .feasibility_first(true)
                    .max_iters(2)
                    .hot_start(crate::HotStartMode::Enabled)
                    .outdir(outdir)
                    .seed(42)
            })
            .min_within(&xlimits)
            .unwrap()
            .run()
            .unwrap();
        // models written from now on are trained after resuming
        std::fs::remove_file(std::path::Path::new(outdir).join(crate::EGOR_GP_FILENAME)).unwrap();

        // resumed with a default configuration: the checkpointed one is kept
        EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                cfg.max_iters(2)
                    .hot_start(crate::HotStartMode::ExtendedIters(1))
                    .outdir(outdir)
                    .seed(42)
            })
            .min_within(&xlimits)
            .unwrap()
            .run()
            .unwrap();
        let checkpoint: basin::ExactCheckpoint<
            crate::EgorSolver<GpMixtureParams<f64>>,
            crate::executor::BasinState,
        > = basin::read_exact_checkpoint(std::path::Path::new(outdir).join(crate::CHECKPOINT_FILE))
            .unwrap();
        let config = &checkpoint.solver().config;
        assert_eq!(config.gp.theta_optimizer, crate::ThetaOptimizer::Lbfgsb);
        assert!(config.feasibility_first);
        let found = saved_theta_optimizers(outdir);
        assert!(
            !found.is_empty() && found.iter().all(|v| v == "Lbfgsb"),
            "{found:?}"
        );
    }

    #[test]
    fn test_gp_config_theta_optimizer_serialization() {
        let gp_config = crate::GpConfig::default().theta_optimizer(crate::ThetaOptimizer::Lbfgsb);
        let mut value = serde_json::to_value(&gp_config).unwrap();
        assert_eq!(value["theta_optimizer"], "Lbfgsb");
        let loaded: crate::GpConfig = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(loaded.theta_optimizer, crate::ThetaOptimizer::Lbfgsb);

        // configurations saved before theta optimizer introduction load with COBYLA
        value.as_object_mut().unwrap().remove("theta_optimizer");
        let loaded: crate::GpConfig = serde_json::from_value(value).unwrap();
        assert_eq!(loaded.theta_optimizer, crate::ThetaOptimizer::Cobyla);
    }

    #[test]
    fn test_egor_config_feasibility_first_serialization() {
        let config = crate::EgorConfig::default().feasibility_first(true);
        let mut value = serde_json::to_value(&config).unwrap();
        assert_eq!(value["feasibility_first"], true);
        let loaded: crate::EgorConfig = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(&loaded).unwrap()["feasibility_first"],
            true
        );

        // configurations saved before feasibility_first introduction load with false
        value.as_object_mut().unwrap().remove("feasibility_first");
        let loaded: crate::EgorConfig = serde_json::from_value(value).unwrap();
        assert_eq!(
            serde_json::to_value(&loaded).unwrap()["feasibility_first"],
            false
        );
    }

    #[test]
    fn test_gp_config_without_noise_ratio_deserialization() {
        let mut value = serde_json::to_value(crate::GpConfig::default()).unwrap();
        value.as_object_mut().unwrap().remove("noise_ratio");
        let gp_config: crate::GpConfig = serde_json::from_value(value).unwrap();
        assert_eq!(gp_config.noise_ratio, crate::ParamTuning::Fixed(0.));
    }

    #[test]
    #[serial]
    fn test_xsinx_logei_egor_builder() {
        let initial_doe = array![[0.], [7.], [25.]];
        let res = EgorBuilder::optimize(xsinx)
            .configure(|cfg| {
                cfg.infill_strategy(InfillStrategy::LogEI)
                    .infill_optimizer(InfillOptimizer::Slsqp)
                    .max_iters(30)
                    .doe(&initial_doe)
                    .seed(42)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize xsinx");
        let expected = array![-15.125];
        assert_abs_diff_eq!(expected, res.y_opt, epsilon = 2e-3);
    }

    #[test]
    #[serial]
    fn test_xsinx_with_domain_constraint() {
        let outdir = "target/test_egor_builder_01";
        let outfile = format!("{outdir}/{DOE_INITIAL_FILE}");
        let _ = std::fs::remove_file(&outfile);
        let initial_doe = array![[0.], [7.], [10.]];
        let res = EgorBuilder::optimize(xsinx)
            .subject_to(vec![|x: &[f64], g: Option<&mut [f64]>, _u| {
                if let Some(g) = g {
                    g[0] = 1.
                }
                x[0] - 17.0
            }])
            .configure(|cfg| {
                cfg.infill_strategy(InfillStrategy::EI)
                    .infill_optimizer(InfillOptimizer::Cobyla)
                    .outdir(outdir)
                    .max_iters(100)
                    .doe(&initial_doe)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize xsinx");
        let expected = array![17.0];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 1e-1);
        let saved_doe: Array2<f64> = read_npy(&outfile).unwrap();
        assert_abs_diff_eq!(
            initial_doe,
            saved_doe.slice(s![..initial_doe.nrows(), ..initial_doe.ncols()]),
            epsilon = 1e-6
        );
    }

    #[test]
    #[serial]
    fn test_xsinx_trego_viability_egor_builder() {
        // The viability constraint enters the infill optimization of local steps too
        let res = EgorBuilder::optimize(xsinx)
            .configure(|config| {
                config
                    .max_iters(5)
                    .trego(true)
                    .failsafe_strategy(FailsafeStrategy::Viability)
                    .seed(42)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize");
        assert_eq!(
            res.state.termination_status,
            TerminationStatus::Terminated(TerminationReason::MaxItersReached)
        );
    }

    #[test]
    #[serial]
    fn test_mixint_trego_function_constraint_egor_builder() {
        // Function constraints get discrete variables values (folded space)
        // in local steps as in global steps
        let mixed_xsinx = |x: &ArrayView2<f64>| -> Array2<f64> {
            x.map_axis(Axis(1), |xi| {
                (xi[0] - 3.5) * ((xi[0] - 3.5) / std::f64::consts::PI).sin() + 0.1 * xi[1]
            })
            .insert_axis(Axis(1))
        };
        let fcstr: Cstr = |x, g, _u| {
            assert_eq!(x[1], x[1].round(), "integer variable expected, got {x:?}");
            if let Some(g) = g {
                g[0] = 0.;
                g[1] = 1.;
            }
            x[1] - 3.
        };
        let res = EgorBuilder::optimize(mixed_xsinx)
            .subject_to(vec![fcstr])
            .configure(|config| config.trego(true).n_doe(5).max_iters(6).seed(42))
            .min_within_mixint_space(&[XType::Float(0., 25.), XType::Int(0, 5)])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize");
        assert!(res.x_opt[1] <= 3., "x_opt = {}", res.x_opt);
    }

    #[test]
    #[serial]
    fn test_xsinx_trego_local_phase() {
        // Local GP, posterior mean minimization and both (STREGO local phase)
        for (local_gp, local_mean) in [(true, false), (false, true), (true, true)] {
            let res = EgorBuilder::optimize(xsinx)
                .configure(|config| {
                    config
                        .max_iters(20)
                        .configure_trego(|trego| {
                            trego
                                .local_gp(local_gp)
                                .local_gp_min_points(4)
                                .local_mean(local_mean)
                        })
                        .seed(1)
                })
                .min_within(&array![[0.0, 25.0]])
                .expect("Egor should be configured")
                .run()
                .expect("Egor should minimize");
            println!(
                "local_gp={local_gp} local_mean={local_mean}: x_opt={} y_opt={}",
                res.x_opt, res.y_opt
            );
            assert_abs_diff_eq!(array![18.9], res.x_opt, epsilon = 5e-1);
        }
    }

    #[test]
    #[serial]
    fn test_sphere_5d_trego_local_phase() {
        let xlimits = Array2::from_shape_fn((5, 2), |(_, j)| if j == 0 { -2. } else { 2. });
        let res = EgorBuilder::optimize(sphere)
            .configure(|config| {
                config
                    .configure_trego(|trego| trego.local_gp(true).local_mean(true))
                    .max_iters(40)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize sphere");
        println!("x_opt={} y_opt={}", res.x_opt, res.y_opt);
        assert!(res.y_opt[0] < 1e-2, "sphere 5d min = {}", res.y_opt[0]);
    }

    #[test]
    #[serial]
    fn test_xsinx_optmod_egor() {
        let res = EgorBuilder::optimize(xsinx)
            .configure(|config| config.max_iters(20).configure_qei(|cfg| cfg.optmod(3)))
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor configured")
            .run()
            .expect("Egor should minimize");
        let expected = array![18.9];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 2e-1);
    }

    #[test]
    #[serial]
    fn test_xsinx_auto_clustering_egor_builder() {
        let res = EgorBuilder::optimize(xsinx)
            .configure(|config| {
                config
                    .configure_gp(|gp| gp.n_clusters(NbClusters::auto()))
                    .max_iters(40)
                    .seed(42)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor configured")
            .run()
            .expect("Egor with auto clustering should minimize xsinx");
        let expected = array![18.9];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 1e-1);
    }

    #[test]
    #[serial]
    fn test_xsinx_with_warmstart_egor_builder() {
        let outdir = "target/test_warmstart_01";
        let _ = std::fs::remove_file(format!("{outdir}/{DOE_INITIAL_FILE}"));
        let _ = std::fs::remove_file(format!("{outdir}/{DOE_FILE}"));
        let xlimits = array![[0.0, 25.0]];
        let doe = array![[0.], [7.], [23.]];
        let _ = EgorBuilder::optimize(xsinx)
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::WB2)
                    .max_iters(2)
                    .doe(&doe)
                    .outdir(outdir)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");

        let filepath = std::path::Path::new(&outdir).join(DOE_FILE);
        assert!(filepath.exists());
        let doe: Array2<f64> = read_npy(&filepath).expect("file read");

        let n_iters = 3;
        let res = EgorBuilder::optimize(xsinx)
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::WB2)
                    .max_iters(n_iters)
                    .outdir(outdir)
                    .warm_start(true)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Egor should minimize xsinx");
        let doe2: Array2<f64> = read_npy(&filepath).expect("file read");

        assert!(doe2.nrows() >= doe.nrows() + n_iters);

        let _ = std::fs::remove_file(format!("{outdir}/{DOE_INITIAL_FILE}"));
        let _ = std::fs::remove_file(format!("{outdir}/{DOE_FILE}"));
        let expected = array![18.9];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 1e-1);
    }

    #[test]
    #[serial]
    fn test_xsinx_with_domain_constraint_warmstart_egor_builder() {
        let outdir = "target/test_warmstart_fcstr";
        let _ = std::fs::remove_dir_all(outdir);
        let xlimits = array![[0.0, 25.0]];
        let doe = array![[0.], [7.], [10.]];
        let fcstr: Cstr = |x, g, _u| {
            if let Some(g) = g {
                g[0] = 1.
            }
            x[0] - 17.0
        };
        let _ = EgorBuilder::optimize(xsinx)
            .subject_to(vec![fcstr])
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::EI)
                    .infill_optimizer(InfillOptimizer::Cobyla)
                    .max_iters(2)
                    .doe(&doe)
                    .outdir(outdir)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");

        // Saved doe layout is [x, y, c]
        let filepath = std::path::Path::new(&outdir).join(DOE_FILE);
        let saved_doe: Array2<f64> = read_npy(&filepath).expect("file read");
        assert_eq!(saved_doe.ncols(), 3);

        let n_iters = 2;
        let res = EgorBuilder::optimize(xsinx)
            .subject_to(vec![fcstr])
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::EI)
                    .infill_optimizer(InfillOptimizer::Cobyla)
                    .max_iters(n_iters)
                    .outdir(outdir)
                    .warm_start(true)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Warm-start minimization");

        // Function constraint values are not read back as objective outputs
        assert_eq!(res.y_doe.ncols(), 1);
        assert!(res.x_doe.nrows() > saved_doe.nrows());
        let _ = std::fs::remove_dir_all(outdir);
    }

    fn sphere(x: &ArrayView2<f64>) -> Array2<f64> {
        let s = (x * x).sum_axis(Axis(1));
        s.insert_axis(Axis(1))
    }

    #[test]
    #[serial]
    fn test_sphere_coego_function_constraint_egor_builder() {
        // Function constraints get full points while only active components are optimized
        let dim = 4;
        let xlimits = Array2::from_shape_vec((dim, 2), [-10.0, 10.0].repeat(dim)).unwrap();
        let fcstr: Cstr = |x, g, _u| {
            assert_eq!(x.len(), 4, "full point expected, got {x:?}");
            if let Some(g) = g {
                g.fill(0.);
                g[0] = -1.;
            }
            1. - x[0]
        };
        let res = EgorBuilder::optimize(sphere)
            .subject_to(vec![fcstr])
            .configure(|config| config.coego(CoegoStatus::Enabled(2)).max_iters(5).seed(42))
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");
        assert!(res.x_opt[0] >= 1. - 1e-3, "x_opt = {}", res.x_opt);
    }

    #[test]
    #[serial]
    fn test_sphere_coego_kpls_egor_builder() {
        // CoEGO and KPLS work together (#398): convergence is checked by snapshot_sphere_coego
        let dim = 8;
        let xlimits = Array2::from_shape_vec((dim, 2), [-10.0, 10.0].repeat(dim)).unwrap();
        let init_doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(dim + 1);
        let max_iters = 10;
        let res = EgorBuilder::optimize(sphere)
            .configure(|config| {
                config
                    .doe(&init_doe)
                    .max_iters(max_iters)
                    .seed(42)
                    .coego(CoegoStatus::Enabled(5))
                    .configure_gp(|gp| gp.kpls(3))
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");

        assert_eq!(res.x_doe.nrows(), init_doe.nrows() + max_iters);
        let y_doe_min = sphere(&init_doe.view()).fold(f64::INFINITY, |m, &v| m.min(v));
        assert!(res.y_opt[0] < y_doe_min, "no improvement: {res:?}");
    }

    fn g24_fcstrs_run(specs: Option<Vec<CstrSpec>>) -> OptimResult<f64> {
        let c1: Cstr = |x, _g, _u| g24_c1(&ArrayView1::from(x));
        let c2: Cstr = |x, _g, _u| g24_c2(&ArrayView1::from(x));
        let builder = EgorBuilder::optimize(f_g24_bare);
        let builder = match specs {
            Some(specs) => builder.subject_to_with_specs(vec![c1, c2], specs),
            None => builder.subject_to(vec![c1, c2]),
        };
        builder
            .configure(|cfg| {
                cfg.infill_optimizer(InfillOptimizer::Cobyla)
                    .max_iters(4)
                    .seed(42)
            })
            .min_within(&array![[0., 3.], [0., 4.]])
            .unwrap()
            .run()
            .expect("Egor should minimize g24")
    }

    fn g24_fcstrs_values(x_data: &Array2<f64>) -> Array2<f64> {
        let mut c = Array2::zeros((x_data.nrows(), 2));
        Zip::from(c.rows_mut())
            .and(x_data.rows())
            .for_each(|mut ci, xi| ci.assign(&array![g24_c1(&xi), g24_c2(&xi)]));
        c
    }

    #[test]
    #[serial]
    fn test_function_constraints_values_stored_unscaled() {
        // Points added by global steps store function constraints values as initial points
        let res = g24_fcstrs_run(None);
        let (x_data, _, c_data) = res.state.surrogate.data.as_ref().unwrap();
        assert!(x_data.nrows() > res.state.doe.doe_size);
        assert_abs_diff_eq!(c_data, &g24_fcstrs_values(x_data), epsilon = 1e-12);
    }

    #[test]
    #[serial]
    fn test_function_constraints_satisfied_at_added_points() {
        // Infill optimization handles function constraints in user units and repairs points
        // slightly outside: added points satisfy them within the tolerance, whatever the optimizer
        let res = g24_fcstrs_run(None);
        let (x_data, _, c_data) = res.state.surrogate.data.as_ref().unwrap();
        let doe_size = res.state.doe.doe_size;
        assert!(x_data.nrows() > doe_size);
        let c_added = c_data.slice(s![doe_size.., ..]);
        assert!(
            c_added.iter().all(|&c| c <= crate::DEFAULT_CSTR_TOL),
            "function constraints violated at added points: {c_added}"
        );
    }

    #[test]
    #[serial]
    fn test_function_constraints_values_stored_with_specs() {
        let specs = vec![CstrSpec::Btw(-100., 0.), CstrSpec::Leq(0.)];
        let res = g24_fcstrs_run(Some(specs.clone()));
        let (x_data, _, c_data) = res.state.surrogate.data.as_ref().unwrap();
        assert!(x_data.nrows() > res.state.doe.doe_size);
        let expected = transform_function_constraints(&g24_fcstrs_values(x_data), &specs);
        assert_abs_diff_eq!(c_data, &expected, epsilon = 1e-12);
    }

    static FCSTR_ORDER_CALLS: std::sync::Mutex<Vec<(&str, Vec<f64>)>> =
        std::sync::Mutex::new(Vec::new());

    #[test]
    #[serial]
    fn test_function_constraints_evaluated_after_objective() {
        let obj = |x: &ArrayView2<f64>| -> Array2<f64> {
            let mut calls = FCSTR_ORDER_CALLS.lock().unwrap();
            x.rows()
                .into_iter()
                .for_each(|xi| calls.push(("obj", xi.to_vec())));
            f_g24_bare(x)
        };
        let fcstr: Cstr = |x, _g, _u| {
            FCSTR_ORDER_CALLS
                .lock()
                .unwrap()
                .push(("fcstr", x.to_vec()));
            g24_c1(&ArrayView1::from(x))
        };
        FCSTR_ORDER_CALLS.lock().unwrap().clear();
        let res = EgorBuilder::optimize(obj)
            .subject_to(vec![fcstr])
            .configure(|cfg| {
                cfg.infill_optimizer(InfillOptimizer::Cobyla)
                    .max_iters(3)
                    .seed(42)
            })
            .min_within(&array![[0., 3.], [0., 4.]])
            .unwrap()
            .run()
            .expect("Egor should minimize g24");

        let calls = FCSTR_ORDER_CALLS.lock().unwrap();
        let (x_data, _, _) = res.state.surrogate.data.as_ref().unwrap();
        for x in x_data.rows().into_iter().skip(res.state.doe.doe_size) {
            let x = x.to_vec();
            let obj_call = calls
                .iter()
                .rposition(|(name, xc)| *name == "obj" && *xc == x)
                .expect("objective evaluated at added point");
            assert_eq!(
                calls.get(obj_call + 1),
                Some(&("fcstr", x.clone())),
                "function constraint not evaluated right after objective at {x:?}"
            );
        }
    }

    // Objective
    fn g24(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> f64 {
        // Function G24: 1 global optimum y_opt = -5.5080 at x_opt =(2.3295, 3.1785)
        -x[0] - x[1]
    }

    // Constraints < 0
    fn g24_c1(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> f64 {
        -2.0 * x[0].powf(4.0) + 8.0 * x[0].powf(3.0) - 8.0 * x[0].powf(2.0) + x[1] - 2.0
    }

    fn grad_g24_c1(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> Array1<f64> {
        array![
            -8.0 * x[0].powf(3.0) + 24.0 * x[0].powf(2.0) - 16.0 * x[0],
            1.0
        ]
    }

    fn g24_c2(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> f64 {
        -4.0 * x[0].powf(4.0) + 32.0 * x[0].powf(3.0) - 88.0 * x[0].powf(2.0) + 96.0 * x[0] + x[1]
            - 36.0
    }

    fn grad_g24_c2(x: &ArrayBase<impl Data<Elem = f64>, Ix1>) -> Array1<f64> {
        array![
            -16.0 * x[0].powf(3.0) + 96.0 * x[0].powf(2.0) - 176.0 * x[0] + 96.0,
            1.0
        ]
    }

    fn f_g24(x: &ArrayView2<f64>) -> Array2<f64> {
        let mut y = Array2::zeros((x.nrows(), 3));
        Zip::from(y.rows_mut())
            .and(x.rows())
            .for_each(|mut yi, xi| {
                yi.assign(&array![g24(&xi), g24_c1(&xi), g24_c2(&xi)]);
            });
        y
    }

    fn f_g24_geq(x: &ArrayView2<f64>) -> Array2<f64> {
        let mut y = Array2::zeros((x.nrows(), 3));
        Zip::from(y.rows_mut())
            .and(x.rows())
            .for_each(|mut yi, xi| {
                yi.assign(&array![g24(&xi), -g24_c1(&xi), -g24_c2(&xi)]);
            });
        y
    }

    fn f_g24_bare(x: &ArrayView2<f64>) -> Array2<f64> {
        let mut y = Array2::zeros((x.nrows(), 1));
        Zip::from(y.rows_mut())
            .and(x.rows())
            .for_each(|mut yi, xi| {
                yi.assign(&array![g24(&xi)]);
            });
        y
    }

    #[test]
    #[serial]
    fn test_egor_g24_basic_egor_builder_cobyla() {
        let _ = env_logger::try_init();
        let xlimits = array![[0., 3.], [0., 4.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(3);
        let res = EgorBuilder::optimize(f_g24)
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::WB2)
                    .n_cstr(2)
                    .doe(&doe)
                    .max_iters(20)
                    .infill_optimizer(InfillOptimizer::Cobyla)
                    .cstr_tol(array![2e-3, 1e-3])
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");
        println!("G24 optim result = {res:?}");
        let expected = array![2.3295, 3.1785];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 3e-2);
    }

    #[test]
    #[serial]
    fn test_egor_g24_metamodelized_geq_constraints() {
        let xlimits = array![[0., 3.], [0., 4.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(3);
        let res = EgorBuilder::optimize(f_g24_geq)
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::WB2)
                    .cstr_specs(vec![CstrSpec::Geq(0.0), CstrSpec::Geq(0.0)])
                    .doe(&doe)
                    .max_iters(20)
                    .infill_optimizer(InfillOptimizer::Cobyla)
                    .cstr_tol(array![2e-3, 1e-3])
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");

        let expected = array![2.3295, 3.1785];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 3e-2);

        // results are given in the raw constraint layout
        let expected_initial_y = f_g24_geq(&doe.view());
        assert_abs_diff_eq!(
            expected_initial_y,
            res.y_doe.slice(s![..doe.nrows(), ..]),
            epsilon = 1e-12
        );
    }

    #[test]
    #[serial]
    fn test_egor_results_in_raw_constraint_layout() {
        let xlimits = array![[0., 3.], [0., 4.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(5);
        let specs = vec![CstrSpec::Btw(-10.0, 2.0), CstrSpec::Eq(36.0)];
        let res = EgorBuilder::optimize(f_g24)
            .configure(|config| {
                config
                    .cstr_specs(specs.clone())
                    .doe(&doe)
                    .max_iters(3)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");

        assert_eq!(res.y_opt.len(), 3);
        assert_eq!(res.y_doe.ncols(), 3);
        assert_abs_diff_eq!(f_g24(&res.x_doe.view()), res.y_doe, epsilon = 1e-9);
        assert_abs_diff_eq!(
            f_g24(&res.x_opt.view().insert_axis(Axis(0))).row(0),
            res.y_opt.view(),
            epsilon = 1e-9
        );
        // the state keeps the internal layout
        let (_, y_internal, _) = res.state.clone().take_data().unwrap();
        assert_abs_diff_eq!(
            transform_constraints(&res.y_doe, &specs),
            y_internal,
            epsilon = 1e-9
        );
    }

    #[test]
    #[serial]
    fn test_egor_warm_start_metamodelized_geq_constraints() {
        let outdir = "target/test_warmstart_geq_constraints";
        let _ = std::fs::remove_dir_all(outdir);
        let xlimits = array![[0., 3.], [0., 4.]];

        let first = EgorBuilder::optimize(f_g24_geq)
            .configure(|config| {
                config
                    .cstr_specs(vec![CstrSpec::Geq(0.0), CstrSpec::Geq(0.0)])
                    .n_doe(15)
                    .max_iters(1)
                    .outdir(outdir)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Initial minimization");

        let restarted = EgorBuilder::optimize(f_g24_geq)
            .configure(|config| {
                config
                    .cstr_specs(vec![CstrSpec::Geq(0.0), CstrSpec::Geq(0.0)])
                    .n_doe(15)
                    .max_iters(0)
                    .outdir(outdir)
                    .warm_start(true)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Warm-start minimization");

        assert_abs_diff_eq!(first.x_opt, restarted.x_opt, epsilon = 1e-12);
        assert_abs_diff_eq!(first.y_opt, restarted.y_opt, epsilon = 1e-12);
        let _ = std::fs::remove_dir_all(outdir);
    }

    #[test]
    #[serial]
    fn test_egor_g24_basic_egor_builder_logei() {
        let xlimits = array![[0., 3.], [0., 4.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(5);
        let res = EgorBuilder::optimize(f_g24)
            .configure(|config| {
                config
                    .n_cstr(2)
                    .doe(&doe)
                    .max_iters(30)
                    .infill_strategy(InfillStrategy::LogEI)
                    .infill_optimizer(InfillOptimizer::Slsqp)
                    //.cstr_infill(true)
                    .cstr_tol(array![2e-3, 1e-3])
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");
        let expected = array![2.3295, 3.1785];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 3e-2);
    }

    /// Objective: sphere, constraints: x_i >= 0.9 for the first 4 components (c <= 0)
    fn f_sphere_far_cstrs(x: &ArrayView2<f64>) -> Array2<f64> {
        let mut y = Array2::zeros((x.nrows(), 5));
        Zip::from(y.rows_mut())
            .and(x.rows())
            .for_each(|mut yi, xi| {
                yi[0] = xi.mapv(|v| v * v).sum();
                for j in 0..4 {
                    yi[j + 1] = 0.9 - xi[j];
                }
            });
        y
    }

    #[test]
    #[serial]
    fn test_egor_no_feasible_initial_point_does_not_stop() {
        // Initial doe far away from feasible domain: no feasible point
        let dim = 6;
        let xlimits = Array2::from_shape_fn((dim, 2), |(_, j)| j as f64);
        let doe_limits = Array2::from_shape_fn((dim, 2), |(_, j)| 0.3 * j as f64);
        let doe = Lhs::new(&doe_limits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(8);
        let max_iters = 10;
        let res = EgorBuilder::optimize(f_sphere_far_cstrs)
            .configure(|config| {
                config
                    .n_cstr(4)
                    .doe(&doe)
                    .max_iters(max_iters)
                    .infill_strategy(InfillStrategy::LogEI)
                    .infill_optimizer(InfillOptimizer::Slsqp)
                    .trego(true)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");
        println!("Result = {res:?}");
        assert!(
            res.x_doe.nrows() > doe.nrows() + 2,
            "Egor should keep adding points, got {} points",
            res.x_doe.nrows()
        );
    }

    #[test]
    #[serial]
    fn test_egor_random_point_fallback_when_infill_optim_fails() {
        // Domain constraint infeasible everywhere: infill optimization always fails
        // and no feasible point is ever known, random points are expected to be added
        let xlimits = array![[0., 1.], [0., 1.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(5);
        let infeasible = |_x: &[f64], g: Option<&mut [f64]>, _u: &mut InfillObjData<f64>| {
            if let Some(g) = g {
                g.fill(0.);
            }
            1.
        };
        let max_iters = 5;
        let res = EgorBuilder::optimize(|x: &ArrayView2<f64>| {
            x.map_axis(Axis(1), |xi| xi.dot(&xi)).insert_axis(Axis(1))
        })
        .subject_to(vec![infeasible])
        .configure(|config| {
            config
                .doe(&doe)
                .max_iters(max_iters)
                .infill_optimizer(InfillOptimizer::Slsqp)
                .seed(42)
        })
        .min_within(&xlimits)
        .expect("Egor configured")
        .run()
        .expect("Minimize failure");
        assert_eq!(res.x_doe.nrows(), doe.nrows() + max_iters);
    }

    #[test]
    #[serial]
    fn test_egor_g24_with_domain_constraints_geq_specs() {
        let xlimits = array![[0., 3.], [0., 4.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(15);
        let c1 = |x: &[f64], g: Option<&mut [f64]>, _u: &mut InfillObjData<f64>| {
            let x = ArrayView1::from(x);
            if let Some(g) = g {
                g.copy_from_slice(grad_g24_c1(&x).mapv(|v| -v).as_slice().unwrap());
            }
            -g24_c1(&x)
        };
        let c2 = |x: &[f64], g: Option<&mut [f64]>, _u: &mut InfillObjData<f64>| {
            let x = ArrayView1::from(x);
            if let Some(g) = g {
                g.copy_from_slice(grad_g24_c2(&x).mapv(|v| -v).as_slice().unwrap());
            }
            -g24_c2(&x)
        };
        let res = EgorBuilder::optimize(f_g24_bare)
            .subject_to_with_specs(vec![c1, c2], vec![CstrSpec::Geq(0.0), CstrSpec::Geq(0.0)])
            .configure(|config| {
                config
                    .doe(&doe)
                    .max_iters(20)
                    .infill_optimizer(InfillOptimizer::Slsqp)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Egor should minimize xsinx");
        let expected = array![2.3295, 3.1785];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 1e-1);
    }

    #[test]
    #[serial]
    fn test_subject_to_with_specs_length_mismatch() {
        let xlimits = array![[0., 3.], [0., 4.]];
        let c1 = |x: &[f64], _g: Option<&mut [f64]>, _u: &mut InfillObjData<f64>| {
            g24_c1(&Array1::from_vec(x.to_vec()))
        };
        let c2 = |x: &[f64], _g: Option<&mut [f64]>, _u: &mut InfillObjData<f64>| {
            g24_c2(&Array1::from_vec(x.to_vec()))
        };

        let res = EgorBuilder::optimize(f_g24_bare)
            .subject_to_with_specs(vec![c1, c2], vec![CstrSpec::Leq(0.0)])
            .min_within(&xlimits);

        assert!(matches!(res, Err(EgoError::InvalidConfigError(_))));
    }

    #[test]
    #[serial]
    fn test_egor_g24_cstr_infill_lbfgsb() {
        let xlimits = array![[0., 3.], [0., 4.]];
        let tol = 1e-3;
        let res = EgorBuilder::optimize(f_g24)
            .configure(|config| {
                config
                    .n_cstr(2)
                    .cstr_tol(array![tol, tol])
                    .cstr_infill(true)
                    .infill_optimizer(InfillOptimizer::Lbfgsb)
                    .n_doe(5)
                    .max_iters(30)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");
        println!("G24 cstr_infill L-BFGS-B result = {res:?}");
        assert!(res.y_opt[0] < -5.0, "{}", res.y_opt);
        assert!(res.y_opt.iter().skip(1).all(|c| *c <= tol), "{}", res.y_opt);
    }

    #[test]
    #[serial]
    fn test_xsinx_lbfgsb_infill_optimizer() {
        // Without constraints the constrained infill criterion is not required
        let res = EgorBuilder::optimize(xsinx)
            .configure(|config| {
                config
                    .infill_optimizer(InfillOptimizer::Lbfgsb)
                    .doe(&array![[0.], [7.], [25.]])
                    .max_iters(20)
                    .seed(42)
            })
            .min_within(&array![[0.0, 25.0]])
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");
        println!("x_opt={} y_opt={}", res.x_opt, res.y_opt);
        assert_abs_diff_eq!(array![18.9], res.x_opt, epsilon = 1e-1);
    }

    #[test]
    #[serial]
    fn test_egor_g24_cstr_infill_lbfgsb_trego_local_mean() {
        // The local posterior mean search handles the constraint surrogates
        // as optimizer constraints, hence uses SLSQP instead of L-BFGS-B
        let res = EgorBuilder::optimize(f_g24)
            .configure(|config| {
                config
                    .n_cstr(2)
                    .cstr_infill(true)
                    .infill_optimizer(InfillOptimizer::Lbfgsb)
                    .configure_trego(|trego| trego.local_mean(true))
                    .n_doe(5)
                    .max_iters(10)
                    .seed(42)
            })
            .min_within(&array![[0., 3.], [0., 4.]])
            .expect("Egor configured")
            .run()
            .expect("Minimize failure");
        assert!(res.y_opt[0].is_finite(), "{}", res.y_opt);
    }

    #[test]
    #[serial]
    fn test_lbfgsb_infill_optimizer_invalid_configs() {
        let xlimits = array![[0., 3.], [0., 4.]];
        let lbfgsb =
            |config: EgorConfig| config.n_cstr(2).infill_optimizer(InfillOptimizer::Lbfgsb);
        // with constraints, valid with the constrained infill criterion only
        assert!(
            lbfgsb(EgorConfig::default())
                .cstr_infill(true)
                .check()
                .is_ok()
        );
        assert!(matches!(
            lbfgsb(EgorConfig::default()).check(),
            Err(EgoError::InvalidConfigError(_))
        ));
        assert!(matches!(
            EgorConfig::default()
                .cstr_specs(vec![CstrSpec::Leq(0.)])
                .infill_optimizer(InfillOptimizer::Lbfgsb)
                .check(),
            Err(EgoError::InvalidConfigError(_))
        ));
        // without constraints, valid without the constrained infill criterion
        assert!(
            EgorConfig::default()
                .infill_optimizer(InfillOptimizer::Lbfgsb)
                .check()
                .is_ok()
        );
        // no viability constraint
        assert!(matches!(
            lbfgsb(EgorConfig::default())
                .cstr_infill(true)
                .failsafe_strategy(FailsafeStrategy::Viability)
                .check(),
            Err(EgoError::InvalidConfigError(_))
        ));
        // no function constraints
        let c1 = |x: &[f64], _g: Option<&mut [f64]>, _u: &mut InfillObjData<f64>| {
            g24_c1(&Array1::from_vec(x.to_vec()))
        };
        let res = EgorBuilder::optimize(f_g24_bare)
            .subject_to(vec![c1])
            .configure(|config| {
                config
                    .cstr_infill(true)
                    .infill_optimizer(InfillOptimizer::Lbfgsb)
            })
            .min_within(&xlimits);
        assert!(matches!(res, Err(EgoError::InvalidConfigError(_))));
    }

    #[test]
    #[serial]
    fn test_egor_g24_qei_egor_builder() {
        let xlimits = array![[0., 3.], [0., 4.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(10);
        let q = 2;
        let res = EgorBuilder::optimize(f_g24)
            .configure(|config| {
                config
                    // Constant trend: with the exact linear trend of the g24 objective,
                    // the GP variance vanishes and qEI points end up rejected
                    .configure_gp(|gp| {
                        gp.regression_spec(RegressionSpec::CONSTANT)
                            .correlation_spec(CorrelationSpec::ALL)
                    })
                    .n_cstr(2)
                    .cstr_tol(array![2e-6, 2e-6])
                    .configure_qei(|qei_config| {
                        qei_config.batch(q).strategy(QEiStrategy::KrigingBeliever)
                    })
                    .doe(&doe)
                    .target(-5.5030)
                    .max_iters(20)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Egor minimization");
        assert_eq!(res.x_doe.nrows(), doe.nrows() + q * res.state.iter as usize);
        println!("G24 optim result = {res:?}");
        let expected = array![2.3295, 3.1785];
        assert_abs_diff_eq!(expected, res.x_opt, epsilon = 2e-2);
    }

    #[test]
    #[serial]
    fn test_egor_qei_models_trained_on_evaluated_data() {
        // qEI run long enough for the incremental model update (fast path) to
        // be used (once nb_points >= 2 * dim = 20 points): the persisted models
        // must be trained on evaluated points only, not on the virtual points
        // (kriging believer predictions) used within the batch selection.
        let xlimits = array![[0., 3.], [0., 4.]];
        let doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(10);
        let q = 2;
        let res = EgorBuilder::optimize(f_g24)
            .configure(|config| {
                config
                    .n_cstr(2)
                    .cstr_tol(array![2e-6, 2e-6])
                    .configure_qei(|qei_config| {
                        qei_config.batch(q).strategy(QEiStrategy::KrigingBeliever)
                    })
                    .doe(&doe)
                    .max_iters(4)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Egor minimization");

        let (x_data, y_data, _) = res
            .state
            .surrogate
            .data
            .as_ref()
            .expect("evaluated data in final state");
        println!("x_data = {x_data}");
        println!("y_data = {y_data}");
        let models = &res.state.surrogate.models;
        assert_eq!(models.len(), 1 + 2); // objective + 2 constraints
        for (k, model) in models.iter().enumerate() {
            let (xt_m, yt_m) = model.training_data();
            for i in 0..xt_m.nrows() {
                let mut matched = false;
                for j in 0..x_data.nrows() {
                    let same_x = xt_m
                        .row(i)
                        .iter()
                        .zip(x_data.row(j).iter())
                        .all(|(a, b)| (a - b).abs() < f64::EPSILON);
                    if same_x {
                        let expected = y_data[[j, k]];
                        assert!(
                            (yt_m[i] - expected).abs() < f64::EPSILON,
                            "model {k} trained with a stale virtual point at row {i}: \
                             y={} instead of the evaluated value {}",
                            yt_m[i],
                            expected
                        );
                        matched = true;
                        break;
                    }
                }
                assert!(
                    matched,
                    "model {k} training point at row {i} not found in evaluated doe"
                );
            }
        }
    }

    // Mixed-integer tests
    fn mixsinx(x: &ArrayView2<f64>) -> Array2<f64> {
        if (x.mapv(|v| v.round()).norm_l2() - x.norm_l2()).abs() < 1e-6 {
            (x - 3.5) * ((x - 3.5) / std::f64::consts::PI).mapv(|v| v.sin())
        } else {
            panic!("Error: mixsinx works only on integer, got {x:?}")
        }
    }

    #[test]
    #[serial]
    fn test_mixsinx_ei_mixint_egor_builder() {
        let max_iters = 20;
        let doe = array![[0.], [7.], [25.]];
        let xtypes = vec![XType::Int(0, 25)];

        let res = EgorBuilder::optimize(mixsinx)
            .configure(|config| {
                config
                    .doe(&doe)
                    .max_iters(max_iters)
                    //.target(-15.1)
                    .infill_strategy(InfillStrategy::EI)
                    .seed(42)
            })
            .verbose(log::LevelFilter::Debug)
            .min_within_mixint_space(&xtypes)
            .expect("Egor configured")
            .run()
            .expect("Optimization successful");
        assert_abs_diff_eq!(array![18.], res.x_opt, epsilon = 2.);
    }

    #[test]
    #[serial]
    fn test_mixsinx_ts_mixint() {
        // candidates projected on integers: batch points are distinct integers,
        // different from the evaluated ones
        let (n_iters, batch) = (4, 3);
        let xtypes = vec![XType::Int(0, 25)];
        let res = EgorBuilder::optimize(mixsinx)
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::TS)
                    .configure_qei(|qei| qei.batch(batch))
                    .doe(&array![[0.], [7.], [25.]])
                    .max_iters(n_iters)
                    .seed(42)
            })
            .min_within_mixint_space(&xtypes)
            .expect("Egor configured")
            .run()
            .expect("Optimization successful");
        let mut xs: Vec<i64> = res.x_doe.iter().map(|v| v.round() as i64).collect();
        assert_eq!(xs.len(), 3 + n_iters * batch);
        xs.sort_unstable();
        xs.dedup();
        assert_eq!(
            xs.len(),
            3 + n_iters * batch,
            "duplicated points: {}",
            res.x_doe
        );
        assert_abs_diff_eq!(array![18.], res.x_opt, epsilon = 2.);
    }

    /// Whether one of the `x` rows from `start` on duplicates a previous row
    fn has_duplicated_rows(x: &Array2<f64>, start: usize) -> bool {
        (start..x.nrows()).any(|i| (0..i).any(|j| x.row(i) == x.row(j)))
    }

    /// Objective of an enum variable (4 levels) and an integer one (0 to 3),
    /// defined on discrete values only
    fn enum_int_obj(x: &ArrayView2<f64>) -> Array2<f64> {
        assert!(
            x.iter().all(|v| v.fract() == 0.),
            "enum_int_obj works only on discrete values, got {x}"
        );
        x.map_axis(Axis(1), |xi| {
            let level_cost = [2., 0.5, 3., 1.][xi[0] as usize];
            level_cost + (xi[1] - 2.).powi(2)
        })
        .insert_axis(Axis(1))
    }

    #[test]
    #[serial]
    fn test_mixint_enum_gp_var_portfolio_distinct() {
        // GP variance portfolio members are projected before being selected:
        // distinct discrete configurations, not evaluated yet
        let xtypes = vec![XType::Enum(4), XType::Int(0, 3)];
        let res = EgorBuilder::optimize(enum_int_obj)
            .configure(|config| {
                config
                    .configure_runtime_flags(|flags| flags.use_gp_var_portfolio(true))
                    .n_doe(5)
                    .max_iters(3)
                    .seed(42)
            })
            .min_within_mixint_space(&xtypes)
            .expect("Egor configured")
            .run()
            .expect("Optimization successful");
        // the initial DOE (5 points) may contain duplicates: only added points are checked
        assert!(
            !has_duplicated_rows(&res.x_doe, 5),
            "duplicated points: {}",
            res.x_doe
        );
    }

    #[test]
    #[serial]
    fn test_mixsinx_wb2_mixint_no_reevaluation() {
        // WB2 mean term may favour an evaluated discrete configuration: it is not re-evaluated
        let xtypes = vec![XType::Int(0, 25)];
        let res = EgorBuilder::optimize(mixsinx)
            .configure(|config| {
                config
                    .infill_strategy(InfillStrategy::WB2)
                    .doe(&array![[0.], [7.], [25.]])
                    .max_iters(20)
                    .seed(42)
            })
            .min_within_mixint_space(&xtypes)
            .expect("Egor configured")
            .run()
            .expect("Optimization successful");
        assert!(
            !has_duplicated_rows(&res.x_doe, 0),
            "duplicated points: {}",
            res.x_doe
        );
    }

    #[test]
    #[serial]
    fn test_mixsinx_wb2_mixint_egor_builder() {
        let max_iters = 20;
        let xtypes = vec![XType::Int(0, 25)];

        let res = EgorBuilder::optimize(mixsinx)
            .configure(|config| {
                config
                    .configure_gp(|gp| {
                        gp.regression_spec(RegressionSpec::CONSTANT)
                            .correlation_spec(CorrelationSpec::SQUAREDEXPONENTIAL)
                    })
                    .max_iters(max_iters)
                    .seed(42)
            })
            .min_within_mixint_space(&xtypes)
            .expect("Egor configured")
            .run()
            .unwrap();
        assert_abs_diff_eq!(&array![18.], &res.x_opt, epsilon = 3.);
    }

    fn mixobj(x: &ArrayView2<f64>) -> Array2<f64> {
        // XType.Float
        let x1 = x.column(0);
        // XType.ENUM 1
        let c1 = x.column(1);
        let x2 = c1.mapv(|v| (v == 0.) as i32 as f64);
        let x3 = c1.mapv(|v| (v == 1.) as i32 as f64);
        let x4 = c1.mapv(|v| (v == 2.) as i32 as f64);
        // XType.ENUM 2
        let c2 = x.column(2);
        let x5 = c2.mapv(|v| (v == 0.) as i32 as f64);
        let x6 = c2.mapv(|v| (v == 1.) as i32 as f64);
        // XTypes.ORD
        let i = x.column(3);

        let y = (x2.clone() + x3.mapv(|v| 2. * v) + x4.mapv(|v| 3. * v)) * x5 * x1
            + (x2 + x3.mapv(|v| 2. * v) + x4.mapv(|v| 3. * v)) * x6 * 0.95 * x1
            + i;
        let d = y.len();
        y.into_shape_with_order((d, 1)).unwrap()
    }

    #[test]
    #[serial]
    fn test_mixobj_mixint_egor_builder() {
        let max_iters = 10;
        let xtypes = vec![
            XType::Float(-5., 5.),
            XType::Enum(3),
            XType::Enum(2),
            XType::Ord(vec![0., 2., 3.]),
        ];

        let res = EgorBuilder::optimize(mixobj)
            .configure(|config| {
                config
                    .configure_gp(|gp| {
                        gp.regression_spec(RegressionSpec::CONSTANT)
                            .correlation_spec(CorrelationSpec::SQUAREDEXPONENTIAL)
                    })
                    .max_iters(max_iters)
                    .seed(42)
            })
            .min_within_mixint_space(&xtypes)
            .expect("Egor configured")
            .run()
            .unwrap();
        println!("res={res:?}");
        assert_abs_diff_eq!(&array![-15.], &res.y_opt, epsilon = 1.);
    }

    fn f_mixint_fcstr(x: &ArrayView2<f64>) -> Array2<f64> {
        let mut y = Array2::zeros((x.nrows(), 1));
        Zip::from(y.rows_mut())
            .and(x.rows())
            .for_each(|mut yi, xi| {
                yi[0] = (xi[0] - 7.).powi(2) + xi[1] + (xi[2] - 3.).powi(2);
            });
        y
    }

    #[test]
    #[serial]
    fn test_mixint_with_function_constraint() {
        let xtypes = vec![XType::Int(0, 10), XType::Enum(3), XType::Float(-5., 5.)];
        // Function constraint expects x in folded space: [int, enum index, float]
        let fcstr = |x: &[f64], g: Option<&mut [f64]>, _u: &mut InfillObjData<f64>| {
            assert_eq!(x.len(), 3);
            assert_eq!(x[0].fract(), 0.);
            assert!([0., 1., 2.].contains(&x[1]));
            if let Some(g) = g {
                assert_eq!(g.len(), 3);
                g.copy_from_slice(&[1., 0., 1.]);
            }
            x[0] + x[2] - 4.
        };

        for optimizer in [InfillOptimizer::Cobyla, InfillOptimizer::Slsqp] {
            let res = EgorBuilder::optimize(f_mixint_fcstr)
                .subject_to_with_specs(vec![fcstr], vec![CstrSpec::Leq(0.)])
                .configure(|config| {
                    config
                        .max_iters(20)
                        .infill_optimizer(optimizer.clone())
                        .seed(42)
                })
                .min_within_mixint_space(&xtypes)
                .expect("Egor configured")
                .run()
                .expect("Minimize failure");
            println!("{optimizer:?}: res={res:?}");
            let x = res.x_opt;
            assert_eq!(x[0].fract(), 0.);
            assert!(x[0] + x[2] - 4. <= 1e-3);
        }
    }

    #[test]
    #[serial]
    fn test_mixobj_mixint_warmstart_egor_builder() {
        let outdir = "target/test_warmstart_02";
        let outfile = format!("{outdir}/{DOE_INITIAL_FILE}");
        let _ = std::fs::remove_file(format!("{outdir}/{DOE_INITIAL_FILE}"));
        let _ = std::fs::remove_file(format!("{outdir}/{DOE_FILE}"));

        let xtypes = vec![
            XType::Float(-5., 5.),
            XType::Enum(3),
            XType::Enum(2),
            XType::Ord(vec![0., 2., 3.]),
        ];
        let xlimits = as_continuous_limits::<f64>(&xtypes);

        EgorBuilder::optimize(mixobj)
            .configure(|config| config.outdir(outdir).max_iters(1).seed(42))
            .min_within_mixint_space(&xtypes)
            .expect("Egor configured")
            .run()
            .unwrap();

        // Check saved DOE has continuous (unfolded) dimension + one output
        let saved_doe: Array2<f64> = read_npy(outfile).unwrap();
        assert_eq!(saved_doe.shape()[1], xlimits.nrows() + 1);

        // Check that with no iteration, obj function is never called
        // as the DOE does not need to be evaluated!
        EgorBuilder::optimize(|_x: &ArrayView2<f64>| -> Array2<f64> {
            panic!("Should not call objective function!")
        })
        .configure(|config| config.outdir(outdir).warm_start(true).max_iters(0).seed(42))
        .min_within_mixint_space(&xtypes)
        .expect("Egor configured")
        .run()
        .unwrap();
    }

    fn branin_forrester(x: ArrayView1<f64>) -> f64 {
        let x1 = x[0] * 15.0 - 5.0;
        let x2 = x[1] * 15.0;
        (x2 - (5.1 / (4.0 * std::f64::consts::PI * std::f64::consts::PI)) * x1 * x1
            + (5.0 / std::f64::consts::PI) * x1
            - 6.0)
            .powi(2)
            + 10.0 * (1.0 - 1.0 / (8.0 * std::f64::consts::PI)) * (x1).cos()
            + 10.0
    }

    #[allow(dead_code)]
    fn branin(x: &ArrayView2<f64>) -> Array2<f64> {
        x.map_axis(ndarray::Axis(1), |xi| branin_forrester(xi.view()))
            .into_shape_with_order((x.nrows(), 1))
            .unwrap()
    }

    fn branin_with_nans(x: &ArrayView2<f64>) -> Array2<f64> {
        x.map_axis(ndarray::Axis(1), |xi| {
            if xi[0] * xi[1] >= 0.2 {
                branin_forrester(xi.view())
            } else {
                f64::NAN
            }
        })
        .into_shape_with_order((x.nrows(), 1))
        .unwrap()
    }

    #[test]
    #[serial]
    fn test_egor_with_initial_failed_points() {
        let initial_doe = Lhs::new(&array![[0.0, 1.0], [0.0, 1.0]])
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(15);
        let expected_nans = branin_with_nans(&initial_doe.view())
            .iter()
            .filter(|v| v.is_nan())
            .count();

        let res = EgorBuilder::optimize(branin_with_nans)
            .configure(|cfg| cfg.doe(&initial_doe).max_iters(0).seed(42))
            .min_within(&array![[0.0, 1.0], [0.0, 1.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize branin_with_nans");
        // Check initial failed points are stored
        assert!(res.state.surrogate.x_fail.is_some());
        assert_eq!(expected_nans, res.state.surrogate.x_fail.unwrap().nrows());
        // let x_expected = array![[0.96773, 0.20667]];
        // println!("{}", branin_with_nans(&x_expected.view()));
        // assert_abs_diff_eq!(x_expected.row(0), res.x_opt, epsilon = 5e-2);

        let res = EgorBuilder::optimize(branin_with_nans)
            .configure(|cfg| cfg.doe(&initial_doe).max_iters(1).seed(42))
            .min_within(&array![[0.0, 1.0], [0.0, 1.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize branin_with_nans");
        assert!(res.state.surrogate.x_fail.is_some());
        let x_fail = res.state.surrogate.x_fail.as_ref().unwrap();
        assert_eq!(expected_nans + 1, x_fail.nrows()); // the one iteration failed point added
        assert_eq!(x_fail.row(expected_nans), res.state.get_param().unwrap());
        let expected_valid = initial_doe.nrows() - expected_nans;
        assert_eq!(expected_valid, res.x_doe.nrows());
        assert_eq!(expected_valid, res.y_doe.nrows());
    }

    #[test]
    #[serial]
    fn test_egor_with_failsafe_failed_points() {
        const MAX_ITERS: usize = 30;
        const N_DOE: usize = 15;

        let initial_doe = Lhs::new(&array![[0.0, 1.0], [0.0, 1.0]])
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(N_DOE);

        // Branin Constraint
        // let fcstr = |x: &[f64], g: Option<&mut [f64]>, _u: &mut InfillObjData<f64>| {
        //     if let Some(g) = g {
        //         g[0] = -x[1];
        //         g[1] = -x[0];
        //     }
        //     0.2 - x[0] * x[1]
        // };

        let x_expected = array![[0.96773, 0.20667]];

        let res = EgorBuilder::optimize(branin_with_nans)
            .configure(|cfg| cfg.doe(&initial_doe).max_iters(MAX_ITERS).seed(42))
            //.subject_to(vec![fcstr])
            .min_within(&array![[0.0, 1.0], [0.0, 1.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize branin_with_nans");
        // The optimizer stalls with the explicit NaNs rejection policy
        // Only some good doe points are kept, no further point is added
        // as the optimizer wants to peek in the bad region
        assert!(N_DOE + MAX_ITERS >= res.x_doe.nrows());

        let res = EgorBuilder::optimize(branin_with_nans)
            .configure(|cfg| {
                cfg.doe(&initial_doe)
                    .max_iters(MAX_ITERS)
                    .failsafe_strategy(FailsafeStrategy::Imputation)
                    .seed(42)
            })
            //.subject_to(vec![fcstr])
            .min_within(&array![[0.0, 1.0], [0.0, 1.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize branin_with_nans");
        assert_abs_diff_eq!(x_expected.row(0), res.x_opt, epsilon = 7e-2);
        if res.state.termination_status
            == TerminationStatus::Terminated(TerminationReason::SolverConverged)
        {
            // May have less points than max iters if converged
            assert!(N_DOE + MAX_ITERS >= res.x_doe.nrows());
        } else {
            assert_eq!(N_DOE + MAX_ITERS, res.x_doe.nrows());
        }
        assert!(res.state.surrogate.x_fail.is_some());

        let res = EgorBuilder::optimize(branin_with_nans)
            .configure(|cfg| {
                cfg.doe(&initial_doe)
                    .max_iters(MAX_ITERS)
                    .failsafe_strategy(FailsafeStrategy::Viability)
                    .seed(42)
            })
            //.subject_to(vec![fcstr])
            .min_within(&array![[0.0, 1.0], [0.0, 1.0]])
            .expect("Egor should be configured")
            .run()
            .expect("Egor should minimize branin_with_nans");
        assert_abs_diff_eq!(x_expected.row(0), res.x_opt, epsilon = 7e-2);
        assert!(N_DOE + MAX_ITERS >= res.x_doe.nrows());
        assert!(res.state.surrogate.x_fail.is_some());
    }

    #[test]
    #[serial]
    fn test_egor_all_initial_points_fail() {
        let xlimits = array![[0.0, 1.0], [0.0, 1.0]];
        let initial_doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(10);

        // unconstrained
        let res = EgorBuilder::optimize(|x: &ArrayView2<f64>| {
            Array2::from_elem((x.nrows(), 1), f64::NAN)
        })
        .configure(|cfg| cfg.doe(&initial_doe).max_iters(5).seed(42))
        .min_within(&xlimits)
        .expect("Egor should be configured")
        .run();
        assert!(matches!(res, Err(EgoError::ObjectiveFunctionError(_))));

        // constrained
        let res = EgorBuilder::optimize(|x: &ArrayView2<f64>| {
            Array2::from_elem((x.nrows(), 2), f64::NAN)
        })
        .configure(|cfg| cfg.doe(&initial_doe).n_cstr(1).max_iters(5).seed(42))
        .min_within(&xlimits)
        .expect("Egor should be configured")
        .run();
        assert!(matches!(res, Err(EgoError::ObjectiveFunctionError(_))));
    }

    /// Constrained problem whose optimum lies on the border of a failure region
    fn cstr_quadratic_with_nans(x: &ArrayView2<f64>) -> Array2<f64> {
        let mut y = Array2::zeros((x.nrows(), 2));
        Zip::from(y.rows_mut())
            .and(x.rows())
            .for_each(|mut yi, xi| {
                if xi[0] * xi[1] >= 0.1 {
                    yi[0] = (xi[0] - 0.2).powi(2) + (xi[1] - 0.2).powi(2);
                    yi[1] = 0.3 - xi[0];
                } else {
                    yi.fill(f64::NAN);
                }
            });
        y
    }

    #[test]
    #[serial]
    fn test_egor_imputation_never_selects_failed_point_as_best() {
        let xlimits = array![[0.0, 1.0], [0.0, 1.0]];
        let initial_doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(10);
        for trego in [false, true] {
            let res = EgorBuilder::optimize(cstr_quadratic_with_nans)
                .configure(|cfg| {
                    cfg.doe(&initial_doe)
                        .n_cstr(1)
                        .cstr_infill(true)
                        .trego(trego)
                        .max_iters(30)
                        .failsafe_strategy(FailsafeStrategy::Imputation)
                        .seed(42)
                })
                .min_within(&xlimits)
                .expect("Egor should be configured")
                .run()
                .expect("Egor should minimize cstr_quadratic_with_nans");

            let x_fail = res.state.surrogate.x_fail.as_ref().expect("failed points");
            assert!(x_fail.nrows() > 0);
            // best point is an actually evaluated one
            assert!(res.y_opt.iter().all(|v| v.is_finite()));
            assert_abs_diff_eq!(
                cstr_quadratic_with_nans(&res.x_opt.view().insert_axis(Axis(0))).row(0),
                res.y_opt.view(),
                epsilon = 1e-12
            );
            assert!(crate::utils::is_update_ok(x_fail, &res.x_opt));
            // imputed values stay within the range of the observed values
            assert!(res.y_doe.iter().all(|v| v.is_finite()));
            let (valid_idx, invalid_idx) =
                crate::utils::filter_nans(&cstr_quadratic_with_nans(&res.x_doe.view()));
            assert!(!invalid_idx.is_empty());
            let y_valid = res.y_doe.select(Axis(0), &valid_idx);
            for &i in &invalid_idx {
                for (j, col) in y_valid.columns().into_iter().enumerate() {
                    let (lo, hi) = col
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &y| {
                            (lo.min(y), hi.max(y))
                        });
                    assert!(lo <= res.y_doe[[i, j]] && res.y_doe[[i, j]] <= hi);
                }
            }
        }
    }

    #[test]
    #[serial]
    fn test_egor_handles_objective_error_with_failsafe_by_default() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let objective_calls = calls.clone();
        let objective = move |x: &ArrayView2<f64>| -> std::result::Result<Array2<f64>, String> {
            if objective_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                Ok(x * x)
            } else {
                Err("simulated objective failure".to_string())
            }
        };

        let result = EgorBuilder::optimize(objective)
            .configure(|cfg| cfg.max_iters(1).seed(42))
            .min_within(&array![[0.0, 1.0]])
            .expect("Egor should be configured")
            .run();

        let result = result.expect("objective failure should use the failsafe by default");
        assert!(calls.load(std::sync::atomic::Ordering::Relaxed) > 1);
        assert!(result.state.surrogate.x_fail.is_some());
    }

    #[test]
    #[serial]
    fn test_egor_stops_on_objective_error_when_configured() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let objective_calls = calls.clone();
        let objective = move |x: &ArrayView2<f64>| -> std::result::Result<Array2<f64>, String> {
            if objective_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                Ok(x * x)
            } else {
                Err("simulated objective failure".to_string())
            }
        };

        let result = EgorBuilder::optimize(objective)
            .configure(|cfg| cfg.max_iters(1).stop_on_error(true).seed(42))
            .min_within(&array![[0.0, 1.0]])
            .expect("Egor should be configured")
            .run()
            .expect("objective failure should terminate optimization normally");

        assert!(calls.load(std::sync::atomic::Ordering::Relaxed) > 1);
        assert_eq!(
            result.state.termination_status,
            TerminationStatus::Terminated(TerminationReason::SolverExit(
                OBJECTIVE_FUNCTION_ERROR.to_string()
            ))
        );
    }

    // sphere function which save nb of calls in temporary file
    // then read it to fail every 5 calls, to test periodic fails
    #[test]
    #[serial]
    fn test_sphere_periodic_failures() {
        // Temp file to count calls
        let mut counter_path: PathBuf = std::env::temp_dir();
        counter_path.push("egobox_sphere_periodic_calls.txt");
        let _ = std::fs::remove_file(&counter_path);

        fn sphere_periodic_fail(
            x: &ArrayView2<f64>,
            counter_path: &PathBuf,
        ) -> std::result::Result<Array2<f64>, String> {
            // Increment counter stored in temp file
            let mut count: usize = std::fs::read_to_string(counter_path)
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(0);
            count += 1;
            let _ = std::fs::write(counter_path, count.to_string());

            // Fail every 5th call by returning an error (simulates evaluation failure)
            if count.is_multiple_of(5) {
                Err(format!("Simulated periodic failure on call {count}"))
            } else {
                let s = (x * x).sum_axis(Axis(1));
                Ok(s.insert_axis(Axis(1)))
            }
        }

        let dim = 4;
        let xlimits = Array2::from_shape_vec((dim, 2), [-10.0, 10.0].repeat(dim)).unwrap();
        let init_doe = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(dim + 1);

        // Wrap the closure to capture counter_path
        let f = |x: &ArrayView2<f64>| sphere_periodic_fail(x, &counter_path);

        let max_iters = 12usize;
        let res = EgorBuilder::optimize(f)
            .configure(|cfg| {
                cfg.doe(&init_doe)
                    .max_iters(max_iters)
                    .failsafe_strategy(FailsafeStrategy::Rejection)
                    .seed(42)
            })
            .min_within(&xlimits)
            .expect("Egor configured")
            .run()
            .expect("Egor should run with periodic failures");

        // Expect failed evaluations to have been recorded
        assert!(res.state.surrogate.x_fail.is_some());

        // Cleanup
        let _ = std::fs::remove_file(&counter_path);
    }
}
