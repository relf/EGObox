//! # EgorConfig - Optimizer Configuration
//!
//! This module provides the configuration system for the EGO optimizer.
//!
//! ## Configuration Types
//!
//! - [`EgorConfig`] - Builder for configuring the optimizer
//! - [`ValidEgorConfig`] - Validated configuration (after `.check()`)
//! - [`GpConfig`] - Gaussian Process surrogate model settings
//! - [`QEiConfig`] - Parallel (q-EI) evaluation settings
//! - [`RuntimeFlags`] - Runtime behavior flags (replaces environment variables)
//! - [`IterationStrategy`] / [`TregoStrategy`] - Trust Region EGO algorithm control
//! - [`ActivityStrategy`] / [`CooperativeActivity`] - Variable activity for CoEGO
//!
//! ## Runtime Flags
//!
//! [`RuntimeFlags`] provides programmatic control over behaviors previously controlled
//! by environment variables. This follows the Dependency Inversion Principle (DIP)
//! by injecting configuration rather than reading from global state.
//!
//! ```ignore
//! use egobox_ego::RuntimeFlags;
//!
//! // All flags disabled
//! let flags = RuntimeFlags::none();
//!
//! // Configure specific flags
//! let flags = RuntimeFlags::none()
//!     .use_gp_var_portfolio(true);
//!
//! // Or use default (reads from environment variables for backward compatibility)
//! let flags = RuntimeFlags::default();
//! ```
//!
//! ## Example
//!
//! ```ignore
//! use egobox_ego::{EgorConfig, TregoStrategy, CooperativeActivity};
//!
//! let config = EgorConfig::default()
//!     .max_iters(50)
//!     .n_doe(10)
//!     .configure_gp(|gp| gp.n_clusters(NbClusters::Auto))
//!     .configure_runtime_flags(|f| f.use_gp_var_portfolio(true))
//!     .check()?;
//!
//! // TREGO with custom parameters
//! let config = EgorConfig::default()
//!     .configure_trego(|trego| trego.beta(0.8).n_gl_steps((2, 5)))
//!     .check()?;
//!
//! // CoEGO for high-dimensional problems
//! let config = EgorConfig::default()
//!     .activity_strategy(Box::new(CooperativeActivity::new(5)))
//!     .check()?;
//! ```

use crate::utils::{EGOR_USE_GP_VAR_PORTFOLIO, EGOR_USE_STATE_RECORDING};
use crate::{HotStartMode, MooConfig, criteria::*, errors::Result, types::*};
use egobox_gp::{ParamTuning, ThetaOptimizer, ThetaTuning};
use egobox_moe::Recombination;
use egobox_moe::{CorrelationSpec, RegressionSpec};
use egobox_moe::{DesignSpace, NbClusters};
use ndarray::Array1;
use ndarray::{Array2, ArrayBase, ArrayView2, Data, Ix2};
use ndarray_rand::rand::SeedableRng;
use rand_xoshiro::Xoshiro256Plus;

use serde::{Deserialize, Serialize};

use super::activity_strategy::{ActivityStrategy, CooperativeActivity, FullActivity};
use super::iteration_strategy::{IterationStrategy, StandardEgoStrategy, TregoStrategy};

/// Default number of starts for multistart approach used for optimization
pub const EGO_GP_OPTIM_N_START: usize = 10;
/// Default number of likelihood evaluation during one internal optimization
pub const EGO_GP_OPTIM_MAX_EVAL: usize = 50;

/// GP configuration
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpConfig {
    /// Regression specification for GP models used by mixture of experts (see [egobox_moe])
    pub(crate) regression_spec: RegressionSpec,
    /// Correlation specification for GP models used by mixture of experts (see [egobox_moe])
    pub(crate) correlation_spec: CorrelationSpec,
    /// Optional dimension reduction (see [egobox_moe])
    pub(crate) kpls_dim: Option<usize>,
    /// Number of clusters used by mixture of experts (see [egobox_moe])
    /// When set to Auto the clusters are computes automatically and refreshed
    /// every 10-points (tentative) additions
    pub(crate) n_clusters: NbClusters,
    /// The mode of recombination to get the output prediction from experts prediction
    pub(crate) recombination: Recombination<f64>,
    /// Parameter tuning hint of the autocorrelation model
    pub(crate) theta_tuning: ThetaTuning<f64>,
    /// Number of starts for multistart approach used for optimization
    pub(crate) n_start: usize,
    /// Number of likelihood evaluation during one internal optimization
    pub(crate) max_eval: usize,
    /// Tuning of the noise-to-signal ratio of a gaussian noise on objective
    /// and constraints values (no noise by default)
    #[serde(default = "no_noise_ratio")]
    pub(crate) noise_ratio: ParamTuning<f64>,
    /// Optimizer of GP hyperparameters (COBYLA by default, also for configurations saved without it)
    #[serde(default)]
    pub(crate) theta_optimizer: ThetaOptimizer,
}

/// Default noise ratio tuning: no noise, GP models interpolate function values
fn no_noise_ratio() -> ParamTuning<f64> {
    ParamTuning::Fixed(0.)
}

impl Default for GpConfig {
    fn default() -> Self {
        GpConfig {
            regression_spec: RegressionSpec::CONSTANT,
            correlation_spec: CorrelationSpec::SQUAREDEXPONENTIAL,
            kpls_dim: None,
            n_clusters: NbClusters::default(),
            recombination: Recombination::Smooth(Some(1.)),
            theta_tuning: ThetaTuning::default(),
            n_start: EGO_GP_OPTIM_N_START,
            max_eval: EGO_GP_OPTIM_MAX_EVAL,
            noise_ratio: no_noise_ratio(),
            theta_optimizer: ThetaOptimizer::default(),
        }
    }
}

impl GpConfig {
    /// Sets the allowed regression models used in gaussian processes.
    pub fn regression_spec(mut self, regression_spec: RegressionSpec) -> Self {
        self.regression_spec = regression_spec;
        self
    }

    /// Sets the allowed correlation models used in gaussian processes.
    pub fn correlation_spec(mut self, correlation_spec: CorrelationSpec) -> Self {
        self.correlation_spec = correlation_spec;
        self
    }

    /// Sets the number of components to be used specifiying PLS projection is used (a.k.a KPLS method).
    pub fn kpls_dim(mut self, kpls_dim: Option<usize>) -> Self {
        self.kpls_dim = kpls_dim;
        self
    }

    /// Sets the number of components to be used specifiying PLS projection is used (a.k.a KPLS method).
    ///
    /// This is used to address high-dimensional problems typically when `nx` > 9 wher `nx` is the dimension of `x`.
    pub fn kpls(mut self, kpls_dim: usize) -> Self {
        self.kpls_dim = Some(kpls_dim);
        self
    }

    /// Sets the number of clusters used by the mixture of surrogate experts.
    pub fn n_clusters(mut self, n_clusters: NbClusters) -> Self {
        self.n_clusters = n_clusters;
        self
    }

    /// Sets the mode of recombination to get the output prediction from experts prediction
    pub fn recombination(mut self, recombination: Recombination<f64>) -> Self {
        self.recombination = recombination;
        self
    }

    /// Sets the parameter tuning hint of the autocorrelation model
    ///
    /// When theta is optimized, the initial theta is clamped within the bounds.
    pub fn theta_tuning(mut self, theta_tuning: ThetaTuning<f64>) -> Self {
        self.theta_tuning = theta_tuning;
        self
    }

    /// Sets the number of starts for multistart approach used for optimization
    pub fn n_start(mut self, n_start: usize) -> Self {
        self.n_start = n_start;
        self
    }

    /// Sets the number of likelihood evaluation during one internal optimization
    pub fn max_eval(mut self, max_eval: usize) -> Self {
        self.max_eval = max_eval;
        self
    }

    /// Sets the tuning of the noise-to-signal ratio `tau^2 / sigma^2` used by GP models,
    /// where `tau^2` is the variance of a gaussian noise on function values and `sigma^2`
    /// the GP process variance.
    ///
    /// By default the ratio is fixed to 0: GP models interpolate function values.
    /// For noisy functions, the ratio can be estimated along with GP hyperparameters, e.g.
    /// `ParamTuning::Optimized { init: 1e-2, bounds: (1e-10, 10.) }`,
    /// so that GP models smooth noisy values (see [egobox_gp::GpParams::noise_ratio]).
    pub fn noise_ratio(mut self, noise_ratio: ParamTuning<f64>) -> Self {
        self.noise_ratio = noise_ratio;
        self
    }

    /// Sets the optimizer of GP hyperparameters (see [egobox_gp::GpParams::theta_optimizer]):
    /// gradient-free COBYLA (default) or L-BFGS-B using the analytic gradient of the likelihood.
    ///
    /// L-BFGS-B usually reaches a higher likelihood, which does not always give better
    /// optimization results with few points in high dimension.
    pub fn theta_optimizer(mut self, theta_optimizer: ThetaOptimizer) -> Self {
        self.theta_optimizer = theta_optimizer;
        self
    }
}

/// A structure to handle qEI (parallel infill criterion) method parameterization
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QEiConfig {
    /// Number of points returned by EGO iteration (aka qEI Multipoint strategy)
    /// Actually as some point determination may fail (at most q_batch are returned).
    /// Not used by Thompson Sampling, which has its own (see
    /// [`crate::criteria::ThompsonSampling::batch`])
    pub(crate) batch: usize,
    /// Multipoint strategy used to get several points to be evaluated at each iteration
    pub(crate) strategy: QEiStrategy,
    /// Interval between two hyperparameters optimizations (as iteration number modulo).
    /// Only used as a periodic override when using the q-points parallel (batch > 1)
    /// strategy: within a batch, pseudo-observations make the z-score check unreliable,
    /// so hyperparameters are otherwise (re)optimized every `optmod` points. Has no
    /// effect when `batch == 1`, where the z-score-driven strategy is used instead.
    pub(crate) optmod: usize,
}

impl Default for QEiConfig {
    fn default() -> Self {
        QEiConfig {
            batch: 1,
            strategy: QEiStrategy::KrigingBeliever,
            optmod: 1,
        }
    }
}

impl QEiConfig {
    /// Sets number of parallel evaluations. Not supported with Thompson Sampling, which sets its
    /// own batch (see [`crate::criteria::ThompsonSampling::batch`])
    pub fn batch(mut self, batch: usize) -> Self {
        self.batch = batch;
        self
    }

    /// Sets the parallel infill strategy
    pub fn strategy(mut self, strategy: QEiStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Sets the number of iteration interval between two hyperparameter optimization.
    /// Only takes effect when the q-points parallel (batch > 1) strategy is used
    /// (see `batch`); otherwise theta (re)optimization is driven automatically by
    /// the data-starved/reclustering/z-score triggers.
    pub fn optmod(mut self, optmod: usize) -> Self {
        self.optmod = optmod;
        self
    }
}

/// An enum to specify CoEGO status and component number
pub enum CoegoStatus {
    /// Do not use CoEGO algorithm
    Disabled,
    /// Apply CoEGO algorithm with a specified number of groups of components
    /// meaning at most nx / n_coop components will be optimized at a time
    Enabled(usize),
}

/// Max number of iterations of EGO algorithm (aka iteration budget)
pub const EGO_DEFAULT_MAX_ITERS: usize = 20;
/// Number of restart for optimization of the infill criterion (aka multistart)
pub const EGO_DEFAULT_N_START: usize = 20;

// =============================================================================
// Runtime flags for behavior control (DIP - Dependency Inversion Principle)
// =============================================================================

/// Runtime flags controlling optimizer behavior.
///
/// These flags replace environment variable checks, allowing programmatic control
/// of runtime behavior while maintaining backward compatibility through the Default
/// implementation which reads from environment variables.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuntimeFlags {
    /// Use GP variance portfolio for infill optimization (env: EGOR_USE_GP_VAR_PORTFOLIO)
    pub use_gp_var_portfolio: bool,
    /// Enable state data recording to JSON (env: EGOR_USE_STATE_RECORDING)
    pub use_state_recording: bool,
}

impl Default for RuntimeFlags {
    /// Creates RuntimeFlags by reading from environment variables for backward compatibility.
    fn default() -> Self {
        RuntimeFlags {
            use_gp_var_portfolio: std::env::var(EGOR_USE_GP_VAR_PORTFOLIO).is_ok(),
            use_state_recording: std::env::var(EGOR_USE_STATE_RECORDING).is_ok(),
        }
    }
}

impl RuntimeFlags {
    /// Creates RuntimeFlags with all flags disabled.
    pub fn none() -> Self {
        RuntimeFlags {
            use_gp_var_portfolio: false,
            use_state_recording: false,
        }
    }

    /// Use GP variance portfolio for infill optimization.
    pub fn use_gp_var_portfolio(mut self, enabled: bool) -> Self {
        self.use_gp_var_portfolio = enabled;
        self
    }

    /// Enable state data recording to JSON.
    pub fn use_state_recording(mut self, enabled: bool) -> Self {
        self.use_state_recording = enabled;
        self
    }
}

/// Valid Egor optimizer configuration
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct ValidEgorConfig {
    /// Max number of function iterations allocated to find the optimum (aka iteration budget)
    /// Note 1 : The number of cost function evaluations is deduced using the following formula (n_doe + max_iters)
    /// Note 2 : When q_batch > 1, the number of cost function evaluations is (n_doe + max_iters * q_batch),
    /// q_batch being the Thompson Sampling batch with this infill strategy
    /// is is an upper bounds as some points may be rejected as being to close to previous ones.   
    pub(crate) max_iters: usize,
    /// Number of starts for multistart approach used for optimization
    pub(crate) n_start: usize,
    /// Number of initial doe drawn using Latin hypercube sampling
    /// Note: n_doe > 0; otherwise n_doe = max(xdim + 1, 5)
    pub(crate) n_doe: usize,
    /// Number of objectives
    /// Note: dim function output = n_obj objectives + n_cstr constraints
    #[serde(default = "default_n_obj")]
    pub(crate) n_obj: usize,
    /// Number of Constraints
    /// Note: dim function output = n_obj objectives + n_cstr constraints
    pub(crate) n_cstr: usize,
    /// Optional constraints violation tolerance meaning cstr < cstr_tol is considered valid
    pub(crate) cstr_tol: Option<Array1<f64>>,
    /// Optional constraint specifications allowing to define how each constraint
    /// should be interpreted (e.g. `c <= n`, `c >= n`, `c = n` or `n1 <= c <= n2`).
    /// When set, `n_cstr` is derived from the number of specs.
    /// Equal and Between specs expand into two internal `<= 0` constraints each.
    pub(crate) cstr_specs: Option<Vec<CstrSpec>>,
    /// Initial doe can be either \[x\] with x inputs only or an evaluated doe \[x, y\]
    /// Note: x dimension is determined using `xlimits.nrows()`
    pub(crate) doe: Option<Array2<f64>>,
    /// qEI parallel evaluation configuration
    pub(crate) qei_config: QEiConfig,
    /// General configuration for GP models used by the optimizer
    pub(crate) gp: GpConfig,
    /// Criterion to select next point to evaluate
    pub(crate) infill_criterion: Box<dyn InfillCriterion>,
    /// The optimizer used to optimize infill criterium
    pub(crate) infill_optimizer: InfillOptimizer,
    /// Specification of a target objective value which is used to stop the algorithm once reached
    pub(crate) target: f64,
    /// Optional timeout in seconds: the optimization is stopped when the elapsed time exceeds this duration
    pub(crate) timeout: Option<f64>,
    /// Directory to save intermediate results: inital doe + evalutions at each iteration
    pub(crate) outdir: Option<String>,
    /// If true use `outdir` to retrieve and start from previous results
    pub(crate) warm_start: bool,
    /// If some enable checkpointing allowing to restart for given ext_iters number of iteration from last checkpointed iteration
    pub(crate) hot_start: HotStartMode,
    /// List of x types allowing the handling of discrete input variables
    pub(crate) xtypes: Vec<XType>,
    /// Hierarchical design space, whose variable types are `xtypes`: points are
    /// corrected (excluded variables at their default value, value constraints
    /// satisfied) wherever discrete values are cast.
    ///
    /// Not serialized, so that hot start checkpoints keep their binary layout:
    /// it is restored from the running configuration when resuming.
    #[serde(skip)]
    pub(crate) design_space: Option<DesignSpace>,
    /// A random generator seed used to get reproductible results.
    pub(crate) seed: Option<u64>,
    /// Constrained infill criterion activation
    pub(crate) cstr_infill: bool,
    /// With `cstr_infill`, only the probability of feasibility drives the infill
    /// until a feasible point is found (false for configurations saved without it).
    #[serde(default)]
    pub(crate) feasibility_first: bool,
    /// Constraints criterion
    pub(crate) cstr_strategy: ConstraintStrategy,
    /// Feasibility Enhanced criterion
    pub(crate) feasibility_infill: FeasibleInfillStrategy,
    /// Failure handling strategy
    pub(crate) failsafe_strategy: FailsafeStrategy,
    /// Stop optimization when the objective function returns an error instead of applying the failsafe strategy
    pub(crate) stop_on_error: bool,
    /// Runtime behavior flags (replaces environment variable checks)
    pub(crate) runtime_flags: RuntimeFlags,
    /// Strategy controlling iteration flow (Standard EGO vs TREGO)
    pub(crate) iteration_strategy: Box<dyn IterationStrategy>,
    /// Strategy controlling variable activity (Full vs Cooperative/CoEGO)
    pub(crate) activity_strategy: Box<dyn ActivityStrategy>,
    /// Multi-objective optimization configuration (used when n_obj > 1)
    #[serde(default)]
    pub(crate) moo: MooConfig,
}

impl Default for ValidEgorConfig {
    fn default() -> Self {
        ValidEgorConfig {
            max_iters: EGO_DEFAULT_MAX_ITERS,
            n_start: EGO_DEFAULT_N_START,
            n_doe: 0,
            n_obj: 1,
            n_cstr: 0,
            cstr_tol: None,
            cstr_specs: None,
            doe: None,
            qei_config: QEiConfig::default(),
            gp: GpConfig::default(),
            infill_criterion: Box::new(LOG_EI),
            infill_optimizer: InfillOptimizer::Slsqp,
            target: f64::MIN,
            timeout: None,
            outdir: None,
            warm_start: false,
            hot_start: HotStartMode::Disabled,
            xtypes: vec![],
            design_space: None,
            seed: None,
            cstr_infill: false,
            feasibility_first: false,
            cstr_strategy: ConstraintStrategy::MeanConstraint,
            feasibility_infill: FeasibleInfillStrategy::None,
            failsafe_strategy: FailsafeStrategy::Rejection,
            stop_on_error: false,
            runtime_flags: RuntimeFlags::default(),
            iteration_strategy: Box::new(StandardEgoStrategy),
            activity_strategy: Box::new(FullActivity),
            moo: MooConfig::default(),
        }
    }
}

impl ValidEgorConfig {
    /// Check whether we are in a discrete optimization context: some
    /// variables are discrete, or a hierarchical design space is set
    pub fn discrete(&self) -> bool {
        egobox_moe::discrete(&self.xtypes) || self.design_space.is_some()
    }

    /// Points of the internal continuous (unfolded) space projected on valid
    /// values, in that same space: discrete values cast and, with a design
    /// space, excluded variables at their default value and value constraints
    /// satisfied. Unchanged for continuous problems.
    pub(crate) fn projected(&self, x: &ArrayBase<impl Data<Elem = f64>, Ix2>) -> Array2<f64> {
        crate::utils::projected(&self.xtypes, self.design_space.as_ref(), x)
    }

    /// Points of the internal space as the objective and constraint functions
    /// expect them: projected (see [`projected`](Self::projected)), then
    /// folded, with one column per variable
    pub(crate) fn to_user_space(&self, x: &ArrayBase<impl Data<Elem = f64>, Ix2>) -> Array2<f64> {
        crate::utils::to_user_space(&self.xtypes, self.design_space.as_ref(), x)
    }

    /// With a design space, corrects a point of the internal space in place
    /// and returns the internal columns of its excluded variables, along
    /// which values are fixed and gradients are zero. Without one, does
    /// nothing and returns no column.
    pub(crate) fn correct_point(&self, x: &mut [f64]) -> Vec<usize> {
        let Some(ds) = &self.design_space else {
            return vec![];
        };
        let (xcorr, included) = ds
            .correct_get_included_unfolded(&ArrayView2::from_shape((1, x.len()), &*x).unwrap())
            .expect("points of the internal space are corrected");
        x.iter_mut().zip(&xcorr).for_each(|(xi, &v)| *xi = v);
        let mut excluded = vec![];
        let mut start = 0;
        for (i, xtype) in self.xtypes.iter().enumerate() {
            let width = match xtype {
                XType::Enum(n) => *n,
                _ => 1,
            };
            if !included[[0, i]] {
                excluded.extend(start..start + width);
            }
            start += width;
        }
        excluded
    }

    /// Returns the number of internal `<= 0` constraints after expanding `cstr_specs`.
    ///
    /// When `cstr_specs` is set, Equal and Between specs each expand to 2 internal constraints.
    /// When `cstr_specs` is not set, this equals `n_cstr` (legacy behavior).
    pub fn n_internal_cstr(&self) -> usize {
        if let Some(ref specs) = self.cstr_specs {
            crate::types::n_internal_cstrs(specs)
        } else {
            self.n_cstr
        }
    }

    /// Number of objectives
    pub(crate) fn n_obj(&self) -> usize {
        self.n_obj
    }

    /// Multi-objective strategy: the configured one or the default given the number of objectives
    pub(crate) fn moo_strategy(&self) -> crate::MooStrategy {
        self.moo
            .strategy
            .clone()
            .unwrap_or_else(|| crate::moo::config::default_strategy(self.n_obj))
    }

    /// Check the configuration options compatible with Thompson Sampling infill strategy
    fn check_thompson_sampling(&self) -> Result<()> {
        let unsupported = if self.is_per_objective() {
            Some(format!(
                "several objectives with {:?} (TS only applies to one objective or ParEGO)",
                self.moo_strategy()
            ))
        } else if self.gp.n_clusters != NbClusters::fixed(1) {
            // the joint posterior is only available with one GP expert
            Some(format!(
                "{:?} clusters (single-cluster surrogates required)",
                self.gp.n_clusters
            ))
        } else if self.iteration_strategy.has_local_steps() {
            Some(format!(
                "{} iteration strategy",
                self.iteration_strategy.name()
            ))
        } else if self.activity_strategy.is_cooperative() {
            Some("CoEGO".to_string())
        } else if self.cstr_infill {
            // constraint surrogates are sampled (SCBO), not weighting the criterion
            Some("constrained infill criterion (cstr_infill)".to_string())
        } else if self.failsafe_strategy == FailsafeStrategy::Viability {
            Some("Viability failsafe strategy".to_string())
        } else if self.feasibility_infill.is_enabled() {
            Some(format!(
                "{:?} feasible infill strategy",
                self.feasibility_infill
            ))
        } else if self.runtime_flags.use_gp_var_portfolio {
            Some("GP variance portfolio".to_string())
        } else if let Some(ts) = self.infill_criterion.thompson_sampling()
            && ts.trust_regions_setting().is_some_and(|m| m > 0)
            && self.design_space.is_some()
        {
            Some("trust region with a hierarchical design space".to_string())
        } else if let Some(ts) = self.infill_criterion.thompson_sampling()
            && ts.trust_regions_setting().is_some_and(|m| m > 0)
            && self.n_obj > 1
        {
            Some("trust region with several objectives".to_string())
        } else if self.infill_criterion.thompson_sampling().is_some() && self.qei_config.batch > 1 {
            Some(format!(
                "qEI batch of {} points (set the batch with ThompsonSampling::batch)",
                self.qei_config.batch
            ))
        } else if let Some(ts) = self.infill_criterion.thompson_sampling()
            && ts.n_draws() < ts.batch_size()
        {
            Some(format!(
                "{} draws for a batch of {} points (draws >= batch required)",
                ts.n_draws(),
                ts.batch_size()
            ))
        } else {
            None
        };
        match unsupported {
            Some(feature) => Err(crate::EgoError::InvalidConfigError(format!(
                "EgorConfig invalid: {feature} is not supported with Thompson Sampling (TS) infill strategy"
            ))),
            None => Ok(()),
        }
    }

    /// Check the configuration options compatible with the STREGO global phase
    /// (see [`crate::criteria::MeanIvrGlobal`])
    fn check_global_batch(&self) -> Result<()> {
        let unsupported = if self.gp.n_clusters != NbClusters::fixed(1) {
            // the integrated variance reduction needs the posterior covariance
            Some(format!(
                "{:?} clusters (single-cluster surrogates required)",
                self.gp.n_clusters
            ))
        } else if self.qei_config.batch > 1 {
            Some(format!(
                "qEI batch of {} points (set the batch with MeanIvrGlobal::batch)",
                self.qei_config.batch
            ))
        } else if self.activity_strategy.is_cooperative() {
            Some("CoEGO".to_string())
        } else {
            None
        };
        match unsupported {
            Some(feature) => Err(crate::EgoError::InvalidConfigError(format!(
                "EgorConfig invalid: {feature} is not supported with the STREGO global phase"
            ))),
            None => Ok(()),
        }
    }

    /// Whether several objectives are scalarized into one surrogate (ParEGO)
    pub(crate) fn is_scalarized(&self) -> bool {
        self.n_obj > 1 && self.moo_strategy() == crate::MooStrategy::ParEgo
    }

    /// Whether several objectives are each modeled with a surrogate
    pub(crate) fn is_per_objective(&self) -> bool {
        self.n_obj > 1 && !self.is_scalarized()
    }

    /// Number of points evaluated per iteration: the Thompson Sampling batch with this
    /// infill strategy, the qEI one otherwise
    pub(crate) fn batch_size(&self) -> usize {
        match self.infill_criterion.thompson_sampling() {
            Some(ts) => ts.batch_size(),
            None => self.qei_config.batch,
        }
    }

    /// Number of trust regions of the Thompson Sampling candidates, 0 for global candidates
    /// (and without Thompson Sampling): the set one, by default one with continuous variables
    /// and a single objective (see [`crate::criteria::ThompsonSampling::trust_regions`])
    pub(crate) fn ts_trust_regions(&self) -> usize {
        match self.infill_criterion.thompson_sampling() {
            Some(ts) => {
                ts.trust_regions_setting()
                    .unwrap_or(if self.discrete() || self.n_obj > 1 {
                        0
                    } else {
                        1
                    })
            }
            None => 0,
        }
    }

    /// Number of surrogate models of the objective(s)
    pub(crate) fn n_obj_models(&self) -> usize {
        if self.is_per_objective() {
            self.n_obj
        } else {
            1
        }
    }

    /// Number of surrogate models: objective(s) models then constraint models
    pub(crate) fn n_surrogates(&self) -> usize {
        self.n_obj_models() + self.n_internal_cstr()
    }

    /// Number of columns of the objective function output: objectives then raw constraints
    pub(crate) fn ny_raw(&self) -> usize {
        self.n_obj + self.n_cstr
    }

    /// Max number of tries without adding a point before the solver is considered converged.
    /// With ParEGO, every weight vector is tried once.
    pub(crate) fn max_point_addition_retries(&self) -> i32 {
        let retries = crate::solver::MAX_POINT_ADDITION_RETRY;
        if self.is_scalarized() {
            retries.max(crate::moo::parego::n_weights(self.n_obj, self.moo.n_divisions) as i32)
        } else {
            retries
        }
    }

    /// Indices of the rows of `x_data` holding failed points with imputed output values: only
    /// with the failsafe imputation strategy, the other strategies never storing failed points in
    /// the data (a later successful evaluation at a failed location is then a regular point).
    /// With imputation, no other point can be that close to a stored failed point.
    pub(crate) fn imputed_rows(
        &self,
        x_data: &ndarray::ArrayBase<impl ndarray::Data<Elem = f64>, ndarray::Ix2>,
        x_fail: Option<&Array2<f64>>,
    ) -> Vec<usize> {
        if self.failsafe_strategy == FailsafeStrategy::Imputation {
            crate::utils::failed_rows(x_data, x_fail)
        } else {
            vec![]
        }
    }

    /// Number of columns of the internal output data: objectives then internal constraints
    pub(crate) fn ny_internal(&self) -> usize {
        self.n_obj + self.n_internal_cstr()
    }

    /// Checks that there is at most one configured constraint tolerance per internal
    /// constraint, `n_cstr` counting the surrogate and the function constraints
    pub(crate) fn check_cstr_tol_len(&self, n_cstr: usize) -> Result<()> {
        match self.cstr_tol.as_ref() {
            Some(cstr_tol) if cstr_tol.len() > n_cstr => {
                Err(crate::EgoError::InvalidConfigError(format!(
                    "cstr_tol length ({}) is larger than total internal constraint count ({})",
                    cstr_tol.len(),
                    n_cstr
                )))
            }
            _ => Ok(()),
        }
    }

    /// Tolerances of the constraints: the configured ones (if any) padded with
    /// [`crate::DEFAULT_CSTR_TOL`] up to `n` constraints
    pub(crate) fn cstr_tol_padded(&self, n: usize) -> Array1<f64> {
        let mut tol = self.cstr_tol.as_ref().map_or(vec![], |tol| tol.to_vec());
        if tol.len() < n {
            tol.resize(n, crate::DEFAULT_CSTR_TOL);
        }
        Array1::from_vec(tol)
    }

    /// Random generator seeded with the configured seed if any, from entropy otherwise
    pub(crate) fn rng(&self) -> Xoshiro256Plus {
        match self.seed {
            Some(seed) => Xoshiro256Plus::seed_from_u64(seed),
            None => Xoshiro256Plus::from_entropy(),
        }
    }

    /// Output values in the internal layout: objectives then internal `<= 0` constraints,
    /// i.e. raw constraint values transformed with `cstr_specs` (if any)
    pub(crate) fn to_internal_outputs(&self, y: Array2<f64>) -> Array2<f64> {
        match self.cstr_specs.as_ref() {
            Some(specs) => crate::types::transform_constraints_at(&y, self.n_obj, specs),
            None => y,
        }
    }
}

fn default_n_obj() -> usize {
    1
}

/// Egor optimizer configuration builder
#[derive(Clone, Serialize, Deserialize, Debug, Default)]
pub struct EgorConfig(ValidEgorConfig);

impl EgorConfig {
    /// Sets the infill criterion
    pub fn infill_criterion(mut self, infill_criterion: Box<dyn InfillCriterion>) -> Self {
        self.0.infill_criterion = infill_criterion;
        self
    }

    /// Sets max number of iterations to optimize the objective function
    pub fn max_iters(mut self, max_iters: usize) -> Self {
        self.0.max_iters = max_iters;
        self
    }

    /// Sets the number of runs of infill strategy optimizations (best result taken)
    pub fn n_start(mut self, n_start: usize) -> Self {
        self.0.n_start = n_start;
        self
    }

    /// Number of samples of initial LHS sampling (used when DOE not provided by the user)
    ///
    /// When 0 a number of points is computed automatically regarding the number of input variables
    /// of the function under optimization.
    pub fn n_doe(mut self, n_doe: usize) -> Self {
        self.0.n_doe = n_doe;
        self
    }

    /// Sets the number of objectives (default 1)
    ///
    /// The objective function is then expected to return rows
    /// `[obj_1, ..., obj_n_obj, cstr_1, ..., cstr_n_cstr]`.
    /// With more than one objective, the Pareto front is approximated using the strategy
    /// set with [`configure_moo`](Self::configure_moo) and retrieved with
    /// [`crate::Egor::run_pareto`] (experimental).
    pub fn n_obj(mut self, n_obj: usize) -> Self {
        self.0.n_obj = n_obj;
        self
    }

    /// Configure multi-objective optimization (used when `n_obj > 1`)
    pub fn configure_moo<F: FnOnce(MooConfig) -> MooConfig>(mut self, init: F) -> Self {
        self.0.moo = init(self.0.moo);
        self
    }

    /// Sets the number of constraint functions
    pub fn n_cstr(mut self, n_cstr: usize) -> Self {
        self.0.n_cstr = n_cstr;
        self
    }

    /// Sets the tolerance on constraints violation (`cstr < tol`)
    pub fn cstr_tol(mut self, tol: Array1<f64>) -> Self {
        self.0.cstr_tol = Some(tol);
        self
    }

    /// Sets constraint specifications allowing to define how each constraint
    /// should be interpreted.
    ///
    /// When set, `n_cstr` is automatically derived from the number of specs.
    /// Internally, all constraints are converted to `c' <= 0` form:
    /// - `CstrSpec::Leq(n)`: `c <= n` → `c - n <= 0`
    /// - `CstrSpec::Geq(n)`: `c >= n` → `n - c <= 0`
    /// - `CstrSpec::Eq(n)`: `c = n` → two constraints: `c - n <= 0` and `n - c <= 0`
    /// - `CstrSpec::Btw(lo, hi)`: `lo <= c <= hi` → two constraints: `lo - c <= 0` and `c - hi <= 0`
    ///
    /// Note: `Equal` and `Between` expand to two internal constraints each,
    /// so the number of GP surrogate models for constraints may be larger
    /// than the number of user-visible constraints.
    pub fn cstr_specs(mut self, specs: Vec<CstrSpec>) -> Self {
        self.0.cstr_specs = Some(specs);
        self
    }

    /// Sets an initial DOE \['ns', `nt`\] containing `ns` samples.
    ///
    /// Either `nt` = `nx` then only `x` input values are specified and `ns` evals are done to get y output doe values,
    /// or `nt = nx + ny` then `x = doe\[:, :nx\]` and `y = doe\[:, nx:\]` are specified
    ///
    /// When optimizing within a mixed-integer space, `x` values are given in the continuous space
    /// where an `XType::Enum` takes one column per category (see `egobox_moe::to_continuous_space`).
    pub fn doe(mut self, doe: &Array2<f64>) -> Self {
        self.0.doe = Some(doe.to_owned());
        self
    }

    /// Configure qEI parameters
    pub fn configure_qei<F: FnOnce(QEiConfig) -> QEiConfig>(mut self, init: F) -> Self {
        self.0.qei_config = init(self.0.qei_config);
        self
    }

    /// Sets the infill strategy
    pub fn infill_strategy(mut self, infill: InfillStrategy) -> Self {
        self.0.infill_criterion = match infill {
            InfillStrategy::EI => Box::new(EI),
            InfillStrategy::LogEI => Box::new(LOG_EI),
            InfillStrategy::WB2 => Box::new(WB2),
            InfillStrategy::WB2S => Box::new(WB2S),
            InfillStrategy::TS => Box::new(TS),
        };
        self
    }

    /// Sets the infill optimizer
    ///
    /// [`InfillOptimizer::Lbfgsb`] handles bound constraints only: with constraints, it requires
    /// the constrained infill criterion (see [`EgorConfig::cstr_infill`]). It is not compatible
    /// with function constraints nor with [`FailsafeStrategy::Viability`].
    pub fn infill_optimizer(mut self, optimizer: InfillOptimizer) -> Self {
        self.0.infill_optimizer = optimizer;
        self
    }

    /// Sets the configuration of the GPs
    pub fn configure_gp<F: FnOnce(GpConfig) -> GpConfig>(mut self, init: F) -> Self {
        self.0.gp = init(self.0.gp);
        self
    }

    /// Sets a known target minimum to be used as a stopping criterion
    /// (mono-objective optimization only).
    pub fn target(mut self, target: f64) -> Self {
        self.0.target = target;
        self
    }

    /// Sets a timeout in seconds: the optimization is stopped when the elapsed time exceeds this duration.
    pub fn timeout(mut self, timeout: f64) -> Self {
        self.0.timeout = Some(timeout);
        self
    }

    /// Sets a directory to write optimization history and used as search path for warm start doe
    pub fn outdir(mut self, outdir: impl Into<String>) -> Self {
        self.0.outdir = Some(outdir.into());
        self
    }

    /// Whether we start by loading last DOE saved in `outdir` as initial DOE
    pub fn warm_start(mut self, warm_start: bool) -> Self {
        self.0.warm_start = warm_start;
        self
    }

    /// Whether checkpointing is enabled allowing hot start from previous checkpointed iteration if any
    pub fn hot_start(mut self, hot_start: HotStartMode) -> Self {
        self.0.hot_start = hot_start;
        self
    }

    /// Allow to specify a seed for random number generator to allow
    /// reproducible runs.
    pub fn seed(mut self, seed: u64) -> Self {
        self.0.seed = Some(seed);
        self
    }

    /// Define design space with given x types
    pub fn xtypes(mut self, xtypes: &[XType]) -> Self {
        self.0.xtypes = xtypes.into();
        self
    }

    /// Define a hierarchical design space, along with its x types
    pub(crate) fn design_space(mut self, design_space: Option<DesignSpace>) -> Self {
        if let Some(ds) = &design_space {
            self.0.xtypes = ds.xtypes().to_vec();
        }
        self.0.design_space = design_space;
        self
    }

    /// Activate or deactivate TREGO method.
    ///
    /// When `activated` is true, sets the iteration strategy to [`TregoStrategy`] with
    /// default parameters. When false, resets to [`StandardEgoStrategy`].
    ///
    /// For custom TREGO parameters, use [`configure_trego`](Self::configure_trego) or
    /// [`iteration_strategy`](Self::iteration_strategy) directly.
    pub fn trego(mut self, activated: bool) -> Self {
        if activated {
            self.0.iteration_strategy = Box::new(TregoStrategy::default());
        } else {
            self.0.iteration_strategy = Box::new(StandardEgoStrategy);
        }
        self
    }

    /// Configure TREGO parameters. TREGO is automatically activated by this method.
    ///
    /// The closure receives a [`TregoStrategy`] for configuration.
    ///
    /// # Example
    /// ```ignore
    /// use egobox_ego::EgorConfig;
    ///
    /// let config = EgorConfig::default()
    ///     .configure_trego(|trego| trego.beta(0.8).n_gl_steps((2, 5)));
    /// ```
    ///
    /// For direct strategy configuration, use [`iteration_strategy`](Self::iteration_strategy).
    pub fn configure_trego<F: FnOnce(TregoStrategy) -> TregoStrategy>(mut self, init: F) -> Self {
        self.0.iteration_strategy = Box::new(init(TregoStrategy::default()));
        self
    }

    /// Sets the iteration strategy directly.
    ///
    /// This is the preferred way to configure algorithm variants like TREGO.
    ///
    /// # Example
    /// ```ignore
    /// use egobox_ego::{EgorConfig, TregoStrategy};
    ///
    /// let config = EgorConfig::default()
    ///     .iteration_strategy(Box::new(TregoStrategy::default().beta(0.8)));
    /// ```
    pub fn iteration_strategy(mut self, strategy: Box<dyn IterationStrategy>) -> Self {
        self.0.iteration_strategy = strategy;
        self
    }

    /// Activate CoEGO method.
    ///
    /// When enabled, sets the activity strategy to [`CooperativeActivity`] with the
    /// specified number of groups. When disabled, resets to [`FullActivity`].
    ///
    /// For direct strategy configuration, use [`activity_strategy`](Self::activity_strategy).
    pub fn coego(mut self, status: CoegoStatus) -> Self {
        match status {
            CoegoStatus::Disabled => {
                self.0.activity_strategy = Box::new(FullActivity);
            }
            CoegoStatus::Enabled(n) => {
                self.0.activity_strategy = Box::new(CooperativeActivity::new(n));
            }
        }
        self
    }

    /// Sets the activity strategy directly.
    ///
    /// This is the preferred way to configure variable grouping strategies like CoEGO.
    ///
    /// # Example
    /// ```ignore
    /// use egobox_ego::{EgorConfig, CooperativeActivity};
    ///
    /// let config = EgorConfig::default()
    ///     .activity_strategy(Box::new(CooperativeActivity::new(5)));
    /// ```
    pub fn activity_strategy(mut self, strategy: Box<dyn ActivityStrategy>) -> Self {
        self.0.activity_strategy = strategy;
        self
    }

    /// Activate constrained infill criterion
    ///
    /// The infill criterion is weighted by the probability of feasibility of the constraint
    /// surrogates which are then not handled by the infill optimizer, allowing the use of
    /// [`InfillOptimizer::Lbfgsb`].
    pub fn cstr_infill(mut self, activated: bool) -> Self {
        self.0.cstr_infill = activated;
        self
    }

    /// Sets how the constrained infill criterion (see [`EgorConfig::cstr_infill`]) searches
    /// while no feasible point is known yet.
    ///
    /// * `false` (default): the infill criterion weighted by the probability of feasibility
    ///   of the constraint surrogates is used from the first iteration.
    /// * `true`: only the probability of feasibility drives the infill until a feasible point
    ///   is found, then the weighted infill criterion is used. It may help when finding
    ///   a feasible point is the hard part of the problem, at the cost of a slower decrease
    ///   of the objective.
    ///
    /// Has no effect when `cstr_infill` is not activated.
    pub fn feasibility_first(mut self, enabled: bool) -> Self {
        self.0.feasibility_first = enabled;
        self
    }

    /// Sets the constraint modeling strategy
    pub fn cstr_strategy(mut self, cstr_strategy: ConstraintStrategy) -> Self {
        self.0.cstr_strategy = cstr_strategy;
        self
    }

    /// Sets the objective evaluation failure handling strategy
    pub fn failsafe_strategy(mut self, failsafe_strategy: FailsafeStrategy) -> Self {
        self.0.failsafe_strategy = failsafe_strategy;
        self
    }

    /// Sets whether an objective function error terminates optimization.
    ///
    /// When false, objective function errors are handled according to [`FailsafeStrategy`].
    pub fn stop_on_error(mut self, stop_on_error: bool) -> Self {
        self.0.stop_on_error = stop_on_error;
        self
    }

    /// Sets the feasibility enhanced infill strategy
    ///
    /// This enables the Feasibility Enhanced Expected Improvement (EFI_FE) acquisition
    /// function from Tfaily et al. (2024) for handling hidden constraints in Bayesian
    /// optimization.
    pub fn feasible_infill_strategy(mut self, strategy: FeasibleInfillStrategy) -> Self {
        self.0.feasibility_infill = strategy;
        self
    }

    /// Configure runtime behavior flags.
    ///
    /// These flags control various runtime behaviors that were previously
    /// controlled by environment variables. Using this method allows
    /// programmatic control without relying on environment.
    ///
    /// # Example
    /// ```ignore
    /// config.configure_runtime_flags(|flags| flags
    ///     .use_gp_var_portfolio(true))
    /// ```
    pub fn configure_runtime_flags<F: FnOnce(RuntimeFlags) -> RuntimeFlags>(
        mut self,
        init: F,
    ) -> Self {
        self.0.runtime_flags = init(self.0.runtime_flags);
        self
    }

    /// Checks and wraps an EgorConfig
    pub fn check(self) -> Result<ValidEgorConfig> {
        let mut config = self.0;
        config.iteration_strategy.check().map_err(invalid)?;
        config.check_constraints()?;
        config.check_theta_lengths()?;
        config.fix_hyperparameters_without_optimization();
        config.check_design_space()?;
        config.check_objectives()?;
        config.check_infill()?;
        Ok(config)
    }
}

/// Error of an invalid configuration
fn invalid(msg: impl std::fmt::Display) -> crate::EgoError {
    crate::EgoError::InvalidConfigError(format!("EgorConfig invalid: {msg}"))
}

/// Checks of [`EgorConfig::check`], possibly adjusting the configuration
impl ValidEgorConfig {
    /// Constraints: number of constraints derived from their specifications if any,
    /// one tolerance at least per constraint
    fn check_constraints(&mut self) -> Result<()> {
        log::info!("n_cstr: {}, cstr_specs: {:?}", self.n_cstr, self.cstr_specs);

        // When cstr_specs is set, derive internal n_cstr and validate
        if let Some(ref specs) = self.cstr_specs {
            // If n_cstr is set and does not match the number of specs, return an error
            if self.n_cstr != specs.len() && self.n_cstr != 0 {
                return Err(invalid(format!(
                    "n_cstr ({}) does not match cstr_specs length ({}). \
                     When using cstr_specs, n_cstr is derived automatically.",
                    self.n_cstr,
                    specs.len()
                )));
            }
            self.n_cstr = specs.len();
        }

        // Check cstr_tol length if any
        let n_eff_cstr = self.n_internal_cstr();
        if n_eff_cstr > 0
            && let Some(cstr_tol) = self.cstr_tol.as_ref()
            && cstr_tol.len() < n_eff_cstr
        {
            return Err(invalid(format!(
                "cstr_tol length ({}) is smaller than effective surrogate constraint count ({})",
                cstr_tol.len(),
                n_eff_cstr
            )));
        }
        Ok(())
    }

    /// Initial theta and its bounds: one value, or one per input of the GP models
    /// (the columns of the continuous relaxation) or per PLS component
    fn check_theta_lengths(&self) -> Result<()> {
        if self.xtypes.is_empty() {
            return Ok(());
        }
        let dim = self
            .gp
            .kpls_dim
            .unwrap_or_else(|| egobox_moe::as_continuous_limits::<f64>(&self.xtypes).nrows());
        let init = self.gp.theta_tuning.init().len();
        let bounds = crate::utils::theta_bounds(&self.gp.theta_tuning).len();
        let expected = if dim == 1 {
            "1 value".to_string()
        } else {
            format!("1 or {dim} values (one per input, or per PLS component with kpls_dim)")
        };
        for (what, n) in [("theta init", init), ("theta bounds", bounds)] {
            if n != 1 && n != dim {
                return Err(invalid(format!("{what} should have {expected}, got {n}")));
            }
        }
        Ok(())
    }

    /// GP hyperparameters (theta, noise ratio) fixed to their initial value when they are
    /// not optimized (`n_start` is 0)
    fn fix_hyperparameters_without_optimization(&mut self) {
        if self.gp.n_start == 0 {
            log::info!(
                "n_start is 0, setting theta value to {}",
                self.gp.theta_tuning.init()
            );
            self.gp.theta_tuning = self.gp.theta_tuning.to_fixed();
            if let ParamTuning::Optimized { init, bounds: _ } = self.gp.noise_ratio {
                log::info!("n_start is 0, setting noise ratio value to {init}");
                self.gp.noise_ratio = ParamTuning::Fixed(init);
            }
        }
    }

    /// Hierarchical design space and cooperative activity (CoEGO) options
    fn check_design_space(&self) -> Result<()> {
        // CoEGO groups and the configurations of a hierarchical design space both
        // drive the infill optimization, and are exclusive (see the optional PR 11
        // of the hierarchical roadmap for combining them)
        if self.activity_strategy.is_cooperative() && self.design_space.is_some() {
            return Err(invalid(
                "CoEGO (activity strategy) is not supported with a hierarchical design space",
            ));
        }

        // With a hierarchical design space which has decreed variables, surrogates
        // use the algebraic kernel when the GP options allow it, otherwise they impute
        // excluded variables with their default value (see
        // `MixintGpMixtureParams::design_space`)
        if self
            .design_space
            .as_ref()
            .is_some_and(DesignSpace::has_decreed)
            && let Some(option) = egobox_moe::algebraic_kernel_unsupported_option(
                self.gp.correlation_spec,
                &self.gp.n_clusters,
                self.gp.kpls_dim,
                &egobox_moe::GpType::FullGp,
            )
        {
            log::warn!(
                "Hierarchical design space with {option}: surrogates impute excluded \
                 variables instead of using the algebraic kernel"
            );
        }

        // When both CoEGO and KPLS are enabled, KPLS takes priority for GP training
        // (full theta optimization in reduced PLS space) while CoEGO is used for
        // infill criterion optimization (partial x-space search).
        if self.activity_strategy.is_cooperative() && self.gp.kpls_dim.is_some() {
            log::info!(
                "CoEGO and KPLS both enabled: KPLS will be used for GP training, \
                 CoEGO for infill criterion optimization"
            );
        }
        Ok(())
    }

    /// Number of objectives and options supported with several objectives
    fn check_objectives(&mut self) -> Result<()> {
        if self.n_obj == 0 {
            return Err(invalid("n_obj should be at least 1"));
        }
        self.moo.check().map_err(invalid)?;
        if self.n_obj > 1 {
            if let Some(feature) = self.unsupported_with_several_objectives() {
                return Err(invalid(format!(
                    "{feature} is not supported with several objectives (n_obj = {})",
                    self.n_obj
                )));
            }
            if self.runtime_flags.use_gp_var_portfolio {
                log::warn!("GP variance portfolio is ignored with several objectives");
                self.runtime_flags.use_gp_var_portfolio = false;
            }
        }
        Ok(())
    }

    /// Option which is not supported with several objectives, if any
    fn unsupported_with_several_objectives(&self) -> Option<String> {
        if self.iteration_strategy.has_local_steps() {
            Some(format!(
                "{} iteration strategy",
                self.iteration_strategy.name()
            ))
        } else if self.activity_strategy.is_cooperative() {
            Some("CoEGO".to_string())
        } else if self.target > f64::MIN {
            // no target: f64::MIN (default) or f64::NEG_INFINITY
            Some("target".to_string())
        } else if self.failsafe_strategy == FailsafeStrategy::Imputation && self.is_scalarized() {
            Some("Imputation failsafe strategy with ParEGO (use EIM or EHVI)".to_string())
        } else if matches!(
            self.moo_strategy(),
            crate::MooStrategy::Ehvi | crate::MooStrategy::QEhvi | crate::MooStrategy::LogEhvi
        ) && self.n_obj > crate::moo::ehvi::MAX_EHVI_OBJECTIVES
        {
            Some(format!(
                "{:?} with more than {} objectives (use EIM)",
                self.moo_strategy(),
                crate::moo::ehvi::MAX_EHVI_OBJECTIVES
            ))
        } else if matches!(
            self.moo_strategy(),
            crate::MooStrategy::QEhvi | crate::MooStrategy::Pots
        ) && self.gp.n_clusters != NbClusters::fixed(1)
        {
            Some(format!(
                "{:?} with {:?} clusters (single-cluster surrogates required)",
                self.moo_strategy(),
                self.gp.n_clusters
            ))
        } else if self.moo_strategy() == crate::MooStrategy::QEhvi
            && self.qei_config.batch > crate::moo::qehvi::MAX_QEHVI_BATCH
        {
            Some(format!(
                "QEhvi with a batch of {} points (at most {})",
                self.qei_config.batch,
                crate::moo::qehvi::MAX_QEHVI_BATCH
            ))
        } else if self.feasibility_infill.is_enabled() && !self.is_scalarized() {
            Some(format!(
                "{:?} feasible infill strategy with {:?}",
                self.feasibility_infill,
                self.moo_strategy()
            ))
        } else {
            None
        }
    }

    /// Infill criterion and infill optimizer options
    fn check_infill(&self) -> Result<()> {
        // Feasible infill strategy not implemented for LogEI
        if self.feasibility_infill.is_enabled() && self.infill_criterion.composition().is_log() {
            return Err(crate::EgoError::InvalidConfigError(format!(
                "Feasible infill strategy {:?} is not implemented for LogEI criterion. Consider using EI, WB2 or WB2S instead.",
                self.feasibility_infill
            )));
        }

        if self.infill_criterion.thompson_sampling().is_some() {
            self.check_thompson_sampling()?;
        }

        if self.iteration_strategy.global_batch().is_some() {
            self.check_global_batch()?;
        }

        // L-BFGS-B handles bound constraints only
        if self.infill_optimizer == InfillOptimizer::Lbfgsb {
            if !self.cstr_infill && self.n_internal_cstr() > 0 {
                return Err(invalid(
                    "L-BFGS-B infill optimizer cannot handle constraint \
                     surrogates as optimizer constraints: use the constrained infill criterion \
                     (cstr_infill), or SLSQP or COBYLA",
                ));
            }
            if self.failsafe_strategy == FailsafeStrategy::Viability {
                return Err(invalid(
                    "L-BFGS-B infill optimizer cannot handle the viability \
                     constraint of the Viability failsafe strategy, use SLSQP or COBYLA",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CoegoStatus, EgoError, FailsafeStrategy, FeasibleInfillStrategy, InfillStrategy, to_xtypes,
    };
    use ndarray::{Array1, array};

    /// Configuration checked for one input within [0, 25]
    fn checked(config: EgorConfig) -> Result<ValidEgorConfig> {
        config.xtypes(&to_xtypes(&array![[0.0, 25.0]])).check()
    }

    #[test]
    fn test_ts_trust_regions_default() {
        let ts = || EgorConfig::default().infill_strategy(InfillStrategy::TS);
        let regions = |config: EgorConfig, xtypes: &[XType]| {
            config.xtypes(xtypes).check().unwrap().ts_trust_regions()
        };
        let float = [XType::Float(0., 25.)];
        let int = [XType::Int(0, 25)];
        // one region with continuous variables and a single objective
        assert_eq!(regions(ts(), &float), 1);
        // global candidates with discrete variables or several objectives
        assert_eq!(regions(ts(), &int), 0);
        let parego = ts()
            .n_obj(2)
            .configure_moo(|moo| moo.strategy(crate::MooStrategy::ParEgo));
        assert_eq!(regions(parego, &float), 0);
        // the set number otherwise
        let set = |m| {
            EgorConfig::default().infill_criterion(Box::new(
                crate::criteria::ThompsonSampling::default().trust_regions(m),
            ))
        };
        assert_eq!(regions(set(0), &float), 0);
        assert_eq!(regions(set(3), &int), 3);
        // no Thompson Sampling
        assert_eq!(regions(EgorConfig::default(), &float), 0);
    }

    #[test]
    fn test_invalid_ts_configs() {
        let invalid = |configure: fn(EgorConfig) -> EgorConfig| {
            let res = checked(configure(
                EgorConfig::default().infill_strategy(InfillStrategy::TS),
            ));
            matches!(res, Err(EgoError::InvalidConfigError(msg)) if msg.contains("Thompson Sampling"))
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
        // fewer draws than batch points
        assert!(invalid(|cfg| {
            cfg.infill_criterion(Box::new(
                crate::criteria::ThompsonSampling::default()
                    .draws(2)
                    .batch(3),
            ))
        }));
        assert!(!invalid(|cfg| {
            cfg.infill_criterion(Box::new(
                crate::criteria::ThompsonSampling::default()
                    .draws(3)
                    .batch(3),
            ))
        }));
        // TS has its own batch: a qEI batch is refused, pointing to it
        let qei_batch = checked(
            EgorConfig::default()
                .infill_strategy(InfillStrategy::TS)
                .configure_qei(|qei| qei.batch(3)),
        );
        assert!(
            matches!(qei_batch, Err(EgoError::InvalidConfigError(msg)) if msg.contains("ThompsonSampling::batch"))
        );
        assert!(!invalid(|cfg| cfg.configure_qei(|qei| qei.optmod(2))));
        assert!(!invalid(|cfg| cfg
            .n_obj(2)
            .configure_moo(|moo| moo.strategy(crate::MooStrategy::ParEgo))));
        // trust region: neither hierarchical design spaces nor several objectives
        let trust_region = || {
            EgorConfig::default().infill_criterion(Box::new(
                crate::criteria::ThompsonSampling::default().trust_regions(3),
            ))
        };
        let ts_error = |res: Result<_>| matches!(res, Err(EgoError::InvalidConfigError(msg)) if msg.contains("trust region"));
        let ds = DesignSpace::new(&[XType::Float(0., 1.), XType::Float(0., 1.)]);
        assert!(ts_error(checked(trust_region().design_space(Some(ds)))));
        assert!(ts_error(checked(
            trust_region()
                .n_obj(2)
                .configure_moo(|moo| moo.strategy(crate::MooStrategy::ParEgo))
        )));
        assert!(checked(trust_region()).is_ok());
    }

    #[test]
    fn test_theta_tuning_lengths() {
        // Initial theta and bounds: one value, or one per input of the GP models
        // (the 4 columns of the relaxed Float and Enum(3) variables) or per PLS
        // component
        let xtypes = [XType::Float(0., 25.), XType::Enum(3)];
        let config = |tuning: ThetaTuning<f64>, kpls_dim: Option<usize>| {
            EgorConfig::default()
                .configure_gp(|gp| gp.theta_tuning(tuning).kpls_dim(kpls_dim))
                .xtypes(&xtypes)
                .check()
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
        let res = checked(EgorConfig::default().configure_trego(|trego| trego.beta_uncertain(0.5)));
        assert!(matches!(res, Err(EgoError::InvalidConfigError(_))));
    }

    #[test]
    fn test_invalid_moo_configs() {
        let invalid = |configure: fn(MooConfig) -> MooConfig| {
            let res = checked(EgorConfig::default().n_obj(2).configure_moo(configure));
            matches!(res, Err(EgoError::InvalidConfigError(msg)) if msg.contains("MOO"))
        };
        assert!(invalid(|moo| moo.n_divisions(0)));
        assert!(invalid(|moo| moo.rho(-1.)));
        assert!(invalid(|moo| moo.hv_stop(1e-3, 0)));
        assert!(!invalid(|moo| moo.hv_stop(1e-3, 2)));
    }

    #[test]
    fn test_no_target_with_several_objectives() {
        // no target: f64::MIN (default) or f64::NEG_INFINITY
        assert!(checked(EgorConfig::default().n_obj(2)).is_ok());
        assert!(checked(EgorConfig::default().n_obj(2).target(f64::NEG_INFINITY)).is_ok());
        assert!(matches!(
            checked(EgorConfig::default().n_obj(2).target(-1.)),
            Err(EgoError::InvalidConfigError(msg)) if msg.contains("target")
        ));
    }

    #[test]
    fn test_gp_config_theta_optimizer_serialization() {
        let gp_config = GpConfig::default().theta_optimizer(crate::ThetaOptimizer::Lbfgsb);
        let mut value = serde_json::to_value(&gp_config).unwrap();
        assert_eq!(value["theta_optimizer"], "Lbfgsb");
        let loaded: GpConfig = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(loaded.theta_optimizer, crate::ThetaOptimizer::Lbfgsb);

        // configurations saved before theta optimizer introduction load with COBYLA
        value.as_object_mut().unwrap().remove("theta_optimizer");
        let loaded: GpConfig = serde_json::from_value(value).unwrap();
        assert_eq!(loaded.theta_optimizer, crate::ThetaOptimizer::Cobyla);
    }

    #[test]
    fn test_egor_config_feasibility_first_serialization() {
        let config = EgorConfig::default().feasibility_first(true);
        let mut value = serde_json::to_value(&config).unwrap();
        assert_eq!(value["feasibility_first"], true);
        let loaded: EgorConfig = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(&loaded).unwrap()["feasibility_first"],
            true
        );

        // configurations saved before feasibility_first introduction load with false
        value.as_object_mut().unwrap().remove("feasibility_first");
        let loaded: EgorConfig = serde_json::from_value(value).unwrap();
        assert_eq!(
            serde_json::to_value(&loaded).unwrap()["feasibility_first"],
            false
        );
    }

    #[test]
    fn test_gp_config_without_noise_ratio_deserialization() {
        let mut value = serde_json::to_value(GpConfig::default()).unwrap();
        value.as_object_mut().unwrap().remove("noise_ratio");
        let gp_config: GpConfig = serde_json::from_value(value).unwrap();
        assert_eq!(gp_config.noise_ratio, ParamTuning::Fixed(0.));
    }
}
