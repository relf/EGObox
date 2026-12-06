use crate::correlation_models::CorrelationModel;
use crate::errors::{GpError, Result};
use crate::mean_models::RegressionModel;
use crate::{Cancellation, GP_OPTIM_MAX_EVAL, GP_OPTIM_MIN_EVAL, GP_OPTIM_N_START};
use linfa::{Float, ParamGuard};

use ndarray::{Array1, array};
#[cfg(feature = "serializable")]
use serde::{Deserialize, Serialize};

/// An enum to represent a n-dim hyper parameter tuning
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serializable", derive(Serialize, Deserialize))]
pub enum ThetaTuning<F: Float> {
    /// Constant parameter (ie given not estimated)
    Fixed(Array1<F>),
    /// Parameter is optimized between given bounds (lower, upper) starting from the inital guess
    Full {
        /// Initial guess for the parameter
        init: Array1<F>,
        /// Bounds for the parameter array(lower, upper)
        bounds: Array1<(F, F)>,
    },
    /// Parameter is partially optimized on specified active components
    Partial {
        /// Initial guess for the parameter
        init: Array1<F>,
        /// Bounds for the parameter array(lower, upper)
        bounds: Array1<(F, F)>,
        /// Active components for the parameter optimization
        active: Vec<usize>,
    },
}

impl<F: Float> Default for ThetaTuning<F> {
    fn default() -> Self {
        ThetaTuning::Full {
            init: array![F::cast(ThetaTuning::<F>::DEFAULT_INIT)],
            bounds: array![(
                F::cast(ThetaTuning::<F>::DEFAULT_BOUNDS.0),
                F::cast(ThetaTuning::<F>::DEFAULT_BOUNDS.1),
            )],
        }
    }
}

impl<F: Float> ThetaTuning<F> {
    /// Default initial theta value
    pub const DEFAULT_INIT: f64 = 1e-1;
    /// Default bounds for theta values, whatever the input dimension.
    ///
    /// With about 100 inputs or more, a higher lower bound such as `2e-2` may improve
    /// Egor optimization results.
    pub const DEFAULT_BOUNDS: (f64, f64) = (1e-2, 1e1);

    /// Get initial theta value
    pub fn init(&self) -> &Array1<F> {
        match self {
            ThetaTuning::Full { init, bounds: _ } => init,
            ThetaTuning::Partial {
                init,
                active: _,
                bounds: _,
            } => init,
            ThetaTuning::Fixed(init) => init,
        }
    }

    /// Get bounds for theta value
    pub fn bounds(&self) -> Option<&Array1<(F, F)>> {
        match self {
            ThetaTuning::Full { init: _, bounds } => Some(bounds),
            ThetaTuning::Partial {
                init: _,
                active: _,
                bounds,
            } => Some(bounds),
            ThetaTuning::Fixed(_) => None,
        }
    }

    /// Convert to fixed theta tuning with the same initial theta value
    pub fn to_fixed(&self) -> Self {
        ThetaTuning::Fixed(self.init().clone())
    }

    /// Check if theta tuning is fixed
    pub fn is_fixed(&self) -> bool {
        matches!(self, ThetaTuning::Fixed(_))
    }
}

/// Tuning of a scalar hyperparameter: either fixed or optimized within bounds
/// (e.g. the noise variance of a sparse GP or the noise ratio of a GP)
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serializable", derive(Serialize, Deserialize))]
pub enum ParamTuning<F: Float> {
    /// Constant parameter (ie given not estimated)
    Fixed(F),
    /// Parameter is optimized between given bounds (lower, upper) starting from the inital guess
    Optimized {
        /// Initial guess parameter value
        init: F,
        /// Bounds of the optimized parameter (lower, upper)
        bounds: (F, F),
    },
}
impl<F: Float> Default for ParamTuning<F> {
    fn default() -> ParamTuning<F> {
        Self::Optimized {
            init: F::cast(1e-2),
            bounds: (F::cast(100.0) * F::epsilon(), F::cast(1e10)),
        }
    }
}

/// Optimizer used to tune GP hyperparameters (theta and noise ratio) by maximizing
/// the likelihood
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serializable", derive(Serialize, Deserialize))]
pub enum ThetaOptimizer {
    /// Gradient-free COBYLA optimizer
    #[default]
    Cobyla,
    /// Gradient-based L-BFGS-B optimizer using the analytic gradient of the likelihood.
    ///
    /// Its likelihood evaluations budget is the COBYLA one scaled by
    /// [`ThetaOptimizer::max_eval_factor`], one evaluation also computing the gradient:
    /// the training takes about the COBYLA time.
    /// Its steps change each log10 hyperparameter by at most half a decade.
    /// It usually reaches a higher likelihood than COBYLA, which does not always give a
    /// better prediction with few training points.
    /// Falls back to COBYLA when the correlation model does not provide derivatives
    /// wrt theta (see [`CorrelationModel::supports_theta_grad`]).
    Lbfgsb,
}

impl ThetaOptimizer {
    /// Factor applied to the COBYLA likelihood evaluations budget of an optimization start
    /// (see [`GpParams::max_eval`]): 1 for COBYLA, 0.5 for L-BFGS-B whose evaluation also
    /// computes the gradient (about 1.7 times the cost of a likelihood alone), so that
    /// both optimizers take about the same time.
    pub const fn max_eval_factor(self) -> f64 {
        match self {
            ThetaOptimizer::Cobyla => 1.0,
            ThetaOptimizer::Lbfgsb => 0.5,
        }
    }

    /// Likelihood evaluations budget of an optimization start given the COBYLA one,
    /// scaled by [`ThetaOptimizer::max_eval_factor`] (at least one evaluation)
    pub fn max_eval(self, cobyla_max_eval: usize) -> usize {
        ((cobyla_max_eval as f64 * self.max_eval_factor()).ceil() as usize).max(1)
    }
}

/// A set of validated GP parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serializable",
    derive(Serialize, Deserialize),
    serde(bound(
        serialize = "F: Serialize, Mean: Serialize, Corr: Serialize",
        deserialize = "F: Deserialize<'de>, Mean: Deserialize<'de>, Corr: Deserialize<'de>"
    ))
)]
pub struct GpValidParams<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>> {
    /// Parameter tuning hint of the autocorrelation model
    pub(crate) theta_tuning: ThetaTuning<F>,
    /// Regression model representing the mean(x)
    pub(crate) mean: Mean,
    /// Correlation model representing the spatial correlation between errors at e(x) and e(x')
    pub(crate) corr: Corr,
    /// Optionally apply dimension reduction (KPLS) or not
    pub(crate) kpls_dim: Option<usize>,
    /// Number of internal likelihood optimization restart
    pub(crate) n_start: usize,
    /// Max number of internal likelihood evaluation during optimization
    pub(crate) max_eval: usize,
    /// Parameter to improve numerical stability
    pub(crate) nugget: F,
    /// Tuning of the noise-to-signal ratio `tau^2 / sigma^2` of a homoscedastic
    /// gaussian noise on training outputs (no noise by default, i.e. interpolation)
    #[cfg_attr(feature = "serializable", serde(default = "no_noise_ratio"))]
    pub(crate) noise_ratio: ParamTuning<F>,
    /// Optimizer of the hyperparameters (COBYLA by default, also for models saved without it)
    #[cfg_attr(feature = "serializable", serde(default))]
    pub(crate) theta_optimizer: ThetaOptimizer,
    /// Request to stop the training early (run-time hook, not serialized)
    #[cfg_attr(feature = "serializable", serde(skip))]
    pub(crate) cancellation: Cancellation,
    /// Groups of input columns measured together by the correlation model, with
    /// the Euclidean norm of their differences: `groups[j]` is the group of
    /// column `j` (saved with the trained model, which needs it to predict;
    /// models saved without it have no groups)
    #[cfg_attr(feature = "serializable", serde(default))]
    pub(crate) theta_groups: Option<Vec<usize>>,
    /// Input columns centered but not divided by their standard deviation
    /// (training option, not serialized: the trained model's normalization
    /// holds it)
    #[cfg_attr(feature = "serializable", serde(skip))]
    pub(crate) unscaled_columns: Vec<usize>,
}

/// Default noise ratio tuning: no noise, the GP interpolates training outputs
pub(crate) fn no_noise_ratio<F: Float>() -> ParamTuning<F> {
    ParamTuning::Fixed(F::zero())
}

impl<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>> Default
    for GpValidParams<F, Mean, Corr>
{
    fn default() -> GpValidParams<F, Mean, Corr> {
        GpValidParams {
            theta_tuning: ThetaTuning::default(),
            mean: Mean::default(),
            corr: Corr::default(),
            kpls_dim: None,
            n_start: GP_OPTIM_N_START,
            max_eval: GP_OPTIM_MAX_EVAL,
            nugget: F::cast(100.0) * F::epsilon(),
            noise_ratio: no_noise_ratio(),
            theta_optimizer: ThetaOptimizer::default(),
            cancellation: Cancellation::default(),
            theta_groups: None,
            unscaled_columns: vec![],
        }
    }
}

impl<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>> GpValidParams<F, Mean, Corr> {
    /// Get mean model  
    pub fn mean(&self) -> &Mean {
        &self.mean
    }

    /// Get correlation corr k(x, x')
    pub fn corr(&self) -> &Corr {
        &self.corr
    }

    /// Get starting theta value for optimization
    pub fn theta_tuning(&self) -> &ThetaTuning<F> {
        &self.theta_tuning
    }

    /// Get number of components used by PLS
    pub fn kpls_dim(&self) -> Option<&usize> {
        self.kpls_dim.as_ref()
    }

    /// Get the number of internal optimization restart
    pub fn n_start(&self) -> usize {
        self.n_start
    }

    /// Get the max number of internal likelihood evaluations during one optimization
    pub fn max_eval(&self) -> usize {
        self.max_eval
    }

    /// Get number of components used by PLS
    pub fn nugget(&self) -> F {
        self.nugget
    }

    /// Get the noise-to-signal ratio tuning
    pub fn noise_ratio(&self) -> &ParamTuning<F> {
        &self.noise_ratio
    }

    /// Get the optimizer of the hyperparameters
    pub fn theta_optimizer(&self) -> ThetaOptimizer {
        self.theta_optimizer
    }

    /// Get the request to stop the training early
    pub fn cancellation(&self) -> &Cancellation {
        &self.cancellation
    }

    /// Get the groups of input columns sharing one theta component, if any
    pub fn theta_groups(&self) -> Option<&[usize]> {
        self.theta_groups.as_deref()
    }

    /// Get the input columns centered but not scaled
    pub fn unscaled_columns(&self) -> &[usize] {
        &self.unscaled_columns
    }

    /// Number of theta components: the PLS dimension with KPLS (with or without
    /// theta groups), the number of groups with theta groups alone, the input
    /// dimension `nx` otherwise
    pub(crate) fn theta_dim(&self, nx: usize) -> usize {
        match (&self.theta_groups, self.kpls_dim) {
            (_, Some(d)) => d,
            (Some(groups), None) => n_groups(groups),
            (None, None) => nx,
        }
    }
}

/// Number of groups of a valid grouping: groups are numbered from 0
pub(crate) fn n_groups(groups: &[usize]) -> usize {
    groups.iter().max().map_or(0, |g| g + 1)
}

#[derive(Clone, Debug)]
/// The set of hyperparameters that can be specified for the execution of
/// the [GP algorithm](struct.GaussianProcess.html).
pub struct GpParams<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>>(
    GpValidParams<F, Mean, Corr>,
);

impl<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>> GpParams<F, Mean, Corr> {
    /// A constructor for GP parameters given mean and correlation models
    pub fn new(mean: Mean, corr: Corr) -> GpParams<F, Mean, Corr> {
        Self(GpValidParams {
            mean,
            corr,
            ..Default::default()
        })
    }

    /// A constructor for GP parameters from validated parameters
    pub fn new_from_valid(params: &GpValidParams<F, Mean, Corr>) -> Self {
        Self(params.clone())
    }

    /// Set mean model.
    pub fn mean(mut self, mean: Mean) -> Self {
        self.0.mean = mean;
        self
    }

    /// Set correlation model.
    pub fn corr(mut self, corr: Corr) -> Self {
        self.0.corr = corr;
        self
    }

    /// Set the number of PLS components.
    /// Should be 0 < n < pb size (i.e. x dimension), or with
    /// [`theta_groups`](Self::theta_groups), 0 < n <= number of groups.
    pub fn kpls_dim(mut self, kpls_dim: Option<usize>) -> Self {
        self.0.kpls_dim = kpls_dim;
        self
    }

    /// Set groups of input columns sharing one theta component: `groups[j]`
    /// is the group of column `j`, groups being numbered from 0 with no gap.
    /// The model then has one theta component per group, and `theta_tuning`
    /// initial values and bounds are given per group.
    ///
    /// The correlation model is applied to the Euclidean norm of the differences
    /// of each group instead of the difference of each column, whatever the
    /// correlation model: with the squared exponential one,
    /// `exp(-½ Σ_g theta_g² ‖d_g‖²)`, with the absolute exponential one,
    /// `exp(-Σ_g theta_g ‖d_g‖)`. A group of one column is the same as no group.
    /// The grouping is saved with the trained model.
    ///
    /// With [`kpls_dim`](Self::kpls_dim) `h` (at most the number of groups), the
    /// theta components are the `h` PLS components instead: the PLS rotation of
    /// the input columns is reduced to one row per group, the root sum of squares
    /// of the rows of its columns, so that the columns of a group keep a common
    /// weight and their Euclidean norm. `theta_tuning` is then given per PLS
    /// component.
    pub fn theta_groups(mut self, groups: Option<Vec<usize>>) -> Self {
        self.0.theta_groups = groups;
        self
    }

    /// Set input columns that are centered but not divided by their standard
    /// deviation, keeping their scale relative to each other (e.g. the
    /// coordinates of an embedding). With [`GpParams::kpls_dim`], PLS scales
    /// the unscaled columns of each theta group together, to a unit total
    /// variance (each column alone without theta groups), and the PLS weights
    /// are expressed in their centered units
    pub fn unscaled_columns(mut self, columns: &[usize]) -> Self {
        self.0.unscaled_columns = columns.to_vec();
        self
    }

    /// Set value for theta hyper parameter.
    ///
    /// When theta is optimized, the internal optimization is started from `theta_init`.
    /// When theta is fixed, this set theta constant value.
    pub fn theta_init(mut self, theta_init: Array1<F>) -> Self {
        self.0.theta_tuning = match self.0.theta_tuning {
            ThetaTuning::Full { init: _, bounds } => ThetaTuning::Full {
                init: theta_init,
                bounds,
            },
            ThetaTuning::Partial {
                init: _,
                active: _,
                bounds,
            } => ThetaTuning::Full {
                init: theta_init,
                bounds,
            },
            ThetaTuning::Fixed(_) => ThetaTuning::Fixed(theta_init),
        };
        self
    }

    /// Set theta hyper parameter search space.
    ///
    /// This function is no-op when theta tuning is fixed
    pub fn theta_bounds(mut self, theta_bounds: Array1<(F, F)>) -> Self {
        self.0.theta_tuning = match self.0.theta_tuning {
            ThetaTuning::Full { init, bounds: _ } => ThetaTuning::Full {
                init,
                bounds: theta_bounds,
            },
            ThetaTuning::Partial {
                init,
                active: _,
                bounds: _,
            } => ThetaTuning::Full {
                init,
                bounds: theta_bounds,
            },
            ThetaTuning::Fixed(f) => ThetaTuning::Fixed(f),
        };
        self
    }

    /// Set theta hyper parameter tuning
    pub fn theta_tuning(mut self, theta_tuning: ThetaTuning<F>) -> Self {
        self.0.theta_tuning = theta_tuning;
        self
    }

    /// Set the number of internal GP hyperparameter theta optimization restarts
    pub fn n_start(mut self, n_start: usize) -> Self {
        self.0.n_start = n_start;
        self
    }

    /// Set the max number of internal likelihood evaluations during one optimization
    /// (default [crate::GP_OPTIM_MAX_EVAL]). A max_eval below [crate::GP_OPTIM_MIN_EVAL]
    /// is raised to it.
    ///
    /// Each COBYLA start gets clamp(10 * n_params, [crate::GP_OPTIM_MIN_EVAL], max_eval)
    /// evaluations, n_params being the number of optimized hyperparameters, scaled by
    /// [`ThetaOptimizer::max_eval_factor`] for the other optimizers (see [`ThetaOptimizer::max_eval`]).
    pub fn max_eval(mut self, max_eval: usize) -> Self {
        self.0.max_eval = GP_OPTIM_MIN_EVAL.max(max_eval);
        self
    }

    /// Set nugget.
    ///
    /// Nugget is used to improve numerical stability
    pub fn nugget(mut self, nugget: F) -> Self {
        self.0.nugget = nugget;
        self
    }

    /// Set the tuning of the noise-to-signal ratio `tau^2 / sigma^2`, where `tau^2` is the
    /// variance of a homoscedastic gaussian noise on training outputs and `sigma^2` the
    /// process variance.
    ///
    /// By default the ratio is fixed to 0 (no noise): the GP interpolates training outputs.
    /// With a positive ratio the GP smoothes noisy outputs; when optimized, the ratio is
    /// estimated along with theta by maximizing the likelihood.
    /// The fitted noise variance is available with [`crate::GaussianProcess::noise_variance`].
    pub fn noise_ratio(mut self, noise_ratio: ParamTuning<F>) -> Self {
        self.0.noise_ratio = noise_ratio;
        self
    }

    /// Set the optimizer of the hyperparameters (theta and noise ratio when optimized):
    /// gradient-free COBYLA (default) or L-BFGS-B using the analytic gradient of the likelihood
    pub fn theta_optimizer(mut self, theta_optimizer: ThetaOptimizer) -> Self {
        self.0.theta_optimizer = theta_optimizer;
        self
    }

    /// Set a request to stop the training early: once cancelled, the hyperparameters
    /// optimization stops and the training fails with [`GpError::Interrupted`](crate::GpError::Interrupted)
    pub fn cancellation(mut self, cancellation: Cancellation) -> Self {
        self.0.cancellation = cancellation;
        self
    }
}

impl<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>>
    From<GpValidParams<F, Mean, Corr>> for GpParams<F, Mean, Corr>
{
    fn from(valid: GpValidParams<F, Mean, Corr>) -> Self {
        GpParams(valid.clone())
    }
}

impl<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>> ParamGuard
    for GpParams<F, Mean, Corr>
{
    type Checked = GpValidParams<F, Mean, Corr>;
    type Error = GpError;

    fn check_ref(&self) -> Result<&Self::Checked> {
        if let Some(groups) = &self.0.theta_groups {
            let n = n_groups(groups);
            if n == 0 || (0..n).any(|g| !groups.contains(&g)) {
                return Err(GpError::InvalidValueError(format!(
                    "`theta_groups` should number groups from 0 with no gap, got {groups:?}"
                )));
            }
            if let Some(d) = self.0.kpls_dim
                && d > n
            {
                return Err(GpError::InvalidValueError(format!(
                    "Dimension reduction ({d}) should not exceed the number of theta groups ({n})"
                )));
            }
            // one theta component per group, or per PLS component with KPLS
            let dim = self.0.kpls_dim.unwrap_or(n);
            let theta = self.0.theta_tuning().init();
            if theta.len() > 1 && theta.len() != dim {
                return Err(GpError::InvalidValueError(format!(
                    "Initial theta length ({}) should be the number of theta components ({dim})",
                    theta.len()
                )));
            }
        }
        if let Some(d) = self.0.kpls_dim {
            if d == 0 {
                return Err(GpError::InvalidValueError(
                    "`kpls_dim` canot be 0!".to_string(),
                ));
            }
            let theta = self.0.theta_tuning().init();
            if theta.len() > 1 && d > theta.len() {
                return Err(GpError::InvalidValueError(format!(
                    "Dimension reduction ({}) should be smaller than expected
                        training input size infered from given initial theta length ({})",
                    d,
                    theta.len()
                )));
            };
        }
        match self.0.noise_ratio {
            ParamTuning::Fixed(ratio) => {
                if ratio.is_nan() || ratio < F::zero() {
                    return Err(GpError::InvalidValueError(format!(
                        "Fixed noise ratio should be positive or zero, got {ratio}"
                    )));
                }
            }
            ParamTuning::Optimized {
                init,
                bounds: (lo, up),
            } => {
                // Optimization is done in log10 space, bounds should be positive
                if !(F::zero() < lo && lo < up) {
                    return Err(GpError::InvalidValueError(format!(
                        "Noise ratio bounds should be (lower, upper) with 0 < lower < upper, got ({lo}, {up})"
                    )));
                }
                if !(lo <= init && init <= up) {
                    return Err(GpError::InvalidValueError(format!(
                        "Noise ratio initial guess {init} should be within bounds ({lo}, {up})"
                    )));
                }
            }
        }
        Ok(&self.0)
    }

    fn check(self) -> Result<Self::Checked> {
        self.check_ref()?;
        Ok(self.0)
    }
}
