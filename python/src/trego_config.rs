use crate::types::repr_kwargs;
use pyo3::exceptions::{PyDeprecationWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// TREGO configuration specification which can be either
/// a boolean to activate/deactivate the TREGO strategy
/// or a full TregoConfig object.
pub enum TregoConfigSpec {
    Activated(bool),
    Custom(TregoConfig),
}

/// Trust region configuration for EGO optimization.
///
/// The TREGO algorithm enhances the Efficient Global Optimization (EGO)
/// by incorporating a trust region strategy to improve local convergence.
///
/// Parameters
/// ----------
/// n_global_local_steps : (int, int)
///     Number of global and local steps: a tuple specifying the number of
///     global and local optimization steps as (n_global_steps, n_local_steps).
/// radius_bounds : tuple of float
///     Trust region radius bounds as (dmin, dmax). The trust region radius
///     is constrained between these values.
/// alpha : float
///     Factor used within the trust region acceptance criteria defined as:
///     rho(sigma) = alpha * sigma * sigma
/// beta : float
///     Trust region contraction factor in ]0., 1.[
/// beta_uncertain : float, optional
///     Contraction factor after an uncertain failure of a local phase (GP modeling noise),
///     in [beta, beta_empty], default sqrt(beta)
/// beta_empty : float, optional
///     Contraction factor after a local phase adding no point (GP modeling noise),
///     in [beta_uncertain, 1[, default sqrt(beta)
/// local_gp : bool
///     Local steps model the objective with a GP trained only on the data points around the
///     best point (at least local_gp_min_points of them) instead of the global surrogate
/// local_gp_min_points : int >= 2
///     Minimal number of training points of the local GP (default 10)
/// local_mean : bool
///     Local steps minimize the posterior mean of the objective surrogate instead of
///     optimizing the infill criterion
/// mean_ivr_batch : int >= 1, optional
///     When set, global steps select a batch of mean_ivr_batch points by the STREGO global
///     phase instead of optimizing the infill criterion: NSMA (NSGA-II with gradient steps,
///     population 100, 20 generations) approximates the Pareto set minimizing the posterior
///     mean and maximizing the integrated variance reduction of the objective surrogate, the
///     batch being the Pareto points nearest the centroids of a k-means clustering in the input
///     space, or the Pareto point of smallest posterior mean for a batch of 1 (single-cluster
///     surrogates, qEI batch of 1)
///
/// sigma0 : float
///     Deprecated and ignored.
///
/// The initial trust region radius is 0.5 * 0.2^(1/nx), the trust region covering
/// 20% of the volume of the design space, as in the TREGO paper.
///
/// TregoConfig.strego() gives the settings of STREGO (Diouane et al. 2026), for noisy as well
/// as noise-free objectives.
#[gen_stub_pyclass]
#[pyclass(module = "egobox")]
#[derive(Clone, Debug)]
pub(crate) struct TregoConfig {
    /// Number of global and local optimization steps (n_global_steps, n_local_steps)
    #[pyo3(get, set)]
    pub n_global_local_steps: (usize, usize),

    /// Trust region radius bounds (dmin, dmax) with 0 < dmin < dmax
    #[pyo3(get, set)]
    pub radius_bounds: (f64, f64),

    /// Threshold ratio for iteration acceptance used in trust region criteria
    /// rho(sigma) = alpha * sigma * sigma
    #[pyo3(get, set)]
    pub alpha: f64,

    /// Trust region contraction factor
    #[pyo3(get, set)]
    pub beta: f64,

    /// Contraction factor after an uncertain failure of a local phase (default sqrt(beta))
    #[pyo3(get, set)]
    pub beta_uncertain: Option<f64>,

    /// Contraction factor after a local phase adding no point (default sqrt(beta))
    #[pyo3(get, set)]
    pub beta_empty: Option<f64>,

    /// Whether local steps model the objective with a GP trained around the best point
    #[pyo3(get, set)]
    pub local_gp: bool,

    /// Minimal number of training points of the local GP
    #[pyo3(get, set)]
    pub local_gp_min_points: usize,

    /// Whether local steps minimize the posterior mean of the objective surrogate
    #[pyo3(get, set)]
    pub local_mean: bool,

    /// Batch size of the STREGO global phase, None for EGO global steps
    #[pyo3(get, set)]
    pub mean_ivr_batch: Option<usize>,

    /// Deprecated initial trust region radius, ignored, kept only to be given back
    sigma0: Option<f64>,
}

/// Emit a `DeprecationWarning` telling that `sigma0` is ignored.
///
/// Stack level 1 points at the user's Python line as native frames do not count.
fn warn_sigma0_ignored(py: Python) -> PyResult<()> {
    let category = py.get_type::<PyDeprecationWarning>();
    PyErr::warn(
        py,
        &category,
        c"`sigma0` is ignored and deprecated, it will be removed in a future release: the initial trust region radius is 0.5 * 0.2^(1/nx), the trust region covering 20% of the design space volume",
        1,
    )
}

impl<'a, 'py> FromPyObject<'a, 'py> for TregoConfig {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        if let Ok(cfg) = obj.extract::<PyRef<'py, Self>>() {
            return Ok(cfg.clone());
        }

        let dict = obj.cast::<PyDict>()?;
        let mut cfg = TregoConfig::default();

        for (key, value) in dict.iter() {
            let key = key.extract::<String>()?;
            match key.as_str() {
                "n_global_local_steps" => cfg.n_global_local_steps = value.extract()?,
                "radius_bounds" => cfg.radius_bounds = value.extract()?,
                "alpha" => cfg.alpha = value.extract()?,
                "beta" => cfg.beta = value.extract()?,
                "beta_uncertain" => cfg.beta_uncertain = value.extract()?,
                "beta_empty" => cfg.beta_empty = value.extract()?,
                "local_gp" => cfg.local_gp = value.extract()?,
                "local_gp_min_points" => cfg.local_gp_min_points = value.extract()?,
                "local_mean" => cfg.local_mean = value.extract()?,
                "mean_ivr_batch" => cfg.mean_ivr_batch = value.extract()?,
                "sigma0" => {
                    warn_sigma0_ignored(obj.py())?;
                    cfg.sigma0 = value.extract()?;
                }
                _ => return Err(PyValueError::new_err(format!("unknown trego key '{key}'"))),
            }
        }

        Ok(cfg)
    }
}

impl Default for TregoConfig {
    fn default() -> Self {
        TregoConfig::from_strategy(&egobox_ego::TregoStrategy::default())
    }
}

impl TregoConfig {
    /// Python configuration of a Rust TREGO strategy
    fn from_strategy(strategy: &egobox_ego::TregoStrategy) -> Self {
        TregoConfig {
            n_global_local_steps: strategy.n_gl_steps,
            radius_bounds: strategy.d,
            alpha: strategy.alpha,
            beta: strategy.beta,
            beta_uncertain: strategy.beta_uncertain,
            beta_empty: strategy.beta_empty,
            local_gp: strategy.local_gp,
            local_gp_min_points: strategy.local_gp_min_points,
            local_mean: strategy.local_mean,
            mean_ivr_batch: strategy.mean_ivr.as_ref().map(|m| m.batch),
            sigma0: None,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl TregoConfig {
    /// Create a new TReGO configuration.
    ///
    /// Parameters
    /// ----------
    /// n_global_local_steps : (int, int), optional
    ///     Number of global/local steps (default: (1, 4))
    /// radius_bounds : tuple of float, optional
    ///     Trust region radius bounds (default: (1e-6, 1.0))
    /// alpha : float, optional
    ///     Threshold ratio for iteration acceptance (default: 1.0)
    /// beta : float, optional
    ///     Trust region contraction factor (default: 0.9)
    /// beta_uncertain : float, optional
    ///     Contraction factor after an uncertain failure of a local phase (default: sqrt(beta))
    /// beta_empty : float, optional
    ///     Contraction factor after a local phase adding no point (default: sqrt(beta))
    /// local_gp : bool, optional
    ///     Local steps use a GP trained around the best point (default: False)
    /// local_gp_min_points : int, optional
    ///     Minimal number of training points of the local GP (default: 10)
    /// local_mean : bool, optional
    ///     Local steps minimize the posterior mean (default: False)
    /// mean_ivr_batch : int, optional
    ///     Batch size of the STREGO global phase, None for EGO global steps (default: None)
    ///
    /// The options after sigma0 follow it, sigma0 staying the fifth positional argument.
    ///
    /// Deprecated
    /// ----------
    /// sigma0 : float, optional
    ///     Ignored: the initial trust region radius is 0.5 * 0.2^(1/nx),
    ///     the trust region covering 20% of the design space volume.
    ///
    /// Returns
    /// -------
    /// TregoConfig
    ///     A new TREGO configuration object
    #[new]
    #[pyo3(signature = (
        n_global_local_steps=TregoConfig::default().n_global_local_steps,
        radius_bounds=TregoConfig::default().radius_bounds,
        alpha=TregoConfig::default().alpha,
        beta=TregoConfig::default().beta,
        sigma0=None,
        beta_uncertain=None,
        beta_empty=None,
        local_gp=false,
        local_gp_min_points=TregoConfig::default().local_gp_min_points,
        local_mean=false,
        mean_ivr_batch=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        py: Python,
        n_global_local_steps: (usize, usize),
        radius_bounds: (f64, f64),
        alpha: f64,
        beta: f64,
        sigma0: Option<f64>,
        beta_uncertain: Option<f64>,
        beta_empty: Option<f64>,
        local_gp: bool,
        local_gp_min_points: usize,
        local_mean: bool,
        mean_ivr_batch: Option<usize>,
    ) -> PyResult<Self> {
        if sigma0.is_some() {
            warn_sigma0_ignored(py)?;
        }
        Ok(TregoConfig {
            n_global_local_steps,
            radius_bounds,
            alpha,
            beta,
            beta_uncertain,
            beta_empty,
            local_gp,
            local_gp_min_points,
            local_mean,
            mean_ivr_batch,
            sigma0,
        })
    }

    /// Settings of STREGO (Diouane et al. 2026), TREGO for noisy and noise-free objectives:
    /// global steps select a batch of 3 points by the STREGO global phase (posterior mean and
    /// integrated variance reduction), then a local step minimizing the posterior mean of a
    /// local GP follows when the decrease is not sufficient, with the trust region parameters
    /// of the STREGO paper (n_global_local_steps=(1, 1), alpha=0.5, beta=0.5,
    /// beta_uncertain=beta_empty=0.7).
    ///
    /// Returns
    /// -------
    /// TregoConfig
    ///     STREGO configuration, to be given as `Egor(..., trego=TregoConfig.strego())`
    #[staticmethod]
    pub fn strego() -> Self {
        TregoConfig::from_strategy(&egobox_ego::TregoStrategy::strego())
    }

    /// Deprecated and ignored: the initial trust region radius is 0.5 * 0.2^(1/nx).
    #[getter(sigma0)]
    fn get_sigma0(&self, py: Python) -> PyResult<Option<f64>> {
        warn_sigma0_ignored(py)?;
        Ok(self.sigma0)
    }

    #[setter(sigma0)]
    fn set_sigma0(&mut self, value: Option<f64>) -> PyResult<()> {
        // no `py` argument as pyo3-stub-gen does not support it on setters
        Python::attach(warn_sigma0_ignored)?;
        self.sigma0 = value;
        Ok(())
    }

    fn __repr__(&self, py: Python) -> PyResult<String> {
        repr_kwargs(
            "TregoConfig",
            &[
                (
                    "n_global_local_steps",
                    self.n_global_local_steps.into_pyobject(py)?.into_any(),
                ),
                (
                    "radius_bounds",
                    self.radius_bounds.into_pyobject(py)?.into_any(),
                ),
                ("alpha", self.alpha.into_pyobject(py)?.into_any()),
                ("beta", self.beta.into_pyobject(py)?.into_any()),
                (
                    "beta_uncertain",
                    self.beta_uncertain.into_pyobject(py)?.into_any(),
                ),
                ("beta_empty", self.beta_empty.into_pyobject(py)?.into_any()),
                (
                    "local_gp",
                    self.local_gp.into_pyobject(py)?.to_owned().into_any(),
                ),
                (
                    "local_gp_min_points",
                    self.local_gp_min_points.into_pyobject(py)?.into_any(),
                ),
                (
                    "local_mean",
                    self.local_mean.into_pyobject(py)?.to_owned().into_any(),
                ),
                (
                    "mean_ivr_batch",
                    self.mean_ivr_batch.into_pyobject(py)?.into_any(),
                ),
            ],
        )
    }
}

impl From<TregoConfig> for egobox_ego::TregoStrategy {
    fn from(config: TregoConfig) -> Self {
        let mut strategy = egobox_ego::TregoStrategy::default()
            .n_gl_steps(config.n_global_local_steps)
            .d(config.radius_bounds)
            .alpha(config.alpha)
            .beta(config.beta)
            .local_gp(config.local_gp)
            .local_gp_min_points(config.local_gp_min_points)
            .local_mean(config.local_mean);
        if let Some(beta_uncertain) = config.beta_uncertain {
            strategy = strategy.beta_uncertain(beta_uncertain);
        }
        if let Some(beta_empty) = config.beta_empty {
            strategy = strategy.beta_empty(beta_empty);
        }
        if let Some(batch) = config.mean_ivr_batch {
            strategy =
                strategy.mean_ivr(egobox_ego::criteria::MeanIvrGlobal::default().batch(batch));
        }
        strategy
    }
}
