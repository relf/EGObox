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
///
/// sigma0 : float
///     Deprecated and ignored.
///
/// The initial trust region radius is 0.5 * 0.2^(1/nx), the trust region covering
/// 20% of the volume of the design space, as in the TREGO paper.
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
        TregoConfig {
            n_global_local_steps: (1, 4),
            radius_bounds: (1e-6, 1.),
            alpha: 1.0,
            beta: 0.9,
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
    ))]
    pub fn new(
        py: Python,
        n_global_local_steps: (usize, usize),
        radius_bounds: (f64, f64),
        alpha: f64,
        beta: f64,
        sigma0: Option<f64>,
    ) -> PyResult<Self> {
        if sigma0.is_some() {
            warn_sigma0_ignored(py)?;
        }
        Ok(TregoConfig {
            n_global_local_steps,
            radius_bounds,
            alpha,
            beta,
            sigma0,
        })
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
            ],
        )
    }
}

impl From<TregoConfig> for egobox_ego::TregoStrategy {
    fn from(config: TregoConfig) -> Self {
        egobox_ego::TregoStrategy::default()
            .n_gl_steps(config.n_global_local_steps)
            .d(config.radius_bounds)
            .alpha(config.alpha)
            .beta(config.beta)
    }
}
