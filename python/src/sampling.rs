use crate::domain;
use egobox_doe::{FullFactorial, Lhs, LhsKind, Random, SOBOL_MAX_DIM, SamplingMethod, Sobol};
use egobox_moe::{HierarchicalSampling, MixintContext, as_continuous_limits};
use ndarray::Array2;
use ndarray_rand::rand::SeedableRng;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass_enum, gen_stub_pyfunction};
use rand_xoshiro::Xoshiro256Plus;

/// Sampling specifies the method used to generate samples, see `sampling()`.
#[gen_stub_pyclass_enum]
#[pyclass(module = "egobox", eq, eq_int, rename_all = "SCREAMING_SNAKE_CASE")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    /// Optimized Latin Hypercube Sampling: sample locations are optimized using the
    /// Enhanced Stochastic Evolutionary algorithm (ESE), see Jin et al. (2005)
    /// "An efficient algorithm for constructing optimal design of computer experiments"
    Lhs = 1,
    /// Full factorial sampling: points of a regular grid
    FullFactorial = 2,
    /// Uniform random sampling
    Random = 3,
    /// Classic LHS: each sample is chosen randomly within its latin hypercube interval
    LhsClassic = 4,
    /// Centered LHS: each sample is the middle of its latin hypercube interval
    LhsCentered = 5,
    /// Maximin LHS: the minimal distance between samples is maximized
    LhsMaximin = 6,
    /// Centered maximin LHS: centered samples with the minimal distance between samples maximized
    LhsCenteredMaximin = 7,
    /// Scrambled Sobol' sequence: low-discrepancy points, balanced when the number of
    /// samples is a power of 2 (otherwise prefer a LHS), for up to 1111 dimensions,
    /// an enumeration counting one dimension per level
    Sobol = 8,
}

impl<'a, 'py> FromPyObject<'a, 'py> for Sampling {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        if let Ok(value) = obj.extract::<PyRef<'py, Self>>() {
            return Ok(*value);
        }
        match obj.extract::<u8>() {
            Ok(1) => Ok(Self::Lhs),
            Ok(2) => Ok(Self::FullFactorial),
            Ok(3) => Ok(Self::Random),
            Ok(4) => Ok(Self::LhsClassic),
            Ok(5) => Ok(Self::LhsCentered),
            Ok(6) => Ok(Self::LhsMaximin),
            Ok(7) => Ok(Self::LhsCenteredMaximin),
            Ok(8) => Ok(Self::Sobol),
            Ok(v) => Err(PyValueError::new_err(format!(
                "sampling method integer value must be in [1, 8], got {v}"
            ))),
            Err(_) => Err(PyTypeError::new_err(
                "method must be a Sampling enum or an integer in [1, 8]",
            )),
        }
    }
}

/// Samples generation using given method
///
/// Parameters
/// ----------
/// xspecs : list of XSpec, list of [lower, upper], array[nx, 2] or DesignSpace
///     Specifications of the nx input variables. With a hierarchical DesignSpace,
///     samples are valid points spread over the valid configurations of the
///     discrete variables, excluded variables being at their default value.
/// n_samples : int
///     number of samples
/// method : Sampling, optional
///     Sampling.LHS (default), FULL_FACTORIAL, RANDOM, LHS_CLASSIC, LHS_CENTERED,
///     LHS_MAXIMIN, LHS_CENTERED_MAXIMIN or SOBOL. Plain LHS is the optimized (ESE) LHS.
///     SOBOL is a scrambled Sobol' sequence, best with a power of 2 n_samples.
/// seed : int >= 0, optional
///     random seed
///
/// Returns
/// -------
/// array[n_samples, nx]
///     the samples
///
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (xspecs, n_samples, method=Sampling::Lhs, seed=None))]
pub fn sampling<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr = "typing.Sequence[XSpec] | typing.Sequence[typing.Sequence[builtins.float]] | numpy.typing.NDArray[numpy.float64] | DesignSpace", imports = ("typing", "builtins", "numpy", "numpy.typing")))]
    xspecs: Py<PyAny>,
    n_samples: usize,
    method: Sampling,
    seed: Option<u64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (xtypes, design_space) = domain::parse(py, xspecs)?;
    let relaxed_dim = match &design_space {
        Some(ds) => as_continuous_limits::<f64>(ds.xtypes()).nrows(),
        None => as_continuous_limits::<f64>(&xtypes).nrows(),
    };
    if method == Sampling::Sobol && relaxed_dim > SOBOL_MAX_DIM {
        return Err(PyValueError::new_err(format!(
            "Sobol sampling is limited to {SOBOL_MAX_DIM} dimensions \
             (an enumeration counting one dimension per level), got {relaxed_dim}"
        )));
    }
    if let Some(ds) = design_space {
        return Ok(hierarchical_sampling(ds, n_samples, method, seed).into_pyarray(py));
    }
    let mixin = MixintContext::new(&xtypes);
    let doe = match method {
        Sampling::Lhs => Box::new(mixin.create_lhs_sampling(LhsKind::default(), seed))
            as Box<dyn SamplingMethod<_>>,
        Sampling::LhsClassic => Box::new(mixin.create_lhs_sampling(LhsKind::Classic, seed))
            as Box<dyn SamplingMethod<_>>,
        Sampling::LhsMaximin => Box::new(mixin.create_lhs_sampling(LhsKind::Maximin, seed))
            as Box<dyn SamplingMethod<_>>,
        Sampling::LhsCentered => Box::new(mixin.create_lhs_sampling(LhsKind::Centered, seed))
            as Box<dyn SamplingMethod<_>>,
        Sampling::LhsCenteredMaximin => {
            Box::new(mixin.create_lhs_sampling(LhsKind::CenteredMaximin, seed))
                as Box<dyn SamplingMethod<_>>
        }
        Sampling::FullFactorial => Box::new(mixin.create_ffact_sampling()),
        Sampling::Random => {
            Box::new(mixin.create_rand_sampling(seed)) as Box<dyn SamplingMethod<_>>
        }
        Sampling::Sobol => {
            Box::new(mixin.create_sobol_sampling(seed)) as Box<dyn SamplingMethod<_>>
        }
    }
    .sample(n_samples);
    Ok(doe.into_pyarray(py))
}

/// Samples of a hierarchical design space, in folded space, `method` sampling the
/// relaxed space within each configuration
fn hierarchical_sampling(
    ds: egobox_moe::DesignSpace,
    n_samples: usize,
    method: Sampling,
    seed: Option<u64>,
) -> Array2<f64> {
    let rng = || {
        seed.map_or_else(Xoshiro256Plus::from_entropy, |seed| {
            Xoshiro256Plus::seed_from_u64(seed)
        })
    };
    let xlimits = as_continuous_limits(ds.xtypes());
    let lhs = |kind: LhsKind| Lhs::new(&xlimits).kind(kind).with_rng(rng());
    fn sample<S: SamplingMethod<f64>>(
        method: S,
        ds: egobox_moe::DesignSpace,
        rng: Xoshiro256Plus,
        n_samples: usize,
    ) -> Array2<f64> {
        let mut sampler = HierarchicalSampling::new(method, ds).with_rng(rng);
        sampler.work_in_folded_space(true);
        sampler.sample(n_samples)
    }
    match method {
        Sampling::Lhs => sample(lhs(LhsKind::default()), ds, rng(), n_samples),
        Sampling::LhsClassic => sample(lhs(LhsKind::Classic), ds, rng(), n_samples),
        Sampling::LhsMaximin => sample(lhs(LhsKind::Maximin), ds, rng(), n_samples),
        Sampling::LhsCentered => sample(lhs(LhsKind::Centered), ds, rng(), n_samples),
        Sampling::LhsCenteredMaximin => sample(lhs(LhsKind::CenteredMaximin), ds, rng(), n_samples),
        Sampling::FullFactorial => sample(FullFactorial::new(&xlimits), ds, rng(), n_samples),
        Sampling::Random => sample(Random::new(&xlimits).with_rng(rng()), ds, rng(), n_samples),
        Sampling::Sobol => sample(Sobol::new(&xlimits).with_rng(rng()), ds, rng(), n_samples),
    }
}

/// Samples generation using optimized Latin Hypercube Sampling,
/// same as `sampling(xspecs, n_samples, method=Sampling.LHS, seed=seed)`
///
/// Parameters
/// ----------
/// xspecs : list of XSpec, list of [lower, upper], array[nx, 2] or DesignSpace
///     Specifications of the nx input variables (see `sampling()`)
/// n_samples : int
///     number of samples
/// seed : int >= 0, optional
///     random seed
///
/// Returns
/// -------
/// array[n_samples, nx]
///     the samples
///
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (xspecs, n_samples, seed=None))]
pub(crate) fn lhs(
    py: Python,
    #[gen_stub(override_type(type_repr = "typing.Sequence[XSpec] | typing.Sequence[typing.Sequence[builtins.float]] | numpy.typing.NDArray[numpy.float64] | DesignSpace", imports = ("typing", "builtins", "numpy", "numpy.typing")))]
    xspecs: Py<PyAny>,
    n_samples: usize,
    seed: Option<u64>,
) -> PyResult<Bound<PyArray2<f64>>> {
    sampling(py, xspecs, n_samples, Sampling::Lhs, seed)
}
