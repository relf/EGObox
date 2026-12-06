//! `egobox`, Rust toolbox for efficient global optimization
//!
//! Thanks to the [PyO3 project](https://pyo3.rs), which makes Rust well suited for building Python extensions,
//! the mixture of gaussian process surrogates is binded in Python. You can install the Python package using:
//!
//! ```bash
//! pip install egobox
//! ```
//!
//! See the [tutorial notebook](https://github.com/relf/EGObox/blob/master/notebooks/Gpx_Tutorial.ipynb) for usage.
//!
use crate::errors::{
    gp_file_format, input_x, interruptible_moe_err, moe_err, moe_file_err, output_y, training_data,
};
use crate::interrupt_flag::{InterruptFlag, interruption};
use crate::logging::init_logger;
use crate::sigint::SigintGuard;
use crate::surrogate_api;
use crate::types::*;
use crate::{domain::parse, gp_config::GpConfig, gp_config::seeded_rng};

use egobox_ego::{EGO_GP_OPTIM_MAX_EVAL, EGO_GP_OPTIM_N_START};
use egobox_moe::{
    GpMixtureParams, GpType, HierarchicalGpMixture, HierarchicalGpMixtureParams, MixintGpMixture,
    MixtureGpSurrogate, NbClusters, ThetaTuning,
};
use linfa::{Dataset, ParamGuard, traits::Fit};
use numpy::{PyArray1, PyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// Gaussian processes mixture builder
///
/// Parameters
/// ----------
/// xspecs : list of XSpec, list of [lower, upper], DesignSpace or None
///     Specifications of the nx components of the input x (eg. len(xspecs) == nx),
///     with XSpec(xtype=FLOAT|INT|ORD|ENUM, xlimits=[<f(xtype)>] or tags=[strings]).
///     Depending on the x type we get the following for xlimits:
///
///     * when FLOAT: xlimits is [float lower_bound, float upper_bound],
///     * when INT: xlimits is [int lower_bound, int upper_bound],
///     * when ORD: xlimits is [float_1, float_2, ..., float_n],
///     * when ENUM: xlimits is just the int size of the enumeration otherwise a list of tags is specified
///       (eg xlimits=[3] or tags=["red", "green", "blue"], tags are there for documentation purpose but
///       tags specific values themselves are not used only indices in the enum are used hence
///       we can just specify the size of the enum, xlimits=[3]).
///
///     When None, inputs are expected to be floats and no input space restriction is applied
///     (ie. xlimits is [-inf, inf] for all components).
///
///     With a hierarchical DesignSpace which has decreed variables, points are corrected
///     (see `DesignSpace.correct()`) and the mixture uses the algebraic kernel of hierarchical
///     spaces, with one theta per variable (or per PLS component with kpls_dim, PLS being
///     applied over the variables) and any correlation: it requires one cluster
///     (ValueError is raised at fit otherwise). Without
///     decreed variables, all variables are always included and the mixture is the same as
///     with the variable specifications.
/// regr_spec : int
///     RegressionSpec flags, an int in [1, 7]. Specification of regression models used in mixture.
///     Can be RegressionSpec.CONSTANT (1), RegressionSpec.LINEAR (2), RegressionSpec.QUADRATIC (4) or
///     any bit-wise union of these values (e.g. RegressionSpec.CONSTANT | RegressionSpec.LINEAR)
/// corr_spec : int
///     CorrelationSpec flags, an int in [1, 15]. Specification of correlation models used in mixture.
///     Can be CorrelationSpec.SQUARED_EXPONENTIAL (1), CorrelationSpec.ABSOLUTE_EXPONENTIAL (2),
///     CorrelationSpec.MATERN32 (4), CorrelationSpec.MATERN52 (8) or
///     any bit-wise union of these values (e.g. CorrelationSpec.MATERN32 | CorrelationSpec.MATERN52)
/// kpls_dim : int, optional
///     Number of components to be used when PLS projection is used (a.k.a KPLS method), 0 < kpls_dim < nx.
///     With a hierarchical DesignSpace, PLS is applied over the variables, and ignored when
///     kpls_dim is not smaller than their number.
///     This is used to address high-dimensional problems typically when nx > 9.
/// n_clusters : int
///     Number of clusters used by the mixture of surrogate experts (default is 1).
///     When set to 0, the number of cluster is determined automatically and refreshed every
///     10-points addition (should say 'tentative addition' because addition may fail for some points
///     but it is counted anyway).
///     When set to negative number -n, the number of clusters is determined automatically in [1, n]
///     this is used to limit the number of trials hence the execution time.
/// recombination : Recombination
///     Specify how the various experts predictions are recombined (default is Recombination.HARD)
///
///     * SMOOTH: prediction is a combination of experts prediction wrt their responsibilities,
///       the heaviside factor which controls steepness of the change between experts regions is optimized
///       to get best mixture quality.
///     * HARD: prediction is taken from the expert with highest responsibility
///       resulting in a model with discontinuities.
/// theta_init : list of float, optional
///     Initial guess for GP theta hyperparameters, one value per input component.
///     When None the default is 1e-1 for all components
/// theta_bounds : list of [float, float], optional
///     Search space [[lower_1, upper_1], ..., [lower_nx, upper_nx]] when optimizing theta GP hyperparameters.
///     When None the default is [1e-2, 1e1] for all components.
/// theta_n_start : int >= 0, optional
///     Number of internal GP hyperparameters optimization restarts (multistart, default is 10).
///     When zero, optimization is disabled and theta init value is used as is.
/// theta_max_eval : int >= 0, optional
///     Max number of likelihood evaluations of each GP hyperparameters optimization start (default is 50).
///     This is an upper limit: each start gets clamp(10 * nx, 25, theta_max_eval) evaluations.
/// theta_optimizer : ThetaOptimizer, optional
///     Optimizer of GP hyperparameters (default is ThetaOptimizer.COBYLA):
///     * COBYLA: gradient-free optimizer
///     * LBFGSB: gradient-based L-BFGS-B optimizer using the analytic gradient of the likelihood.
/// seed : int >= 0, optional
///     Random generator seed to allow computation reproducibility.
///     Unlike `Egor` where seed is given to `minimize()`, it is given here at construction.
/// verbose : Verbose or int in [0, 4], optional
///     Optional verbose level to control logging output (default is 0)
///     Used mainly for debugging and development purposes.
///     Unlike `Egor` where verbose is given to `minimize()`, it is given here at construction.
///
/// Returns
/// -------
/// GpMix
///     A builder which can be fitted to data to get a Gpx object (a trained Gaussian processes mixture)
///
#[gen_stub_pyclass]
#[pyclass(module = "egobox")]
pub(crate) struct GpMix {
    gp_config: GpConfig,
    xtypes: Option<Vec<egobox_moe::XType>>,
    design_space: Option<egobox_moe::DesignSpace>,
    seed: Option<u64>,
}

#[gen_stub_pymethods]
#[pymethods]
impl GpMix {
    #[new]
    #[pyo3(signature = (
        xspecs=None,
        regr_spec=RegressionSpec::CONSTANT,
        corr_spec=CorrelationSpec::SQUARED_EXPONENTIAL,
        kpls_dim=None,
        n_clusters=1,
        recombination=Recombination::Hard,
        theta_init=None,
        theta_bounds=None,
        theta_n_start=EGO_GP_OPTIM_N_START,
        theta_max_eval=EGO_GP_OPTIM_MAX_EVAL,
        theta_optimizer=ThetaOptimizer::Cobyla,
        seed=None,
        verbose=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python,
        #[gen_stub(override_type(type_repr = "typing.Sequence[XSpec] | typing.Sequence[typing.Sequence[builtins.float]] | numpy.typing.NDArray[numpy.float64] | DesignSpace | None", imports = ("typing", "builtins", "numpy", "numpy.typing")))]
        xspecs: Option<Py<PyAny>>,
        regr_spec: u8,
        corr_spec: u8,
        kpls_dim: Option<usize>,
        n_clusters: isize,
        recombination: Recombination,
        theta_init: Option<Vec<f64>>,
        theta_bounds: Option<Vec<Vec<f64>>>,
        theta_n_start: usize,
        theta_max_eval: usize,
        theta_optimizer: ThetaOptimizer,
        seed: Option<u64>,
        #[gen_stub(override_type(type_repr = "Verbose | builtins.int | None", imports = ("typing", "builtins", "numpy", "numpy.typing")))]
        verbose: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        init_logger(py, verbose);
        let (xtypes, design_space) = match xspecs.as_ref() {
            Some(xspecs) => {
                let (xtypes, design_space) = parse(py, xspecs.clone_ref(py))?;
                (Some(xtypes), design_space)
            }
            None => (None, None),
        };
        Ok(GpMix {
            gp_config: GpConfig::from_values(
                regr_spec,
                corr_spec,
                kpls_dim,
                n_clusters,
                recombination,
                theta_init,
                theta_bounds,
                theta_n_start,
                theta_max_eval,
                theta_optimizer,
            ),
            xtypes,
            design_space,
            seed,
        })
    }

    /// Fit the parameters of the model using the training dataset to build a trained model
    ///
    /// Parameters
    /// ----------
    /// xt : array[nsamples, nx] or array[nsamples] when nx == 1
    ///     input samples, one column per variable: an ENUM variable is given
    ///     by its category index, as returned by `egx.lhs(xspecs, n)`
    /// yt : array[nsamples] or array[nsamples, 1]
    ///     output samples
    /// interrupt : InterruptFlag, optional
    ///     the training is interrupted (Interrupted raised) once this flag is set,
    ///     e.g. from another thread
    ///
    /// Returns
    /// -------
    /// Gpx
    ///     the fitted Gaussian process mixture
    ///
    /// Notes
    /// -----
    /// Ctrl-C (KeyboardInterrupt) stops the training at once, unless called from another
    /// thread than the main one or with a custom SIGINT handler. The training is also
    /// interrupted when the `interrupt` flag is set, raising Interrupted.
    ///
    #[pyo3(signature = (xt, yt, interrupt = None))]
    fn fit(
        &mut self,
        py: Python,
        xt: PyReadonlyArrayDyn<f64>,
        yt: PyReadonlyArrayDyn<f64>,
        interrupt: Option<Py<InterruptFlag>>,
    ) -> PyResult<Gpx> {
        self.gp_config.validate()?;
        let (xt, yt) = training_data(xt.as_array(), yt.as_array())?;
        if let Some(xtypes) = self.xtypes.as_ref()
            && xtypes.len() != xt.ncols()
        {
            return Err(PyValueError::new_err(format!(
                "training input should have {} columns as specified by xspecs, got {}",
                xtypes.len(),
                xt.ncols()
            )));
        }
        let dataset = Dataset::new(xt, yt);

        // heaviside factor optimized at fit, while Egor fixes it
        let recomb = match self.gp_config.recombination {
            Recombination::Hard => egobox_moe::Recombination::Hard,
            Recombination::Smooth => egobox_moe::Recombination::Smooth(None),
        };
        let rng = seeded_rng(self.seed);
        let mut theta_tuning = self.gp_config.theta_tuning();
        let n_clusters = self.gp_config.n_clusters();
        let n_start: usize = if self.gp_config.theta_n_start == 0 {
            // no multistart, use theta_init as is
            theta_tuning = ThetaTuning::Fixed(theta_tuning.init().to_owned());
            0 // no multistart, value not used
        } else {
            self.gp_config.theta_n_start
        };

        let theta_tunings = if let NbClusters::Fixed { nb } = n_clusters {
            vec![theta_tuning; nb]
        } else {
            vec![theta_tuning; 1] // used as default theta tuning for all experts
        };

        // The algebraic kernel when some variable can be excluded, otherwise a
        // mixed-integer model as without design space
        let hierarchical = self.design_space.as_ref().filter(|ds| ds.has_decreed());
        if let Some(option) = hierarchical.and_then(|_| {
            egobox_moe::algebraic_kernel_unsupported_option(
                self.gp_config.correlation_spec(),
                &n_clusters,
                self.gp_config.kpls_dim,
                &GpType::FullGp,
            )
        }) {
            return Err(PyValueError::new_err(format!(
                "with a hierarchical DesignSpace, the GP mixture requires one cluster, \
                 got {option}"
            )));
        }

        // xt has one column per variable, enum variables given by their category index
        let mut params = MixintGpMixture::params(self.xtypes.as_deref());
        params.work_in_folded_space(true);
        // Ctrl-C stops the training at once
        let sigint = SigintGuard::install(py);
        let cancellation = sigint.as_ref().map(SigintGuard::cancellation);
        let flag = interrupt.as_ref().map(|flag| flag.get());
        let cancellation = interruption(cancellation, flag);
        let moe = py.detach(|| match hierarchical {
            // Hierarchical design space: the algebraic kernel
            Some(ds) => {
                let gpmix = GpMixtureParams::new_with_rng(GpType::FullGp, rng)
                    .cancellation(cancellation)
                    .n_clusters(n_clusters)
                    .recombination(recomb)
                    .regression_spec(self.gp_config.regression_spec())
                    .correlation_spec(self.gp_config.correlation_spec())
                    .theta_tunings(&theta_tunings)
                    .kpls_dim(self.gp_config.kpls_dim)
                    .n_start(n_start)
                    .max_eval(self.gp_config.theta_max_eval)
                    .theta_optimizer(self.gp_config.theta_optimizer.into());
                HierarchicalGpMixtureParams::new(ds, &gpmix)
                    .work_in_folded_space(true)
                    .check()
                    .and_then(|params| params.train(dataset.records(), dataset.targets()))
                    .map(GpxModel::Hierarchical)
            }
            None => params
                .cancellation(cancellation)
                .n_clusters(n_clusters)
                .recombination(recomb)
                .regression_spec(self.gp_config.regression_spec())
                .correlation_spec(self.gp_config.correlation_spec())
                .theta_tunings(&theta_tunings)
                .kpls_dim(self.gp_config.kpls_dim)
                .n_start(n_start)
                .max_eval(self.gp_config.theta_max_eval)
                .theta_optimizer(self.gp_config.theta_optimizer.into())
                .with_rng(rng)
                .fit(&dataset)
                .map(GpxModel::Mixint),
        });
        drop(sigint);

        Ok(Gpx(moe.map_err(|e| interruptible_moe_err(py, e, flag))?))
    }
}

/// The model of a `Gpx`: a mixed-integer mixture, or a mixture on a hierarchical
/// design space
#[derive(Clone)]
pub(crate) enum GpxModel {
    Mixint(MixintGpMixture),
    Hierarchical(HierarchicalGpMixture),
}

impl GpxModel {
    fn surrogate(&self) -> &dyn MixtureGpSurrogate {
        match self {
            GpxModel::Mixint(moe) => moe,
            GpxModel::Hierarchical(moe) => moe,
        }
    }
}

/// A trained Gaussian processes mixture
#[gen_stub_pyclass]
#[pyclass(module = "egobox")]
pub(crate) struct Gpx(GpxModel);

#[gen_stub_pymethods]
#[pymethods]
impl Gpx {
    /// Get Gaussian processes mixture builder aka `GpMix`
    ///
    /// See `GpMix` constructor for parameters description
    #[staticmethod]
    #[pyo3(signature = (
        xspecs=None,
        regr_spec=GpConfig::default().regr_spec,
        corr_spec=GpConfig::default().corr_spec,
        kpls_dim=GpConfig::default().kpls_dim,
        n_clusters=GpConfig::default().n_clusters,
        recombination=GpConfig::default().recombination,
        theta_init=GpConfig::default().theta_init,
        theta_bounds=GpConfig::default().theta_bounds,
        theta_n_start=GpConfig::default().theta_n_start,
        theta_max_eval=GpConfig::default().theta_max_eval,
        theta_optimizer=GpConfig::default().theta_optimizer,
        seed=None,
        verbose=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn builder(
        py: Python,
        #[gen_stub(override_type(type_repr = "typing.Sequence[XSpec] | typing.Sequence[typing.Sequence[builtins.float]] | numpy.typing.NDArray[numpy.float64] | DesignSpace | None", imports = ("typing", "builtins", "numpy", "numpy.typing")))]
        xspecs: Option<Py<PyAny>>,
        regr_spec: u8,
        corr_spec: u8,
        kpls_dim: Option<usize>,
        n_clusters: isize,
        recombination: Recombination,
        theta_init: Option<Vec<f64>>,
        theta_bounds: Option<Vec<Vec<f64>>>,
        theta_n_start: usize,
        theta_max_eval: usize,
        theta_optimizer: ThetaOptimizer,
        seed: Option<u64>,
        #[gen_stub(override_type(type_repr = "Verbose | builtins.int | None", imports = ("typing", "builtins", "numpy", "numpy.typing")))]
        verbose: Option<Py<PyAny>>,
    ) -> PyResult<GpMix> {
        GpMix::new(
            py,
            xspecs,
            regr_spec,
            corr_spec,
            kpls_dim,
            n_clusters,
            recombination,
            theta_init,
            theta_bounds,
            theta_n_start,
            theta_max_eval,
            theta_optimizer,
            seed,
            verbose,
        )
    }

    /// Returns the String representation from serde json serializer
    fn __repr__(&self) -> PyResult<String> {
        match &self.0 {
            GpxModel::Mixint(moe) => serde_json::to_string(moe),
            GpxModel::Hierarchical(moe) => serde_json::to_string(moe),
        }
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Returns a String informal representation
    fn __str__(&self) -> String {
        self.0.surrogate().to_string()
    }

    /// Save Gaussian processes mixture in a file.
    /// If the filename has .json JSON human readable format is used
    /// otherwise an optimized binary format is used.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     file path with .json or .bin extension
    ///
    /// Returns
    /// -------
    /// bool
    ///     True when save succeeds
    ///
    /// Raises
    /// ------
    /// OSError or ValueError
    ///     when the model can not be saved
    ///
    fn save(&self, filename: String) -> PyResult<bool> {
        surrogate_api::save(self.0.surrogate(), &filename)
    }

    /// Load Gaussian processes mixture from file.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     .json or .bin file path generated by saving a trained model
    ///
    /// Returns
    /// -------
    /// Gpx
    ///     the loaded model
    ///
    /// Raises
    /// ------
    /// OSError or ValueError
    ///     when the model can not be loaded
    ///
    #[staticmethod]
    fn load(filename: String) -> PyResult<Gpx> {
        match MixintGpMixture::load(&filename, gp_file_format(&filename)) {
            Ok(moe) => Ok(Gpx(GpxModel::Mixint(*moe))),
            // a model of a hierarchical design space, otherwise the first error
            Err(err) => HierarchicalGpMixture::load(&filename, gp_file_format(&filename))
                .map(|moe| Gpx(GpxModel::Hierarchical(*moe)))
                .map_err(|_| moe_file_err(err, &filename)),
        }
    }

    /// Predict output values at nsamples points.
    ///
    /// Parameters
    /// ----------
    /// x : array[nsamples, nx] or array[nsamples] when nx == 1
    ///     input values
    /// return_std : bool
    ///     When True, the standard deviations of the predictions are also returned,
    ///     computed as sqrt(predict_var(x)) (default is False)
    ///
    /// Returns
    /// -------
    /// array[nsamples] or (array[nsamples], array[nsamples])
    ///     the output values at the nsamples x points,
    ///     and their standard deviations when return_std is True
    ///
    #[pyo3(signature = (x, return_std=false))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float64] | tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]", imports = ("numpy", "numpy.typing")))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
        return_std: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        surrogate_api::predict(self.0.surrogate(), py, x, return_std)
    }

    /// Predict variances at nsamples points.
    ///
    /// Parameters
    /// ----------
    /// x : array[nsamples, nx] or array[nsamples] when nx == 1
    ///     input values
    ///
    /// Returns
    /// -------
    /// array[nsamples]
    ///     the variances of the output values at the nsamples x points
    ///
    fn predict_var<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        surrogate_api::predict_var(self.0.surrogate(), py, x)
    }

    /// Predict surrogate output derivatives at nsamples points.
    ///
    /// Parameters
    /// ----------
    /// x : array[nsamples, nx] or array[nsamples] when nx == 1
    ///     input values
    ///
    /// Returns
    /// -------
    /// array[nsamples, nx]
    ///     the output derivatives wrt inputs at the nsamples x points.
    ///     The ith column is the partial derivative wrt the ith component of x.
    ///     It is NaN for an ENUM variable, which has no derivative.
    ///
    fn predict_gradients<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        surrogate_api::predict_gradients(self.0.surrogate(), py, x)
    }

    /// Predict variance derivatives at nsamples points.
    ///
    /// Parameters
    /// ----------
    /// x : array[nsamples, nx] or array[nsamples] when nx == 1
    ///     input values
    ///
    /// Returns
    /// -------
    /// array[nsamples, nx]
    ///     the variance derivatives wrt inputs at the nsamples x points.
    ///     The ith column is the partial derivative wrt the ith component of x.
    ///     It is NaN for an ENUM variable, which has no derivative.
    ///
    fn predict_var_gradients<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        surrogate_api::predict_var_gradients(self.0.surrogate(), py, x)
    }

    /// Sample gaussian process trajectories.
    ///
    /// Parameters
    /// ----------
    /// x : array[nsamples, nx] or array[nsamples] when nx == 1
    ///     locations of the sampled trajectories
    /// n_traj : int
    ///     number of trajectories to generate
    ///
    /// Returns
    /// -------
    /// array[nsamples, n_traj]
    ///     the trajectories
    ///
    fn sample<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
        n_traj: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        surrogate_api::sample(self.0.surrogate(), py, x, n_traj)
    }

    /// Get the input and output dimensions of the surrogate
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    ///     the couple (nx, ny)
    ///
    fn dims(&self) -> (usize, usize) {
        self.0.surrogate().dims()
    }

    /// Number of input components
    #[getter]
    fn nx(&self) -> usize {
        self.0.surrogate().dims().0
    }

    /// Number of output components
    #[getter]
    fn ny(&self) -> usize {
        self.0.surrogate().dims().1
    }

    /// Update the mixture of experts with new data points.
    ///
    /// For single-expert mixtures, uses efficient GP update with Cholesky rank-1 updates.
    /// For multi-expert mixtures, assigns new points to clusters and refits experts with fixed theta.
    ///
    /// Parameters
    /// ----------
    /// x_new : array[n_new, nx] or array[n_new] when nx == 1
    ///     new input data points
    /// y_new : array[n_new] or array[n_new, 1]
    ///     new output data values
    ///
    /// Returns
    /// -------
    /// Gpx
    ///     a new Gpx instance updated with the new data
    ///
    /// Examples
    /// --------
    /// >>> import egobox as egx
    /// >>> import numpy as np
    /// >>> gpx = egx.Gpx.builder().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    /// >>> gpx_updated = gpx.update(np.array([[2.0]]), np.array([1.5]))
    ///
    fn update(
        &self,
        x_new: PyReadonlyArrayDyn<f64>,
        y_new: PyReadonlyArrayDyn<f64>,
    ) -> PyResult<Gpx> {
        let x_arr = input_x(x_new.as_array(), self.0.surrogate().dims().0)?;
        let y_arr = output_y(y_new.as_array())?;
        if x_arr.nrows() != y_arr.len() {
            return Err(PyValueError::new_err(format!(
                "x_new and y_new should have the same number of samples, got {} and {}",
                x_arr.nrows(),
                y_arr.len()
            )));
        }

        let updated = match &self.0 {
            GpxModel::Mixint(moe) => {
                GpxModel::Mixint(moe.clone().update(&x_arr, &y_arr).map_err(moe_err)?)
            }
            GpxModel::Hierarchical(moe) => {
                GpxModel::Hierarchical(moe.clone().update(&x_arr, &y_arr).map_err(moe_err)?)
            }
        };
        Ok(Gpx(updated))
    }

    /// Get the nt training data points used to fit the surrogate
    ///
    /// Returns
    /// -------
    /// tuple[array[nt, nx], array[nt]]
    ///     the couple (xt, yt)
    ///
    fn training_data<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>) {
        surrogate_api::training_data(self.0.surrogate(), py)
    }

    /// Optimized thetas hyperparameters of the fitted GP experts,
    /// array[n_clusters, nx or kpls_dim] (one row per expert)
    #[getter]
    fn thetas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        surrogate_api::thetas(self.0.surrogate(), py)
    }

    /// Variance of the fitted GP experts (ie posterior GP variance), array[n_clusters]
    /// (one value per expert)
    #[getter]
    fn variances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        surrogate_api::variances(self.0.surrogate(), py)
    }

    /// Reduced likelihood values obtained when fitting the GP experts, array[n_clusters]
    /// (one value per expert). May be used to compare various parameterizations.
    #[getter]
    fn likelihoods<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        surrogate_api::likelihoods(self.0.surrogate(), py)
    }
}

impl From<MixintGpMixture> for Gpx {
    fn from(moe: MixintGpMixture) -> Self {
        Gpx(GpxModel::Mixint(moe))
    }
}
