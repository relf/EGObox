use crate::errors::{GpError, Result};
use crate::linalg::{
    UPLO, cholesky, cholesky_inverse, eigh, qr, singular_values, solve_triangular, tri_solve,
};
use crate::mean_models::*;
use crate::optimization::{
    Algorithm, OptimParams, broadcast_bounds, broadcast_theta0, check_active, check_kpls_dim,
    group_rotation, into_f64, multistart_minimize, pls_column_scales, pls_rotation,
    prepare_multistart,
};
use crate::parameters::{GpParams, GpValidParams, ThetaOptimizer, n_groups};
use crate::utils::{
    DiffMatrix, NormalizedData, check_training_size, differences, group_distances, group_jacobian,
    pairwise_differences,
};
use crate::{ParamTuning, ThetaTuning, correlation_models::*};

use linfa::prelude::{DatasetBase, Fit, Float, PredictInplace};

use ndarray::{Array, Array1, Array2, ArrayBase, Axis, Data, Ix1, Ix2, Zip, s};

use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Normal;
use ndarray_stats::QuantileExt;

#[cfg(feature = "serializable")]
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::OnceLock;

/// Default number of multistart for hyperparameters optimization
pub const GP_OPTIM_N_START: usize = 10;
/// Minimum number of likelihood evaluations of a GP hyperparameters optimization start
pub const GP_OPTIM_MIN_EVAL: usize = 25;
/// Default maximum number of likelihood evaluations of a GP hyperparameters optimization start
pub const GP_OPTIM_MAX_EVAL: usize = 1000;
/// Minimum number of likelihood evaluations of a GP hyperparameters optimization start
#[deprecated(since = "0.39.0", note = "use GP_OPTIM_MIN_EVAL")]
pub const GP_COBYLA_MIN_EVAL: usize = GP_OPTIM_MIN_EVAL;
/// Default maximum number of likelihood evaluations of a GP hyperparameters optimization start
#[deprecated(since = "0.39.0", note = "use GP_OPTIM_MAX_EVAL")]
pub const GP_COBYLA_MAX_EVAL: usize = GP_OPTIM_MAX_EVAL;

/// Number of pairwise differences of points (rows times components) computed at a time for
/// correlation matrices between many points (prediction, posterior covariance): bounds their
/// memory (32 MB in f64) whatever the number of points
const CORRELATION_BLOCK_SIZE: usize = 1 << 22;

/// Internal parameters computed Gp during training
/// used later on in prediction computations
#[derive(Default, Debug)]
#[cfg_attr(
    feature = "serializable",
    derive(Serialize, Deserialize),
    serde(bound(deserialize = "F: Deserialize<'de>"))
)]
pub(crate) struct GpInnerParams<F: Float> {
    /// Gaussian process variance
    sigma2: F,
    /// Generalized least-squares regression weights for Universal Kriging or given beta0 for Ordinary Kriging
    beta: Array2<F>,
    /// Gaussian Process weights
    gamma: Array2<F>,
    /// Cholesky decomposition of the correlation matrix \[R\]
    r_chol: Array2<F>,
    /// Solution of the linear equation system : \[R\] x Ft = y
    ft: Array2<F>,
    /// R upper triangle matrix of QR decomposition of the matrix Ft
    ft_qr_r: Array2<F>,
    /// \[R\]^-1 x F, prediction-only term computed lazily on first use (not serialized)
    #[cfg_attr(feature = "serializable", serde(skip))]
    r_inv_f: OnceLock<Array2<F>>,
}

impl<F: Float> Clone for GpInnerParams<F> {
    fn clone(&self) -> Self {
        Self {
            sigma2: self.sigma2.to_owned(),
            beta: self.beta.to_owned(),
            gamma: self.gamma.to_owned(),
            r_chol: self.r_chol.to_owned(),
            ft: self.ft.to_owned(),
            ft_qr_r: self.ft_qr_r.to_owned(),
            r_inv_f: self.r_inv_f.clone(),
        }
    }
}

impl<F: Float> GpInnerParams<F> {
    /// \[R\]^-1 x F = Rc^-T x Ft where Rc is the Cholesky factor of \[R\]
    fn r_inv_f(&self) -> &Array2<F> {
        self.r_inv_f
            .get_or_init(|| tri_solve(&self.r_chol.t(), self.ft.to_owned(), UPLO::Upper))
    }
}

/// A GP regression is an interpolation method where the
/// interpolated values are modeled by a Gaussian process with a mean and
/// governed by a prior covariance kernel, which depends on some
/// parameters to be determined.
///
/// The interpolated output is modeled as stochastic process as follows:
///
/// `Y(x) = mu(x) + Z(x)`
///
/// where:
/// * `mu(x)` is the trend i.e. the mean of the gaussian process
/// * `Z(x)` the realization of stochastic gaussian process ~ `Normal(0, sigma^2)`
///
/// which in turn is written as:
///
/// `Y(x) = betas.regr(x) + sigma^2*corr(x, x')`
///
/// where:
/// * `betas` is a vector of linear regression parameters to be determined
/// * `regr(x)` a vector of polynomial basis functions
/// * `sigma^2` is the process variance
/// * `corr(x, x')` is a correlation function which depends on `distance(x, x')`
///   and a set of unknown parameters `thetas` to be determined.
///
/// # Implementation
///
/// * Based on [ndarray](https://github.com/rust-ndarray/ndarray)
///   and [linfa](https://github.com/rust-ml/linfa) and strive to follow [linfa guidelines](https://github.com/rust-ml/linfa/blob/master/CONTRIBUTE.md)
/// * GP mean model can be constant, linear or quadratic
/// * GP correlation model can be build the following kernels: squared exponential, absolute exponential, matern 3/2, matern 5/2    
///   cf. [SMT Kriging](https://smt.readthedocs.io/en/latest/_src_docs/surrogate_models/krg.html)
/// * For high dimensional problems, the classic GP algorithm does not perform well as
///   it depends on the inversion of a correlation (n, n) matrix which is an O(n3) operation.
///   To work around this problem the library implements dimension reduction using
///   Partial Least Squares method upon Kriging method also known as KPLS algorithm (see Reference)
/// * GP models can be saved and loaded using [serde](https://serde.rs/).
///   See `serializable` feature section below.
///
/// # Features
///
/// ## serializable
///
/// The `serializable` feature enables the serialization of GP models using the [`serde crate`](https://serde.rs/).
///
/// ## blas
///
/// The `blas` feature enables the use of BLAS/LAPACK linear algebra backend available with [`ndarray-linalg`](https://github.com/rust-ndarray/ndarray-linalg).
///
/// # Example
///
/// ```no_run
/// use egobox_gp::{correlation_models::*, mean_models::*, GaussianProcess};
/// use linfa::prelude::*;
/// use ndarray::{arr2, concatenate, Array, Array1, Array2, Axis};
///
/// // one-dimensional test function to approximate
/// fn xsinx(x: &Array2<f64>) -> Array1<f64> {
///     ((x - 3.5) * ((x - 3.5) / std::f64::consts::PI).mapv(|v| v.sin())).remove_axis(Axis(1))
/// }
///
/// // training data
/// let xt = arr2(&[[0.0], [5.0], [10.0], [15.0], [18.0], [20.0], [25.0]]);
/// let yt = xsinx(&xt);
///
/// // GP with constant mean model and squared exponential correlation model
/// // i.e. Oridinary Kriging model
/// let kriging = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
///                 ConstantMean::default(),
///                 SquaredExponentialCorr::default())
///                 .fit(&Dataset::new(xt, yt))
///                 .expect("Kriging trained");
///
/// // Use trained model for making predictions
/// let xtest = Array::linspace(0., 25., 26).insert_axis(Axis(1));
/// let ytest = xsinx(&xtest);
///
/// let ypred = kriging.predict(&xtest).expect("Kriging prediction");
/// let yvariances = kriging.predict_var(&xtest).expect("Kriging prediction");  
///```
///
/// # Reference:
///
/// Mohamed Amine Bouhlel, John T. Hwang, Nathalie Bartoli, Rémi Lafage, Joseph Morlier, Joaquim R.R.A. Martins,
/// [A Python surrogate modeling framework with derivatives](https://doi.org/10.1016/j.advengsoft.2019.03.005),
/// Advances in Engineering Software, Volume 135, 2019, 102662, ISSN 0965-9978.
///
/// Bouhlel, Mohamed Amine, et al. [Improving kriging surrogates of high-dimensional design
/// models by Partial Least Squares dimension reduction](https://hal.archives-ouvertes.fr/hal-01232938/document)
/// Structural and Multidisciplinary Optimization 53.5 (2016): 935-952.
///
#[derive(Debug)]
#[cfg_attr(
    feature = "serializable",
    derive(Serialize, Deserialize),
    serde(bound(
        serialize = "F: Serialize, Mean: Serialize, Corr: Serialize",
        deserialize = "F: Deserialize<'de>, Mean: Deserialize<'de>, Corr: Deserialize<'de>"
    ))
)]
pub struct GaussianProcess<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>> {
    /// Parameter of the autocorrelation model equal to the inverse of length scale
    theta: Array1<F>,
    /// Noise-to-signal ratio `tau^2 / sigma^2` (0 when no noise is modeled)
    #[cfg_attr(feature = "serializable", serde(default = "F::zero"))]
    noise_ratio: F,
    /// Reduced likelihood value (result from internal optimization)
    /// Maybe used to compare different trained models
    likelihood: F,
    /// Gaussian process internal fitted params
    inner_params: GpInnerParams<F>,
    /// Weights in case of KPLS dimension reduction coming from PLS regression (orig_dim, kpls_dim)
    w_star: Array2<F>,
    /// Training inputs
    xt_norm: NormalizedData<F>,
    /// Training outputs
    yt_norm: NormalizedData<F>,
    /// Training dataset (input, output)
    pub(crate) training_data: (Array2<F>, Array1<F>),
    /// Parameters used to fit this model
    pub(crate) params: GpValidParams<F, Mean, Corr>,
}

pub(crate) enum GpSamplingMethod {
    Cholesky,
    EigenValues,
}

/// Kriging as GP special case when using constant mean and squared exponential correlation
pub type Kriging<F> = GpParams<F, ConstantMean, SquaredExponentialCorr>;

impl<F: Float> Kriging<F> {
    /// Kriging parameters constructor
    pub fn params() -> GpParams<F, ConstantMean, SquaredExponentialCorr> {
        GpParams::new(ConstantMean(), SquaredExponentialCorr())
    }
}

impl<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>> Clone
    for GaussianProcess<F, Mean, Corr>
{
    fn clone(&self) -> Self {
        Self {
            theta: self.theta.to_owned(),
            noise_ratio: self.noise_ratio,
            likelihood: self.likelihood,
            inner_params: self.inner_params.clone(),
            w_star: self.w_star.to_owned(),
            xt_norm: self.xt_norm.clone(),
            yt_norm: self.yt_norm.clone(),
            training_data: self.training_data.clone(),
            params: self.params.clone(),
        }
    }
}

impl<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>> fmt::Display
    for GaussianProcess<F, Mean, Corr>
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "GP(mean={}, corr={}, theta={}, variance={}",
            self.params.mean, self.params.corr, self.theta, self.inner_params.sigma2,
        )?;
        if self.noise_ratio > F::zero() {
            write!(f, ", noise variance={}", self.noise_variance())?;
        }
        write!(f, ", likelihood={})", self.likelihood)
    }
}

impl<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>> GaussianProcess<F, Mean, Corr> {
    /// Gp parameters contructor
    pub fn params<NewMean: RegressionModel<F>, NewCorr: CorrelationModel<F>>(
        mean: NewMean,
        corr: NewCorr,
    ) -> GpParams<F, NewMean, NewCorr> {
        GpParams::new(mean, corr)
    }

    /// Predict output values at n given `x` points of nx components specified as a (n, nx) matrix.
    /// Returns n scalar output values as a vector (n,).
    pub fn predict(&self, x: &ArrayBase<impl Data<Elem = F>, Ix2>) -> Result<Array1<F>> {
        let xnorm = (x - &self.xt_norm.mean) / &self.xt_norm.std;
        // Compute the mean term at x
        let f = self.params.mean.coefs(&xnorm);
        // Compute the correlation term at x
        let corr = self._compute_correlation(&xnorm);
        // Scaled predictor
        let y_ = &f.dot(&self.inner_params.beta) + &corr.dot(&self.inner_params.gamma);
        // Predictor
        Ok((&y_ * &self.yt_norm.std + &self.yt_norm.mean).remove_axis(Axis(1)))
    }

    /// Predict variance values at n given `x` points of nx components specified as a (n, nx) matrix.
    /// Returns n variance values as (n,) column vector.
    pub fn predict_var(&self, x: &ArrayBase<impl Data<Elem = F>, Ix2>) -> Result<Array1<F>> {
        let xnorm = (x - &self.xt_norm.mean) / &self.xt_norm.std;
        let corr = self._compute_correlation(&xnorm);
        let (rt, u) = self._compute_rt_u(&xnorm, &corr);

        let mut mse = Array::ones(rt.ncols()) - rt.mapv(|v| v * v).sum_axis(Axis(0))
            + u.mapv(|v: F| v * v).sum_axis(Axis(0));
        mse.mapv_inplace(|v| self.inner_params.sigma2 * v);

        // Mean Squared Error might be slightly negative depending on
        // machine precision: set to zero in that case
        Ok(mse.mapv(|v| if v < F::zero() { F::zero() } else { F::cast(v) }))
    }

    /// Predict both output values and variance at n given `x` points of nx components
    pub fn predict_valvar(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix2>,
    ) -> Result<(Array1<F>, Array1<F>)> {
        let xnorm = (x - &self.xt_norm.mean) / &self.xt_norm.std;
        // Compute the mean term at x
        let f = self.params.mean.coefs(&xnorm);
        // Compute the correlation term at x
        let corr = self._compute_correlation(&xnorm);
        // Scaled predictor
        let y_ = &f.dot(&self.inner_params.beta) + &corr.dot(&self.inner_params.gamma);
        // Predictor
        let yp = (&y_ * &self.yt_norm.std + &self.yt_norm.mean).remove_axis(Axis(1));

        let (rt, u) = self._compute_rt_u(&xnorm, &corr);

        let mut mse = Array::ones(rt.ncols()) - rt.mapv(|v| v * v).sum_axis(Axis(0))
            + u.mapv(|v: F| v * v).sum_axis(Axis(0));
        mse.mapv_inplace(|v| self.inner_params.sigma2 * v);

        // Mean Squared Error might be slightly negative depending on
        // machine precision: set to zero in that case
        let vmse = mse.mapv(|v| if v < F::zero() { F::zero() } else { F::cast(v) });

        Ok((yp, vmse))
    }

    /// Predict the posterior covariance matrix between n given `x` points of nx components
    /// specified as a (n, nx) matrix. Returns a (n, n) matrix whose diagonal is the
    /// predicted variance (see [`GaussianProcess::predict_var`]).
    pub fn predict_covariance(&self, x: &ArrayBase<impl Data<Elem = F>, Ix2>) -> Result<Array2<F>> {
        Ok(self._compute_covariance(x))
    }

    /// Predict the posterior covariances `cov(z_k, x)` between m points `z` given as a (m, nx)
    /// matrix and a point `x` given as a (nx,) vector, and their derivatives wrt `x`.
    /// Returns the (m,) covariances and the (m, nx) derivatives. The covariances are the last
    /// column of [`GaussianProcess::predict_covariance`] of the points `[z; x]`, without the
    /// covariances between the `z` points.
    pub fn predict_covariance_with_gradients(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix1>,
        z: &ArrayBase<impl Data<Elem = F>, Ix2>,
    ) -> (Array1<F>, Array2<F>) {
        let inners = &self.inner_params;
        let x_std = &self.xt_norm.std;
        let xnorm = (x - &self.xt_norm.mean) / x_std;
        let znorm = (z - &self.xt_norm.mean) / x_std;

        // prior correlations k(x, z) (m, 1) and their derivatives (m, nx)
        let (k, dk) = self.correlation_with_jac_to(&xnorm, &znorm);
        // correlations with the training points r(x, X) (n, 1), derivatives (n, nx)
        let (r, dr) = self.correlation_with_jac(&xnorm);
        let f = self.params.mean.coefs(&xnorm.view().insert_axis(Axis(0)));
        let df = self.params.mean.jac(&xnorm);

        // rt = Rc^-1 . r(x, X), u = Rq^-t . (Ft^t . rt - f(x)^t), and their derivatives
        let rt = tri_solve(&inners.r_chol, r, UPLO::Lower);
        let u = tri_solve(
            &inners.ft_qr_r.t(),
            inners.ft.t().dot(&rt) - f.t(),
            UPLO::Lower,
        );
        let drt = tri_solve(&inners.r_chol, dr, UPLO::Lower);
        let du = tri_solve(
            &inners.ft_qr_r.t(),
            inners.ft.t().dot(&drt) - &df,
            UPLO::Lower,
        );
        // the same terms at the z points (n, m) and (p, m)
        let corr_z = self._compute_correlation(&znorm);
        let (rt_z, u_z) = self._compute_rt_u(&znorm, &corr_z);

        // cov(z, x) / sigma2 = k(z, x) - rt(z)^t . rt(x) + u(z)^t . u(x)
        let cov = k.column(0).to_owned() - rt_z.t().dot(&rt).column(0) + u_z.t().dot(&u).column(0);
        let dcov = dk - rt_z.t().dot(&drt) + u_z.t().dot(&du);
        let sigma2 = inners.sigma2;
        (cov.mapv(|v| sigma2 * v), dcov.mapv(|v| sigma2 * v) / x_std)
    }

    /// Compute covariance matrix given x points specified as a (n, nx) matrix
    fn _compute_covariance(&self, x: &ArrayBase<impl Data<Elem = F>, Ix2>) -> Array2<F> {
        let xnorm = (x - &self.xt_norm.mean) / &self.xt_norm.std;
        let corr = self._compute_correlation(&xnorm);
        let (rt, u) = self._compute_rt_u(&xnorm, &corr);

        let k = self.correlation_between(&xnorm, &xnorm);

        // let cov_matrix =
        //     &array![self.inner_params.sigma2] * (k - rt.t().to_owned().dot(&rt) + u.t().dot(&u));
        let mut cov_matrix = k - rt.t().to_owned().dot(&rt) + u.t().dot(&u);
        cov_matrix.mapv_inplace(|v| self.inner_params.sigma2 * v);
        cov_matrix
    }

    /// Compute `rt` and `u` matrices and return normalized x as well
    /// This method factorizes computations done to get variances and covariance matrix
    fn _compute_rt_u(
        &self,
        xnorm: &ArrayBase<impl Data<Elem = F>, Ix2>,
        corr: &ArrayBase<impl Data<Elem = F>, Ix2>,
    ) -> (Array2<F>, Array2<F>) {
        let inners = &self.inner_params;

        // rt = Rc^-1 . r(x, X)^t
        let rt = tri_solve(&inners.r_chol, corr.t().to_owned(), UPLO::Lower);
        // u = Rq^-t . (Ft^t . rt - f(x)^t) where Rq^t is lower triangular
        let rhs = inners.ft.t().dot(&rt) - self.params.mean.coefs(xnorm).t();
        let u = tri_solve(&inners.ft_qr_r.t(), rhs, UPLO::Lower);
        (rt, u)
    }

    /// Compute correlation matrix given x points specified as a (n, nx) matrix
    fn _compute_correlation(&self, xnorm: &ArrayBase<impl Data<Elem = F>, Ix2>) -> Array2<F> {
        self.correlation_between(xnorm, &self.xt_norm.data)
    }

    /// Correlation matrix (na, nb) between normalized points `a` (na, nx) and `b` (nb, nx).
    /// Computed by blocks of rows of `a`, so that the pairwise differences of the points
    /// ((na * nb, nx), and their transforms) are never held at once: about
    /// [`CORRELATION_BLOCK_SIZE`] differences at a time. Each value is computed as with the
    /// whole matrix of differences.
    fn correlation_between(
        &self,
        a: &ArrayBase<impl Data<Elem = F>, Ix2>,
        b: &ArrayBase<impl Data<Elem = F>, Ix2>,
    ) -> Array2<F> {
        let (na, nb) = (a.nrows(), b.nrows());
        let mut r = Array2::zeros((na, nb));
        let rows = (CORRELATION_BLOCK_SIZE / (nb * a.ncols()).max(1)).max(1);
        for (a_rows, mut r_rows) in a
            .axis_chunks_iter(Axis(0), rows)
            .zip(r.axis_chunks_iter_mut(Axis(0), rows))
        {
            // pairwise componentwise differences of the block rows with the `b` points
            let dx = self.kernel_distances(pairwise_differences(&a_rows, b));
            let block = self
                .params
                .corr
                .rval_from_distances(&dx, &self.theta, &self.w_star);
            r_rows.assign(&block.into_shape_with_order((a_rows.nrows(), nb)).unwrap());
        }
        r
    }

    /// Distances given to the correlation model for the differences `d` (n, nx)
    /// between normalized points: with theta groups, the Euclidean norms of the
    /// differences of each group (n, n_groups), otherwise the differences
    fn kernel_distances(&self, d: Array2<F>) -> Array2<F> {
        match self.params.theta_groups.as_deref() {
            Some(groups) => group_distances(&d, groups),
            None => d,
        }
    }

    /// With theta groups, the correlation model sees the normalized point `x` and
    /// the training points through their group distances: returns the origin and
    /// the opposite of the group distances (nt, n_groups), a point and training
    /// points of the correlation model whose differences are the group distances
    /// (`differences` gives `x - xtrain`), together with the differences (nt, nx)
    /// and the group distances themselves
    fn group_distances_from(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix1>,
        points: &ArrayBase<impl Data<Elem = F>, Ix2>,
        groups: &[usize],
    ) -> (Array1<F>, Array2<F>, Array2<F>, Array2<F>) {
        let d = differences(x, points);
        let dist = group_distances(&d, groups);
        let origin = Array1::zeros(dist.ncols());
        let xtrain = dist.mapv(|v| -v);
        (origin, xtrain, d, dist)
    }

    /// Derivatives of the correlations r(x, xtrain) (nt, nx) wrt the normalized point `x`
    fn correlation_jac(&self, x: &ArrayBase<impl Data<Elem = F>, Ix1>) -> Array2<F> {
        let corr = &self.params.corr;
        match self.params.theta_groups.as_deref() {
            None => corr.jac(x, &self.xt_norm.data, &self.theta, &self.w_star),
            Some(groups) => {
                let (origin, xtrain, d, dist) =
                    self.group_distances_from(x, &self.xt_norm.data, groups);
                let jac_dist = corr.jac(&origin, &xtrain, &self.theta, &self.w_star);
                group_jacobian(&jac_dist, &d, &dist, groups)
            }
        }
    }

    /// Correlations r(x, xtrain) (nt, 1) and their derivatives (nt, nx) wrt the
    /// normalized point `x`
    fn correlation_with_jac(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix1>,
    ) -> (Array2<F>, Array2<F>) {
        self.correlation_with_jac_to(x, &self.xt_norm.data)
    }

    /// Correlations r(x, points) (np, 1) between the normalized point `x` and normalized
    /// `points` (np, nx), and their derivatives (np, nx) wrt `x`
    fn correlation_with_jac_to(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix1>,
        points: &ArrayBase<impl Data<Elem = F>, Ix2>,
    ) -> (Array2<F>, Array2<F>) {
        let corr = &self.params.corr;
        match self.params.theta_groups.as_deref() {
            None => corr.rval_with_jac(x, points, &self.theta, &self.w_star),
            Some(groups) => {
                let (origin, xtrain, d, dist) = self.group_distances_from(x, points, groups);
                let (r, jac_dist) = corr.rval_with_jac(&origin, &xtrain, &self.theta, &self.w_star);
                (r, group_jacobian(&jac_dist, &d, &dist, groups))
            }
        }
    }

    /// Sample the gaussian process for `n_traj` trajectories using cholesky decomposition
    pub fn sample_chol(&self, x: &ArrayBase<impl Data<Elem = F>, Ix2>, n_traj: usize) -> Array2<F> {
        self._sample(x, n_traj, GpSamplingMethod::Cholesky)
    }

    /// Sample the gaussian process for `n_traj` trajectories using eigenvalues decomposition
    pub fn sample_eig(&self, x: &ArrayBase<impl Data<Elem = F>, Ix2>, n_traj: usize) -> Array2<F> {
        self._sample(x, n_traj, GpSamplingMethod::EigenValues)
    }

    /// Sample the gaussian process for `n_traj` trajectories using eigenvalues decomposition (alias of `sample_eig`)
    pub fn sample(&self, x: &ArrayBase<impl Data<Elem = F>, Ix2>, n_traj: usize) -> Array2<F> {
        self.sample_eig(x, n_traj)
    }

    /// Sample the gaussian process for `n_traj` trajectories using either
    /// cholesky or eigenvalues decomposition to compute the decomposition of the conditioned covariance matrix.
    /// The later one is recommended as cholesky decomposition suffer from occurence of ill-conditioned matrices
    /// when the number of x locations increase.
    fn _sample(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix2>,
        n_traj: usize,
        method: GpSamplingMethod,
    ) -> Array2<F> {
        let mean = self.predict(x).unwrap();
        let cov = self._compute_covariance(x);
        sample(x, mean.insert_axis(Axis(1)), cov, n_traj, method)
    }

    /// Retrieve optimized hyperparameters theta
    pub fn theta(&self) -> &Array1<F> {
        &self.theta
    }

    /// Estimated variance
    pub fn variance(&self) -> F {
        self.inner_params.sigma2
    }

    /// Noise-to-signal ratio `tau^2 / sigma^2` used by the model (0 when no noise is modeled)
    pub fn noise_ratio(&self) -> F {
        self.noise_ratio
    }

    /// Estimated variance `tau^2` of the gaussian noise on training outputs
    /// (0 when no noise is modeled)
    pub fn noise_variance(&self) -> F {
        self.noise_ratio * self.inner_params.sigma2
    }

    /// Retrieve reduced likelihood value
    pub fn likelihood(&self) -> F {
        self.likelihood
    }

    /// Retrieve number of PLS components 1 <= n <= x dimension, `None` without
    /// dimension reduction (in particular with theta groups alone, where one
    /// theta component weights each group)
    pub fn kpls_dim(&self) -> Option<usize> {
        // The weights map the inputs of the correlation model (input columns, or
        // groups of columns with theta groups) to the theta components
        if self.params.kpls_dim.is_some() && self.w_star.ncols() < self.w_star.nrows() {
            Some(self.w_star.ncols())
        } else {
            None
        }
    }

    /// Retrieve input and output dimensions
    pub fn dims(&self) -> (usize, usize) {
        (self.xt_norm.ncols(), self.yt_norm.ncols())
    }

    /// Update the model with `m` new training observations `(x_new, y_new)`
    /// without a full refit: theta and the input/output normalization are kept
    /// fixed, and the correlation matrix's Cholesky factor is updated with an
    /// exact block (rank-`m`) update instead of being recomputed from scratch.
    /// Consumes `self` and returns a new `GaussianProcess`.
    pub fn update(
        self,
        x_new: &ArrayBase<impl Data<Elem = F>, Ix2>,
        y_new: &ArrayBase<impl Data<Elem = F>, Ix1>,
    ) -> Result<Self> {
        let m = x_new.nrows();
        if m == 0 {
            return Ok(self);
        }
        let n = self.xt_norm.data.nrows();

        // Normalize new points using the EXISTING (frozen) mean/std.
        let xnew_norm = (x_new - &self.xt_norm.mean) / &self.xt_norm.std;
        let ynew_norm =
            (&y_new.to_owned().insert_axis(Axis(1)) - &self.yt_norm.mean) / &self.yt_norm.std;

        // R21 (m, n): correlation between new points and existing training points.
        let r21 = self._compute_correlation(&xnew_norm);

        // R22 (m, m): correlation among the new points themselves (+ nugget and noise ratio),
        // built the same way `reduced_likelihood` builds R for a fresh fit.
        let mut new_distances = DiffMatrix::new(&xnew_norm);
        new_distances.d = self.kernel_distances(std::mem::take(&mut new_distances.d));
        let rnew =
            self.params
                .corr
                .rval_from_distances(&new_distances.d, &self.theta, &self.w_star);
        let r22 = correlation_matrix(
            &new_distances,
            &rnew,
            self.params.nugget() + self.noise_ratio,
        );

        let l11 = self.inner_params.r_chol; // (n, n) lower triangular

        // L21 (m, n): solve L11 @ L21^T = R21^T
        let l21_t = solve_triangular(&l11, r21.t().to_owned(), UPLO::Lower)?; // (n, m)
        let l21 = l21_t.t().to_owned(); // (m, n)

        // Schur complement and its Cholesky factor L22 (m, m)
        let schur = r22 - l21.dot(&l21_t);
        let l22 = cholesky(schur)?;

        // Assemble the augmented Cholesky factor L (n+m, n+m)
        let mut l = Array2::<F>::zeros((n + m, n + m));
        l.slice_mut(s![..n, ..n]).assign(&l11);
        l.slice_mut(s![n.., ..n]).assign(&l21);
        l.slice_mut(s![n.., n..]).assign(&l22);

        // Extend F (mean-basis matrix) and its whitened counterpart ft = L^-1 F.
        // ft_top is UNCHANGED (still L11^-1 @ F_old) -- only the bottom m rows
        // need a new (small) triangular solve against L22.
        let fnew = self.params.mean.coefs(&xnew_norm); // (m, p)
        let ft_top = self.inner_params.ft; // (n, p)
        let ft_bottom = solve_triangular(&l22, &fnew - &l21.dot(&ft_top), UPLO::Lower)?;
        let mut ft = Array2::<F>::zeros((n + m, ft_top.ncols()));
        ft.slice_mut(s![..n, ..]).assign(&ft_top);
        ft.slice_mut(s![n.., ..]).assign(&ft_bottom);

        // Extend the whitened targets yt = L^-1 y. yt_top is an O(n^2) solve
        // against the frozen L11 (NOT a refactorization); yt_bottom is a small
        // solve against L22.
        let yt_top = solve_triangular(&l11, self.yt_norm.data.to_owned(), UPLO::Lower)?; // (n, 1)
        let yt_bottom = solve_triangular(&l22, &ynew_norm - &l21.dot(&yt_top), UPLO::Lower)?;
        let mut yt = Array2::<F>::zeros((n + m, 1));
        yt.slice_mut(s![..n, ..]).assign(&yt_top);
        yt.slice_mut(s![n.., ..]).assign(&yt_bottom);

        // Re-run the cheap (p is small) GLS step on the augmented system.
        let ft_qr = qr(&ft)?;
        let (likelihood, inner_params) = gls_params(l, ft, ft_qr, yt, self.yt_norm.std[0])?;

        // Append the new points to the stored (normalized and raw) datasets.
        let mut xt_data = Array2::<F>::zeros((n + m, self.xt_norm.data.ncols()));
        xt_data.slice_mut(s![..n, ..]).assign(&self.xt_norm.data);
        xt_data.slice_mut(s![n.., ..]).assign(&xnew_norm);

        let mut yt_data = Array2::<F>::zeros((n + m, 1));
        yt_data.slice_mut(s![..n, ..]).assign(&self.yt_norm.data);
        yt_data.slice_mut(s![n.., ..]).assign(&ynew_norm);

        let mut x_train = Array2::<F>::zeros((n + m, x_new.ncols()));
        x_train.slice_mut(s![..n, ..]).assign(&self.training_data.0);
        x_train.slice_mut(s![n.., ..]).assign(x_new);

        let mut y_train = Array1::<F>::zeros(n + m);
        y_train.slice_mut(s![..n]).assign(&self.training_data.1);
        y_train.slice_mut(s![n..]).assign(y_new);

        Ok(GaussianProcess {
            theta: self.theta,
            noise_ratio: self.noise_ratio,
            likelihood,
            inner_params,
            w_star: self.w_star,
            xt_norm: NormalizedData {
                data: xt_data,
                mean: self.xt_norm.mean,
                std: self.xt_norm.std,
            },
            yt_norm: NormalizedData {
                data: yt_data,
                mean: self.yt_norm.mean,
                std: self.yt_norm.std,
            },
            training_data: (x_train, y_train),
            params: self.params,
        })
    }

    /// Predict derivatives of the output prediction
    /// wrt the kxth component at a set of n points `x` specified as a (n, nx) matrix where x has nx components.
    /// This is the `kx` column of [`predict_gradients`](Self::predict_gradients).
    pub fn predict_kth_derivatives(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix2>,
        kx: usize,
    ) -> Array1<F> {
        self.predict_gradients(x).column(kx).to_owned()
    }

    /// Predict derivatives at a set of point `x` specified as a (n, nx) matrix where x has nx components.
    /// Returns a (n, nx) matrix containing output derivatives at x wrt each nx components
    pub fn predict_gradients(&self, x: &ArrayBase<impl Data<Elem = F>, Ix2>) -> Array2<F> {
        let mut drv = Array2::<F>::zeros((x.nrows(), self.xt_norm.data.ncols()));
        Zip::from(drv.rows_mut())
            .and(x.rows())
            .for_each(|mut row, xi| {
                let pred = self.predict_jacobian(&xi);
                row.assign(&pred.column(0));
            });
        drv
    }

    /// Predict gradient at a given x point
    /// Note: output is one dimensional, named jacobian as result is given as a one-column matrix  
    fn predict_jacobian(&self, x: &ArrayBase<impl Data<Elem = F>, Ix1>) -> Array2<F> {
        let xx = x.to_owned().insert_axis(Axis(0));
        let mut jac = Array2::zeros((xx.ncols(), 1));

        let xnorm = (xx - &self.xt_norm.mean) / &self.xt_norm.std;

        let beta = &self.inner_params.beta;
        let gamma = &self.inner_params.gamma;

        let df = self.params.mean.jac(&xnorm.row(0));
        let df_dx = df.t().dot(beta);

        let dr = self.correlation_jac(&xnorm.row(0));

        let dr_dx = df_dx + dr.t().dot(gamma);
        Zip::from(jac.rows_mut())
            .and(dr_dx.rows())
            .and(&self.xt_norm.std)
            .for_each(|mut jc, dr_i, std_i| {
                let jc_i = dr_i.map(|v| *v * self.yt_norm.std[0] / *std_i);
                jc.assign(&jc_i)
            });

        jac
    }

    /// Predict value, variance and their derivatives at a point `x` specified as a (nx,) vector.
    /// The correlation and its jacobian are evaluated once, and the four predictions share
    /// the two triangular solves against the Cholesky factor of \[R\].
    fn _predict_valvar_with_gradients_single(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix1>,
    ) -> (F, F, Array1<F>, Array1<F>) {
        let inners = &self.inner_params;
        let xnorm = (x - &self.xt_norm.mean) / &self.xt_norm.std;

        // r(x, X) (n, 1) and dr(x, X)/dx (n, nx)
        let (r, dr) = self.correlation_with_jac(&xnorm);
        // f(x) (1, p) and df(x)/dx (p, nx)
        let f = self.params.mean.coefs(&xnorm.view().insert_axis(Axis(0)));
        let df = self.params.mean.jac(&xnorm);

        // Value and its derivatives
        let val = (f.dot(&inners.beta) + r.t().dot(&inners.gamma))[[0, 0]];
        let dval = df.t().dot(&inners.beta) + dr.t().dot(&inners.gamma);

        // rt = Rc^-1 . r(x, X)
        let rt = tri_solve(&inners.r_chol, r, UPLO::Lower);
        // With A = f(x) - r(x, X)^t . R^-1 . F = f(x) - rt^t . Ft and Ft = Q . Rq
        // u = Rq^-t . (Ft^t . rt - f(x)^t) = -Rq^-t . A^t
        let u = tri_solve(
            &inners.ft_qr_r.t(),
            inners.ft.t().dot(&rt) - f.t(),
            UPLO::Lower,
        );
        let mse = F::one() - rt.mapv(|v| v * v).sum() + u.mapv(|v| v * v).sum();

        // inv_kr = Rc^-t . Rc^-1 . r(x, X) = R^-1 . r(x, X)
        let inv_kr = tri_solve(&inners.r_chol.t(), rt, UPLO::Upper);
        // p2 = r(x, X)^t . R^-1 . dr(x, X)/dx
        let p2 = inv_kr.t().dot(&dr);

        // B = F^t . R^-1 . F = Rq^t . Rq hence D = B^-1 . A^t = -Rq^-1 . u
        let d_mat = tri_solve(&inners.ft_qr_r, u.mapv(|v| -v), UPLO::Upper);
        // dA/dx = df(x)/dx^t - dr(x, X)/dx^t . R^-1 . F
        let d_a = df.t().to_owned() - dr.t().dot(inners.r_inv_f());
        // p4 = A . B^-1 . dA/dx^t
        let p4 = d_mat.t().dot(&d_a.t());

        let x_std = &self.xt_norm.std;
        let y_std = self.yt_norm.std[0];
        let sigma2 = inners.sigma2;
        let two = F::cast(2.);
        (
            val * y_std + self.yt_norm.mean[0],
            // Mean Squared Error might be slightly negative depending on
            // machine precision: set to zero in that case
            sigma2 * if mse < F::zero() { F::zero() } else { mse },
            dval.column(0).to_owned() * y_std / x_std,
            (p4 - p2).row(0).mapv(|v| two * sigma2 * v) / x_std,
        )
    }

    /// Predict output values, variances and their derivatives at a set of points `x`
    /// specified as a (n, nx) matrix where x has nx components.
    /// Returns (values (n,), variances (n,), value derivatives (n, nx), variance derivatives (n, nx)).
    /// Cheaper than calling `predict_valvar` and `predict_valvar_gradients` separately
    /// as the computations are shared.
    #[allow(clippy::type_complexity)]
    pub fn predict_valvar_with_gradients(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix2>,
    ) -> Result<(Array1<F>, Array1<F>, Array2<F>, Array2<F>)> {
        let mut vals = Array1::zeros(x.nrows());
        let mut vars = Array1::zeros(x.nrows());
        let mut val_derivs = Array2::zeros((x.nrows(), x.ncols()));
        let mut var_derivs = Array2::zeros((x.nrows(), x.ncols()));
        Zip::from(&mut vals)
            .and(&mut vars)
            .and(val_derivs.rows_mut())
            .and(var_derivs.rows_mut())
            .and(x.rows())
            .for_each(|val, var, mut val_der, mut var_der, x| {
                let (v, s, dv, ds) = self._predict_valvar_with_gradients_single(&x);
                *val = v;
                *var = s;
                val_der.assign(&dv);
                var_der.assign(&ds);
            });
        Ok((vals, vars, val_derivs, var_derivs))
    }

    /// Predict variance derivatives at a point `x` specified as a (nx,) vector where x has nx components.
    /// Returns a (nx,) vector containing variance derivatives at `x` wrt each nx components
    pub fn predict_var_gradients_single(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix1>,
    ) -> Array1<F> {
        self._predict_valvar_with_gradients_single(x).3
    }

    /// Predict variance derivatives at a set of points `x` specified as a (n, nx) matrix where x has nx components.
    /// Returns a (n, nx) matrix containing variance derivatives at `x` wrt each nx components
    pub fn predict_var_gradients(&self, x: &ArrayBase<impl Data<Elem = F>, Ix2>) -> Array2<F> {
        let mut derivs = Array::zeros((x.nrows(), x.ncols()));
        Zip::from(derivs.rows_mut())
            .and(x.rows())
            .for_each(|mut der, x| der.assign(&self.predict_var_gradients_single(&x)));
        derivs
    }

    /// Predict both value and variance gradients at a set of points `x` specified as a (n, nx) matrix
    /// where x has nx components.
    pub fn predict_valvar_gradients(
        &self,
        x: &ArrayBase<impl Data<Elem = F>, Ix2>,
    ) -> (Array2<F>, Array2<F>) {
        let (_, _, val_derivs, var_derivs) = self.predict_valvar_with_gradients(x).unwrap();
        (val_derivs, var_derivs)
    }
}

impl<F, D, Mean, Corr> PredictInplace<ArrayBase<D, Ix2>, Array1<F>>
    for GaussianProcess<F, Mean, Corr>
where
    F: Float,
    D: Data<Elem = F>,
    Mean: RegressionModel<F>,
    Corr: CorrelationModel<F>,
{
    fn predict_inplace(&self, x: &ArrayBase<D, Ix2>, y: &mut Array1<F>) {
        assert_eq!(
            x.nrows(),
            y.len(),
            "The number of data points must match the number of output targets."
        );

        let values = self.predict(x).expect("GP Prediction");
        *y = values;
    }

    fn default_target(&self, x: &ArrayBase<D, Ix2>) -> Array1<F> {
        Array1::zeros((x.nrows(),))
    }
}

/// Gausssian Process adaptator to implement `linfa::Predict` trait for variance prediction.
#[allow(dead_code)]
pub struct GpVariancePredictor<'a, F, Mean, Corr>(&'a GaussianProcess<F, Mean, Corr>)
where
    F: Float,
    Mean: RegressionModel<F>,
    Corr: CorrelationModel<F>;

impl<F, D, Mean, Corr> PredictInplace<ArrayBase<D, Ix2>, Array1<F>>
    for GpVariancePredictor<'_, F, Mean, Corr>
where
    F: Float,
    D: Data<Elem = F>,
    Mean: RegressionModel<F>,
    Corr: CorrelationModel<F>,
{
    fn predict_inplace(&self, x: &ArrayBase<D, Ix2>, y: &mut Array1<F>) {
        assert_eq!(
            x.nrows(),
            y.len(),
            "The number of data points must match the number of output targets."
        );

        let values = self.0.predict_var(x).expect("GP Prediction");
        *y = values;
    }

    fn default_target(&self, x: &ArrayBase<D, Ix2>) -> Array1<F> {
        Array1::zeros(x.nrows())
    }
}

impl<F: Float, Mean: RegressionModel<F>, Corr: CorrelationModel<F>, D: Data<Elem = F>>
    Fit<ArrayBase<D, Ix2>, ArrayBase<D, Ix1>, GpError> for GpValidParams<F, Mean, Corr>
{
    type Object = GaussianProcess<F, Mean, Corr>;

    /// Fit GP parameters using maximum likelihood
    fn fit(
        &self,
        dataset: &DatasetBase<ArrayBase<D, Ix2>, ArrayBase<D, Ix1>>,
    ) -> Result<Self::Object> {
        let x = dataset.records();
        let y = dataset.targets().to_owned().insert_axis(Axis(1));
        check_training_size(x)?;
        check_kpls_dim(self.kpls_dim(), x.ncols())?;
        check_columns_options(self.theta_groups(), self.unscaled_columns(), x.ncols())?;

        // Number of theta components
        let dim = self.theta_dim(x.ncols());

        let active = match self.theta_tuning() {
            ThetaTuning::Partial { active, .. } => {
                check_active(active, dim)?;
                active.to_vec()
            }
            ThetaTuning::Fixed(_) | ThetaTuning::Full { .. } => (0..dim).collect::<Vec<_>>(),
        };
        // Initial guess for theta, also the fixed theta, with one value per component
        let theta0 = broadcast_theta0(self.theta_tuning().init(), dim)?;

        let xtrain = NormalizedData::new_with_unscaled(x, self.unscaled_columns());
        let ytrain = NormalizedData::new(&y);

        // Weights of the inputs of the correlation model, the input columns or,
        // with theta groups, the groups of columns: PLS rotations (reduced to one
        // row per group with groups) or identity. PLS works on the normalized
        // inputs, the unscaled columns of each group scaled together to a unit
        // total variance (`pls_column_scales`), and its weights are expressed in
        // the coordinates the correlation model sees (unscaled columns centered).
        // Without unscaled columns, PLS standardizes the inputs itself, as
        // `xtrain` is (same results as before, to the last digit)
        let pls = || -> Result<Array2<F>> {
            if self.unscaled_columns().is_empty() {
                return pls_rotation(x, &y, self.kpls_dim(), true);
            }
            let scales =
                pls_column_scales(&xtrain.data, self.unscaled_columns(), self.theta_groups());
            let w = pls_rotation(
                &(&xtrain.data / &scales),
                &ytrain.data,
                self.kpls_dim(),
                false,
            )?;
            Ok(w / &scales.insert_axis(Axis(1)))
        };
        let w_star = match (self.theta_groups(), self.kpls_dim()) {
            (Some(groups), None) => Array2::eye(n_groups(groups)),
            (None, None) => Array2::eye(x.ncols()),
            (Some(groups), Some(_)) => group_rotation(&pls()?, groups),
            (None, Some(_)) => pls()?,
        };
        let mut x_distances = DiffMatrix::new(&xtrain.data);
        let sums = x_distances
            .d
            .mapv(|v| num_traits::float::Float::abs(v))
            .sum_axis(Axis(1));
        if *sums.min().unwrap() == F::zero() {
            log::warn!("Warning: multiple x have the same value (at least same row twice).");
        }
        // Inputs of the correlation model: with theta groups, the Euclidean norms
        // of the differences of each group
        let mut kernel_distances = std::mem::take(&mut x_distances.d);
        if let Some(groups) = self.theta_groups() {
            kernel_distances = group_distances(&kernel_distances, groups);
        }
        // Distances are transformed once for all correlation computations below
        let prepared_distances = self.corr().prepare_distances(kernel_distances);
        let fx = self.mean().coefs(&xtrain.data);

        // Noise ratio: either fixed or optimized along with theta
        let (noise_bounds, noise0) = match self.noise_ratio() {
            ParamTuning::Fixed(ratio) => (None, *ratio),
            ParamTuning::Optimized { init, bounds } => (Some(*bounds), *init),
        };

        // Theta base value, components to optimize (none when theta is fixed) and their bounds
        let (theta_base, active, theta_bounds) = match self.theta_tuning() {
            ThetaTuning::Fixed(_) => (theta0.to_owned(), vec![], vec![]),
            ThetaTuning::Full { init: _, bounds }
            | ThetaTuning::Partial {
                init: _,
                bounds,
                active: _,
            } => {
                let bounds = broadcast_bounds(bounds, dim)?;

                // Select bounds wrt to activity
                let active_bounds = bounds
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| active.contains(i))
                    .map(|(_, &b)| b)
                    .collect::<Vec<_>>();
                (theta0.to_owned(), active, active_bounds)
            }
        };
        let n_theta = active.len();

        let (opt_active, opt_noise) = if n_theta == 0 && noise_bounds.is_none() {
            // Easy path no optimization
            (Array1::zeros(0), noise0)
        } else {
            let base: f64 = 10.;
            // Optimizer actually used: COBYLA when L-BFGS-B lacks the likelihood gradient
            let theta_optimizer = match self.theta_optimizer() {
                ThetaOptimizer::Lbfgsb if n_theta > 0 && !self.corr().supports_theta_grad() => {
                    log::info!(
                        "{} correlation model has no derivatives wrt theta: COBYLA is used instead of L-BFGS-B",
                        self.corr()
                    );
                    ThetaOptimizer::Cobyla
                }
                theta_optimizer => theta_optimizer,
            };
            let algorithm = match theta_optimizer {
                ThetaOptimizer::Cobyla => Algorithm::Cobyla,
                ThetaOptimizer::Lbfgsb => Algorithm::Lbfgsb,
            };
            let ystd2 = ytrain.std[0] * ytrain.std[0];
            // Opposite of the likelihood and its gradient when requested (L-BFGS-B)
            let objfn = |x: &[f64], gradient: Option<&mut [f64]>, _params: &mut ()| -> f64 {
                let mut theta = theta_base.to_owned();
                std::iter::zip(&active, &x[..n_theta])
                    .for_each(|(&i, xi)| theta[i] = F::cast(base.powf(*xi)));
                let noise_ratio = if noise_bounds.is_some() {
                    F::cast(base.powf(x[n_theta]))
                } else {
                    noise0
                };

                // check params as optimizer may return nan values
                if noise_ratio.is_nan() || theta.iter().any(|v| v.is_nan()) {
                    // shortcut return worst value wrt to rlf minimization
                    return f64::INFINITY;
                }
                let rxx =
                    self.corr()
                        .rval_from_prepared_distances(&prepared_distances, &theta, &w_star);
                let Ok((lkh, inner_params)) = reduced_likelihood(
                    &fx,
                    rxx.view(),
                    &x_distances,
                    &ytrain,
                    self.nugget(),
                    noise_ratio,
                ) else {
                    return f64::INFINITY;
                };
                if let Some(gradient) = gradient {
                    let Some(grad) = reduced_likelihood_gradient(
                        self.corr(),
                        &x_distances,
                        &prepared_distances,
                        &rxx,
                        &theta,
                        &w_star,
                        &inner_params,
                        inner_params.sigma2 / ystd2,
                        &active,
                        noise_bounds.map(|_| noise_ratio),
                    ) else {
                        return f64::INFINITY;
                    };
                    std::iter::zip(gradient.iter_mut(), &grad).for_each(|(g, v)| *g = -into_f64(v));
                }
                -into_f64(&lkh)
            };

            // Optimization parameters: [theta_active..., [noise_ratio]] (log10 scale)
            let mut params0 = theta_base.select(Axis(0), &active).to_vec();
            let mut bounds = theta_bounds;
            if let Some(noise_bounds) = noise_bounds {
                params0.push(noise0);
                bounds.push(noise_bounds);
            }
            // Multistart: user params0 + LHS samples within bounds
            let (params_inits, bounds) =
                prepare_multistart(self.n_start(), &Array1::from_vec(params0), &bounds);
            // Evaluations budget of a start scaled by the optimizer factor
            let maxeval = theta_optimizer
                .max_eval((10 * params_inits.ncols()).clamp(GP_OPTIM_MIN_EVAL, self.max_eval()));
            let opt_params = multistart_minimize(
                objfn,
                &params_inits,
                &bounds,
                OptimParams {
                    algorithm,
                    maxeval,
                    ..OptimParams::default()
                },
                self.cancellation(),
            );
            // a cancelled optimization gives meaningless hyperparameters
            if self.cancellation().is_cancelled() {
                return Err(GpError::Interrupted);
            }
            let opt_params = opt_params.1.mapv(|v| F::cast(base.powf(v)));
            let opt_noise = if noise_bounds.is_some() {
                opt_params[n_theta]
            } else {
                noise0
            };
            (opt_params.slice(s![..n_theta]).to_owned(), opt_noise)
        };

        // Set optimized theta components
        let opt_theta = match self.theta_tuning() {
            ThetaTuning::Fixed(_) => theta0,
            ThetaTuning::Full { init: _, bounds: _ } => opt_active,
            ThetaTuning::Partial {
                init: _,
                bounds: _,
                active,
            } => {
                // In case of partial optimization we set only active components
                let mut opt_theta = theta0;
                std::iter::zip(active.clone(), opt_active)
                    .for_each(|(i, xi)| opt_theta[i] = F::cast(xi));
                opt_theta
            }
        };

        let rxx =
            self.corr()
                .rval_from_prepared_distances(&prepared_distances, &opt_theta, &w_star);
        let (lkh, inner_params) =
            reduced_likelihood(&fx, rxx, &x_distances, &ytrain, self.nugget(), opt_noise)?;
        Ok(GaussianProcess {
            theta: opt_theta,
            noise_ratio: opt_noise,
            likelihood: lkh,
            inner_params,
            w_star,
            xt_norm: xtrain,
            yt_norm: ytrain,
            training_data: (x.to_owned(), y.to_owned().remove_axis(Axis(1))),
            params: self.clone(),
        })
    }
}

/// Correlation matrix of the points of `distances` given the correlation values `rvals`
/// of their pairs, with `diag` added on the diagonal (nugget and noise ratio)
fn correlation_matrix<F: Float>(
    distances: &DiffMatrix<F>,
    rvals: &ArrayBase<impl Data<Elem = F>, Ix2>,
    diag: F,
) -> Array2<F> {
    let mut r_mx: Array2<F> = Array2::<F>::eye(distances.n_obs).mapv(|v| v + v * diag);
    for (i, ij) in distances.d_indices.outer_iter().enumerate() {
        r_mx[[ij[0], ij[1]]] = rvals[[i, 0]];
        r_mx[[ij[1], ij[0]]] = rvals[[i, 0]];
    }
    r_mx
}

/// Compute reduced likelihood function
/// fx: mean factors term at x samples,
/// rxx: correlation factors at x samples,
/// x_distances: pairwise distances between x samples
/// ytrain: normalized output training values
/// nugget: factor to improve numerical stability
/// noise_ratio: noise-to-signal ratio tau^2 / sigma^2 added to the diagonal of R
fn reduced_likelihood<F: Float>(
    fx: &ArrayBase<impl Data<Elem = F>, Ix2>,
    rxx: ArrayBase<impl Data<Elem = F>, Ix2>,
    x_distances: &DiffMatrix<F>,
    ytrain: &NormalizedData<F>,
    nugget: F,
    noise_ratio: F,
) -> Result<(F, GpInnerParams<F>)> {
    // Set up R
    let r_mx = correlation_matrix(x_distances, &rxx, nugget + noise_ratio);
    // R cholesky decomposition
    let r_chol = cholesky(r_mx)?;
    // Solve generalized least squared problem
    let ft = solve_triangular(&r_chol, fx.to_owned(), UPLO::Lower)?;
    let ft_qr = qr(&ft)?;

    // Check whether we have an ill-conditionned problem
    let sv_qr_r = singular_values(&ft_qr.1)?;
    let cond_ft = sv_qr_r[sv_qr_r.len() - 1] / sv_qr_r[0];
    if cond_ft < F::cast(1e-10) {
        let sv_f = singular_values(fx)?;
        let cond_fx = sv_f[0] / sv_f[sv_f.len() - 1];
        if cond_fx > F::cast(1e15) {
            return Err(GpError::LikelihoodComputationError(
                "F is too ill conditioned. Poor combination \
                of regression model and observations."
                    .to_string(),
            ));
        } else {
            // ft is too ill conditioned, get out (try different theta)
            return Err(GpError::LikelihoodComputationError(
                "ft is too ill conditioned, try another theta again".to_string(),
            ));
        }
    }
    let yt = solve_triangular(&r_chol, ytrain.data.to_owned(), UPLO::Lower)?;

    gls_params(r_chol, ft, ft_qr, yt, ytrain.std[0])
}

/// Compute the gradient of the reduced likelihood wrt log10 of the optimized hyperparameters:
/// the `active` theta components, then the noise ratio when `noise_ratio` is given (optimized).
/// corr: correlation model providing derivatives wrt theta,
/// x_distances: pairs of x samples (only indices and number of samples are used),
/// prepared: distances between x samples prepared by `corr`,
/// rxx: correlation factors of the pairs (given theta and w_star),
/// inner_params: internal params computed by [reduced_likelihood] with rxx,
/// sigma2: process variance estimated on normalized output training values.
/// Returns None when the correlation model does not provide derivatives wrt theta.
///
/// With R the correlation matrix, gamma = R^-1 (y - F beta) and Psi = gamma gamma^t / sigma2 - R^-1,
/// d(reduced_likelihood)/d(log10 p) = p tr(Psi dR/dp) for any hyperparameter p
/// as beta and sigma2 derivatives vanish at their optimal values.
#[allow(clippy::too_many_arguments)]
fn reduced_likelihood_gradient<F: Float>(
    corr: &impl CorrelationModel<F>,
    x_distances: &DiffMatrix<F>,
    prepared: &ArrayBase<impl Data<Elem = F>, Ix2>,
    rxx: &ArrayBase<impl Data<Elem = F>, Ix2>,
    theta: &ArrayBase<impl Data<Elem = F>, Ix1>,
    w_star: &ArrayBase<impl Data<Elem = F>, Ix2>,
    inner_params: &GpInnerParams<F>,
    sigma2: F,
    active: &[usize],
    noise_ratio: Option<F>,
) -> Option<Array1<F>> {
    let r_inv = cholesky_inverse(&inner_params.r_chol).ok()?;
    let gamma = inner_params.gamma.column(0);
    let mut grad = Vec::with_capacity(active.len() + 1);
    if !active.is_empty() {
        // dR/dtheta_l is zero on the diagonal and equal to r_ij . dln(r_ij)/dtheta_l otherwise:
        // tr(Psi dR/dtheta_l) = 2 sum_{i<j} Psi_ij r_ij dln(r_ij)/dtheta_l
        let coefs = Zip::from(x_distances.d_indices.rows())
            .and(rxx.column(0))
            .map_collect(|ij, &r| {
                (gamma[ij[0]] * gamma[ij[1]] / sigma2 - r_inv[[ij[0], ij[1]]]) * r
            });
        let dlog_r = corr.log_rval_theta_grad_dot(prepared, theta, w_star, &coefs)?;
        let two = F::cast(2.);
        grad.extend(active.iter().map(|&l| two * theta[l] * dlog_r[l]));
    }
    if let Some(noise_ratio) = noise_ratio {
        // dR/d(noise_ratio) = I: tr(Psi) = gamma^t gamma / sigma2 - tr(R^-1)
        let tr_psi = gamma.dot(&gamma) / sigma2 - r_inv.diag().sum();
        grad.push(noise_ratio * tr_psi);
    }
    Some(Array1::from_vec(grad))
}

/// Generalized least squares estimation of the GP parameters and reduced likelihood given
/// the Cholesky factor `r_chol` of the correlation matrix R, the regression matrix whitened
/// by R `ft = r_chol^-1 . F` with its QR decomposition, the normalized outputs whitened by R
/// `yt = r_chol^-1 . y` and the outputs standard deviation `y_std`
fn gls_params<F: Float>(
    r_chol: Array2<F>,
    ft: Array2<F>,
    (ft_qr_q, ft_qr_r): (Array2<F>, Array2<F>),
    yt: Array2<F>,
    y_std: F,
) -> Result<(F, GpInnerParams<F>)> {
    let beta = solve_triangular(&ft_qr_r, ft_qr_q.t().dot(&yt), UPLO::Upper)?;
    let rho = yt - ft.dot(&beta);
    let rho_sqr = rho.mapv(|v| v * v).sum_axis(Axis(0));

    let gamma = solve_triangular(&r_chol.t(), rho, UPLO::Upper)?;
    // The determinant of R is equal to the squared product of
    // the diagonal elements of its Cholesky decomposition r_chol
    let n_obs: F = F::cast(r_chol.nrows());

    let logdet = r_chol.diag().mapv(|v: F| v.log10()).sum() * F::cast(2.) / n_obs;

    // Reduced likelihood
    let sigma2 = rho_sqr / n_obs;
    let reduced_likelihood = -n_obs * (sigma2.sum().log10() + logdet);

    Ok((
        reduced_likelihood,
        GpInnerParams {
            sigma2: sigma2[0] * y_std * y_std,
            beta,
            gamma,
            r_chol,
            ft,
            ft_qr_r,
            r_inv_f: OnceLock::new(),
        },
    ))
}

/// Check theta groups and unscaled columns against the input dimension `nx`
fn check_columns_options(
    theta_groups: Option<&[usize]>,
    unscaled_columns: &[usize],
    nx: usize,
) -> Result<()> {
    if let Some(groups) = theta_groups
        && groups.len() != nx
    {
        return Err(GpError::InvalidValueError(format!(
            "`theta_groups` should give one group per input column ({nx}), got {}",
            groups.len()
        )));
    }
    if let Some(j) = unscaled_columns.iter().find(|&&j| j >= nx) {
        return Err(GpError::InvalidValueError(format!(
            "unscaled column {j} out of range: the inputs have {nx} columns"
        )));
    }
    Ok(())
}

/// Sample the gaussian process for `n_traj` trajectories using either
/// cholesky or eigenvalues decomposition to compute the decomposition of the conditioned covariance matrix.
/// `cov_x` is the covariance matrix at the given x points [n, nx]
/// The later one is recommended as cholesky decomposition suffer from occurence of ill-conditioned matrices
/// when the number of x locations increase.
pub(crate) fn sample<F: Float>(
    x: &ArrayBase<impl Data<Elem = F>, Ix2>,
    mean_x: Array2<F>,
    cov_x: Array2<F>,
    n_traj: usize,
    method: GpSamplingMethod,
) -> Array2<F> {
    let n_eval = x.nrows();
    let c = match method {
        GpSamplingMethod::Cholesky => cholesky(cov_x).unwrap(),
        GpSamplingMethod::EigenValues => {
            let (v, w) = eigh(cov_x).unwrap();
            let v = v.mapv(|x| {
                // We lower bound the float value at 1e-9
                if x < F::cast(1e-9) {
                    return F::zero();
                }
                x.sqrt()
            });
            w.dot(&Array2::from_diag(&v))
        }
    };
    let normal = Normal::new(0., 1.).unwrap();
    let ary = Array::random((n_eval, n_traj), normal).mapv(|v| F::cast(v));
    mean_x.to_owned() + c.dot(&ary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cancelled_fit_is_interrupted() {
        let xt = arr2(&[[0.0], [5.0], [10.0], [15.0], [18.0], [20.0], [25.0]]);
        let yt = arr1(&[0.0, 1.0, 1.5, 0.9, 1.0, 0.5, 0.2]);
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = calls.clone();
        let res = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .cancellation(crate::Cancellation::new(move || {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }))
        .fit(&Dataset::new(xt, yt));
        assert!(matches!(res, Err(GpError::Interrupted)));
        // checked before each start, no optimization run
        assert!(calls.load(std::sync::atomic::Ordering::Relaxed) > 0);
    }
    use approx::{assert_abs_diff_eq, assert_abs_diff_ne};
    use argmin_testfunctions::rosenbrock;
    use egobox_doe::{Lhs, LhsKind, SamplingMethod};
    use linfa::prelude::{Dataset, Predict};
    use linfa_linalg::norm::Norm;
    use ndarray::{Array, Zip, arr1, arr2, array};
    use ndarray_npy::write_npy;
    use ndarray_rand::RandomExt;
    use ndarray_rand::rand::SeedableRng;
    use ndarray_rand::rand_distr::Uniform;
    use ndarray_stats::DeviationExt;
    use paste::paste;
    use rand_xoshiro::Xoshiro256Plus;

    #[test]
    fn test_fit_single_point_is_an_error() {
        let xt = arr2(&[[0.5, 1.0]]);
        let yt = arr1(&[3.0]);
        let res = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .fit(&Dataset::new(xt, yt));
        assert!(matches!(res, Err(GpError::InvalidValueError(_))));
    }

    #[test]
    fn test_fit_less_points_than_regression_terms_is_an_error() {
        // 5 points for the 6 terms of a 2D quadratic trend
        let xt = arr2(&[[0., 0.], [1., 0.], [0., 1.], [1., 1.], [0.5, 0.2]]);
        let yt = arr1(&[0., 1., 2., 3., 4.]);
        let res = GaussianProcess::<f64, QuadraticMean, SquaredExponentialCorr>::params(
            QuadraticMean::default(),
            SquaredExponentialCorr::default(),
        )
        .fit(&Dataset::new(xt, yt));
        assert!(res.is_err());
    }

    #[test]
    fn test_f32_and_f64_fits_agree() {
        // Same training data in single and double precision: the hyperparameters
        // optimization must give close models (likelihoods converted to f64 safely),
        // up to single precision effects on a flat likelihood (about 1% with blas)
        let xt = arr2(&[[0.0], [5.0], [10.0], [15.0], [18.0], [20.0], [25.0]]);
        let yt = (&xt - 3.5) * ((&xt - 3.5) / std::f64::consts::PI).mapv(|v| v.sin());
        let yt = yt.remove_axis(Axis(1));
        let gp64 = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .fit(&Dataset::new(xt.clone(), yt.clone()))
        .expect("f64 GP fitted");
        let gp32 = GaussianProcess::<f32, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .fit(&Dataset::new(xt.mapv(|v| v as f32), yt.mapv(|v| v as f32)))
        .expect("f32 GP fitted");
        let (theta64, theta32) = (gp64.theta()[0], gp32.theta()[0] as f64);
        assert!(
            (theta64 - theta32).abs() <= 5e-2 * theta64.abs(),
            "theta f64 = {theta64}, theta f32 = {theta32}"
        );
        assert!(
            (gp64.likelihood() - gp32.likelihood() as f64).abs() <= 5e-2 * gp64.likelihood().abs(),
            "likelihood f64 = {}, likelihood f32 = {}",
            gp64.likelihood(),
            gp32.likelihood()
        );
    }
    #[test]
    fn test_constant_function() {
        let dim = 3;
        let lim = array![[0., 1.]];
        let xlimits = lim.broadcast((dim, 2)).unwrap();
        let rng = Xoshiro256Plus::seed_from_u64(42);
        let nt = 5;
        let xt = Lhs::new(&xlimits).with_rng(rng).sample(nt);
        let yt = Array::from_vec(vec![3.1; nt]);
        let gp = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .theta_init(array![0.1])
        .kpls_dim(Some(1))
        .fit(&Dataset::new(xt, yt))
        .expect("GP fit error");
        let rng = Xoshiro256Plus::seed_from_u64(43);
        let xtest = Lhs::new(&xlimits).with_rng(rng).sample(nt);
        let ytest = gp.predict(&xtest).expect("prediction error");
        assert_abs_diff_eq!(Array::from_elem((nt,), 3.1), ytest, epsilon = 1e-6);
    }

    macro_rules! test_gp {
        ($regr:ident, $corr:ident) => {
            paste! {

                #[test]
                fn [<test_gp_ $regr:snake _ $corr:snake >]() {
                    let xt = array![[0.0], [1.0], [2.0], [3.0], [4.0]];
                    let xplot = Array::linspace(0., 4., 100).insert_axis(Axis(1));
                    let yt = array![0.0, 1.0, 1.5, 0.9, 1.0];
                    let gp = GaussianProcess::<f64, [<$regr Mean>], [<$corr Corr>] >::params(
                        [<$regr Mean>]::default(),
                        [<$corr Corr>]::default(),
                    )
                    .theta_init(array![0.1])
                    .fit(&Dataset::new(xt, yt))
                    .expect("GP fit error");
                    let yvals = gp
                        .predict(&arr2(&[[1.0], [3.5]]))
                        .expect("prediction error");
                    let expected_y = arr1(&[1.0, 0.9]);
                    assert_abs_diff_eq!(expected_y, yvals, epsilon = 0.5);

                    let gpr_vals = gp.predict(&xplot).unwrap();

                    let yvars = gp
                        .predict_var(&arr2(&[[1.0], [3.5]]))
                        .expect("prediction error");
                    let expected_vars = arr1(&[0., 0.1]);
                    assert_abs_diff_eq!(expected_vars, yvars, epsilon = 0.5);

                    let gpr_vars = gp.predict_var(&xplot).unwrap();

                    let test_dir = "target/tests";
                    std::fs::create_dir_all(test_dir).ok();

                    let xplot_file = stringify!([<gp_x_ $regr:snake _ $corr:snake >]);
                    let file_path = format!("{}/{}.npy", test_dir, xplot_file);
                    write_npy(file_path, &xplot).expect("x saved");

                    let gp_vals_file = stringify!([<gp_vals_ $regr:snake _ $corr:snake >]);
                    let file_path = format!("{}/{}.npy", test_dir, gp_vals_file);
                    write_npy(file_path, &gpr_vals).expect("gp vals saved");

                    let gp_vars_file = stringify!([<gp_vars_ $regr:snake _ $corr:snake >]);
                    let file_path = format!("{}/{}.npy", test_dir, gp_vars_file);
                    write_npy(file_path, &gpr_vars).expect("gp vars saved");
                }
            }
        };
    }

    test_gp!(Constant, SquaredExponential);
    test_gp!(Constant, Matern52);
    test_gp!(Linear, AbsoluteExponential);
    test_gp!(Quadratic, Matern32);

    fn griewank(x: &Array2<f64>) -> Array1<f64> {
        let dim = x.ncols();
        let d = Array1::linspace(1., dim as f64, dim).mapv(|v| v.sqrt());
        let mut y = Array1::zeros((x.nrows(),));
        Zip::from(&mut y).and(x.rows()).for_each(|y, x| {
            let s = x.mapv(|v| v * v).sum() / 4000.;
            let p = (x.to_owned() / &d)
                .mapv(|v| v.cos())
                .fold(1., |acc, x| acc * x);
            *y = s - p + 1.;
        });
        y
    }

    #[test]
    fn test_kpls_griewank() {
        let dims = [5]; // , 10, 60];
        let nts = [100]; // , 300, 500];
        let lim = array![[-600., 600.]];

        let test_dir = "target/tests";
        std::fs::create_dir_all(test_dir).ok();

        (0..dims.len()).for_each(|i| {
            let dim = dims[i];
            let nt = nts[i];
            let xlimits = lim.broadcast((dim, 2)).unwrap();

            let prefix = "griewank";
            let xfilename = format!("{test_dir}/{prefix}_xt_{nt}x{dim}.npy");
            let yfilename = format!("{test_dir}/{prefix}_yt_{nt}x1.npy");

            let rng = Xoshiro256Plus::seed_from_u64(42);
            let xt = Lhs::new(&xlimits).with_rng(rng).sample(nt);
            write_npy(xfilename, &xt).expect("cannot save xt");
            let yt = griewank(&xt);
            write_npy(yfilename, &yt).expect("cannot save yt");

            let gp = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
                ConstantMean::default(),
                SquaredExponentialCorr::default(),
            )
            .kpls_dim(Some(3))
            .fit(&Dataset::new(xt, yt))
            .expect("GP fit error");

            let rng = Xoshiro256Plus::seed_from_u64(0);
            let xtest = Lhs::new(&xlimits).with_rng(rng).sample(100);
            //let xtest = Array2::ones((1, dim));
            let ytest = gp.predict(&xtest).expect("prediction error");
            let ytrue = griewank(&xtest);

            let nrmse = (ytrue.to_owned() - &ytest).norm_l2() / ytrue.norm_l2();
            println!(
                "diff={}  ytrue={} nrsme={}",
                (ytrue.to_owned() - &ytest).norm_l2(),
                ytrue.norm_l2(),
                nrmse
            );
            assert_abs_diff_eq!(nrmse, 0., epsilon = 1e-2);
        });
    }

    /// Test that incremental GP update produces identical predictions to full refit
    /// with fixed theta (no hyperparameter optimization).
    ///
    /// This validates the mathematical equivalence of the O(n²k) update algorithm
    /// versus the O(n³) full refit algorithm.
    ///
    /// Performance results (for reference, not tested):
    /// - Small datasets (50→150 pts): ~20× speedup with update
    /// - Medium datasets (100→200 pts): ~17× speedup with update
    /// - Larger batches (k=20): ~7× speedup with update
    ///
    /// The speedup grows with dataset size due to O(n²k) vs O(n³) complexity.
    #[test]
    fn test_update_vs_refit_predictions() {
        use ndarray_rand::rand::Rng;

        let n_initial = 50;
        let n_new = 10;
        let dim = 3;
        let n_iterations = 10;

        // Generate training data with fixed seed
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let xlimits = array![[-1., 1.]];
        let xlimits = xlimits.broadcast((dim, 2)).unwrap();
        let xt_initial = Lhs::new(&xlimits).with_rng(rng.clone()).sample(n_initial);
        let yt_initial = sphere(&xt_initial);

        // Generate all new points upfront with same rng
        let n_total_new = n_new * n_iterations;
        let mut x_new_all = Array2::zeros((n_total_new, dim));
        for i in 0..n_total_new {
            for j in 0..dim {
                x_new_all[[i, j]] = rng.sample(Uniform::new(-1., 1.));
            }
        }
        let y_new_all = sphere(&x_new_all);

        // Generate test data
        let xtest = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(999))
            .sample(100);
        let ytest_true = sphere(&xtest);

        let theta_init = arr1(&[1.0]);

        // Build model using incremental updates
        let mut gp_update = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .theta_tuning(ThetaTuning::Fixed(theta_init.clone()))
        .fit(&Dataset::new(xt_initial.clone(), yt_initial.clone()))
        .expect("Initial fit failed");

        for i in 0..n_iterations {
            let start_idx = i * n_new;
            let end_idx = (i + 1) * n_new;
            let x_new = x_new_all
                .slice(ndarray::s![start_idx..end_idx, ..])
                .to_owned();
            let y_new = y_new_all.slice(ndarray::s![start_idx..end_idx]).to_owned();

            gp_update = gp_update.update(&x_new, &y_new).expect("Update failed");
        }

        // Build model using full refit on all data
        let mut xt_final = xt_initial.clone();
        let mut yt_final = yt_initial.clone();

        for i in 0..n_iterations {
            let end_idx = (i + 1) * n_new;
            xt_final = ndarray::concatenate(
                Axis(0),
                &[
                    xt_final.view(),
                    x_new_all.slice(ndarray::s![..end_idx, ..]).view(),
                ],
            )
            .unwrap()
            .to_owned();
            yt_final = ndarray::concatenate(
                Axis(0),
                &[
                    yt_final.view(),
                    y_new_all.slice(ndarray::s![..end_idx]).view(),
                ],
            )
            .unwrap()
            .to_owned();
        }

        let gp_refit = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .theta_tuning(ThetaTuning::Fixed(theta_init.clone()))
        .fit(&Dataset::new(xt_final, yt_final))
        .expect("Refit failed");

        // Compare predictions - they should be numerically very close
        let ypred_update = gp_update.predict(&xtest).expect("Update prediction failed");
        let ypred_refit = gp_refit.predict(&xtest).expect("Refit prediction failed");

        // Check that predictions are very close (allowing for numerical precision in incremental updates)
        // The update algorithm involves sequential matrix operations that accumulate small numerical errors
        let diff = &ypred_update - &ypred_refit;
        let abs_diff = diff.mapv(|v| v.abs());
        let max_diff = abs_diff.max().unwrap();
        println!("Max prediction difference: {:.6}", max_diff);
        // The update algorithm accumulates numerical errors over multiple iterations
        // Max difference around 0.003-0.005 is acceptable for this test configuration
        assert!(
            *max_diff < 1e-2,
            "Max difference {} exceeds tolerance 1e-2",
            max_diff
        );

        // Also verify both models predict the true function reasonably well
        let mse_update = ((&ypred_update - &ytest_true).mapv(|v| v * v)).sum() / 100.0;
        let mse_refit = ((&ypred_refit - &ytest_true).mapv(|v| v * v)).sum() / 100.0;

        println!("MSE (update): {:.6}", mse_update);
        println!("MSE (refit):  {:.6}", mse_refit);

        // Both should have similar prediction quality (within numerical tolerance)
        let mse_diff = (mse_update - mse_refit).abs();
        println!("MSE difference: {:.6}", mse_diff);
        assert!(
            mse_diff < 1e-2,
            "MSE difference {} exceeds tolerance 1e-2",
            mse_diff
        );
    }

    fn tensor_product_exp(x: &ArrayBase<impl Data<Elem = f64>, Ix2>) -> Array1<f64> {
        x.mapv(|v| v.exp()).map_axis(Axis(1), |row| row.product())
    }

    #[test]
    fn test_kpls_tp_exp() {
        let dim = 3;
        let nt = 300;
        let lim = array![[-1., 1.]];
        let xlimits = lim.broadcast((dim, 2)).unwrap();
        let rng = Xoshiro256Plus::seed_from_u64(42);
        let xt = Lhs::new(&xlimits).with_rng(rng).sample(nt);
        let yt = tensor_product_exp(&xt);

        let gp = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .kpls_dim(Some(1))
        .fit(&Dataset::new(xt, yt))
        .expect("GP training");

        let xv = Lhs::new(&xlimits).sample(100);
        let yv = tensor_product_exp(&xv);

        let ytest = gp.predict(&xv).unwrap();
        let err = ytest.l2_dist(&yv).unwrap() / yv.norm_l2();
        assert_abs_diff_eq!(err, 0., epsilon = 2e-2);
    }

    fn rosenb(x: &ArrayBase<impl Data<Elem = f64>, Ix2>) -> Array1<f64> {
        let mut y: Array1<f64> = Array1::zeros((x.nrows(),));
        Zip::from(&mut y).and(x.rows()).par_for_each(|yi, xi| {
            *yi = rosenbrock(&xi.to_vec());
        });
        y
    }

    #[test]
    fn test_kpls_rosenb() {
        let dim = 20;
        let nt = 30;
        let lim = array![[-1., 1.]];
        let xlimits = lim.broadcast((dim, 2)).unwrap();
        let rng = Xoshiro256Plus::seed_from_u64(42);
        let xt = Lhs::new(&xlimits).with_rng(rng).sample(nt);
        let yt = rosenb(&xt);

        let gp = GaussianProcess::<f64, ConstantMean, Matern32Corr>::params(
            ConstantMean::default(),
            Matern52Corr::default(),
        )
        .kpls_dim(Some(1))
        .fit(&Dataset::new(xt.to_owned(), yt))
        .expect("GP training");

        let rng2 = Xoshiro256Plus::seed_from_u64(41);
        let xv = Lhs::new(&xlimits).with_rng(rng2).sample(300);
        let yv = rosenb(&xv);

        let ytest = gp.predict(&xv).expect("GP prediction");
        let err = ytest.l2_dist(&yv).unwrap() / yv.norm_l2();
        assert_abs_diff_eq!(err, 0., epsilon = 4e-1);

        let var = GpVariancePredictor(&gp).predict(&xt);
        assert_abs_diff_eq!(var, Array1::zeros(nt), epsilon = 2e-1);
    }

    fn sphere(x: &Array2<f64>) -> Array1<f64> {
        (x * x).sum_axis(Axis(1))
    }

    fn dsphere(x: &Array2<f64>) -> Array2<f64> {
        x.mapv(|v| 2. * v)
    }

    fn norm1(x: &Array2<f64>) -> Array1<f64> {
        x.mapv(|v| v.abs()).sum_axis(Axis(1)).to_owned()
    }

    fn dnorm1(x: &Array2<f64>) -> Array2<f64> {
        x.mapv(|v| if v > 0. { 1. } else { -1. })
    }

    macro_rules! test_gp_derivatives {
        ($regr:ident, $corr:ident, $func:ident, $limit:expr_2021, $nt:expr_2021) => {
            paste! {

                #[test]
                fn [<test_gp_derivatives_ $regr:snake _ $corr:snake>]() {
                    let mut rng = Xoshiro256Plus::seed_from_u64(42);
                    let xt = egobox_doe::Lhs::new(&array![[-$limit, $limit], [-$limit, $limit]])
                    .kind(egobox_doe::LhsKind::CenteredMaximin)
                    .with_rng(rng.clone())
                    .sample($nt);

                    let yt = [<$func>](&xt);
                    let gp = GaussianProcess::<f64, [<$regr Mean>], [<$corr Corr>] >::params(
                        [<$regr Mean>]::default(),
                        [<$corr Corr>]::default(),
                    )
                    .fit(&Dataset::new(xt, yt))
                    .expect("GP fitting");

                    let x = Array::random_using((2,), Uniform::new(-$limit, $limit), &mut rng);
                    //let x = array![3., 5.];
                    let xa: f64 = x[0];
                    let xb: f64 = x[1];
                    let e = 1e-5;

                    let x = array![
                        [xa, xb],
                        [xa + e, xb],
                        [xa - e, xb],
                        [xa, xb + e],
                        [xa, xb - e]
                    ];

                    let y_pred = gp.predict(&x).unwrap();
                    println!("value at [{},{}] = {}", xa, xb, y_pred);
                    let y_deriv = gp.predict_gradients(&x);
                    println!("deriv at [{},{}] = {}", xa, xb, y_deriv);
                    let true_deriv = [<d $func>](&array![[xa, xb]]);
                    println!("true deriv at [{},{}] = {}", xa, xb, true_deriv);
                    println!("jacob = at [{},{}] = {}", xa, xb, gp.predict_jacobian(&array![xa, xb]));

                    let diff_g = (y_pred[1] - y_pred[2]) / (2. * e);
                    let diff_d = (y_pred[3] - y_pred[4]) / (2. * e);

                    // test only if fdiff is not largely wrong
                    if (diff_g-true_deriv[[0, 0]]).abs() < 10. {
                        assert_rel_or_abs_error(y_deriv[[0, 0]], diff_g);
                    }
                    if (diff_d-true_deriv[[0, 1]]).abs() < 10. {
                        assert_rel_or_abs_error(y_deriv[[0, 1]], diff_d);
                    }
                }
            }
        };
    }

    test_gp_derivatives!(Linear, AbsoluteExponential, norm1, 10., 16);
    test_gp_derivatives!(Quadratic, Matern32, sphere, 10., 16);

    macro_rules! test_gp_variance_derivatives {
        ($regr:ident, $corr:ident, $func:ident, $limit:expr_2021, $nt:expr_2021) => {
            paste! {

                #[test]
                fn [<test_gp_variance_derivatives_ $regr:snake _ $corr:snake _ $func:snake>]() {
                    let mut rng = Xoshiro256Plus::seed_from_u64(42);
                    let xt = egobox_doe::Lhs::new(&array![[-$limit, $limit], [-$limit, $limit]]).with_rng(rng.clone()).sample($nt);
                    let yt = [<$func>](&xt);
                    println!(stringify!(<$func>));

                    let gp = GaussianProcess::<f64, [<$regr Mean>], [<$corr Corr>] >::params(
                        [<$regr Mean>]::default(),
                        [<$corr Corr>]::default(),
                    )
                    .fit(&Dataset::new(xt, yt))
                    .expect("GP fitting");

                    for _ in 0..10 {
                        let x = Array::random_using((2,), Uniform::new(-$limit, $limit), &mut rng);
                        let xa: f64 = x[0];
                        let xb: f64 = x[1];
                        let e = 1e-5;

                        let x = array![
                            [xa, xb],
                            [xa + e, xb],
                            [xa - e, xb],
                            [xa, xb + e],
                            [xa, xb - e]
                        ];
                        println!("****************************************");
                        let y_pred = gp.predict(&x).unwrap();
                        println!("value at [{},{}] = {}", xa, xb, y_pred);
                        let y_deriv = gp.predict_gradients(&x);
                        println!("deriv at [{},{}] = {}", xa, xb, y_deriv);
                        let y_pred = gp.predict_var(&x).unwrap();
                        println!("variance at [{},{}] = {}", xa, xb, y_pred);
                        let y_deriv = gp.predict_var_gradients(&x);
                        println!("variance deriv at [{},{}] = {}", xa, xb, y_deriv);

                        let diff_g = (y_pred[1] - y_pred[2]) / (2. * e);
                        let diff_d = (y_pred[3] - y_pred[4]) / (2. * e);

                        assert_rel_or_abs_error(y_deriv[[0, 0]], diff_g);
                        assert_rel_or_abs_error(y_deriv[[0, 1]], diff_d);
                    }
                }
            }
        };
    }

    test_gp_variance_derivatives!(Linear, AbsoluteExponential, norm1, 1., 50);
    test_gp_variance_derivatives!(Quadratic, Matern32, sphere, 10., 100);

    #[test]
    fn test_fixed_theta() {
        let xt = array![[0.0], [1.0], [2.0], [3.0], [4.0]];
        let yt = array![0.0, 1.0, 1.5, 0.9, 1.0];
        let gp = Kriging::params()
            .fit(&Dataset::new(xt.clone(), yt.clone()))
            .expect("GP fit error");
        let default = ThetaTuning::default();
        assert_abs_diff_ne!(*gp.theta(), default.init());
        let expected = gp.theta();

        let gp = Kriging::params()
            .theta_tuning(ThetaTuning::Fixed(expected.clone()))
            .fit(&Dataset::new(xt, yt))
            .expect("GP fit error");
        assert_abs_diff_eq!(*gp.theta(), expected);
    }

    fn x2sinx(x: &Array2<f64>) -> Array1<f64> {
        ((x * x) * (x).mapv(|v| v.sin())).remove_axis(Axis(1))
    }

    #[test]
    fn test_sampling() {
        let xdoe = array![[-8.5], [-4.0], [-3.0], [-1.0], [4.0], [7.5]];
        let ydoe = x2sinx(&xdoe);
        let krg = Kriging::<f64>::params()
            .fit(&Dataset::new(xdoe, ydoe))
            .expect("Kriging training");
        let n_plot = 35;
        let n_traj = 10;
        let (x_min, x_max) = (-10., 10.);
        let x = Array::linspace(x_min, x_max, n_plot)
            .into_shape_with_order((n_plot, 1))
            .unwrap();
        let trajs = krg.sample(&x, n_traj);
        assert_eq!(&[n_plot, n_traj], trajs.shape())
    }

    #[test]
    fn test_correlation_by_blocks() {
        // correlation matrices computed by blocks of rows are the ones computed at once,
        // with KPLS weights too
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let xt = Array::random_using((20, 4), Uniform::new(-1., 1.), &mut rng);
        let yt = xt.map_axis(Axis(1), |x| x.sum() + x[0] * x[1]);
        let a = Array::random_using((1500, 4), Uniform::new(-1., 1.), &mut rng);
        let b = Array::random_using((800, 4), Uniform::new(-1., 1.), &mut rng);
        // CORRELATION_BLOCK_SIZE / (800 * 4) = 1310 rows: 2 blocks
        assert!(CORRELATION_BLOCK_SIZE / (b.nrows() * b.ncols()) < a.nrows());
        for kpls_dim in [None, Some(2)] {
            let gp = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
                ConstantMean::default(),
                SquaredExponentialCorr::default(),
            )
            .kpls_dim(kpls_dim)
            .fit(&Dataset::new(xt.clone(), yt.clone()))
            .expect("GP fit");
            let dx = gp.kernel_distances(pairwise_differences(&a, &b));
            let expected = gp
                .params
                .corr
                .rval_from_distances(&dx, &gp.theta, &gp.w_star)
                .into_shape_with_order((a.nrows(), b.nrows()))
                .unwrap();
            assert_eq!(gp.correlation_between(&a, &b), expected);
        }
    }

    #[test]
    fn test_predict_covariance() {
        let xdoe = array![[-8.5], [-4.0], [-3.0], [-1.0], [4.0], [7.5]];
        let ydoe = x2sinx(&xdoe);
        let krg = Kriging::<f64>::params()
            .fit(&Dataset::new(xdoe, ydoe))
            .expect("Kriging training");
        let x = array![[-9.], [-3.5], [-3.2], [0.], [5.], [9.]];
        let cov = krg.predict_covariance(&x).expect("covariance");
        assert_eq!(cov.dim(), (6, 6));
        // diagonal is the predicted variance
        let var = krg.predict_var(&x).expect("variance");
        assert_abs_diff_eq!(
            cov.diag(),
            var,
            epsilon = 1e-9 * (1. + var.fold(0., |m: f64, v| m.max(*v)))
        );
        // symmetric
        assert_abs_diff_eq!(
            cov,
            cov.t(),
            epsilon = 1e-9 * (1. + var.fold(0., |m: f64, v| m.max(*v)))
        );
        // close points are positively correlated
        assert!(cov[[1, 2]] > 0.);
        // positive semi-definite: non negative quadratic forms
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let vs = Array::random_using((20, 6), Uniform::new(-1., 1.), &mut rng);
        let max = var.fold(0., |m: f64, v| m.max(*v));
        for v in vs.rows() {
            assert!(v.dot(&cov.dot(&v)) > -1e-8 * max);
        }
    }

    /// Checks `predict_covariance_with_gradients` of `gp` at random points of [-1, 1]^3:
    /// covariances equal to the last column of the covariance of `[z; x]`, derivatives equal to
    /// central finite differences
    fn check_covariance_gradients<Mean: RegressionModel<f64>, Corr: CorrelationModel<f64>>(
        gp: &GaussianProcess<f64, Mean, Corr>,
    ) {
        let mut rng = Xoshiro256Plus::seed_from_u64(7);
        let z = Array::random_using((6, 3), Uniform::new(-1., 1.), &mut rng);
        for _ in 0..5 {
            let x = Array::random_using((3,), Uniform::new(-1., 1.), &mut rng);
            let (cov, dcov) = gp.predict_covariance_with_gradients(&x, &z);
            let all = ndarray::concatenate![Axis(0), z, x.view().insert_axis(Axis(0))];
            let full = gp.predict_covariance(&all).unwrap();
            let scale = 1. + full.fold(0., |m: f64, v| m.max(v.abs()));
            assert_abs_diff_eq!(cov, full.slice(s![..6, 6]), epsilon = 1e-9 * scale);
            let e = 1e-6;
            for j in 0..3 {
                let mut xp = x.clone();
                xp[j] += e;
                let mut xm = x.clone();
                xm[j] -= e;
                let fd = (gp.predict_covariance_with_gradients(&xp, &z).0
                    - gp.predict_covariance_with_gradients(&xm, &z).0)
                    / (2. * e);
                assert_abs_diff_eq!(dcov.column(j), fd.view(), epsilon = 1e-5 * scale);
            }
        }
    }

    fn covariance_gradient_data() -> (Array2<f64>, Array1<f64>) {
        let xt = egobox_doe::Lhs::new(&array![[-1., 1.], [-1., 1.], [-1., 1.]])
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(15);
        let yt = xt.map_axis(Axis(1), |x: ndarray::ArrayView1<f64>| {
            x[0].sin() + x[1] * x[2] + x[2] * x[2]
        });
        (xt, yt)
    }

    macro_rules! test_gp_covariance_gradients {
        ($regr:ident, $corr:ident) => {
            paste! {
                #[test]
                fn [<test_gp_covariance_gradients_ $regr:snake _ $corr:snake>]() {
                    let (xt, yt) = covariance_gradient_data();
                    let gp = GaussianProcess::<f64, [<$regr Mean>], [<$corr Corr>]>::params(
                        [<$regr Mean>]::default(),
                        [<$corr Corr>]::default(),
                    )
                    .theta_tuning(ThetaTuning::Fixed(array![0.8, 1.5, 0.5]))
                    .fit(&Dataset::new(xt, yt))
                    .expect("GP fitting");
                    check_covariance_gradients(&gp);
                }
            }
        };
    }

    test_gp_covariance_gradients!(Constant, SquaredExponential);
    test_gp_covariance_gradients!(Linear, Matern52);
    test_gp_covariance_gradients!(Quadratic, Matern32);

    #[test]
    fn test_gp_covariance_gradients_kpls_noise_and_groups() {
        let (xt, yt) = covariance_gradient_data();
        let kpls = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .kpls_dim(Some(2))
        .noise_ratio(ParamTuning::Fixed(0.05))
        .fit(&Dataset::new(xt.clone(), yt.clone()))
        .expect("GP fitting");
        check_covariance_gradients(&kpls);
        let grouped = GpParams::new(ConstantMean(), Matern52Corr())
            .theta_groups(Some(vec![0, 0, 1]))
            .theta_tuning(ThetaTuning::Fixed(array![1.5, 0.7]))
            .fit(&Dataset::new(xt, yt))
            .expect("GP fitting");
        check_covariance_gradients(&grouped);
    }

    #[test]
    fn test_sampling_eigen() {
        let xdoe = array![[-8.5], [-4.0], [-3.0], [-1.0], [4.0], [7.5]];
        let ydoe = x2sinx(&xdoe);
        let krg = Kriging::<f64>::params()
            .fit(&Dataset::new(xdoe, ydoe))
            .expect("Kriging training");
        let n_plot = 500;
        let n_traj = 10;
        let (x_min, x_max) = (-10., 10.);
        let x = Array::linspace(x_min, x_max, n_plot)
            .into_shape_with_order((n_plot, 1))
            .unwrap();
        let trajs = krg.sample_eig(&x, n_traj);
        assert_eq!(&[n_plot, n_traj], trajs.shape());
        assert!(!trajs.fold(false, |acc, v| acc || v.is_nan())); // check no nans
    }

    fn sin_mix(x: &Array2<f64>) -> Array1<f64> {
        let x0 = x.column(0);
        let x1 = x.column(1);
        let x2 = x.column(2);
        &x0 * &x0 + x1.mapv(f64::sin) * x2 + &x0 * &x2
    }

    /// Check analytic derivatives `deriv` (n, nx) at `x` against central finite differences of `f`
    fn assert_fdiff_close(
        f: impl Fn(&Array2<f64>) -> Array1<f64>,
        x: &Array2<f64>,
        deriv: &Array2<f64>,
        scale: f64,
    ) {
        let e = 1e-6;
        for (i, xi) in x.rows().into_iter().enumerate() {
            for k in 0..x.ncols() {
                let mut xp = xi.to_owned().insert_axis(Axis(0));
                let mut xm = xp.clone();
                xp[[0, k]] += e;
                xm[[0, k]] -= e;
                let fdiff = (f(&xp)[0] - f(&xm)[0]) / (2. * e);
                assert_abs_diff_eq!(
                    deriv[[i, k]],
                    fdiff,
                    epsilon = 1e-2 * fdiff.abs() + 1e-9 * scale
                );
            }
        }
    }

    macro_rules! test_gp_valvar_with_gradients {
        ($regr:ident, $corr:ident, $kpls:literal) => {
            paste! {
                #[test]
                fn [<test_gp_valvar_with_gradients_ $regr:snake _ $corr:snake _kpls_ $kpls>]() {
                    let mut rng = Xoshiro256Plus::seed_from_u64(42);
                    let xlimits = array![[-3., 3.], [-3., 3.], [-3., 3.]];
                    let xt = Lhs::new(&xlimits).with_rng(rng.clone()).sample(30);
                    let yt = sin_mix(&xt);

                    let params = GaussianProcess::<f64, [<$regr Mean>], [<$corr Corr>]>::params(
                        [<$regr Mean>]::default(),
                        [<$corr Corr>]::default(),
                    );
                    let params = if $kpls > 0 { params.kpls_dim(Some($kpls)) } else { params };
                    let gp = params.fit(&Dataset::new(xt, yt)).expect("GP fitting");

                    let x = Array::random_using((5, 3), Uniform::new(-3., 3.), &mut rng);
                    let (vals, vars, dvals, dvars) = gp.predict_valvar_with_gradients(&x).unwrap();

                    // Same values as the separate prediction methods
                    let (expected_vals, expected_vars) = gp.predict_valvar(&x).unwrap();
                    let var_scale = gp.variance();
                    assert_abs_diff_eq!(vals, expected_vals, epsilon = 1e-8 * (1. + expected_vals.mapv(f64::abs).sum()));
                    assert_abs_diff_eq!(vars, expected_vars, epsilon = 1e-8 * var_scale);
                    let (val_grads, var_grads) = gp.predict_valvar_gradients(&x);
                    assert_abs_diff_eq!(dvals, gp.predict_gradients(&x), epsilon = 1e-8 * (1. + dvals.mapv(f64::abs).sum()));
                    assert_abs_diff_eq!(dvals, val_grads);
                    assert_abs_diff_eq!(dvars, var_grads);
                    assert_abs_diff_eq!(dvars, gp.predict_var_gradients(&x));

                    // Derivatives match finite differences
                    let val_scale = 1. + vals.mapv(f64::abs).sum();
                    assert_fdiff_close(|x| gp.predict(x).unwrap(), &x, &dvals, val_scale);
                    assert_fdiff_close(|x| gp.predict_var(x).unwrap(), &x, &dvars, var_scale);
                }
            }
        };
    }

    test_gp_valvar_with_gradients!(Constant, SquaredExponential, 0);
    test_gp_valvar_with_gradients!(Linear, SquaredExponential, 0);
    test_gp_valvar_with_gradients!(Quadratic, SquaredExponential, 0);
    test_gp_valvar_with_gradients!(Constant, Matern52, 0);
    test_gp_valvar_with_gradients!(Linear, Matern32, 0);
    test_gp_valvar_with_gradients!(Quadratic, Matern52, 0);
    test_gp_valvar_with_gradients!(Constant, AbsoluteExponential, 0);
    test_gp_valvar_with_gradients!(Constant, SquaredExponential, 2);
    test_gp_valvar_with_gradients!(Linear, Matern52, 1);

    #[cfg(feature = "serializable")]
    #[test]
    fn test_valvar_with_gradients_after_deserialization() {
        let xlimits = array![[-3., 3.], [-3., 3.], [-3., 3.]];
        let xt = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(20);
        let yt = sin_mix(&xt);
        let gp = GaussianProcess::<f64, LinearMean, Matern52Corr>::params(
            LinearMean::default(),
            Matern52Corr::default(),
        )
        .fit(&Dataset::new(xt, yt))
        .expect("GP fitting");

        let x = array![[0.5, -1.2, 2.], [-2.5, 0.3, -0.7]];
        // populate the lazily computed term before saving: it must not be serialized
        let expected = gp.predict_valvar_with_gradients(&x).unwrap();
        let json = serde_json::to_string(&gp).unwrap();
        assert!(!json.contains("r_inv_f"));
        let loaded: GaussianProcess<f64, LinearMean, Matern52Corr> =
            serde_json::from_str(&json).unwrap();
        let actual = loaded.predict_valvar_with_gradients(&x).unwrap();
        assert_abs_diff_eq!(actual.0, expected.0, epsilon = 1e-10);
        assert_abs_diff_eq!(actual.1, expected.1, epsilon = 1e-10);
        assert_abs_diff_eq!(actual.2, expected.2, epsilon = 1e-10);
        assert_abs_diff_eq!(actual.3, expected.3, epsilon = 1e-10);
    }

    fn assert_rel_or_abs_error(y_deriv: f64, fdiff: f64) {
        println!("analytic deriv = {y_deriv}, fdiff = {fdiff}");
        if fdiff.abs() < 1. {
            let atol = 1.;
            println!("Check absolute error: abs({y_deriv}) should be < {atol}");
            assert_abs_diff_eq!(y_deriv, 0.0, epsilon = atol); // check absolute when close to zero
        } else {
            let rtol = 6e-1;
            let rel_error = (y_deriv - fdiff).abs() / fdiff.abs(); // check relative
            println!("Check relative error: {rel_error} should be < {rtol}");
            assert_abs_diff_eq!(rel_error, 0.0, epsilon = rtol);
        }
    }

    fn sin_linear(x: &Array2<f64>) -> Array2<f64> {
        // sin + linear trend
        let x1 = x.column(0).to_owned().mapv(|v| v.sin());
        let x2 = x.column(0).mapv(|v| 2. * v) + x.column(1).mapv(|v| 5. * v);
        (x1 + x2)
            .mapv(|v| v + 10.)
            .into_shape_with_order((x.nrows(), 1))
            .unwrap()
    }

    #[test]
    fn test_bug_var_derivatives() {
        let _xt = egobox_doe::Lhs::new(&array![[-5., 10.], [-5., 10.]])
            .kind(LhsKind::Centered)
            .sample(12);
        let _yt = sin_linear(&_xt);

        let xt = array![
            [6.875, -4.375],
            [-3.125, 1.875],
            [1.875, -1.875],
            [-4.375, 3.125],
            [8.125, 9.375],
            [4.375, 4.375],
            [0.625, 0.625],
            [9.375, 6.875],
            [5.625, 8.125],
            [-0.625, -3.125],
            [3.125, 5.625],
            [-1.875, -0.625]
        ];
        let yt = array![
            2.43286801,
            13.10840811,
            5.32908578,
            17.81862219,
            74.08849877,
            39.68137781,
            14.96009727,
            63.17475741,
            61.26331775,
            -7.46009727,
            44.39159189,
            2.17091422,
        ];

        let gp = GaussianProcess::<f64, ConstantMean, SquaredExponentialCorr>::params(
            ConstantMean::default(),
            SquaredExponentialCorr::default(),
        )
        .theta_tuning(ThetaTuning::Fixed(array![
            f64::sqrt(2. * 0.0437386),
            f64::sqrt(2. * 0.00697978)
        ]))
        .fit(&Dataset::new(xt, yt))
        .expect("GP fitting");

        let e = 5e-6;
        let xa = -1.3;
        let xb = 2.5;
        let x = array![
            [xa, xb],
            [xa + e, xb],
            [xa - e, xb],
            [xa, xb + e],
            [xa, xb - e]
        ];
        let y_pred = gp.predict_var(&x).unwrap();
        let y_deriv = gp.predict_var_gradients(&array![[xa, xb]]);
        let diff_g = (y_pred[1] - y_pred[2]) / (2. * e);
        let diff_d = (y_pred[3] - y_pred[4]) / (2. * e);

        assert_abs_diff_eq!(y_deriv[[0, 0]], diff_g, epsilon = 1e-5);
        assert_abs_diff_eq!(y_deriv[[0, 1]], diff_d, epsilon = 1e-5);
    }

    /// Noisy observations of sin(x) on [0, 10] with a gaussian noise of std `noise_std`
    fn noisy_sin(nt: usize, noise_std: f64, seed: u64) -> (Array2<f64>, Array1<f64>) {
        let mut rng = Xoshiro256Plus::seed_from_u64(seed);
        let xt = Lhs::new(&array![[0., 10.]])
            .with_rng(rng.clone())
            .sample(nt);
        let noise = Array1::random_using(nt, Normal::new(0., noise_std).unwrap(), &mut rng);
        let yt = xt.column(0).mapv(f64::sin) + noise;
        (xt, yt)
    }

    #[test]
    fn test_noise_ratio_estimation() {
        let noise_std = 0.1;
        let (xt, yt) = noisy_sin(40, noise_std, 42);
        let xtest = Array::linspace(0., 10., 200).insert_axis(Axis(1));
        let ytest = xtest.column(0).mapv(f64::sin);

        let gp_interp = Kriging::params()
            .fit(&Dataset::new(xt.clone(), yt.clone()))
            .expect("GP fitting");
        assert_eq!(gp_interp.noise_ratio(), 0.);
        assert_eq!(gp_interp.noise_variance(), 0.);

        let gp_noisy = Kriging::params()
            .noise_ratio(ParamTuning::Optimized {
                init: 1e-2,
                bounds: (1e-8, 10.),
            })
            .fit(&Dataset::new(xt.clone(), yt))
            .expect("GP fitting");
        println!("{gp_noisy}");

        // Estimated noise variance close to the actual one
        let noise_var = noise_std * noise_std;
        assert!(
            gp_noisy.noise_variance() > noise_var / 4.
                && gp_noisy.noise_variance() < 4. * noise_var,
            "noise variance {} should be close to {noise_var}",
            gp_noisy.noise_variance()
        );
        assert_abs_diff_eq!(
            gp_noisy.noise_variance(),
            gp_noisy.noise_ratio() * gp_noisy.variance()
        );

        // Smoothing noisy observations gives a better approximation of the underlying function
        let rmse = |gp: &GaussianProcess<f64, ConstantMean, SquaredExponentialCorr>| {
            let ypred = gp.predict(&xtest).unwrap();
            (ypred.sq_l2_dist(&ytest).unwrap() / ytest.len() as f64).sqrt()
        };
        println!(
            "rmse interp = {}, rmse noisy = {}",
            rmse(&gp_interp),
            rmse(&gp_noisy)
        );
        assert!(rmse(&gp_noisy) < rmse(&gp_interp));
        assert!(rmse(&gp_noisy) < noise_std);

        // Latent variance does not vanish at training points anymore
        let var_train = gp_noisy.predict_var(&xt).unwrap();
        assert!(var_train.iter().all(|&v| v > 1e-4 * noise_var));
    }

    #[test]
    fn test_noise_ratio_with_fixed_theta() {
        let (xt, yt) = noisy_sin(30, 0.1, 0);
        let theta = array![1.];
        let gp = Kriging::params()
            .theta_tuning(ThetaTuning::Fixed(theta.clone()))
            .noise_ratio(ParamTuning::Optimized {
                init: 1e-2,
                bounds: (1e-8, 10.),
            })
            .fit(&Dataset::new(xt, yt))
            .expect("GP fitting");
        assert_abs_diff_eq!(*gp.theta(), theta);
        assert!(gp.noise_ratio() > 1e-8 && gp.noise_ratio() < 10.);
        assert_abs_diff_ne!(gp.noise_ratio(), 1e-2);
    }

    #[test]
    fn test_fixed_noise_ratio() {
        let (xt, yt) = noisy_sin(20, 0.1, 0);
        let gp = Kriging::params()
            .noise_ratio(ParamTuning::Fixed(0.1))
            .fit(&Dataset::new(xt, yt))
            .expect("GP fitting");
        assert_eq!(gp.noise_ratio(), 0.1);
        assert_abs_diff_eq!(gp.noise_variance(), 0.1 * gp.variance());
    }

    #[test]
    fn test_noise_ratio_validation() {
        use linfa::ParamGuard;

        let invalid = [
            ParamTuning::Fixed(-1.),
            ParamTuning::Optimized {
                init: 1e-2,
                bounds: (0., 1.),
            },
            ParamTuning::Optimized {
                init: 1e-2,
                bounds: (1., 1e-1),
            },
            ParamTuning::Optimized {
                init: 2.,
                bounds: (1e-3, 1.),
            },
        ];
        for noise_ratio in invalid {
            let params = Kriging::<f64>::params().noise_ratio(noise_ratio.clone());
            assert!(
                params.check_ref().is_err(),
                "{noise_ratio:?} should be rejected"
            );
        }
    }

    #[test]
    fn test_update_vs_refit_with_noise_ratio() {
        let (xt, yt) = noisy_sin(40, 0.1, 42);
        let params = Kriging::params()
            .theta_tuning(ThetaTuning::Fixed(array![1.]))
            .noise_ratio(ParamTuning::Fixed(1e-2));

        let n0 = 30;
        let mut gp_update = params
            .clone()
            .fit(&Dataset::new(
                xt.slice(s![..n0, ..]).to_owned(),
                yt.slice(s![..n0]).to_owned(),
            ))
            .expect("GP fitting");
        for i in (n0..xt.nrows()).step_by(5) {
            gp_update = gp_update
                .update(&xt.slice(s![i..i + 5, ..]), &yt.slice(s![i..i + 5]))
                .expect("GP update");
        }
        assert_eq!(gp_update.noise_ratio(), 1e-2);

        let gp_refit = params
            .fit(&Dataset::new(xt.clone(), yt.clone()))
            .expect("GP fitting");

        let xtest = Array::linspace(0., 10., 50).insert_axis(Axis(1));
        let (val_update, var_update) = gp_update.predict_valvar(&xtest).unwrap();
        let (val_refit, var_refit) = gp_refit.predict_valvar(&xtest).unwrap();
        // Input normalization is frozen at the initial fit by update while the refit
        // renormalizes (hence a different length scale for the same fixed theta)
        assert_abs_diff_eq!(val_update, val_refit, epsilon = 5e-2);
        assert_abs_diff_eq!(var_update, var_refit, epsilon = 5e-2 * gp_refit.variance());

        // Added noisy observations are smoothed, not interpolated
        let xnew = xt.slice(s![n0.., ..]);
        let ynew = yt.slice(s![n0..]);
        let max_residual = |gp: &GaussianProcess<f64, ConstantMean, SquaredExponentialCorr>| {
            *(gp.predict(&xnew).unwrap() - ynew)
                .mapv(f64::abs)
                .max()
                .unwrap()
        };
        assert!(max_residual(&gp_update) > 0.5 * max_residual(&gp_refit));
    }

    #[test]
    fn test_valvar_gradients_with_noise_ratio() {
        let xlimits = array![[-3., 3.], [-3., 3.], [-3., 3.]];
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let xt = Lhs::new(&xlimits).with_rng(rng.clone()).sample(30);
        let yt = sin_mix(&xt);
        let gp = Kriging::params()
            .noise_ratio(ParamTuning::Fixed(1e-2))
            .fit(&Dataset::new(xt, yt))
            .expect("GP fitting");

        let x = Array::random_using((5, 3), Uniform::new(-3., 3.), &mut rng);
        let (vals, _vars, dvals, dvars) = gp.predict_valvar_with_gradients(&x).unwrap();
        let val_scale = 1. + vals.mapv(f64::abs).sum();
        assert_fdiff_close(|x| gp.predict(x).unwrap(), &x, &dvals, val_scale);
        assert_fdiff_close(|x| gp.predict_var(x).unwrap(), &x, &dvars, gp.variance());
    }

    #[cfg(feature = "serializable")]
    #[test]
    fn test_noise_ratio_serialization() {
        let (xt, yt) = noisy_sin(20, 0.1, 0);
        let gp = Kriging::params()
            .noise_ratio(ParamTuning::Optimized {
                init: 1e-2,
                bounds: (1e-8, 10.),
            })
            .fit(&Dataset::new(xt.clone(), yt.clone()))
            .expect("GP fitting");
        let json = serde_json::to_string(&gp).unwrap();
        let loaded: GaussianProcess<f64, ConstantMean, SquaredExponentialCorr> =
            serde_json::from_str(&json).unwrap();
        // JSON float round trip may differ by one ulp
        assert_abs_diff_eq!(loaded.noise_ratio(), gp.noise_ratio(), epsilon = 1e-15);
        assert_eq!(loaded.params.noise_ratio(), gp.params.noise_ratio());

        // Models saved before noise ratio introduction load as noise-free models
        let gp = Kriging::params()
            .fit(&Dataset::new(xt.clone(), yt))
            .expect("GP fitting");
        let mut value = serde_json::to_value(&gp).unwrap();
        value.as_object_mut().unwrap().remove("noise_ratio");
        value["params"]
            .as_object_mut()
            .unwrap()
            .remove("noise_ratio");
        let loaded: GaussianProcess<f64, ConstantMean, SquaredExponentialCorr> =
            serde_json::from_value(value).unwrap();
        assert_eq!(loaded.noise_ratio(), 0.);
        assert_eq!(*loaded.params.noise_ratio(), ParamTuning::Fixed(0.));
        assert_abs_diff_eq!(loaded.predict(&xt).unwrap(), gp.predict(&xt).unwrap());
    }

    macro_rules! test_reduced_likelihood_gradient {
        ($regr:ident, $corr:ident, $case:ident) => {
            paste! {
                #[test]
                fn [<test_reduced_likelihood_gradient_ $regr:snake _ $corr:snake _ $case>]() {
                    let xlimits = array![[-3., 3.], [-3., 3.], [-3., 3.]];
                    let xt = Lhs::new(&xlimits)
                        .with_rng(Xoshiro256Plus::seed_from_u64(42))
                        .sample(25);
                    let yt = sin_mix(&xt).insert_axis(Axis(1));
                    let xtrain = NormalizedData::new(&xt);
                    let ytrain = NormalizedData::new(&yt);
                    let x_distances = DiffMatrix::new(&xtrain.data);
                    let fx = [<$regr Mean>]::default().coefs(&xtrain.data);
                    let corr = [<$corr Corr>]::default();
                    let nugget = 100. * f64::EPSILON;
                    let (theta, w_star, active, noise) = match stringify!($case) {
                        "kpls" => (
                            array![0.8, 1.7],
                            array![[0.6, -0.3], [-0.5, 0.8], [0.4, 0.2]],
                            vec![0, 1],
                            None,
                        ),
                        "partial" => (array![0.8, 1.5, 0.4], Array2::eye(3), vec![0, 2], None),
                        "noise" => (array![0.8, 1.5, 0.4], Array2::eye(3), vec![0, 1, 2], Some(1e-2)),
                        // groups [0, 0, 1]: weights of the 2 groups
                        "groups" => (array![0.8, 1.5], Array2::eye(2), vec![0, 1], None),
                        "groups_kpls" => (array![1.2], array![[0.7], [-0.4]], vec![0], None),
                        _ => (array![0.8, 1.5, 0.4], Array2::eye(3), vec![0, 1, 2], None),
                    };
                    // Inputs of the correlation model: group distances with groups
                    let kernel_distances = if stringify!($case).starts_with("groups") {
                        group_distances(&x_distances.d, &[0, 0, 1])
                    } else {
                        x_distances.d.clone()
                    };
                    let prepared = corr.prepare_distances(kernel_distances);
                    let noise_ratio = noise.unwrap_or(0.);
                    let lkh = |theta: &Array1<f64>, noise_ratio: f64| {
                        let rxx = corr.rval_from_prepared_distances(&prepared, theta, &w_star);
                        reduced_likelihood(&fx, rxx, &x_distances, &ytrain, nugget, noise_ratio)
                            .unwrap()
                    };

                    let rxx = corr.rval_from_prepared_distances(&prepared, &theta, &w_star);
                    let (_, inner_params) = lkh(&theta, noise_ratio);
                    let sigma2 = inner_params.sigma2 / (ytrain.std[0] * ytrain.std[0]);
                    let grad = reduced_likelihood_gradient(
                        &corr, &x_distances, &prepared, &rxx, &theta, &w_star, &inner_params,
                        sigma2, &active, noise,
                    )
                    .unwrap();
                    assert_eq!(grad.len(), active.len() + usize::from(noise.is_some()));

                    // central finite differences wrt log10 of hyperparameters
                    let e = 1e-6;
                    let step = 10f64.powf(e);
                    for (k, &l) in active.iter().enumerate() {
                        let (mut tp, mut tm) = (theta.clone(), theta.clone());
                        tp[l] *= step;
                        tm[l] /= step;
                        let fdiff = (lkh(&tp, noise_ratio).0 - lkh(&tm, noise_ratio).0) / (2. * e);
                        assert_abs_diff_eq!(grad[k], fdiff, epsilon = 1e-5 * (1. + fdiff.abs()));
                    }
                    if noise.is_some() {
                        let fdiff = (lkh(&theta, noise_ratio * step).0
                            - lkh(&theta, noise_ratio / step).0)
                            / (2. * e);
                        assert_abs_diff_eq!(
                            grad[active.len()],
                            fdiff,
                            epsilon = 1e-5 * (1. + fdiff.abs())
                        );
                    }
                }
            }
        };
    }

    test_reduced_likelihood_gradient!(Constant, SquaredExponential, full);
    test_reduced_likelihood_gradient!(Constant, AbsoluteExponential, full);
    test_reduced_likelihood_gradient!(Constant, Matern32, full);
    test_reduced_likelihood_gradient!(Constant, Matern52, full);
    test_reduced_likelihood_gradient!(Linear, SquaredExponential, full);
    test_reduced_likelihood_gradient!(Linear, Matern52, full);
    test_reduced_likelihood_gradient!(Quadratic, SquaredExponential, full);
    test_reduced_likelihood_gradient!(Quadratic, Matern32, full);
    test_reduced_likelihood_gradient!(Constant, SquaredExponential, kpls);
    test_reduced_likelihood_gradient!(Linear, Matern52, kpls);
    test_reduced_likelihood_gradient!(Constant, Matern32, partial);
    test_reduced_likelihood_gradient!(Quadratic, AbsoluteExponential, partial);
    test_reduced_likelihood_gradient!(Constant, SquaredExponential, noise);
    test_reduced_likelihood_gradient!(Linear, Matern52, noise);
    test_reduced_likelihood_gradient!(Constant, SquaredExponential, groups);
    test_reduced_likelihood_gradient!(Constant, AbsoluteExponential, groups);
    test_reduced_likelihood_gradient!(Constant, Matern32, groups);
    test_reduced_likelihood_gradient!(Linear, Matern52, groups);
    test_reduced_likelihood_gradient!(Constant, Matern52, groups_kpls);
    test_reduced_likelihood_gradient!(Constant, AbsoluteExponential, groups_kpls);

    #[test]
    fn test_lbfgsb_theta_optimizer() {
        for dim in [2, 5] {
            let xlimits = array![[-3., 3.]].broadcast((dim, 2)).unwrap().to_owned();
            let xt = Lhs::new(&xlimits)
                .with_rng(Xoshiro256Plus::seed_from_u64(42))
                .sample(12 * dim);
            let yt = xt.map_axis(Axis(1), |x| {
                x.iter()
                    .enumerate()
                    .map(|(i, &v): (usize, &f64)| (i as f64 + 1.).sqrt() * v.sin() + 0.1 * v * v)
                    .sum::<f64>()
            });
            let fit = |theta_optimizer| {
                GaussianProcess::<f64, ConstantMean, Matern52Corr>::params(
                    ConstantMean::default(),
                    Matern52Corr::default(),
                )
                .theta_optimizer(theta_optimizer)
                .fit(&Dataset::new(xt.clone(), yt.clone()))
                .expect("GP fitting")
            };
            let cobyla = fit(ThetaOptimizer::Cobyla);
            let lbfgsb = fit(ThetaOptimizer::Lbfgsb);
            println!(
                "dim={dim}: likelihood cobyla={} lbfgsb={}",
                cobyla.likelihood(),
                lbfgsb.likelihood()
            );
            assert_eq!(lbfgsb.params.theta_optimizer(), ThetaOptimizer::Lbfgsb);
            assert!(lbfgsb.likelihood() >= cobyla.likelihood() - 1e-3 * cobyla.likelihood().abs());
            // interpolation of training data
            let ypred = lbfgsb.predict(&xt).unwrap();
            assert_abs_diff_eq!(ypred, yt, epsilon = 1e-4 * (1. + yt.mapv(f64::abs).sum()));
        }
    }

    #[test]
    fn test_lbfgsb_theta_optimizer_partial() {
        let xlimits = array![[-3., 3.], [-3., 3.], [-3., 3.]];
        let xt = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(30);
        let yt = sin_mix(&xt);
        let init = array![0.1, 0.5, 0.1];
        let gp = GaussianProcess::<f64, ConstantMean, Matern52Corr>::params(
            ConstantMean::default(),
            Matern52Corr::default(),
        )
        .theta_tuning(ThetaTuning::Partial {
            init: init.clone(),
            bounds: array![(1e-2, 1e1)],
            active: vec![0, 2],
        })
        .theta_optimizer(ThetaOptimizer::Lbfgsb)
        .fit(&Dataset::new(xt.clone(), yt.clone()))
        .expect("GP fitting");
        // non active component is kept
        assert_eq!(gp.theta()[1], init[1]);
        assert!(gp.theta()[0] != init[0] || gp.theta()[2] != init[2]);
        let ypred = gp.predict(&xt).unwrap();
        assert_abs_diff_eq!(ypred, yt, epsilon = 1e-4 * (1. + yt.mapv(f64::abs).sum()));
    }

    #[test]
    fn test_lbfgsb_with_noise_ratio() {
        let noise_std = 0.1;
        let (xt, yt) = noisy_sin(40, noise_std, 42);
        let fit = |theta_optimizer| {
            Kriging::params()
                .noise_ratio(ParamTuning::Optimized {
                    init: 1e-2,
                    bounds: (1e-8, 10.),
                })
                .theta_optimizer(theta_optimizer)
                .fit(&Dataset::new(xt.clone(), yt.clone()))
                .expect("GP fitting")
        };
        let cobyla = fit(ThetaOptimizer::Cobyla);
        let lbfgsb = fit(ThetaOptimizer::Lbfgsb);
        println!(
            "likelihood cobyla={} lbfgsb={}, noise variance cobyla={} lbfgsb={}",
            cobyla.likelihood(),
            lbfgsb.likelihood(),
            cobyla.noise_variance(),
            lbfgsb.noise_variance()
        );
        assert!(lbfgsb.likelihood() >= cobyla.likelihood() - 1e-3 * cobyla.likelihood().abs());
        let noise_var = noise_std * noise_std;
        assert!(
            lbfgsb.noise_variance() > noise_var / 4. && lbfgsb.noise_variance() < 4. * noise_var,
            "noise variance {} should be close to {noise_var}",
            lbfgsb.noise_variance()
        );
    }

    #[test]
    fn test_lbfgsb_theta_optimizer_fallback() {
        // correlation model without derivatives wrt theta falls back to COBYLA
        #[derive(Clone, Copy, Debug, Default)]
        struct NoThetaGradCorr(SquaredExponentialCorr);
        impl fmt::Display for NoThetaGradCorr {
            fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
                write!(f, "NoThetaGrad")
            }
        }
        impl CorrelationModel<f64> for NoThetaGradCorr {
            fn rval_from_distances(
                &self,
                distances: &ArrayBase<impl Data<Elem = f64>, Ix2>,
                theta: &ArrayBase<impl Data<Elem = f64>, Ix1>,
                weights: &ArrayBase<impl Data<Elem = f64>, Ix2>,
            ) -> Array2<f64> {
                self.0.rval_from_distances(distances, theta, weights)
            }
            fn jac(
                &self,
                x: &ArrayBase<impl Data<Elem = f64>, Ix1>,
                xtrain: &ArrayBase<impl Data<Elem = f64>, Ix2>,
                theta: &ArrayBase<impl Data<Elem = f64>, Ix1>,
                weights: &ArrayBase<impl Data<Elem = f64>, Ix2>,
            ) -> Array2<f64> {
                self.0.jac(x, xtrain, theta, weights)
            }
            fn rval_with_jac(
                &self,
                x: &ArrayBase<impl Data<Elem = f64>, Ix1>,
                xtrain: &ArrayBase<impl Data<Elem = f64>, Ix2>,
                theta: &ArrayBase<impl Data<Elem = f64>, Ix1>,
                weights: &ArrayBase<impl Data<Elem = f64>, Ix2>,
            ) -> (Array2<f64>, Array2<f64>) {
                self.0.rval_with_jac(x, xtrain, theta, weights)
            }
        }

        let xt = array![[0.0], [5.0], [10.0], [15.0], [18.0], [20.0], [25.0]];
        let yt = array![0.0, 1.0, 1.5, 0.9, 1.0, -0.3, 0.2];
        let fit = |theta_optimizer| {
            GaussianProcess::<f64, ConstantMean, NoThetaGradCorr>::params(
                ConstantMean::default(),
                NoThetaGradCorr::default(),
            )
            .theta_optimizer(theta_optimizer)
            .fit(&Dataset::new(xt.clone(), yt.clone()))
            .expect("GP fitting")
        };
        assert_eq!(
            fit(ThetaOptimizer::Lbfgsb).theta(),
            fit(ThetaOptimizer::Cobyla).theta()
        );
    }

    #[test]
    fn test_theta_optimizer_max_eval() {
        for n in [1, 25, 30, 50, 1000] {
            assert_eq!(ThetaOptimizer::Cobyla.max_eval(n), n);
        }
        assert_eq!(ThetaOptimizer::Cobyla.max_eval_factor(), 1.);
        assert_eq!(ThetaOptimizer::Lbfgsb.max_eval(50), 25);
        assert_eq!(ThetaOptimizer::Lbfgsb.max_eval(25), 13);
        assert_eq!(ThetaOptimizer::Lbfgsb.max_eval(1), 1);
        assert_eq!(ThetaOptimizer::Lbfgsb.max_eval(0), 1);
    }

    #[cfg(feature = "serializable")]
    #[test]
    fn test_theta_optimizer_serialization() {
        let (xt, yt) = noisy_sin(20, 0.1, 0);
        let gp = Kriging::params()
            .theta_optimizer(ThetaOptimizer::Lbfgsb)
            .fit(&Dataset::new(xt.clone(), yt))
            .expect("GP fitting");
        let mut value = serde_json::to_value(&gp).unwrap();
        assert_eq!(value["params"]["theta_optimizer"], "Lbfgsb");
        let loaded: GaussianProcess<f64, ConstantMean, SquaredExponentialCorr> =
            serde_json::from_value(value.clone()).unwrap();
        assert_eq!(loaded.params.theta_optimizer(), ThetaOptimizer::Lbfgsb);
        assert_abs_diff_eq!(loaded.predict(&xt).unwrap(), gp.predict(&xt).unwrap());

        // JSON models saved before theta optimizer introduction load with COBYLA
        value["params"]
            .as_object_mut()
            .unwrap()
            .remove("theta_optimizer");
        let loaded: GaussianProcess<f64, ConstantMean, SquaredExponentialCorr> =
            serde_json::from_value(value).unwrap();
        assert_eq!(loaded.params.theta_optimizer(), ThetaOptimizer::Cobyla);
    }

    /// Training data of the theta optimizer bench: `nt` LHS points in [-3, 3]^dim
    fn theta_bench_data(dim: usize, nt: usize) -> (Array2<f64>, Array1<f64>) {
        let xlimits = array![[-3., 3.]].broadcast((dim, 2)).unwrap().to_owned();
        let xt = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(nt);
        let yt = xt.map_axis(Axis(1), |x| {
            x.iter()
                .enumerate()
                .map(|(i, &v): (usize, &f64)| (i as f64 + 1.).sqrt() * v.sin() + 0.1 * v * v)
                .sum::<f64>()
        });
        (xt, yt)
    }

    /// Time per call of the likelihood and of its gradient parts (Matern52):
    /// cargo test --release -p egobox-gp -- --ignored --nocapture profile_likelihood_gradient
    #[test]
    #[ignore]
    fn profile_likelihood_gradient() {
        use std::time::Instant;
        let time = |reps: usize, mut f: Box<dyn FnMut() + '_>| {
            f();
            let now = Instant::now();
            for _ in 0..reps {
                f();
            }
            now.elapsed().as_secs_f64() * 1e3 / reps as f64
        };
        for (dim, nt) in [(5, 60), (10, 120), (20, 200)] {
            let (xt, yt) = theta_bench_data(dim, nt);
            let yt = yt.insert_axis(Axis(1));
            let xtrain = NormalizedData::new(&xt);
            let ytrain = NormalizedData::new(&yt);
            let x_distances = DiffMatrix::new(&xtrain.data);
            let fx = ConstantMean::default().coefs(&xtrain.data);
            let corr = Matern52Corr::default();
            let prepared = corr.prepare_distances(x_distances.d.clone());
            let nugget = 100. * f64::EPSILON;
            let theta = Array1::from_elem(dim, 0.3);
            let w_star = Array2::eye(dim);
            let active = (0..dim).collect::<Vec<_>>();
            let reps = 20;

            let rxx = corr.rval_from_prepared_distances(&prepared, &theta, &w_star);
            let (_, inner_params) =
                reduced_likelihood(&fx, rxx.view(), &x_distances, &ytrain, nugget, 0.).unwrap();
            let sigma2 = inner_params.sigma2 / (ytrain.std[0] * ytrain.std[0]);

            let t_rval = time(
                reps,
                Box::new(|| {
                    corr.rval_from_prepared_distances(&prepared, &theta, &w_star);
                }),
            );
            let t_chol = time(
                reps,
                Box::new(|| {
                    cholesky(correlation_matrix(&x_distances, &rxx, nugget)).unwrap();
                }),
            );
            let t_lkh = time(
                reps,
                Box::new(|| {
                    let rxx = corr.rval_from_prepared_distances(&prepared, &theta, &w_star);
                    reduced_likelihood(&fx, rxx, &x_distances, &ytrain, nugget, 0.).unwrap();
                }),
            );
            let t_solve = time(
                reps,
                Box::new(|| {
                    solve_triangular(&inner_params.r_chol, Array2::eye(nt), UPLO::Lower).unwrap();
                }),
            );
            let r_chol_inv =
                solve_triangular(&inner_params.r_chol, Array2::eye(nt), UPLO::Lower).unwrap();
            let t_dot = time(
                reps,
                Box::new(|| {
                    r_chol_inv.t().dot(&r_chol_inv);
                }),
            );
            let t_inv = time(
                reps,
                Box::new(|| {
                    cholesky_inverse(&inner_params.r_chol).unwrap();
                }),
            );
            // same inverse as the triangular solve
            assert_abs_diff_eq!(
                cholesky_inverse(&inner_params.r_chol).unwrap(),
                r_chol_inv.t().dot(&r_chol_inv),
                epsilon = 1e-6 * r_chol_inv.mapv(f64::abs).sum()
            );
            let coefs = Array1::from_elem(x_distances.d.nrows(), 1e-3);
            let t_dlog = time(
                reps,
                Box::new(|| {
                    corr.log_rval_theta_grad_dot(&prepared, &theta, &w_star, &coefs);
                }),
            );
            let t_grad = time(
                reps,
                Box::new(|| {
                    reduced_likelihood_gradient(
                        &corr,
                        &x_distances,
                        &prepared,
                        &rxx,
                        &theta,
                        &w_star,
                        &inner_params,
                        sigma2,
                        &active,
                        None,
                    )
                    .unwrap();
                }),
            );
            println!(
                "dim={dim} nt={nt} (ms/call): likelihood={t_lkh:.3} [rval={t_rval:.3} cholesky={t_chol:.3}] \
                 gradient={t_grad:.3} [cholesky_inverse={t_inv:.3} (vs solve(L, I)={t_solve:.3} \
                 + dot={t_dot:.3}) dlog_r={t_dlog:.3}]"
            );
        }
    }

    /// Evaluations used by each start of the theta optimization (debug log of the basin adapter):
    /// RUST_LOG=egobox_gp::basin_optimizer=debug cargo test --release -p egobox-gp -- --ignored --nocapture profile_theta_optimizer_evaluations
    #[test]
    #[ignore]
    fn profile_theta_optimizer_evaluations() {
        let _ = env_logger::builder().is_test(true).try_init();
        for (dim, nt) in [(5, 60), (10, 120), (20, 200)] {
            let (xt, yt) = theta_bench_data(dim, nt);
            for theta_optimizer in [ThetaOptimizer::Cobyla, ThetaOptimizer::Lbfgsb] {
                println!("=== dim={dim} nt={nt} {theta_optimizer:?}");
                let now = std::time::Instant::now();
                let gp = GaussianProcess::<f64, ConstantMean, Matern52Corr>::params(
                    ConstantMean::default(),
                    Matern52Corr::default(),
                )
                .max_eval(50)
                .theta_optimizer(theta_optimizer)
                .fit(&Dataset::new(xt.clone(), yt.clone()))
                .expect("GP fitting");
                println!(
                    "=== dim={dim} {theta_optimizer:?}: likelihood={} in {:?}",
                    gp.likelihood(),
                    now.elapsed()
                );
            }
        }
    }

    /// Smooth function of 3 inputs, the second one ranging over [0, 100]
    fn three_inputs(x: &Array2<f64>) -> Array1<f64> {
        x.map_axis(Axis(1), |r| {
            (r[0] * 3.).sin() + (r[1] / 30.).cos() + r[2] * r[2]
        })
    }

    fn three_inputs_data(n: usize) -> (Array2<f64>, Array1<f64>) {
        let xlimits = array![[0., 1.], [0., 100.], [-1., 1.]];
        let xt = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(42))
            .sample(n);
        let yt = three_inputs(&xt);
        (xt, yt)
    }

    #[test]
    fn test_identity_theta_groups_as_without_groups() {
        // One group per column: the same model as without groups
        let (xt, yt) = three_inputs_data(20);
        let ds = Dataset::new(xt, yt);
        let gp = Kriging::params().fit(&ds).expect("GP fit");
        let grouped = Kriging::params()
            .theta_groups(Some(vec![0, 1, 2]))
            .fit(&ds)
            .expect("GP fit");
        assert_abs_diff_eq!(grouped.theta(), gp.theta(), epsilon = 1e-12);
        assert_abs_diff_eq!(grouped.likelihood(), gp.likelihood(), epsilon = 1e-12);
        let x = array![[0.3, 12., -0.5], [0.8, 77., 0.2]];
        assert_abs_diff_eq!(
            grouped.predict(&x).unwrap(),
            gp.predict(&x).unwrap(),
            epsilon = 1e-12
        );
        assert_eq!(grouped.kpls_dim(), None);
    }

    #[test]
    fn test_theta_groups_tie_components() {
        // Columns 0 and 2 share a theta component: with fixed values, the model
        // is the one without groups where they have the same value
        let (xt, yt) = three_inputs_data(20);
        let ds = Dataset::new(xt, yt);
        let grouped = Kriging::params()
            .theta_groups(Some(vec![0, 1, 0]))
            .theta_tuning(ThetaTuning::Fixed(array![0.7, 0.2]))
            .fit(&ds)
            .expect("GP fit");
        let gp = Kriging::params()
            .theta_tuning(ThetaTuning::Fixed(array![0.7, 0.2, 0.7]))
            .fit(&ds)
            .expect("GP fit");
        let x = array![[0.3, 12., -0.5], [0.8, 77., 0.2]];
        assert_abs_diff_eq!(
            grouped.predict(&x).unwrap(),
            gp.predict(&x).unwrap(),
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            grouped.predict_gradients(&x),
            gp.predict_gradients(&x),
            epsilon = 1e-10
        );
        // Optimized: one theta component per group, no PLS
        let optimized = Kriging::params()
            .theta_groups(Some(vec![0, 1, 0]))
            .fit(&ds)
            .expect("GP fit");
        assert_eq!(optimized.theta().len(), 2);
        assert_eq!(optimized.kpls_dim(), None);
    }

    #[test]
    fn test_unscaled_columns() {
        // An unscaled column with theta t is a scaled one with theta t * std
        let (xt, yt) = three_inputs_data(20);
        let std1 = xt.column(1).std(1.);
        let ds = Dataset::new(xt.clone(), yt.clone());
        let unscaled = Kriging::params()
            .unscaled_columns(&[1])
            .theta_tuning(ThetaTuning::Fixed(array![2., 0.01, 1.]))
            .fit(&ds)
            .expect("GP fit");
        assert_eq!(unscaled.xt_norm.std[1], 1.);
        let mean1 = xt.column(1).mean().unwrap();
        assert_abs_diff_eq!(
            unscaled.xt_norm.data.column(1),
            xt.column(1).mapv(|v| v - mean1),
            epsilon = 1e-12
        );
        let scaled = Kriging::params()
            .theta_tuning(ThetaTuning::Fixed(array![2., 0.01 * std1, 1.]))
            .fit(&ds)
            .expect("GP fit");
        let x = array![[0.3, 12., -0.5], [0.8, 77., 0.2]];
        assert_abs_diff_eq!(
            unscaled.predict(&x).unwrap(),
            scaled.predict(&x).unwrap(),
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            unscaled.predict_gradients(&x),
            scaled.predict_gradients(&x),
            epsilon = 1e-8
        );
    }

    #[test]
    fn test_theta_tuning_lengths() {
        // Theta values given with the wrong length are errors, not panics: one
        // value, or one per theta component (input, group or PLS component)
        let (xt, yt) = three_inputs_data(12);
        let ds = Dataset::new(xt, yt);
        let full =
            |init: Array1<f64>, bounds: Array1<(f64, f64)>| ThetaTuning::Full { init, bounds };
        let invalid = [
            (
                Kriging::params()
                    .kpls_dim(Some(1))
                    .theta_tuning(full(array![0.1, 0.1, 0.1], array![(1e-3, 10.)])),
                "Initial theta should have 1 value, got 3",
            ),
            (
                Kriging::params().theta_tuning(full(array![0.1, 0.1], array![(1e-3, 10.)])),
                "Initial theta should have 1 or 3 values",
            ),
            (
                Kriging::params().theta_tuning(full(array![0.1], array![(1e-3, 10.), (1e-3, 10.)])),
                "Theta bounds should have 1 or 3 values",
            ),
            (
                Kriging::params()
                    .kpls_dim(Some(1))
                    .theta_tuning(full(array![0.1], Array1::from_elem(3, (1e-3, 10.)))),
                "Theta bounds should have 1 value, got 3",
            ),
            (
                Kriging::params().theta_tuning(ThetaTuning::Fixed(array![0.5, 0.5])),
                "Initial theta should have 1 or 3 values",
            ),
            (
                Kriging::params().theta_tuning(ThetaTuning::Partial {
                    init: array![0.1, 0.1, 0.1],
                    bounds: array![(1e-3, 10.)],
                    active: vec![5],
                }),
                "Active theta component 5 out of range",
            ),
        ];
        for (params, message) in invalid {
            let err = params.fit(&ds).expect_err("invalid theta tuning");
            assert!(err.to_string().contains(message), "{err}");
        }

        // One fixed value is used for every component
        let gp = Kriging::params()
            .theta_tuning(ThetaTuning::Fixed(array![0.5]))
            .fit(&ds)
            .expect("GP fit");
        assert_eq!(gp.theta(), &array![0.5, 0.5, 0.5]);
        let x = array![[0.3, 12., -0.5]];
        assert_abs_diff_eq!(
            gp.predict_kth_derivatives(&x, 2),
            gp.predict_gradients(&x).column(2),
            epsilon = 1e-10
        );
        // Partial optimization from one initial value: the other components keep it
        let gp = Kriging::params()
            .theta_tuning(ThetaTuning::Partial {
                init: array![0.5],
                bounds: array![(1e-3, 10.)],
                active: vec![2],
            })
            .fit(&ds)
            .expect("GP fit");
        assert_eq!(gp.theta().len(), 3);
        assert_eq!((gp.theta()[0], gp.theta()[1]), (0.5, 0.5));
    }

    #[test]
    fn test_invalid_theta_groups_and_unscaled_columns() {
        use linfa::ParamGuard;
        let (xt, yt) = three_inputs_data(10);
        let ds = Dataset::new(xt, yt);
        // With PLS, at most one component per group and one theta initial
        // value per component; groups numbered from 0 with no gap, one theta
        // initial value per group
        assert!(
            Kriging::<f64>::params()
                .theta_groups(Some(vec![0, 0, 1]))
                .kpls_dim(Some(1))
                .check()
                .is_ok()
        );
        assert!(
            Kriging::<f64>::params()
                .theta_groups(Some(vec![0, 0, 1]))
                .kpls_dim(Some(3))
                .check()
                .is_err()
        );
        assert!(
            Kriging::<f64>::params()
                .theta_groups(Some(vec![0, 0, 1]))
                .kpls_dim(Some(1))
                .theta_tuning(ThetaTuning::Fixed(array![1., 1.]))
                .check()
                .is_err()
        );
        assert!(
            Kriging::<f64>::params()
                .theta_groups(Some(vec![0, 2, 2]))
                .check()
                .is_err()
        );
        assert!(
            Kriging::<f64>::params()
                .theta_groups(Some(vec![0, 0, 1]))
                .theta_tuning(ThetaTuning::Fixed(array![1., 1., 1.]))
                .check()
                .is_err()
        );
        // One group per column, unscaled columns in range
        assert!(
            Kriging::<f64>::params()
                .theta_groups(Some(vec![0, 1]))
                .fit(&ds)
                .is_err()
        );
        assert!(
            Kriging::<f64>::params()
                .unscaled_columns(&[3])
                .fit(&ds)
                .is_err()
        );
    }

    #[cfg(feature = "serializable")]
    #[test]
    fn test_theta_groups_save_load() {
        // The grouping is saved with the model, which needs it to predict; unscaled
        // columns are not, the model's normalization holds them
        fn check<Corr>(corr: Corr)
        where
            Corr: CorrelationModel<f64> + Serialize + for<'de> Deserialize<'de>,
        {
            let (xt, yt) = three_inputs_data(20);
            let gp = GpParams::new(ConstantMean(), corr)
                .theta_groups(Some(vec![0, 1, 0]))
                .unscaled_columns(&[1])
                .fit(&Dataset::new(xt, yt))
                .expect("GP fit");
            let json = serde_json::to_string(&gp).unwrap();
            assert!(json.contains("theta_groups") && !json.contains("unscaled_columns"));
            let loaded: GaussianProcess<f64, ConstantMean, Corr> =
                serde_json::from_str(&json).unwrap();
            let x = array![[0.3, 12., -0.5], [0.8, 77., 0.2]];
            assert_abs_diff_eq!(
                loaded.predict(&x).unwrap(),
                gp.predict(&x).unwrap(),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(
                loaded.predict_gradients(&x),
                gp.predict_gradients(&x),
                epsilon = 1e-12
            );
            assert_eq!(loaded.kpls_dim(), None);
            assert_eq!(loaded.theta().len(), 2);
        }
        check(SquaredExponentialCorr());
        check(Matern52Corr());
    }

    #[cfg(feature = "serializable")]
    #[test]
    fn test_theta_groups_saved_without_groups() {
        // Models saved before the grouping was saved held it in their weights, a
        // (nx, n_groups) 0/1 matrix, with the squared exponential correlation only:
        // they load without groups and predict the same
        let (xt, yt) = three_inputs_data(20);
        let gp = Kriging::params()
            .theta_groups(Some(vec![0, 1, 0]))
            .fit(&Dataset::new(xt, yt))
            .expect("GP fit");
        let mut value = serde_json::to_value(&gp).unwrap();
        value["params"]
            .as_object_mut()
            .unwrap()
            .remove("theta_groups");
        value["w_star"] = serde_json::to_value(array![[1., 0.], [0., 1.], [1., 0.]]).unwrap();
        let loaded: GaussianProcess<f64, ConstantMean, SquaredExponentialCorr> =
            serde_json::from_value(value).unwrap();
        assert_eq!(loaded.params.theta_groups(), None);
        let x = array![[0.3, 12., -0.5], [0.8, 77., 0.2]];
        assert_abs_diff_eq!(
            loaded.predict(&x).unwrap(),
            gp.predict(&x).unwrap(),
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            loaded.predict_var(&x).unwrap(),
            gp.predict_var(&x).unwrap(),
            epsilon = 1e-10
        );
    }

    /// Training data of a function of three inputs, the first two of the same scale
    fn grouped_inputs_data() -> (Array2<f64>, Array1<f64>) {
        let xlimits = array![[-1., 1.], [-1., 1.], [0., 1.]];
        let xt: Array2<f64> = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(15);
        let yt = xt.map_axis(Axis(1), |x| (3. * x[0]).sin() + x[0] * x[1] + x[2] * x[2]);
        (xt, yt)
    }

    /// Rotation of the first two columns of `x`
    fn rotate(x: &Array2<f64>, angle: f64) -> Array2<f64> {
        let (c, s) = (angle.cos(), angle.sin());
        let mut rotated = x.to_owned();
        Zip::from(rotated.rows_mut())
            .and(x.rows())
            .for_each(|mut r, x| {
                r[0] = c * x[0] - s * x[1];
                r[1] = s * x[0] + c * x[1];
            });
        rotated
    }

    macro_rules! test_theta_groups_any_corr {
        ($corr:ident) => {
            paste! {
                #[test]
                fn [<test_theta_groups_euclidean_ $corr:snake>]() {
                    // The first two columns form a group measured by the Euclidean norm
                    // of their differences: rotating them doesn't change the model
                    // (they are only centered, rotation commuting with centering)
                    let (xt, yt) = grouped_inputs_data();
                    let fit = |xt: &Array2<f64>| {
                        GpParams::new(ConstantMean(), [<$corr Corr>]())
                            .theta_groups(Some(vec![0, 0, 1]))
                            .unscaled_columns(&[0, 1])
                            .theta_tuning(ThetaTuning::Fixed(array![1.5, 2.]))
                            .fit(&Dataset::new(xt.to_owned(), yt.to_owned()))
                            .expect("GP fit")
                    };
                    let angle = 0.7;
                    let gp = fit(&xt);
                    let gp_rotated = fit(&rotate(&xt, angle));
                    let x = array![[0.3, -0.6, 0.5], [-0.8, 0.1, 0.2], [0.05, 0.9, 0.7]];
                    let x_rotated = rotate(&x, angle);
                    assert_abs_diff_eq!(
                        gp_rotated.predict(&x_rotated).unwrap(),
                        gp.predict(&x).unwrap(),
                        epsilon = 1e-8
                    );
                    assert_abs_diff_eq!(
                        gp_rotated.predict_var(&x_rotated).unwrap(),
                        gp.predict_var(&x).unwrap(),
                        epsilon = 1e-8
                    );
                    // Training points are still interpolated
                    assert_abs_diff_eq!(gp.predict(&xt).unwrap(), yt, epsilon = 1e-6);
                }

                #[test]
                fn [<test_theta_groups_gradients_ $corr:snake>]() {
                    let (xt, yt) = grouped_inputs_data();
                    let gp = GpParams::new(ConstantMean(), [<$corr Corr>]())
                        .theta_groups(Some(vec![0, 0, 1]))
                        .fit(&Dataset::new(xt.to_owned(), yt))
                        .expect("GP fit");
                    let x = array![[0.3, -0.6, 0.5], [-0.8, 0.1, 0.2], [0.05, 0.9, 0.7]];
                    let dvals = gp.predict_gradients(&x);
                    let dvars = gp.predict_var_gradients(&x);
                    assert_fdiff_close(|x| gp.predict(x).unwrap(), &x, &dvals, 1.);
                    assert_fdiff_close(|x| gp.predict_var(x).unwrap(), &x, &dvars, gp.variance());
                    let (dvals2, dvars2) = gp.predict_valvar_gradients(&x);
                    assert_abs_diff_eq!(dvals2, dvals, epsilon = 1e-12);
                    assert_abs_diff_eq!(dvars2, dvars, epsilon = 1e-12);
                    // kth derivatives with groups go through the gradients
                    assert_abs_diff_eq!(gp.predict_kth_derivatives(&x, 1), dvals.column(1));
                    // finite at the training points, where a group distance is 0
                    let dvals = gp.predict_gradients(&xt);
                    assert!(dvals.iter().all(|g| g.is_finite()));
                }

                #[test]
                fn [<test_group_jacobian_with_weights_ $corr:snake>]() {
                    // Derivatives of the correlations wrt the differences through the
                    // group distances, with weights reducing the groups to fewer theta
                    // components (as PLS would)
                    let corr = [<$corr Corr>]();
                    let groups = [0, 0, 1, 2, 2];
                    let theta = array![1.3, 0.6];
                    let weights = array![[0.8, -0.2], [0.3, 0.9], [-0.5, 0.4]];
                    let d = Array2::random_using(
                        (6, 5),
                        Uniform::new(-1., 1.),
                        &mut Xoshiro256Plus::seed_from_u64(3),
                    );
                    let r = |d: &Array2<f64>| {
                        corr.rval_from_distances(&group_distances(d, &groups), &theta, &weights)
                    };
                    let dist = group_distances(&d, &groups);
                    let jac_dist = corr.jac(&Array1::zeros(3), &dist.mapv(|v| -v), &theta, &weights);
                    let jac = group_jacobian(&jac_dist, &d, &dist, &groups);
                    let e = 1e-6;
                    for k in 0..d.ncols() {
                        let (mut dp, mut dm) = (d.clone(), d.clone());
                        dp.column_mut(k).mapv_inplace(|v| v + e);
                        dm.column_mut(k).mapv_inplace(|v| v - e);
                        let fdiff = (r(&dp) - r(&dm)).mapv(|v| v / (2. * e));
                        for i in 0..d.nrows() {
                            assert_abs_diff_eq!(
                                jac[[i, k]],
                                fdiff[[i, 0]],
                                epsilon = 1e-6 * (1. + fdiff[[i, 0]].abs())
                            );
                        }
                    }
                }
            }
        };
    }

    test_theta_groups_any_corr!(SquaredExponential);
    test_theta_groups_any_corr!(AbsoluteExponential);
    test_theta_groups_any_corr!(Matern32);
    test_theta_groups_any_corr!(Matern52);

    /// Training data of a function of five inputs, in three groups `[0, 0, 1, 2, 2]`
    fn five_inputs_data() -> (Array2<f64>, Array1<f64>) {
        let xlimits = array![[-1., 1.], [-1., 1.], [-1., 1.], [-1., 1.], [0., 1.]];
        let xt: Array2<f64> = Lhs::new(&xlimits)
            .with_rng(Xoshiro256Plus::seed_from_u64(1))
            .sample(25);
        let yt = xt.map_axis(Axis(1), |x| {
            (3. * x[0]).sin() + x[1] * x[2] + x[3] * x[3] + 0.5 * x[4]
        });
        (xt, yt)
    }

    const FIVE_INPUTS_GROUPS: [usize; 5] = [0, 0, 1, 2, 2];

    #[test]
    fn test_theta_groups_kpls_weights() {
        // With PLS, the weights of the groups are the root sums of squares of the
        // PLS rotation rows of their columns, one theta component per PLS component
        let (xt, yt) = five_inputs_data();
        let gp = Kriging::params()
            .theta_groups(Some(FIVE_INPUTS_GROUPS.to_vec()))
            .kpls_dim(Some(2))
            .fit(&Dataset::new(xt.clone(), yt.clone()))
            .expect("GP fit");
        assert_eq!(gp.theta().len(), 2);
        assert_eq!(gp.kpls_dim(), Some(2));
        let rotation = pls_rotation(&xt, &yt.insert_axis(Axis(1)), Some(&2), true).unwrap();
        let expected = group_rotation(&rotation, &FIVE_INPUTS_GROUPS);
        assert_eq!(gp.w_star.dim(), (3, 2));
        assert_abs_diff_eq!(gp.w_star, expected, epsilon = 1e-12);
        assert_abs_diff_eq!(
            expected.row(0).mapv(|v| v * v),
            rotation.row(0).mapv(|v| v * v) + rotation.row(1).mapv(|v| v * v),
            epsilon = 1e-12
        );
        // as many components as groups: no reduction
        let gp = Kriging::params()
            .theta_groups(Some(FIVE_INPUTS_GROUPS.to_vec()))
            .kpls_dim(Some(3))
            .fit(&Dataset::new(xt, five_inputs_data().1))
            .expect("GP fit");
        assert_eq!(gp.kpls_dim(), None);
    }

    #[test]
    fn test_kpls_unscaled_column_alone() {
        // An unscaled column alone in its group is standardized for PLS, its
        // weight being expressed in its centered units: the model is the one
        // where it is scaled
        let (mut xt, yt) = five_inputs_data();
        xt.column_mut(1).mapv_inplace(|v| 10. * v);
        let fit = |unscaled: &[usize]| {
            Kriging::params()
                .unscaled_columns(unscaled)
                .kpls_dim(Some(2))
                .theta_tuning(ThetaTuning::Fixed(array![0.7, 1.3]))
                .fit(&Dataset::new(xt.clone(), yt.clone()))
                .expect("GP fit")
        };
        let (gp, gp_scaled) = (fit(&[1]), fit(&[]));
        let std = gp_scaled.xt_norm.std[1];
        assert_abs_diff_eq!(
            gp.w_star.row(1).mapv(|v| v * std),
            gp_scaled.w_star.row(1),
            epsilon = 1e-10
        );
        let x = xt.slice(s![..5, ..]).mapv(|v| v + 0.05);
        assert_abs_diff_eq!(
            gp.predict(&x).unwrap(),
            gp_scaled.predict(&x).unwrap(),
            epsilon = 1e-8
        );
    }

    #[test]
    fn test_theta_groups_kpls_group_scale_invariance() {
        // The unscaled columns of a group are scaled together for PLS, by the
        // root of their total variance: scaling the variable doesn't change the
        // model
        let (xt, yt) = grouped_inputs_data();
        let fit = |xt: &Array2<f64>| {
            Kriging::params()
                .theta_groups(Some(vec![0, 0, 1]))
                .unscaled_columns(&[0, 1])
                .kpls_dim(Some(1))
                .theta_tuning(ThetaTuning::Fixed(array![1.5]))
                .fit(&Dataset::new(xt.to_owned(), yt.to_owned()))
                .expect("GP fit")
        };
        let scale = |x: &Array2<f64>| {
            let mut x = x.to_owned();
            x.slice_mut(s![.., ..2]).mapv_inplace(|v| 10. * v);
            x
        };
        let gp = fit(&xt);
        let gp_scaled = fit(&scale(&xt));
        let x = array![[0.3, -0.6, 0.5], [-0.8, 0.1, 0.2], [0.05, 0.9, 0.7]];
        assert_abs_diff_eq!(
            gp_scaled.predict(&scale(&x)).unwrap(),
            gp.predict(&x).unwrap(),
            epsilon = 1e-8
        );
        assert_abs_diff_eq!(
            gp_scaled.predict_var(&scale(&x)).unwrap(),
            gp.predict_var(&x).unwrap(),
            epsilon = 1e-8
        );
    }

    #[test]
    fn test_theta_groups_kpls_rotation_invariance() {
        // Rotating the two columns of a group of unscaled columns rotates their
        // PLS weights, leaving the weight of the group, hence the model, unchanged
        let (xt, yt) = grouped_inputs_data();
        let fit = |xt: &Array2<f64>| {
            Kriging::params()
                .theta_groups(Some(vec![0, 0, 1]))
                .unscaled_columns(&[0, 1])
                .kpls_dim(Some(1))
                .theta_tuning(ThetaTuning::Fixed(array![1.5]))
                .fit(&Dataset::new(xt.to_owned(), yt.to_owned()))
                .expect("GP fit")
        };
        let angle = 0.7;
        let gp = fit(&xt);
        let gp_rotated = fit(&rotate(&xt, angle));
        assert_eq!(gp.kpls_dim(), Some(1));
        assert_abs_diff_eq!(gp_rotated.w_star, gp.w_star, epsilon = 1e-10);
        let x = array![[0.3, -0.6, 0.5], [-0.8, 0.1, 0.2], [0.05, 0.9, 0.7]];
        let x_rotated = rotate(&x, angle);
        assert_abs_diff_eq!(
            gp_rotated.predict(&x_rotated).unwrap(),
            gp.predict(&x).unwrap(),
            epsilon = 1e-8
        );
        assert_abs_diff_eq!(
            gp_rotated.predict_var(&x_rotated).unwrap(),
            gp.predict_var(&x).unwrap(),
            epsilon = 1e-8
        );
    }

    #[test]
    fn test_theta_groups_kpls_as_theta_per_group() {
        // The kernel of each group only depends on its distance: with the squared
        // exponential (resp. absolute exponential) correlation, the PLS components
        // `theta_l` give group `g` the theta `‖theta ⊙ w_g‖` (resp. `Σ_l theta_l |w_gl|`)
        fn check<Corr: CorrelationModel<f64>>(corr: Corr, per_group: fn(&Array1<f64>) -> f64) {
            let (xt, yt) = five_inputs_data();
            let theta = array![1.3, 0.4];
            let gp = GpParams::new(ConstantMean(), corr)
                .theta_groups(Some(FIVE_INPUTS_GROUPS.to_vec()))
                .kpls_dim(Some(2))
                .theta_tuning(ThetaTuning::Fixed(theta.clone()))
                .fit(&Dataset::new(xt.clone(), yt.clone()))
                .expect("GP fit");
            let theta_groups: Array1<f64> = gp
                .w_star
                .rows()
                .into_iter()
                .map(|w| per_group(&(&theta * &w)))
                .collect();
            let gp_groups = GpParams::new(ConstantMean(), corr)
                .theta_groups(Some(FIVE_INPUTS_GROUPS.to_vec()))
                .theta_tuning(ThetaTuning::Fixed(theta_groups))
                .fit(&Dataset::new(xt, yt))
                .expect("GP fit");
            let x = array![[0.3, -0.6, 0.5, 0.1, 0.9], [-0.8, 0.1, 0.2, -0.4, 0.3]];
            assert_abs_diff_eq!(
                gp.predict(&x).unwrap(),
                gp_groups.predict(&x).unwrap(),
                epsilon = 1e-10
            );
            assert_abs_diff_eq!(
                gp.predict_var(&x).unwrap(),
                gp_groups.predict_var(&x).unwrap(),
                epsilon = 1e-10
            );
        }
        check(SquaredExponentialCorr(), |tw| {
            tw.mapv(|v| v * v).sum().sqrt()
        });
        check(AbsoluteExponentialCorr(), |tw| tw.mapv(f64::abs).sum());
    }

    macro_rules! test_theta_groups_kpls_gradients {
        ($corr:ident) => {
            paste! {
                #[test]
                fn [<test_theta_groups_kpls_gradients_ $corr:snake>]() {
                    let (xt, yt) = five_inputs_data();
                    let gp = GpParams::new(ConstantMean(), [<$corr Corr>]())
                        .theta_groups(Some(FIVE_INPUTS_GROUPS.to_vec()))
                        .kpls_dim(Some(2))
                        .fit(&Dataset::new(xt.clone(), yt))
                        .expect("GP fit");
                    let x = array![[0.3, -0.6, 0.5, 0.1, 0.9], [-0.8, 0.1, 0.2, -0.4, 0.3]];
                    let dvals = gp.predict_gradients(&x);
                    let dvars = gp.predict_var_gradients(&x);
                    assert_fdiff_close(|x| gp.predict(x).unwrap(), &x, &dvals, 1.);
                    assert_fdiff_close(|x| gp.predict_var(x).unwrap(), &x, &dvars, gp.variance());
                    assert!(gp.predict_gradients(&xt).iter().all(|g| g.is_finite()));
                }
            }
        };
    }

    test_theta_groups_kpls_gradients!(SquaredExponential);
    test_theta_groups_kpls_gradients!(AbsoluteExponential);
    test_theta_groups_kpls_gradients!(Matern52);

    #[cfg(feature = "serializable")]
    #[test]
    fn test_theta_groups_kpls_save_load() {
        let (xt, yt) = five_inputs_data();
        let gp = GpParams::new(ConstantMean(), Matern52Corr())
            .theta_groups(Some(FIVE_INPUTS_GROUPS.to_vec()))
            .kpls_dim(Some(2))
            .fit(&Dataset::new(xt.clone(), yt))
            .expect("GP fit");
        let json = serde_json::to_string(&gp).unwrap();
        let loaded: GaussianProcess<f64, ConstantMean, Matern52Corr> =
            serde_json::from_str(&json).unwrap();
        assert_eq!(loaded.kpls_dim(), Some(2));
        assert_abs_diff_eq!(
            loaded.predict(&xt).unwrap(),
            gp.predict(&xt).unwrap(),
            epsilon = 1e-12
        );
    }
}
