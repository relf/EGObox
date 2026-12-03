use crate::Cancellation;
pub(crate) use crate::basin_optimizer::Algorithm;
use crate::errors::{GpError, Result};
use egobox_doe::{Lhs, SamplingMethod};
use linfa_pls::PlsRegression;
use ndarray::{ArrayBase, Data, Ix2, arr1, s};
use ndarray_rand::rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;

use ndarray::{Array, Array1, Array2, Zip};

use linfa::prelude::{Dataset, Fit, Float};

use log::debug;
use rayon::prelude::*;
use std::time::Instant;

/// Check that the dimension reduction `kpls_dim`, if any, is not greater
/// than the training input dimension `nx`
pub(crate) fn check_kpls_dim(kpls_dim: Option<&usize>, nx: usize) -> Result<()> {
    if let Some(d) = kpls_dim
        && *d > nx
    {
        return Err(GpError::InvalidValueError(format!(
            "Dimension reduction {d} should be smaller than actual                     training input dimensions {nx}"
        )));
    }
    Ok(())
}

/// Weights of the training inputs: PLS rotations reducing their dimension to `kpls_dim`
/// when specified (zeros if PLS fails on constant residuals), identity otherwise.
///
/// PLS centers `x` and `y`, and with `scale` divides their columns by their
/// standard deviations (ddof 1, as egobox normalizes its inputs); without it,
/// `x` and `y` must already be scaled as wanted. The caller expresses the
/// rotations in the coordinates the correlation model works in
pub(crate) fn pls_rotation<F: Float>(
    x: &ArrayBase<impl Data<Elem = F>, Ix2>,
    y: &Array2<F>,
    kpls_dim: Option<&usize>,
    scale: bool,
) -> Result<Array2<F>> {
    let Some(n_components) = kpls_dim else {
        return Ok(Array2::eye(x.ncols()));
    };
    let ds = Dataset::new(x.to_owned(), y.to_owned());
    let w_star = PlsRegression::params(*n_components)
        .scale(scale)
        .fit(&ds)
        .map_or_else(
            |e| match e {
                linfa_pls::PlsError::PowerMethodConstantResidualError() => {
                    Ok(Array2::zeros((x.ncols(), *n_components)))
                }
                err => Err(err),
            },
            |v| Ok(v.rotations().0.to_owned()),
        )?;
    Ok(w_star)
}

/// Scales of the input columns `x` (nt, nx) before PLS: 1 for the columns
/// already standardized, and for the `unscaled` ones, which are only centered,
/// the square root of the total variance of the unscaled columns of their
/// theta group (each column its own group without `groups`). Each variable then
/// has a unit variance for PLS, while the columns of a group keep their
/// relative scales, hence their Euclidean distance
pub(crate) fn pls_column_scales<F: Float>(
    x: &ArrayBase<impl Data<Elem = F>, Ix2>,
    unscaled: &[usize],
    groups: Option<&[usize]>,
) -> Array1<F> {
    let var = x.var_axis(ndarray::Axis(0), F::one());
    let group = |j: usize| groups.map_or(j, |g| g[j]);
    let mut scales = Array1::ones(x.ncols());
    for &j in unscaled {
        let total = unscaled
            .iter()
            .filter(|&&k| group(k) == group(j))
            .fold(F::zero(), |acc, &k| acc + var[k]);
        if total > F::zero() {
            scales[j] = total.sqrt();
        }
    }
    scales
}

/// Weights (n_groups, h) of groups of input columns from the weights `w` (nx, h)
/// of the columns, `groups[j]` being the group of column `j`: the root sum of
/// squares of the rows of the columns of each group, so that the columns of a
/// group share a weight whose square is the sum of their squared weights
pub(crate) fn group_rotation<F: Float>(w: &Array2<F>, groups: &[usize]) -> Array2<F> {
    let mut wg: Array2<F> = Array2::zeros((crate::parameters::n_groups(groups), w.ncols()));
    for (j, &g) in groups.iter().enumerate() {
        let mut row = wg.row_mut(g);
        row.zip_mut_with(&w.row(j), |s, &v| *s += v * v);
    }
    wg.mapv_inplace(|v| v.sqrt());
    wg
}

/// What the `dim` theta components are, for error messages
const THETA_COMPONENTS: &str = "one per input, per theta group or per PLS component";

/// Admissible numbers of theta values, for error messages
fn theta_lengths(dim: usize) -> String {
    if dim == 1 {
        "1 value".to_string()
    } else {
        format!("1 or {dim} values ({THETA_COMPONENTS})")
    }
}

/// Initial guess of theta of dimension `dim` given either one value for all components
/// or one value per component
pub(crate) fn broadcast_theta0<F: Float>(init: &Array1<F>, dim: usize) -> Result<Array1<F>> {
    match init.len() {
        1 => Ok(Array1::from_elem(dim, init[0])),
        n if n == dim => Ok(init.to_owned()),
        n => Err(GpError::InvalidValueError(format!(
            "Initial theta should have {}, got {n}",
            theta_lengths(dim)
        ))),
    }
}

/// Bounds of theta of dimension `dim` given either one bounds for all components
/// or one bounds per component
pub(crate) fn broadcast_bounds<F: Float>(
    bounds: &Array1<(F, F)>,
    dim: usize,
) -> Result<Vec<(F, F)>> {
    match bounds.len() {
        1 => Ok(vec![bounds[0]; dim]),
        n if n == dim => Ok(bounds.to_vec()),
        n => Err(GpError::InvalidValueError(format!(
            "Theta bounds should have {}, got {n}",
            theta_lengths(dim)
        ))),
    }
}

/// Check that the active components of a partial theta tuning are among the `dim`
/// theta components
pub(crate) fn check_active(active: &[usize], dim: usize) -> Result<()> {
    match active.iter().find(|&&i| i >= dim) {
        Some(i) => Err(GpError::InvalidValueError(format!(
            "Active theta component {i} out of range: the model has {dim} theta components \
             ({THETA_COMPONENTS})"
        ))),
        None => Ok(()),
    }
}

/// Settings of the GP hyperparameters optimization
#[derive(Clone, Copy)]
pub(crate) struct OptimParams {
    /// Optimizer: gradient-free COBYLA or L-BFGS-B using the objective gradient
    pub algorithm: Algorithm,
    /// COBYLA initial trust region radius
    pub rhobeg: f64,
    /// L-BFGS-B largest change of a (log10) hyperparameter in one iteration
    pub max_step: Option<f64>,
    pub ftol_rel: f64,
    pub maxeval: usize,
    pub bounded_evaluations: bool,
}

impl Default for OptimParams {
    fn default() -> Self {
        OptimParams {
            algorithm: Algorithm::Cobyla,
            rhobeg: 0.5,
            // as COBYLA initial trust region radius: half a decade
            max_step: Some(0.5),
            ftol_rel: 1e-4,
            maxeval: 200,
            bounded_evaluations: false,
        }
    }
}

pub(crate) fn prepare_multistart<F: Float>(
    n_start: usize,
    theta0: &Array1<F>,
    bounds: &[(F, F)],
) -> (Array2<F>, Vec<(F, F)>) {
    // Use log10 theta as optimization parameter
    let bounds: Vec<(F, F)> = bounds
        .iter()
        .map(|(lo, up)| (lo.log10(), up.log10()))
        .collect();

    // Multistart: user/default defined theta0 + values on log10 scale
    let mut theta0s = Array2::zeros((n_start + 1, theta0.len()));
    theta0s.row_mut(0).assign(&theta0.mapv(|v| F::log10(v)));

    match n_start.cmp(&1) {
        std::cmp::Ordering::Equal => {
            //let mut rng = Xoshiro256Plus::seed_from_u64(42);
            let mut rng = Xoshiro256Plus::from_entropy();
            let vals = bounds.iter().map(|(a, b)| rng.gen_range(*a..*b)).collect();
            theta0s.row_mut(1).assign(&Array::from_vec(vals))
        }
        std::cmp::Ordering::Greater => {
            let mut xlimits: Array2<F> = Array2::zeros((bounds.len(), 2));
            // for mut row in xlimits.rows_mut() {
            //     row.assign(&arr1(&[limits.0, limits.1]));
            // }
            Zip::from(xlimits.rows_mut())
                .and(&bounds)
                .for_each(|mut row, limits| row.assign(&arr1(&[limits.0, limits.1])));
            // Use a seed here for reproducibility. Do we need to make it truly random
            // Probably no, as it is just to get init values spread over
            // [lower bound, upper bound] for multistart thanks to LHS method.

            let seeds = Lhs::new(&xlimits)
                .kind(egobox_doe::LhsKind::Maximin)
                .with_rng(Xoshiro256Plus::seed_from_u64(42))
                .sample(n_start);
            Zip::from(theta0s.slice_mut(s![1.., ..]).rows_mut())
                .and(seeds.rows())
                .par_for_each(|mut theta, row| theta.assign(&row));
        }
        std::cmp::Ordering::Less => (),
    };
    (theta0s, bounds)
}

/// Minimize `objfn` with the `optim` algorithm started in parallel from each row of `inits`
/// (log10 scale) within `bounds`, returns the best value and parameters, (inf, ones) when all fail.
/// Once `cancellation` is requested, starts not begun yet are skipped and running ones stop
/// early: the caller has to discard the result.
pub(crate) fn multistart_minimize<ObjF, F>(
    objfn: ObjF,
    inits: &Array2<F>,
    bounds: &[(F, F)],
    optim: OptimParams,
    cancellation: &Cancellation,
) -> (f64, Array1<f64>)
where
    ObjF: Fn(&[f64], Option<&mut [f64]>, &mut ()) -> f64 + Sync,
    F: Float,
{
    debug!("Optimize with multistart params = {inits:?} and bounds = {bounds:?}");
    let now = Instant::now();
    let opt = (0..inits.nrows())
        .into_par_iter()
        .map(|i| {
            if cancellation.is_cancelled() {
                (f64::INFINITY, Array::ones((inits.ncols(),)))
            } else {
                optimize_params(
                    &objfn,
                    &inits.row(i).to_owned(),
                    bounds,
                    optim,
                    cancellation,
                )
            }
        })
        .reduce(
            || (f64::INFINITY, Array::ones((inits.ncols(),))),
            |a, b| if b.0 < a.0 { b } else { a },
        );
    debug!("elapsed optim = {:?}", now.elapsed().as_millis());
    opt
}

/// Conversion of a float value to f64, used by the f64 optimizers
#[inline(always)]
pub(crate) fn into_f64<F: Float>(v: &F) -> f64 {
    num_traits::ToPrimitive::to_f64(v).expect("float convertible to f64")
}

/// Optimize log10 GP hyperparameters using Basin's bounded COBYLA or L-BFGS-B adapter.
/// With L-BFGS-B, `objfn` has to fill the gradient when requested.
pub(crate) fn optimize_params<ObjF, F>(
    objfn: ObjF,
    param0: &Array1<F>,
    bounds: &[(F, F)],
    optim: OptimParams,
    cancellation: &Cancellation,
) -> (f64, Array1<f64>)
where
    ObjF: Fn(&[f64], Option<&mut [f64]>, &mut ()) -> f64,
    F: Float,
{
    use crate::basin_optimizer::{Settings, minimize};
    let xinit: Vec<_> = param0.iter().map(into_f64).collect();
    let bounds: Vec<_> = bounds
        .iter()
        .map(|(lo, hi)| (into_f64(lo), into_f64(hi)))
        .collect();
    let (value, params) = minimize(
        optim.algorithm,
        &|x, g| objfn(x, g, &mut ()),
        &|_, _, _| unreachable!("GP fitting has no nonlinear constraints"),
        Settings {
            xinit: &xinit,
            bounds: &bounds,
            n_constraints: 0,
            max_evals: optim.maxeval,
            ftol_abs: 0.,
            ftol_rel: optim.ftol_rel,
            initial_radius: optim.rhobeg,
            max_step: optim.max_step,
            bounded_evaluations: optim.bounded_evaluations,
            cancellation: cancellation.clone(),
        },
    );
    (value, arr1(&params))
}
