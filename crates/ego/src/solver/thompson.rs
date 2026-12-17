//! Exact discrete Thompson Sampling: joint posterior samples of the surrogates on a finite
//! candidate set, the minimizer of a sample being the candidate point.

use crate::TsRegionState;
use crate::utils::{cholesky_psd, compute_cstr_scales, cstr_sum_at, first_argmin};

use egobox_doe::{Lhs, LhsKind, SamplingMethod, Sobol};
use egobox_moe::{DesignSpace, HierarchicalSampling, MixtureGpSurrogate, MoeError};
use log::info;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Zip, concatenate};
use ndarray_rand::RandomExt;
use ndarray_rand::rand::{Rng, SeedableRng};
use ndarray_rand::rand_distr::StandardNormal;
use rand_xoshiro::Xoshiro256Plus;
use std::cmp::Ordering;

/// Ratio of local candidates (around the best point) to global candidates
const LOCAL_CANDIDATES_RATIO: f64 = 0.2;
/// Standard deviation of local candidates perturbations, relative to the domain ranges
const LOCAL_CANDIDATES_STD: f64 = 0.05;

/// Candidate points: `n_global` LHS points of the domain `xlimits` and `n_global * 0.2`
/// gaussian perturbations of the `centers` points, taken in turn (standard deviation 5% of the
/// ranges, clipped to the domain), for the set to be dense around the current best point(s).
/// With a hierarchical `design_space`, the global points are spread over its valid
/// configurations (see [`HierarchicalSampling`]).
pub(crate) fn candidate_set(
    xlimits: &Array2<f64>,
    centers: ArrayView2<f64>,
    n_global: usize,
    rng: &mut Xoshiro256Plus,
    design_space: Option<&DesignSpace>,
) -> Array2<f64> {
    let sub_rng = Xoshiro256Plus::seed_from_u64(rng.r#gen());
    let lhs = Lhs::new(xlimits).kind(LhsKind::Classic).with_rng(sub_rng);
    let global = match design_space {
        Some(ds) => HierarchicalSampling::new(lhs, ds.clone())
            .with_rng(Xoshiro256Plus::seed_from_u64(rng.r#gen()))
            .sample(n_global.max(1)),
        None => lhs.sample(n_global.max(1)),
    };
    let n_local = ((n_global as f64) * LOCAL_CANDIDATES_RATIO).ceil() as usize;
    let mut local = Array2::zeros((n_local, xlimits.nrows()));
    for (j, mut col) in local.columns_mut().into_iter().enumerate() {
        let (lower, upper) = (xlimits[[j, 0]], xlimits[[j, 1]]);
        let std = LOCAL_CANDIDATES_STD * (upper - lower);
        let center = |i: usize| centers[[i % centers.nrows(), j]];
        if std > 0. {
            // `center + std * z`, as a normal distribution of mean `center` draws it
            let z: Array1<f64> = Array1::random_using(n_local, StandardNormal, rng);
            for (i, (v, zi)) in col.iter_mut().zip(z.iter()).enumerate() {
                *v = (center(i) + std * zi).clamp(lower, upper);
            }
        } else {
            for (i, v) in col.iter_mut().enumerate() {
                *v = center(i);
            }
        }
    }
    concatenate![Axis(0), global, local]
}

/// Initial side length of the trust region of TS candidates, relative to the domain ranges
pub(crate) const TS_REGION_INIT_LENGTH: f64 = 0.8;
/// Maximal side length of the trust region
const TS_REGION_MAX_LENGTH: f64 = 1.6;
/// Side length below which the trust region is restarted: `0.5^7`
const TS_REGION_MIN_LENGTH: f64 = 0.0078125;
/// Number of successive improvements doubling the trust region
const TS_REGION_SUCCESSES: usize = 3;
/// Relative improvement of the best value counted as a success
const TS_REGION_IMPROVEMENT: f64 = 1e-3;
/// Average number of components of the best point replaced in a trust region candidate
const TS_REGION_PERTURBED: f64 = 20.;

/// Merit of a point of outputs `y` (objectives then constraints) and function constraints
/// values `c`: `(0, objective)` when feasible, `(1, total constraint violation)` otherwise,
/// lower being better (lexicographic order)
pub(crate) fn merit(
    y: ArrayView1<f64>,
    c: ArrayView1<f64>,
    n_obj: usize,
    cstr_tol: &Array1<f64>,
) -> (u8, f64) {
    let y_c = concatenate![Axis(0), y, c];
    let violation = cstr_sum_at(&y_c, n_obj, cstr_tol);
    if violation == 0. {
        (0, y_c[0])
    } else {
        (1, violation)
    }
}

/// Whether merit `new` improves on `old` by more than [`TS_REGION_IMPROVEMENT`] of its value
fn improves(new: (u8, f64), old: (u8, f64)) -> bool {
    new.0 < old.0 || (new.0 == old.0 && new.1 < old.1 - TS_REGION_IMPROVEMENT * old.1.abs())
}

/// Whether merit `new` is lower than `old`
pub(crate) fn lower(new: (u8, f64), old: (u8, f64)) -> bool {
    new.0 < old.0 || (new.0 == old.0 && new.1 < old.1)
}

/// Updates the trust region given the merit of the current best point, for `nx` variables and
/// a batch of `batch` points per iteration (TuRBO rules, see
/// [`crate::criteria::ThompsonSampling::trust_regions`])
pub(crate) fn update_region(region: &mut TsRegionState, best: (u8, f64), nx: usize, batch: usize) {
    let Some(previous) = region.best else {
        region.best = Some(best);
        return;
    };
    if improves(best, previous) {
        region.successes += 1;
        region.failures = 0;
    } else {
        region.successes = 0;
        region.failures += 1;
    }
    if lower(best, previous) {
        region.best = Some(best);
    }
    let max_failures = nx.max(4).div_ceil(batch.max(1));
    if region.successes == TS_REGION_SUCCESSES {
        region.successes = 0;
        let length = (2. * region.length).min(TS_REGION_MAX_LENGTH);
        info!(
            "TS trust region: {TS_REGION_SUCCESSES} successes, length {} -> {length}",
            region.length
        );
        region.length = length;
    } else if region.failures == max_failures {
        region.failures = 0;
        info!(
            "TS trust region: {max_failures} failures, length {} -> {}",
            region.length,
            region.length / 2.
        );
        region.length /= 2.;
    }
    if region.length < TS_REGION_MIN_LENGTH {
        region.restarts += 1;
        info!(
            "TS trust region: length below {TS_REGION_MIN_LENGTH}, restart {} at length {TS_REGION_INIT_LENGTH}",
            region.restarts
        );
        region.length = TS_REGION_INIT_LENGTH;
    }
}

/// Merits (see [`merit`]) of the evaluated points of outputs `y` and function constraints
/// values `c`
pub(crate) fn merits(
    y: &ArrayView2<f64>,
    c: &ArrayView2<f64>,
    n_obj: usize,
    cstr_tol: &Array1<f64>,
) -> Vec<(u8, f64)> {
    y.rows()
        .into_iter()
        .zip(c.rows())
        .map(|(yi, ci)| merit(yi, ci, n_obj, cstr_tol))
        .collect()
}

/// Total order of merits, lower being better
fn merit_order(a: &(u8, f64), b: &(u8, f64)) -> Ordering {
    a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// Coordinates of points `x` in the unit cube of the domain `xlimits`
pub(crate) fn unit_coordinates(xlimits: &Array2<f64>, x: &ArrayView2<f64>) -> Array2<f64> {
    let lower = xlimits.column(0);
    let range = &xlimits.column(1) - &lower;
    let mut units = x.to_owned();
    for mut row in units.rows_mut() {
        Zip::from(&mut row)
            .and(&lower)
            .and(&range)
            .for_each(|v, lo, r| *v = if *r > 0. { (*v - lo) / r } else { 0. });
    }
    units
}

/// Distance of point `u` to the centre `c` of a region of side `length` (unit cube
/// coordinates, max norm) relative to the half side: at most 1 within the unstretched region
fn region_distance(u: ArrayView1<f64>, c: ArrayView1<f64>, length: f64) -> f64 {
    let d = u
        .iter()
        .zip(c)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    d / (length / 2.)
}

/// Centre of a new trust region among the evaluated points (unit cube coordinates `units`):
/// the point of lowest merit outside the `others` regions, else the point of lowest merit
/// which is not their centre, else the point of lowest merit
fn new_center(units: &Array2<f64>, merits: &[(u8, f64)], others: &[&TsRegionState]) -> usize {
    let mut order: Vec<usize> = (0..merits.len()).collect();
    // stable: ties keep the first evaluated point
    order.sort_by(|&i, &j| merit_order(&merits[i], &merits[j]));
    let outside = |i: usize| {
        others
            .iter()
            .all(|r| region_distance(units.row(i), units.row(r.center), r.length) > 1.)
    };
    let not_center = |i: usize| others.iter().all(|r| r.center != i);
    order
        .iter()
        .copied()
        .find(|&i| outside(i))
        .or_else(|| order.iter().copied().find(|&i| not_center(i)))
        .unwrap_or(order[0])
}

/// Updates `n_regions` trust regions given the evaluated points (unit cube coordinates
/// `units`) and their `merits`, for a batch of `batch` points per iteration
/// (see [`crate::criteria::ThompsonSampling::trust_regions`]). Each point evaluated since the
/// last update belongs to the nearest region (see [`region_distance`]), whose best point (its
/// centre) and length are updated if it has new points (see [`update_region`]). A restarted
/// region moves to the best point outside the other regions. Missing regions are created
/// (first iteration, or hot start with more regions) at the best points outside the other
/// regions, extra ones are dropped.
pub(crate) fn update_regions(
    regions: &mut Vec<TsRegionState>,
    n_regions: usize,
    units: &Array2<f64>,
    merits: &[(u8, f64)],
    batch: usize,
) {
    let (n, nx) = units.dim();
    regions.truncate(n_regions);
    if n == 0 {
        return;
    }
    let start = regions.iter().map(|r| r.evaluated).min().unwrap_or(n);
    let mut new_points: Vec<Vec<usize>> = vec![vec![]; regions.len()];
    for i in start..n {
        let distances = regions
            .iter()
            .enumerate()
            .filter(|(_, r)| r.evaluated <= i && r.center < n)
            .map(|(k, r)| {
                (
                    k,
                    region_distance(units.row(i), units.row(r.center), r.length),
                )
            });
        if let Some(k) = first_argmin(distances) {
            new_points[k].push(i);
        }
    }
    let mut restarted = vec![];
    for (k, (region, points)) in regions.iter_mut().zip(&new_points).enumerate() {
        region.evaluated = n;
        let Some(&i) = points
            .iter()
            .min_by(|&&a, &&b| merit_order(&merits[a], &merits[b]))
        else {
            continue;
        };
        let previous = region.best.unwrap_or(merits[region.center]);
        let best = if lower(merits[i], previous) {
            region.center = i;
            merits[i]
        } else {
            previous
        };
        let restarts = region.restarts;
        update_region(region, best, nx, batch);
        if region.restarts > restarts {
            restarted.push(k);
        }
    }
    for k in restarted {
        let others: Vec<&TsRegionState> = regions
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != k)
            .map(|(_, r)| r)
            .collect();
        let center = new_center(units, merits, &others);
        info!("TS trust region {k}: restarted at x[{center}]");
        regions[k].center = center;
        regions[k].best = Some(merits[center]);
    }
    while regions.len() < n_regions {
        let others: Vec<&TsRegionState> = regions.iter().collect();
        let center = new_center(units, merits, &others);
        info!("TS trust region {}: created at x[{center}]", regions.len());
        regions.push(TsRegionState {
            best: Some(merits[center]),
            center,
            evaluated: n,
            ..TsRegionState::default()
        });
    }
}

/// `n` candidate points in the trust region of side `length` (relative to the ranges of the
/// domain `xlimits`) centred on `xbest`: each candidate is `xbest` with a random subset of its
/// components, `min(20, nx)` on average and at least one, replaced by the components of a point
/// of a scrambled Sobol' sequence over the region. The region is stretched along each variable
/// by the inverse of `theta` (normalized to a geometric mean of 1) when given with one value
/// per variable, and clipped to the domain.
pub(crate) fn trust_region_candidates(
    xlimits: &Array2<f64>,
    xbest: ArrayView1<f64>,
    length: f64,
    theta: Option<&Array1<f64>>,
    n: usize,
    rng: &mut Xoshiro256Plus,
) -> Array2<f64> {
    let nx = xlimits.nrows();
    let lower = xlimits.column(0);
    let range = &xlimits.column(1) - &lower;
    // best point in unit cube coordinates
    let center = Zip::from(&xbest)
        .and(&lower)
        .and(&range)
        .map_collect(|x, lo, r| if *r > 0. { (x - lo) / r } else { 0. });
    let weights = match theta {
        Some(theta) if theta.len() == nx && theta.iter().all(|t| t.is_finite() && *t > 0.) => {
            let inverse = theta.mapv(|t| 1. / t);
            let geomean = inverse.mapv(f64::ln).mean().unwrap().exp();
            inverse / geomean
        }
        _ => Array1::ones(nx),
    };
    let mut region = Array2::zeros((nx, 2));
    Zip::from(region.rows_mut())
        .and(&center)
        .and(&weights)
        .for_each(|mut bounds, c, w| {
            bounds[0] = (c - w * length / 2.).max(0.);
            bounds[1] = (c + w * length / 2.).min(1.);
        });
    let n = n.max(1);
    let perturbations = Sobol::new(&region)
        .with_rng(Xoshiro256Plus::seed_from_u64(rng.r#gen()))
        .sample(n);
    let probability = (TS_REGION_PERTURBED / nx as f64).min(1.);
    let mut candidates = center.broadcast((n, nx)).unwrap().to_owned();
    for (mut candidate, perturbation) in candidates.rows_mut().into_iter().zip(perturbations.rows())
    {
        let mut perturbed = false;
        for j in 0..nx {
            if probability >= 1. || rng.r#gen::<f64>() < probability {
                candidate[j] = perturbation[j];
                perturbed = true;
            }
        }
        if !perturbed {
            let j = rng.gen_range(0..nx);
            candidate[j] = perturbation[j];
        }
    }
    candidates * &range + lower
}

/// Joint posterior distribution of a surrogate on fixed points, ready to be sampled
pub(crate) struct JointSampler {
    mean: Array1<f64>,
    /// Lower Cholesky factor of the posterior covariance
    factor: Array2<f64>,
}

impl JointSampler {
    /// Posterior mean and covariance of `model` at `x` points
    pub(crate) fn new(model: &dyn MixtureGpSurrogate, x: &Array2<f64>) -> Result<Self, MoeError> {
        let mean = model.predict(&x.view())?;
        let cov = model.predict_covariance(&x.view())?;
        Ok(JointSampler {
            mean,
            factor: cholesky_psd(&cov),
        })
    }

    /// A joint posterior sample at the points, drawn from `rng`
    pub(crate) fn sample(&self, rng: &mut Xoshiro256Plus) -> Array1<f64> {
        let z = Array1::random_using(self.mean.len(), StandardNormal, rng);
        &self.mean + &self.factor.dot(&z)
    }
}

/// Constraint sampler: a joint posterior sampler, or an affine transform of the sample of a
/// previous constraint (second constraint of an expanded `Eq` or `Btw` specification)
pub(crate) enum CstrSampler {
    Joint(JointSampler),
    Affine {
        /// Index of the source constraint, before this one
        source: usize,
        scale: f64,
        offset: f64,
    },
}

/// Joint samples of the constraints: affine constraints get the transformed sample of their
/// source constraint, without drawing from `rng`
pub(crate) fn sample_constraints(
    samplers: &[CstrSampler],
    rng: &mut Xoshiro256Plus,
) -> Vec<Array1<f64>> {
    let mut g: Vec<Array1<f64>> = Vec::with_capacity(samplers.len());
    for sampler in samplers {
        let gk = match sampler {
            CstrSampler::Joint(joint) => joint.sample(rng),
            CstrSampler::Affine {
                source,
                scale,
                offset,
            } => g[*source].mapv(|v| scale * v + offset),
        };
        g.push(gk);
    }
    g
}

/// `scale` when it is positive and finite, 1 otherwise
fn usable_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0. {
        scale
    } else {
        1.
    }
}

/// Constraint scales for the sampled violations: the largest magnitude of the mean prediction
/// of each constraint model at the candidate points `x` (see [`compute_cstr_scales`]),
/// 1 when it is null or not finite
pub(crate) fn violation_scales(
    cstr_models: &[Box<dyn MixtureGpSurrogate>],
    x: &Array2<f64>,
) -> Vec<f64> {
    compute_cstr_scales(&x.view(), cstr_models)
        .iter()
        .map(|&s| usable_scale(s))
        .collect()
}

/// Scales of the function constraints values `c` (one column per constraint) for their
/// violations: the largest magnitude of each column, 1 when it is null or not finite
pub(crate) fn value_scales(c: &Array2<f64>) -> Vec<f64> {
    c.columns()
        .into_iter()
        .map(|col| {
            usable_scale(
                col.iter()
                    .filter(|v| v.is_finite())
                    .fold(0., |m: f64, v| m.max(v.abs())),
            )
        })
        .collect()
}

/// Index of the point selected among the `available` ones from an objective sample `f` and
/// constraint samples `g` (`g_k <= tols[k]` is feasible), Scalable Constrained Bayesian
/// Optimization (SCBO) rule: the minimizer of `f` among the points feasible for all sampled
/// constraints, or the minimizer of the total sampled violation when no point is feasible,
/// the violation of each constraint being divided by its scale `scales[k]`
/// (see [`violation_scales`]). `None` when no point is available.
pub(crate) fn sampled_argmin(
    f: &Array1<f64>,
    g: &[Array1<f64>],
    tols: &[f64],
    scales: &[f64],
    available: &[bool],
) -> Option<usize> {
    let violation = |i: usize| sampled_violation(g, tols, scales, i);
    let candidates = || (0..f.len()).filter(|&i| available[i]);
    first_argmin(
        candidates()
            .filter(|&i| violation(i) == 0.)
            .map(|i| (i, f[i])),
    )
    .or_else(|| first_argmin(candidates().map(|i| (i, violation(i)))))
}

/// Total violation of the constraint samples `g` at point `i`, each constraint violation
/// being divided by its scale (see [`sampled_argmin`])
pub(crate) fn sampled_violation(g: &[Array1<f64>], tols: &[f64], scales: &[f64], i: usize) -> f64 {
    g.iter()
        .zip(tols)
        .zip(scales)
        .map(|((gk, tol), scale)| (gk[i] - tol).max(0.) / scale)
        .sum()
}

/// The point selected by [`sampled_argmin`] and its sampled merit: `(0, f)` when feasible
/// for the constraint samples, `(1, total scaled violation)` otherwise, to compare the
/// selections of samples drawn on several candidate sets (lower is better, see [`lower`])
pub(crate) fn sampled_best(
    f: &Array1<f64>,
    g: &[Array1<f64>],
    tols: &[f64],
    scales: &[f64],
    available: &[bool],
) -> Option<(usize, (u8, f64))> {
    sampled_argmin(f, g, tols, scales, available).map(|k| {
        let violation = sampled_violation(g, tols, scales, k);
        (
            k,
            if violation == 0. {
                (0, f[k])
            } else {
                (1, violation)
            },
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use egobox_moe::GpMixture;
    use linfa::prelude::{Dataset, Fit};
    use ndarray::array;

    fn xsinx_model() -> GpMixture {
        let xt = array![[0.], [7.], [12.], [25.]];
        let yt = xt.mapv(|x: f64| (x - 3.5) * ((x - 3.5) / std::f64::consts::PI).sin());
        GpMixture::params()
            .fit(&Dataset::new(xt, yt.column(0).to_owned()))
            .expect("GP fitted")
    }

    #[test]
    fn test_joint_samples_moments() {
        let model = xsinx_model();
        let x = array![[2.], [3.], [18.]];
        let sampler = JointSampler::new(&model, &x).unwrap();
        let cov = <GpMixture as egobox_moe::GpSurrogateExt>::predict_covariance(&model, &x.view())
            .unwrap();
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let n = 20000;
        let mut samples = Array2::zeros((n, 3));
        for mut row in samples.rows_mut() {
            row.assign(&sampler.sample(&mut rng));
        }
        let mean = samples.mean_axis(Axis(0)).unwrap();
        let centered = &samples - &mean;
        let emp_cov = centered.t().dot(&centered) / (n as f64 - 1.);
        let scale = cov.diag().iter().fold(0., |m: f64, v| m.max(*v));
        assert_abs_diff_eq!(mean, sampler.mean, epsilon = 0.05 * scale.sqrt());
        assert_abs_diff_eq!(emp_cov, cov, epsilon = 0.05 * scale);
    }

    #[test]
    fn test_samples_are_reproducible() {
        let model = xsinx_model();
        let sampler = JointSampler::new(&model, &array![[2.], [18.]]).unwrap();
        let mut rng1 = Xoshiro256Plus::seed_from_u64(1);
        let mut rng2 = Xoshiro256Plus::seed_from_u64(1);
        assert_eq!(sampler.sample(&mut rng1), sampler.sample(&mut rng2));
    }

    #[test]
    fn test_sampled_argmin() {
        let f = array![3., 1., 2., 0.];
        let all = [true; 4];
        // no constraint
        assert_eq!(sampled_argmin(&f, &[], &[], &[], &all), Some(3));
        // best feasible point
        let g = [array![0., 0., 0., 1.]];
        assert_eq!(sampled_argmin(&f, &g, &[1e-4], &[1.], &all), Some(1));
        // no feasible point: least total violation
        let g = [array![2., 3., 0.5, 1.], array![0., 0., 1., 1.]];
        assert_eq!(sampled_argmin(&f, &g, &[0., 0.], &[1., 1.], &all), Some(2));
    }

    #[test]
    fn test_sampled_argmin_without_replacement() {
        let f = array![3., 1., 2., 0.];
        assert_eq!(
            sampled_argmin(&f, &[], &[], &[], &[true, true, true, false]),
            Some(1)
        );
        // the best feasible point among the available ones
        let g = [array![0., 1., 0., 0.]];
        assert_eq!(
            sampled_argmin(&f, &g, &[0.], &[1.], &[true, true, true, false]),
            Some(2)
        );
        assert_eq!(sampled_argmin(&f, &[], &[], &[], &[false; 4]), None);
    }

    #[test]
    fn test_sampled_argmin_scaled_violation() {
        let f = array![0., 1.];
        let all = [true; 2];
        // a constraint of order 1000 and a constraint of order 1, none feasible
        let g = [array![1000., 0.], array![0., 1.5]];
        let tols = [0., 0.];
        // raw violations 1000 vs 1.5: the large constraint dominates
        assert_eq!(sampled_argmin(&f, &g, &tols, &[1., 1.], &all), Some(1));
        // scaled violations 1 vs 1.5
        assert_eq!(sampled_argmin(&f, &g, &tols, &[1000., 1.], &all), Some(0));
        // feasibility does not depend on scales
        let g = [array![0., 1000.], array![0., 0.]];
        assert_eq!(sampled_argmin(&f, &g, &tols, &[1000., 1.], &all), Some(0));
    }

    #[test]
    fn test_sample_constraints_affine() {
        let model = xsinx_model();
        let x = array![[2.], [3.], [18.]];
        let samplers = vec![
            CstrSampler::Joint(JointSampler::new(&model, &x).unwrap()),
            // Eq: opposite of the source
            CstrSampler::Affine {
                source: 0,
                scale: -1.,
                offset: 0.,
            },
            // Btw(lo, hi): opposite of the source plus lo - hi
            CstrSampler::Affine {
                source: 0,
                scale: -1.,
                offset: -2.,
            },
        ];
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let g = sample_constraints(&samplers, &mut rng);
        assert_eq!(g[1], g[0].mapv(|v| -v));
        assert_eq!(g[2], g[0].mapv(|v| -v - 2.));
        // affine constraints do not draw from the generator
        let mut rng_joint = Xoshiro256Plus::seed_from_u64(42);
        let g0 = sample_constraints(&samplers[..1], &mut rng_joint);
        assert_eq!(g0[0], g[0]);
        assert_eq!(rng, rng_joint);
    }

    #[test]
    fn test_value_scales() {
        let c = array![[1., 0., f64::INFINITY], [-3., 0., 2.]];
        assert_eq!(value_scales(&c), vec![3., 1., 2.]);
    }

    #[test]
    fn test_candidate_set() {
        let xlimits = array![[0., 25.], [-1., 1.]];
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let xc = candidate_set(&xlimits, array![[24.9, 0.]].view(), 50, &mut rng, None);
        assert_eq!(xc.nrows(), 60);
        for row in xc.rows() {
            for (v, lim) in row.iter().zip(xlimits.rows()) {
                assert!(*v >= lim[0] && *v <= lim[1]);
            }
        }
        // local points around the best point
        let local = xc.slice(ndarray::s![50.., ..]);
        assert!(
            local
                .column(0)
                .iter()
                .all(|v| (v - 24.9).abs() < 25. * 0.05 * 6.)
        );
    }

    #[test]
    fn test_trust_region_candidates_low_dim() {
        // all components perturbed below 20 variables: points of the clipped region
        let xlimits = array![[0., 25.], [-1., 1.]];
        let xbest = array![24., 0.];
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let xc = trust_region_candidates(&xlimits, xbest.view(), 0.4, None, 64, &mut rng);
        assert_eq!(xc.dim(), (64, 2));
        for row in xc.rows() {
            // [24 - 0.2 * 25, 25] x [-0.4, 0.4]
            assert!(row[0] >= 19. && row[0] <= 25.);
            assert!(row[1] >= -0.4 && row[1] <= 0.4);
        }
        // one Sobol' point per interval of the clipped first component
        let mut first: Vec<f64> = xc.column(0).to_vec();
        first.sort_by(f64::total_cmp);
        assert!(first[0] < 19.2 && first[63] > 24.8);
    }

    #[test]
    fn test_trust_region_candidates_high_dim() {
        let nx = 100;
        let mut xlimits = Array2::zeros((nx, 2));
        xlimits.column_mut(1).fill(2.);
        let xbest = Array1::from_elem(nx, 1.);
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let n = 1000;
        let xc = trust_region_candidates(&xlimits, xbest.view(), 0.2, None, n, &mut rng);
        let perturbed: Vec<usize> = xc
            .rows()
            .into_iter()
            .map(|row| row.iter().filter(|&&v| v != 1.).count())
            .collect();
        // at least one component, 20 on average
        assert!(perturbed.iter().all(|&k| k >= 1));
        let mean = perturbed.iter().sum::<usize>() as f64 / n as f64;
        assert_abs_diff_eq!(mean, 20., epsilon = 1.);
        // within the region of side 0.2 * range
        assert!(xc.iter().all(|&v| (v - 1.).abs() <= 0.2 + 1e-12));
    }

    #[test]
    fn test_trust_region_candidates_lengthscales() {
        // the region is stretched along the variable of small theta (large lengthscale)
        let xlimits = array![[0., 1.], [0., 1.]];
        let theta = array![0.25, 4.];
        let mut rng = Xoshiro256Plus::seed_from_u64(0);
        let xc = trust_region_candidates(
            &xlimits,
            array![0.5, 0.5].view(),
            0.2,
            Some(&theta),
            64,
            &mut rng,
        );
        // weights 4 and 1/4: half sides 0.4 and 0.025
        let spread = |j: usize| {
            let col = xc.column(j);
            col.fold(f64::NEG_INFINITY, |m, &v| m.max(v))
                - col.fold(f64::INFINITY, |m, &v| m.min(v))
        };
        assert!(spread(0) > 0.7 && spread(0) <= 0.8 + 1e-12);
        assert!(spread(1) > 0.04 && spread(1) <= 0.05 + 1e-12);
    }

    #[test]
    fn test_update_region() {
        let mut region = TsRegionState::default();
        let (nx, batch) = (10, 2);
        // first update: only the best merit is recorded
        update_region(&mut region, (1, 5.), nx, batch);
        assert_eq!(region.best, Some((1, 5.)));
        assert_eq!((region.successes, region.failures), (0, 0));
        // a first feasible point is a success, whatever its value
        update_region(&mut region, (0, 100.), nx, batch);
        assert_eq!(region.successes, 1);
        // improvements below 0.1% are failures, but the best merit is updated
        update_region(&mut region, (0, 99.99), nx, batch);
        assert_eq!((region.successes, region.failures), (0, 1));
        assert_eq!(region.best, Some((0, 99.99)));
        // 3 successive successes double the length
        for y in [90., 80., 70.] {
            update_region(&mut region, (0, y), nx, batch);
        }
        assert_eq!(region.length, 1.6);
        assert_eq!(region.successes, 0);
        // ceil(max(4, 10) / 2) = 5 successive failures halve it
        for _ in 0..4 {
            update_region(&mut region, (0, 70.), nx, batch);
        }
        assert_eq!(region.length, 1.6);
        update_region(&mut region, (0, 70.), nx, batch);
        assert_eq!(region.length, 0.8);
        // shrinking below 0.5^7 restarts the region
        for _ in 0..(7 * 5) {
            update_region(&mut region, (0, 70.), nx, batch);
        }
        assert_eq!(region.restarts, 1);
        assert_eq!(region.length, TS_REGION_INIT_LENGTH);
    }

    #[test]
    fn test_update_regions() {
        // 1D unit cube, merits: x[0] best, x[1] next to it, x[2] far away, x[3] infeasible
        let units = array![[0.5], [0.55], [0.0], [1.0]];
        let merits = [(0, 1.), (0, 2.), (0, 3.), (1, 0.1)];
        let mut regions = vec![];
        update_regions(&mut regions, 2, &units, &merits, 1);
        // the second region starts at the best point outside the first one (x[1] is within)
        assert_eq!(regions.len(), 2);
        assert_eq!((regions[0].center, regions[1].center), (0, 2));
        assert_eq!(regions[1].best, Some((0, 3.)));
        assert!(regions.iter().all(|r| r.evaluated == 4));

        // new points belong to the nearest region: x[4] improves region 1, x[5] fails region 0
        let units = array![[0.5], [0.55], [0.0], [1.0], [0.05], [0.45]];
        let merits = [(0, 1.), (0, 2.), (0, 3.), (1, 0.1), (0, 2.5), (0, 1.5)];
        update_regions(&mut regions, 2, &units, &merits, 1);
        assert_eq!((regions[0].center, regions[0].failures), (0, 1));
        assert_eq!((regions[1].center, regions[1].successes), (4, 1));
        assert_eq!(regions[1].best, Some((0, 2.5)));

        // without new points, a region is unchanged; a third region is created on demand
        update_regions(&mut regions, 3, &units, &merits, 1);
        assert_eq!((regions[0].failures, regions[1].successes), (1, 1));
        assert_eq!(regions[2].center, 3);
        // and dropped
        update_regions(&mut regions, 1, &units, &merits, 1);
        assert_eq!(regions.len(), 1);
    }

    #[test]
    fn test_update_regions_restart() {
        // a region shrinking below 0.5^7 moves to the best point outside the other regions
        let units = array![[0.5], [0.0], [1.0]];
        let merits = [(0, 1.), (0, 2.), (0, 3.)];
        let mut regions = vec![];
        update_regions(&mut regions, 2, &units, &merits, 1);
        assert_eq!((regions[0].center, regions[1].center), (0, 1));
        regions[1].length = 0.01;
        regions[1].failures = 3;
        // a point near region 1, failing: ceil(max(4, 1) / 1) = 4 failures halve its length
        let units = array![[0.5], [0.0], [1.0], [0.001]];
        let merits = [(0, 1.), (0, 2.), (0, 3.), (0, 4.)];
        update_regions(&mut regions, 2, &units, &merits, 1);
        assert_eq!(regions[1].restarts, 1);
        assert_eq!(regions[1].length, TS_REGION_INIT_LENGTH);
        // x[1] and x[3] are outside region 0, x[1] being the better one
        assert_eq!(regions[1].center, 1);
        assert_eq!(regions[1].best, Some((0, 2.)));
    }

    #[test]
    fn test_new_center_fallbacks() {
        // all points within the other region: the best one which is not its centre
        let units = array![[0.5], [0.6], [0.4]];
        let merits = [(0, 1.), (0, 3.), (0, 2.)];
        let region = TsRegionState {
            center: 0,
            ..TsRegionState::default()
        };
        assert_eq!(new_center(&units, &merits, &[&region]), 2);
        // a single point: itself
        let units = array![[0.5]];
        assert_eq!(new_center(&units, &[(0, 1.)], &[&region]), 0);
    }

    #[test]
    fn test_sampled_best() {
        let f = array![3., 1., 2.];
        let tols = [0.];
        let scales = [2.];
        // feasible: objective sample
        let g = [array![0., 1., -1.]];
        assert_eq!(
            sampled_best(&f, &g, &tols, &scales, &[true; 3]),
            Some((2, (0, 2.)))
        );
        // none feasible: scaled violation
        let g = [array![4., 1., 2.]];
        assert_eq!(
            sampled_best(&f, &g, &tols, &scales, &[true; 3]),
            Some((1, (1, 0.5)))
        );
        assert_eq!(sampled_best(&f, &g, &tols, &scales, &[false; 3]), None);
        // feasible beats infeasible, whatever the values
        assert!(lower((0, 100.), (1, 0.)));
    }

    #[test]
    fn test_merit() {
        let tol = array![0.1, 0.1];
        // feasible within tolerance: objective
        assert_eq!(
            merit(array![3., 0.05].view(), array![0.].view(), 1, &tol),
            (0, 3.)
        );
        // infeasible: total violation beyond tolerances
        let (rank, violation) = merit(array![3., 0.6].view(), array![0.3].view(), 1, &tol);
        assert_eq!(rank, 1);
        assert_abs_diff_eq!(violation, 0.7, epsilon = 1e-12);
    }
}
