use crate::criteria::{InfillCriterion, PosteriorMean};
use egobox_moe::MixtureGpSurrogate;
use ndarray::Array1;

use serde::{Deserialize, Serialize};

/// Maximum default number of global candidate points
const MAX_DEFAULT_GLOBAL_CANDIDATES: usize = 1000;
/// Default number of global candidate points per input dimension
const DEFAULT_GLOBAL_CANDIDATES_PER_DIM: usize = 100;

/// Thompson Sampling (TS) infill strategy, exact on a discrete candidate set.
///
/// At each iteration, `Egor` draws joint samples of the objective surrogate posterior on
/// a candidate set (points of a trust region around the best point by default, see
/// [`ThompsonSampling::trust_regions`], or a LHS of the domain completed with points around the
/// current best point, see [`ThompsonSampling::candidates`]), the minimizer of each sample
/// being a candidate point. The posterior covariance of the candidate set is factorized once per iteration,
/// samples are drawn from the optimizer random generator, so that runs are reproducible given
/// a seed and consistent with hot start. Several samples are drawn per iteration
/// (see [`ThompsonSampling::draws`]) without replacement: each sample minimizer is taken among
/// the candidates not selected by a previous sample and not duplicating an evaluated point,
/// so that a batch is full even when the posterior is concentrated. The points to evaluate
/// (as many as the batch size, see [`ThompsonSampling::batch`]) are selected from these
/// minimizers in draw order.
///
/// Constraint surrogates are sampled as well (Scalable Constrained Bayesian Optimization rule):
/// the candidate minimizes the objective sample among the points feasible for the constraint
/// samples, or minimizes the total sampled violation when none is feasible, each constraint
/// violation being divided by the largest magnitude of its mean prediction on the candidate set.
/// The second constraint of an expanded `Eq` or `Btw` specification is the affine transform of
/// the sample of the first one. Points violating function constraints are removed from the
/// candidate set, unless none satisfies them: the least violation is then selected.
/// With discrete variables, candidates are projected on discrete values so that samples
/// select distinct discrete points.
///
/// TS follows the GP posterior belief: with few points, a GP confident that unexplored
/// regions are high keeps sampling the current basin where EI would explore, hence an
/// initial DOE spread over the domain is recommended.
///
/// Requires single-cluster surrogates (joint posterior of one GP). Unlike the other criteria,
/// no infill criterion optimization is run: this criterion value is the opposite of the
/// posterior mean, only used by the scaling computations common to all criteria.
///
/// [`crate::InfillStrategy::TS`] uses the default settings, other ones are given with
/// [`crate::EgorConfig::infill_criterion`]:
///
/// ```no_run
/// # use egobox_ego::{EgorConfig, criteria::ThompsonSampling};
/// let config = EgorConfig::default()
///     .infill_criterion(Box::new(
///         ThompsonSampling::default().batch(4).draws(20).candidates(500),
///     ));
/// ```
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ThompsonSampling {
    batch: Option<usize>,
    draws: Option<usize>,
    candidates: Option<usize>,
    #[serde(default)]
    trust_regions: Option<usize>,
}

/// Thompson Sampling infill strategy with default settings
pub const TS: ThompsonSampling = ThompsonSampling {
    batch: None,
    draws: None,
    candidates: None,
    trust_regions: None,
};

/// Default minimum number of Thompson samples per iteration
const DEFAULT_MIN_DRAWS: usize = 10;
/// Default number of Thompson samples per point of the batch
const DEFAULT_DRAWS_PER_POINT: usize = 4;

impl ThompsonSampling {
    /// Sets the number of points evaluated per iteration (default 1), selected from the
    /// minimizers of the posterior samples (see [`ThompsonSampling::draws`]). Thompson Sampling
    /// handles its batches itself: the qEI configuration ([`crate::EgorConfig::configure_qei`])
    /// is not used, a qEI batch larger than 1 being refused with Thompson Sampling.
    pub fn batch(mut self, q: usize) -> Self {
        self.batch = Some(q);
        self
    }

    /// Sets the number of posterior samples drawn per iteration, at least the batch size
    /// (see [`ThompsonSampling::batch`]), `max(10, 4 * batch)` by default. The minimizer of each
    /// sample, among the candidates not selected by a previous sample, is a candidate point,
    /// then the points to evaluate (as many as the batch size) are selected from these
    /// candidates in draw order:
    /// one per cluster of candidates first, then the next ones. The first sample is always
    /// selected, the extra samples diversify batches. Samples are cheap: the posterior
    /// covariance is factorized once per iteration.
    pub fn draws(mut self, n: usize) -> Self {
        self.draws = Some(n);
        self
    }

    /// Sets the number of candidate points the samples are drawn on, `min(100 * nx, 1000)` by
    /// default: the points of each trust region (see [`ThompsonSampling::trust_regions`]), or a
    /// LHS of the domain completed with 20% of points around the current best point. The posterior covariance of these points is computed
    /// and factorized at each iteration (cubic cost).
    pub fn candidates(mut self, n: usize) -> Self {
        self.candidates = Some(n);
        self
    }

    /// Sets the number of trust regions the candidates are drawn in, as TuRBO and SCBO do
    /// (Eriksson et al., 2019; Eriksson and Poloczek, 2021). By default one region with continuous
    /// variables and a single objective, global candidates (0 regions) otherwise: discrete
    /// variables (a region holds few discrete points, a batch may not be filled in low
    /// dimension), hierarchical design space or several objectives (not supported). One region
    /// follows the best point: it is better than global candidates, which get too sparse with
    /// the dimension, on low dimensional problems as well.
    /// Several regions (TuRBO-m) follow distinct points, so that a region stuck in a basin
    /// does not hold the whole search, at the cost of fewer points per region (best with large
    /// batches, see [`ThompsonSampling::batch`]). 0 sets global candidates.
    ///
    /// A region is a box centred on its best point, of side `length` (relative to the domain
    /// ranges, 0.8 initially) along each variable, stretched along the variables the objective
    /// surrogate varies least with (inverse of its `theta`, normalized to a geometric mean of 1)
    /// when it has one `theta` per variable, and clipped to the domain. Each candidate is the best
    /// point with a random subset of its components, `min(20, nx)` on average and at least one,
    /// replaced by the components of a point of a scrambled Sobol' sequence over the region.
    /// Each region has its own candidates (see [`ThompsonSampling::candidates`]), its posterior
    /// samples being drawn independently of the other regions; each sample selects the best
    /// candidate over all regions, so that regions get points as their samples win.
    ///
    /// Points are ranked by merit: feasible points by objective value, before infeasible ones
    /// by total constraint violation. Regions start at the best points, each one outside the
    /// boxes of the previous ones. Each evaluated point belongs to the nearest region (distance
    /// to its centre relative to its side). After `ceil(max(4, nx) / batch)` successive
    /// iterations where its points do not improve its best point (by more than 0.1% of its
    /// value, a first feasible point being an improvement), a region length is halved, after
    /// 3 successive improvements it is doubled, up to 1.6; iterations without points in the
    /// region do not count. Below `0.5^7`, the region is restarted at its initial length around
    /// the best point outside the other regions, the evaluated points being kept. Regions are
    /// saved in the optimizer state, hence resumed by hot start. With the ask-and-tell interface
    /// ([`crate::EgorServiceApi::suggest`]), which keeps no state, regions are the initial ones.
    ///
    /// The cost of an iteration is proportional to the number of regions (posterior covariance
    /// of the candidates of each region). Not supported with a hierarchical design space nor
    /// with several objectives (ParEGO).
    pub fn trust_regions(mut self, n: usize) -> Self {
        self.trust_regions = Some(n);
        self
    }

    /// Number of trust regions of candidates when set (see [`ThompsonSampling::trust_regions`])
    pub(crate) fn trust_regions_setting(&self) -> Option<usize> {
        self.trust_regions
    }

    /// Number of points evaluated per iteration
    pub(crate) fn batch_size(&self) -> usize {
        self.batch.unwrap_or(1).max(1)
    }

    /// Number of samples drawn per iteration
    pub(crate) fn n_draws(&self) -> usize {
        self.draws
            .unwrap_or((DEFAULT_DRAWS_PER_POINT * self.batch_size()).max(DEFAULT_MIN_DRAWS))
    }

    /// Number of global candidate points for `nx` input dimensions
    pub(crate) fn n_candidates(&self, nx: usize) -> usize {
        self.candidates
            .unwrap_or((DEFAULT_GLOBAL_CANDIDATES_PER_DIM * nx).min(MAX_DEFAULT_GLOBAL_CANDIDATES))
    }
}

#[typetag::serde]
impl InfillCriterion for ThompsonSampling {
    fn name(&self) -> &'static str {
        "TS"
    }

    fn thompson_sampling(&self) -> Option<&ThompsonSampling> {
        Some(self)
    }

    /// Opposite of the posterior mean
    fn value(
        &self,
        x: &[f64],
        obj_model: &dyn MixtureGpSurrogate,
        fmin: f64,
        viability_model: Option<&dyn MixtureGpSurrogate>,
        alpha: Option<f64>,
        sigma_weight: Option<f64>,
        scale: Option<f64>,
    ) -> f64 {
        PosteriorMean.value(
            x,
            obj_model,
            fmin,
            viability_model,
            alpha,
            sigma_weight,
            scale,
        )
    }

    /// Derivatives wrt x components of the opposite of the posterior mean
    fn grad(
        &self,
        x: &[f64],
        obj_model: &dyn MixtureGpSurrogate,
        fmin: f64,
        viability_model: Option<&dyn MixtureGpSurrogate>,
        alpha: Option<f64>,
        sigma_weight: Option<f64>,
        scale: Option<f64>,
    ) -> Array1<f64> {
        PosteriorMean.grad(
            x,
            obj_model,
            fmin,
            viability_model,
            alpha,
            sigma_weight,
            scale,
        )
    }
}
