//! Multi-objective optimization configuration

use serde::{Deserialize, Serialize};

/// Strategy used to optimize several objectives
///
/// When not set with [`MooConfig::strategy`], the strategy depends on the number of objectives:
/// [`MooStrategy::Ehvi`] for 2 or 3 objectives, [`MooStrategy::ParEgo`] beyond.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MooStrategy {
    /// ParEGO (Knowles 2006): at each iteration, objectives normalized with their observed
    /// bounds are aggregated with an augmented Tchebycheff function using a weight vector
    /// randomly drawn from a simplex lattice, then the mono-objective EGO machinery is applied
    /// to that scalarized objective.
    ParEgo,
    /// Expected Improvement Matrix (Zhan et al. 2017): one surrogate per objective, the
    /// expected improvements of each objective over each point of the current Pareto front
    /// (objectives normalized with their observed bounds) are aggregated into an infill
    /// criterion (see [`MooConfig::eim_aggregation`]).
    Eim,
    /// Expected Hypervolume Improvement (Emmerich et al. 2006): one surrogate per objective,
    /// expected improvement of the hypervolume dominated by the current Pareto front
    /// (objectives normalized with their observed bounds, reference point at the front nadir
    /// plus 10 % of its range), computed in closed form.
    ///
    /// The computation decomposes the region not dominated by the front into up to
    /// `(front_size + 1)^(n_obj - 1)` boxes: with large fronts (more than 5792 points for
    /// 2 objectives, 146 for 3, 24 for 4, 9 for 5), the front is approximated by a spread subset
    /// of its points, which overestimates the improvement near the left out points. At most
    /// 8 objectives are supported (use [`MooStrategy::Eim`] beyond).
    Ehvi,
    /// Batch Expected Hypervolume Improvement (qEHVI, Daulton et al. 2020) for batches of points
    /// (see [`crate::EgorConfig::configure_qei`]): the first point of a batch maximizes
    /// [`MooStrategy::Ehvi`], each following point maximizes the expected hypervolume improvement
    /// it brings to the points already selected in the batch, under the joint posterior of the
    /// objective surrogates at these points (sequential greedy optimization).
    ///
    /// The surrogates are not updated with virtual points within a batch (the qEI strategy
    /// is not used). The criterion is estimated by Monte Carlo with 128 fixed base samples and
    /// optimized with finite difference gradients. Requires single-cluster surrogates
    /// (see [`crate::GpConfig::n_clusters`]), batches of at most 4 points and at most
    /// 8 objectives. With one point per iteration, it is the same as [`MooStrategy::Ehvi`].
    QEhvi,
    /// Logarithm of the Expected Hypervolume Improvement (LogEHVI, Ament et al. 2023): the
    /// closed form of [`MooStrategy::Ehvi`] computed in log space.
    ///
    /// EHVI and its gradient underflow to zero where the objective predictions are dominated by
    /// the Pareto front by more than a few standard deviations, leaving the infill optimizer
    /// on flat plateaus. LogEHVI keeps an informative value and gradient there, as LogEI does
    /// for the expected improvement. Far from the front, its landscape has many local maxima
    /// (where the uncertainty is the largest) instead of being flat: the infill optimization
    /// also starts from the best points of a random sample, the best of them being proposed
    /// when the maximum found is an evaluated point (where the residual uncertainty of the
    /// surrogates leaves a tiny improvement). Same box decomposition and limits as
    /// [`MooStrategy::Ehvi`]; batches of points use the qEI strategy
    /// (see [`crate::EgorConfig::configure_qei`]). With constraints and the constrained infill
    /// criterion (see [`crate::EgorConfig::cstr_infill`]), the log of the probability of
    /// feasibility is added to the criterion.
    LogEhvi,
    /// Pareto optimal Thompson sampling (qPOTS, Renganathan and Carlson 2023) on a finite
    /// candidate set, for batches of any size (see [`crate::EgorConfig::configure_qei`]): at each
    /// iteration, one joint posterior sample of each objective surrogate (and of each constraint
    /// surrogate) is drawn on candidate points: Latin hypercube points, as for Thompson sampling
    /// (see [`crate::criteria::ThompsonSampling`]), and gaussian perturbations of the points of the
    /// current Pareto set (clipped to the domain, so that fronts on the bounds of some variables
    /// are reached). The non-dominated sampled feasible candidates
    /// form the sampled Pareto set, from which the points of the batch are picked by sequential
    /// maximin: each one is the farthest from the evaluated points and the points already picked.
    /// When the sampled Pareto set has fewer points than the batch, the next sampled fronts are
    /// used.
    ///
    /// The surrogates are trained once per iteration, without virtual points, and no infill
    /// criterion is optimized: a batch costs the posterior covariances of the surrogates on the
    /// candidates, whatever its size. Requires single-cluster surrogates
    /// (see [`crate::GpConfig::n_clusters`]).
    Pots,
}

impl MooStrategy {
    /// Name of the infill criterion optimized with this strategy, used in logs
    /// (`None` for ParEGO which optimizes the mono-objective infill criterion)
    pub(crate) fn criterion_name(&self) -> Option<&'static str> {
        match self {
            MooStrategy::ParEgo => None,
            MooStrategy::Eim => Some("EIM"),
            MooStrategy::Ehvi => Some("EHVI"),
            MooStrategy::QEhvi => Some("qEHVI"),
            MooStrategy::LogEhvi => Some("LogEHVI"),
            MooStrategy::Pots => Some("qPOTS"),
        }
    }
}

/// Aggregation of the expected improvement matrix used by [`MooStrategy::Eim`]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum EimAggregation {
    /// Minimum over front points of the Euclidean norm of the expected improvements
    #[default]
    Euclidean,
    /// Minimum over front points of the maximum expected improvement
    Maximin,
    /// Minimum over front points of the expected hypervolume improvement of the
    /// hyper-rectangle dominated by the point improved by the expected improvements
    Hypervolume,
}

/// Multi-objective optimization configuration, used when the number of objectives is
/// greater than 1 (see [`crate::EgorConfig::n_obj`])
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MooConfig {
    /// Strategy used to optimize the objectives (`None` for the default depending on the number
    /// of objectives, see [`MooStrategy`])
    #[serde(default)]
    pub(crate) strategy: Option<MooStrategy>,
    /// ParEGO augmented Tchebycheff coefficient
    pub(crate) rho: f64,
    /// ParEGO number of divisions of the weight simplex lattice
    /// (`None` for the default: 10 for 2 objectives, 4 for 3 objectives, 3 otherwise)
    pub(crate) n_divisions: Option<usize>,
    /// EIM aggregation of the expected improvement matrix
    #[serde(default)]
    pub(crate) eim_aggregation: EimAggregation,
    /// Optional hypervolume-based stop: (relative tolerance, number of iterations)
    #[serde(default)]
    pub(crate) hv_stop: Option<(f64, usize)>,
}

impl MooConfig {
    /// Checks the multi-objective settings, returns the error message otherwise
    pub(crate) fn check(&self) -> std::result::Result<(), String> {
        if self.n_divisions == Some(0) {
            return Err("MOO n_divisions should be at least 1".to_string());
        }
        if !self.rho.is_finite() || self.rho < 0. {
            return Err(format!(
                "MOO rho should be a finite non-negative value, got {}",
                self.rho
            ));
        }
        if let Some((tol, n_iters)) = self.hv_stop
            && (!tol.is_finite() || tol < 0. || n_iters == 0)
        {
            return Err(format!(
                "MOO hv_stop expects a finite non-negative tolerance and at least one iteration, got ({tol}, {n_iters})"
            ));
        }
        Ok(())
    }
}

/// Default multi-objective strategy given the number of objectives
pub(crate) fn default_strategy(n_obj: usize) -> MooStrategy {
    if n_obj <= 3 {
        MooStrategy::Ehvi
    } else {
        MooStrategy::ParEgo
    }
}

impl Default for MooConfig {
    fn default() -> Self {
        MooConfig {
            strategy: None,
            rho: crate::moo::scalarization::PAREGO_RHO,
            n_divisions: None,
            eim_aggregation: EimAggregation::default(),
            hv_stop: None,
        }
    }
}

impl MooConfig {
    /// Sets the multi-objective strategy (by default, [`MooStrategy::Ehvi`] for 2 or 3 objectives,
    /// [`MooStrategy::ParEgo`] beyond)
    pub fn strategy(mut self, strategy: MooStrategy) -> Self {
        self.strategy = Some(strategy);
        self
    }

    /// Sets the ParEGO augmented Tchebycheff coefficient (default 0.05)
    pub fn rho(mut self, rho: f64) -> Self {
        self.rho = rho;
        self
    }

    /// Sets the ParEGO number of divisions of the weight simplex lattice
    pub fn n_divisions(mut self, n_divisions: usize) -> Self {
        self.n_divisions = Some(n_divisions);
        self
    }

    /// Sets the aggregation of the expected improvement matrix (EIM strategy, default Euclidean)
    pub fn eim_aggregation(mut self, aggregation: EimAggregation) -> Self {
        self.eim_aggregation = aggregation;
        self
    }

    /// Stops the optimization when the hypervolume of the (feasible) Pareto front increased by less
    /// than `tol` (relative to its current value) during the last `n_iters` iterations.
    /// The termination reason is then [`crate::TerminationReason::SolverConverged`].
    ///
    /// The front of `n_iters` iterations ago is the one of the data without the last
    /// `n_iters * batch` points (`batch` being the qEI batch size): when proposed points are
    /// rejected (too close to existing ones) or fail, the window covers more iterations, which
    /// only delays the stop.
    pub fn hv_stop(mut self, tol: f64, n_iters: usize) -> Self {
        self.hv_stop = Some((tol, n_iters));
        self
    }
}
