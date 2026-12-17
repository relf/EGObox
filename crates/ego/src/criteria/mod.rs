//! Available infill criteria to be used by Egor solver
mod ei;
pub(crate) mod ivr;
mod mean;
mod mean_ivr;
mod ts;
mod wb2;

pub use ei::{EI, ExpectedImprovement, LOG_EI, LogExpectedImprovement};
pub(crate) use mean::PosteriorMean;
pub use mean_ivr::MeanIvrGlobal;
pub(crate) use mean_ivr::kmeans_batch;
pub use ts::{TS, ThompsonSampling};
pub use wb2::{WB2, WB2Criterion, WB2S};

use dyn_clonable::*;
use egobox_moe::MixtureGpSurrogate;
use ndarray::{Array1, ArrayView2};

/// How an infill criterion combines with feasibility terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfillComposition {
    /// Criterion values combine multiplicatively with feasibility terms.
    Linear,
    /// Criterion values combine additively in log-space with feasibility terms.
    Log,
}

impl InfillComposition {
    /// Whether the infill criterion values are expressed in log-space.
    pub fn is_log(&self) -> bool {
        matches!(self, InfillComposition::Log)
    }
}

/// A trait for infill criterion which maximum location will
/// determine the next most promising point expected to be the
/// optimum location of the objective function
#[clonable]
#[typetag::serde(tag = "type_infill")]
pub trait InfillCriterion: Clone + Sync {
    /// Name of the infill criterion
    fn name(&self) -> &'static str;

    /// How the criterion combines with feasibility terms.
    fn composition(&self) -> InfillComposition {
        InfillComposition::Linear
    }

    /// Thompson Sampling settings when the criterion is the Thompson Sampling one,
    /// which selects points by sampling instead of being optimized
    fn thompson_sampling(&self) -> Option<&ThompsonSampling> {
        None
    }

    /// Whether the criterion uses a dynamic scaling factor computed from samples.
    fn uses_dynamic_scaling(&self) -> bool {
        false
    }

    /// Criterion value at given point x with regards to given
    /// surrogate of the objective function, the current found min,
    /// an optional viability model, an optional alpha parameter,
    /// an optional scaling factor and an optional weight for the
    /// standard deviation
    #[allow(clippy::too_many_arguments)]
    fn value(
        &self,
        x: &[f64],
        obj_model: &dyn MixtureGpSurrogate,
        fmin: f64,
        viability_model: Option<&dyn MixtureGpSurrogate>,
        alpha: Option<f64>,
        sigma_weight: Option<f64>,
        scale: Option<f64>,
    ) -> f64;

    /// Derivatives wrt x components of the criterion value
    #[allow(clippy::too_many_arguments)]
    fn grad(
        &self,
        x: &[f64],
        obj_model: &dyn MixtureGpSurrogate,
        fmin: f64,
        viability_model: Option<&dyn MixtureGpSurrogate>,
        alpha: Option<f64>,
        sigma_weight: Option<f64>,
        scale: Option<f64>,
    ) -> Array1<f64>;

    /// Scaling factor computation
    fn scaling(
        &self,
        _x: &ArrayView2<f64>,
        _obj_model: &dyn MixtureGpSurrogate,
        _fmin: f64,
        _viability_model: Option<&dyn MixtureGpSurrogate>,
        _alpha: Option<f64>,
        _sigma_weight: Option<f64>,
    ) -> f64 {
        1.0
    }
}

impl std::fmt::Debug for dyn InfillCriterion {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.name())
    }
}
