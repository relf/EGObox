//! Multi-objective optimization building blocks: Pareto dominance, hypervolume and
//! scalarization utilities used by the [`crate::Egor`] multi-objective strategies.
//!
//! All objectives are minimized.

pub(crate) mod config;
pub(crate) mod criterion;
pub(crate) mod ehvi;
pub(crate) mod eim;
pub(crate) mod hypervolume;
pub(crate) mod logehvi;
pub(crate) mod nsga2;
pub(crate) mod nsma;
pub(crate) mod parego;
pub(crate) mod pareto;
pub(crate) mod pots;
pub(crate) mod qehvi;
mod result;
pub(crate) mod scalarization;

pub use config::{EimAggregation, MooConfig, MooStrategy};
pub(crate) use result::FrontContext;
pub use result::{ParetoResult, PredictedFront, PredictedFrontConfig};
