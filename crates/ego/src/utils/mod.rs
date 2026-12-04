mod bounds;
mod cstr_pof;
mod find_result;
mod hot_start;
mod linalg;
mod logei_helper;
mod misc;
mod portfolio;
mod start_points;

pub(crate) mod gp_recorder;
pub(crate) mod logging;

pub(crate) use bounds::*;
pub(crate) use cstr_pof::*;
pub use find_result::*;
pub use gp_recorder::*;
pub use hot_start::*;
pub(crate) use linalg::*;
pub(crate) use logei_helper::*;
pub(crate) use misc::*;
pub(crate) use portfolio::*;
pub(crate) use start_points::*;

/// Env variable to enable logging feature
pub const EGOBOX_LOG: &str = "EGOBOX_LOG";

/// Env variable to enable the portfolio method used for global infill criterion optimization
pub const EGOR_USE_GP_VAR_PORTFOLIO: &str = "EGOR_USE_GP_VAR_PORTFOLIO";

/// Env variable to trigger run recording
pub const EGOR_USE_STATE_RECORDING: &str = "EGOR_USE_STATE_RECORDING";
