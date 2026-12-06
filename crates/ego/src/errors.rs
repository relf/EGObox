use thiserror::Error;

use crate::EgorState;

/// A result type for EGO errors
pub type Result<T> = std::result::Result<T, EgoError>;

impl EgoError {
    /// Whether the error is an interruption of the optimization: [`EgoError::Interrupted`]
    /// or an interrupted surrogate training ([`egobox_gp::GpError::Interrupted`])
    pub fn is_interruption(&self) -> bool {
        use egobox_gp::GpError;
        matches!(
            self,
            EgoError::Interrupted
                | EgoError::GpError(GpError::Interrupted)
                | EgoError::MoeError(egobox_moe::MoeError::GpError(GpError::Interrupted))
        )
    }

    /// [`EgoError::Interrupted`] for an interruption (see [`EgoError::is_interruption`]),
    /// the error itself otherwise
    pub(crate) fn or_interrupted(self) -> Self {
        if self.is_interruption() {
            EgoError::Interrupted
        } else {
            self
        }
    }
}

/// An error for efficient global optimization algorithm
#[derive(Error, Debug)]
pub enum EgoError {
    /// When configuration is invalid
    #[error("Invalid configuration: {0}")]
    InvalidConfigError(String),
    /// When LikelihoodComputation computation fails
    #[error("GP error")]
    GpError(#[from] egobox_gp::GpError),
    /// When the objective function fails and optimization is configured to stop
    #[error("Objective function error: {0}")]
    ObjectiveFunctionError(String),
    /// When the optimization is interrupted: returned by an [`ObjFn`](crate::ObjFn) implementation,
    /// it stops the optimization cleanly. The unfinished iteration is dropped (not saved in a hot
    /// start checkpoint, so that it is done again when resuming) and the result is the last
    /// completed iteration with [`TerminationReason::Interrupt`](crate::TerminationReason).
    /// Returned while the initial DOE is evaluated, the optimization fails with this error.
    #[error("Optimization interrupted")]
    Interrupted,
    /// When an invalid value is encountered
    #[error("Value error: {0}")]
    InvalidValue(String),
    /// When Moe error occurs
    #[error("MOE error")]
    MoeError(#[from] egobox_moe::MoeError),
    /// When IO fails
    #[error("IO error")]
    IoError(#[from] std::io::Error),
    /// When numpy array read fails
    #[error("IO error")]
    ReadNpyError(#[from] ndarray_npy::ReadNpyError),
    /// When numpy array write fails
    #[error("IO error")]
    WriteNpyError(#[from] ndarray_npy::WriteNpyError),
    /// When a `linfa` error occurs
    #[error(transparent)]
    LinfaError(#[from] linfa::error::Error),
    /// When an unexpected internal error occurs
    #[error("Internal error: {0}")]
    InternalError(String),
    /// When global EGO step cannot add any point
    #[error("EGO exit (no more point)")]
    NoMorePointToAddError(Box<EgorState<f64>>),
    /// When error during saving
    #[error("Save error: {0}")]
    SaveBinaryError(postcard::Error),
    /// When error during loading
    #[error("Load error: {0}")]
    LoadBinaryError(postcard::Error),
    /// When error during saving
    #[error("Save error: {0}")]
    JsonError(#[from] serde_json::Error),
}
