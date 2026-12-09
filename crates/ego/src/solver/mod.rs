//! # Solver Module - EGO Optimizer Implementation
//!
//! This module contains the core implementation of the Efficient Global Optimization (EGO)
//! algorithm, executed with the basin optimization framework.
//!
//! ## Architecture Overview
//!
//! The solver is organized following SOLID principles with clear separation of concerns:
//!
//! ### Public API
//!
//! - [`EgorSolver`] - Main optimizer implementing `basin::Solver` trait
//! - [`EgorState`] - Optimizer state (iterations, best point, surrogate data, ...)
//! - [`TerminationStatus`] / [`TerminationReason`] - Optimization termination status
//! - [`EgorConfig`] / [`ValidEgorConfig`] - Configuration builders and validated config
//! - [`EgorServiceBuilder`] / [`EgorServiceApi`] - Ask-and-tell interface for external control
//!
//! ### State Organization ([`egor_state`])
//!
//! The optimizer state is decomposed into logical sub-states for maintainability:
//!
//! - [`DoeState`] - Design of Experiments tracking (points added, DOE size, retries)
//! - [`SurrogateState`] - GP surrogate model state (clusterings, hyperparameters, training data)
//! - [`TregoState`] - Trust Region EGO algorithm state (sigma, iteration counters)
//! - [`CoegoState`] - Cooperative EGO state (component activity for high-dim problems)
//! - [`TsRegionState`] - Trust regions of Thompson Sampling candidates (centre, length, counters)
//!
//! ### Strategy Pattern for Algorithm Variants
//!
//! Algorithm variants are implemented using the **Strategy pattern**, decoupling
//! algorithm-specific logic from the core solver loop:
//!
//! - **Iteration strategy** ([`IterationStrategy`]) - Controls whether each iteration
//!   performs global or local search:
//!   - [`StandardEgoStrategy`] - Default: always global search
//!   - [`TregoStrategy`] - Trust Region EGO with adaptive global/local phases
//!
//! - **Activity strategy** ([`ActivityStrategy`]) - Controls which variables are
//!   optimized at each step:
//!   - [`FullActivity`] - Default: all variables active
//!   - [`CooperativeActivity`] - CoEGO: random variable grouping for high-dim problems
//!
//! Strategies are stateless configuration objects. Mutable per-iteration state
//! (sigma, phase counters, activity matrices) lives in [`EgorState`] sub-states.
//!
//! ```ignore
//! use egobox_ego::{EgorConfig, TregoStrategy, CooperativeActivity};
//!
//! // TREGO with custom parameters
//! let config = EgorConfig::default()
//!     .iteration_strategy(Box::new(TregoStrategy::default().beta(0.8)))
//!     .check()?;
//!
//! // CoEGO for high-dimensional problems
//! let config = EgorConfig::default()
//!     .activity_strategy(Box::new(CooperativeActivity::new(5)))
//!     .check()?;
//! ```
//!
//! ### Internal Implementation
//!
//! - `egor_solver` - Solver definition, initial state and iteration dispatch (global or local step)
//! - `solver_impl` - Ask-and-tell API, global step, evaluation bookkeeping, interrupted updates
//! - `training` - Surrogate models training (clustering, theta hyperparameters, full or
//!   incremental updates) and viability model
//! - `noisy` - Noisy function values estimated by the surrogate models
//! - `point_selection` - Candidate points of an iteration (infill optimization per batch point,
//!   GP variance portfolio, Thompson sampling)
//! - `solver_computations` - Infill scaling, constraint predictions, virtual points, evaluations
//! - `solver_infill_optim` - Infill criterion optimization (SLSQP, Cobyla, L-BFGS-B backends)
//! - `multistart` - Starting points of the infill criterion optimization
//! - `trego` - Local step (TREGO, STREGO): local models, trust region search
//! - `coego` - CoEGO cooperative variable handling utilities
//!
//! ## Configuration
//!
//! Runtime behavior can be controlled via [`RuntimeFlags`] instead of environment variables:
//!
//! ```ignore
//! EgorBuilder::optimize(f)
//!     .configure(|config| config
//!         .max_iters(100)
//!         .configure_runtime_flags(|flags| flags
//!             .use_gp_var_portfolio(true)))
//!     .min_within(&xlimits)
//!     .run()
//! ```

mod acquisition;
pub mod activity_strategy;
mod coego;
mod configurations;
mod egor_config;
mod egor_service;
mod egor_solver;
mod egor_state;
pub mod iteration_strategy;
mod multistart;
mod noisy;
mod point_selection;
mod solver_computations;
mod solver_impl;
mod solver_infill_optim;
mod surrogate_set;
mod termination;
mod thompson;
mod training;
mod trego;

pub use activity_strategy::{ActivityStrategy, CooperativeActivity, FullActivity};
pub use egor_config::*;
pub use egor_service::*;
pub use egor_solver::*;
pub use egor_state::*;
pub use iteration_strategy::{
    IterationMode, IterationStrategy, LocalStepConfig, StandardEgoStrategy, TregoStrategy,
};
pub use termination::*;
