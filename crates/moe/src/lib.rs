//! This library implements Mixture of Experts method using [GP models](egobox_gp).
//!
//! MoE method aims at increasing the accuracy of a function approximation by replacing
//! a single global model by a weighted sum of local gp regression models (experts).
//! It is based on a partition of the problem domain into several subdomains
//! via clustering algorithms followed by a local expert training on each subdomain.
//!
//! The recombination between the GP models can be either:
//! * `hard`: one GP model is being responsible to provide the predicted value
//!   at the given point. GP selection is done by taking the largest probability of the
//!   given point being part of the cluster corresponding to the expert GP.
//!   In hard mode, transition between models leads to discontinuity.
//! * `smooth`: all GPs models are taken and their predicted values at a given point are
//!   weighted regarding their responsability (probability of the given point being part
//!   of the cluster corresponding to the expert GP). In this case the MoE model is continuous.
//!   The smoothness is automatically adjusted using a factor, the heaviside factor,
//!   which can also be set manually.
//!
//! # Implementation
//!
//! * Clusters are defined by clustering the training data with
//!   [linfa-clustering](https://docs.rs/linfa-clustering/latest/linfa_clustering/)
//!   gaussian mixture model.
//! * This library is inspired from the
//!   [SMT MoE method](https://smt.readthedocs.io/en/latest/_src_docs/applications/moe.html)
//!   using egobox GP models as experts.
//! * It leverages on the egobox GP PLS reduction feature to handle high dimensional problems.
//! * Mixed-integer variables are supported via continuous relaxation and projection of the MoE model.
//!   See `mixint` module for more details.
//! * MoE trained model is serializable with [serde](https://serde.rs/) and can be saved to disk
//!   and reloaded using `save()`/`load()` methods (json or binary format).
//!
//! # Example
//!
//! ```no_run
//! use ndarray::{Array2, Array1, Zip, Axis};
//! use egobox_moe::{GpMixture, Recombination, NbClusters};
//! use ndarray_rand::{RandomExt, rand::SeedableRng, rand_distr::Uniform};
//! use rand_xoshiro::Xoshiro256Plus;
//! use linfa::{traits::Fit, ParamGuard, Dataset};
//!
//! // One-dimensional test function with 3 modes
//! fn f3modes(x: &Array1<f64>) -> Array1<f64> {
//!     let mut y = Array1::zeros(x.len());
//!     Zip::from(&mut y).and(x).for_each(|yi, &xi| {
//!         if xi < 0.4 {
//!             *yi = xi * xi;
//!         } else if (0.4..0.8).contains(&xi) {
//!             *yi = 3. * xi + 1.;
//!         } else {
//!             *yi = f64::sin(10. * xi);
//!         }
//!     });
//!     y
//! }
//!
//! // Training data
//! let mut rng = Xoshiro256Plus::from_entropy();
//! let xt = Array1::random_using((50, ), Uniform::new(0., 1.), &mut rng);
//! let yt = f3modes(&xt);
//! let ds = Dataset::new(xt.insert_axis(Axis(1)), yt);
//!
//! // Predictions
//! let observations = Array1::linspace(0., 1., 100).insert_axis(Axis(1));
//! let predictions = GpMixture::params()
//!                     .n_clusters(NbClusters::fixed(3))
//!                     .recombination(Recombination::Hard)
//!                     .fit(&ds)
//!                     .expect("MoE model training")
//!                     .predict(&observations)
//!                     .expect("MoE predictions");
//! ```
//!
//! Hierarchical design spaces, where some variables are only included for some values
//! of other variables, are described with [`DesignSpace`], and modeled with
//! [`HierarchicalGpMixture`] which uses the algebraic kernel of Saves et al. (2026).
//!
//! # References
//!
//! Bettebghor, Dimitri, et al. [Surrogate modeling approximation using a mixture of
//! experts based on EM joint estimation](https://hal.archives-ouvertes.fr/hal-01852300/document)
//! Structural and multidisciplinary optimization 43.2 (2011): 243-259.
//!
//! Saves, P., Hallé-Hannan, E., Bussemaker, J., Diouane, Y., & Bartoli, N. (2026).
//! [Modeling hierarchical spaces: a review and unified framework for surrogate-based
//! architecture design](https://doi.org/10.1007/s00158-026-04249-2).
//! Structural and Multidisciplinary Optimization, 69, 65.
//!
#![warn(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]
mod clustering;
mod errors;
mod experts;
mod gaussian_mixture;
mod persistence;
mod surrogates;
mod types;

mod affined_surrogate;
mod algorithm;
mod hierarchy;
mod metrics;
mod mixint;
mod parameters;
mod xtypes;

mod surrogate_builder;

pub use clustering::*;
pub use errors::*;
pub use gaussian_mixture::*;
pub use metrics::*;
pub use surrogates::*;
pub use types::*;

pub use affined_surrogate::*;
pub use algorithm::*;
pub use hierarchy::{
    Condition, DesignSpace, HierarchicalGpMixture, HierarchicalGpMixtureParams,
    HierarchicalGpMixtureValidParams, HierarchicalSampling, OrderRelation, Role, ValueConstraint,
    Var, algebraic_kernel_unsupported_option,
};
pub use parameters::*;
pub use persistence::{load_models, save_models, write_atomically};
pub use xtypes::*;

pub use mixint::{
    MixintContext, MixintGpMixture, MixintGpMixtureParams, MixintGpMixtureValidParams,
    MixintSampling, MoeBuilder, as_continuous_limits, to_continuous_space, to_discrete_space,
};
pub use surrogate_builder::*;
