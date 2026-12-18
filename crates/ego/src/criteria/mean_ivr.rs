//! Global phase of STREGO (Diouane et al. 2026, "STREGO: A Scalable Implementation of a
//! Trust-Region Framework for Noisy Bayesian Optimization", arXiv 2610.14338): a batch of points
//! picked from the Pareto set of the bi-objective problem minimizing the posterior mean of the
//! objective and maximizing the integrated variance reduction (IVR, see
//! [`crate::criteria::ivr`]), the batch being the Pareto points nearest the centroids of a
//! k-means clustering of the Pareto set in the input space.

use linfa::DatasetBase;
use linfa::traits::Fit;
use linfa_clustering::KMeans;
use ndarray::{Array2, ArrayBase, Data, Ix2};
use ndarray_rand::rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;
use serde::{Deserialize, Serialize};

/// Number of k-means runs with different initial centroids, the best one being kept
const KMEANS_RUNS: usize = 10;

/// Settings of the STREGO global phase: global steps of TREGO select a batch of points
/// minimizing the posterior mean of the objective and maximizing the integrated variance
/// reduction (IVR) instead of maximizing the infill criterion
/// (see [`crate::TregoStrategy::mean_ivr`] and [`crate::TregoStrategy::strego`]).
///
/// At each global step, NSGA-II (population `pop_size`, `n_gen` generations, SBX crossover and
/// polynomial mutation) approximates the Pareto set of the posterior mean of the objective
/// surrogate and of its IVR over 64 Sobol' reference points (the same at each step), subject to
/// the posterior means of the constraint surrogates and to the function constraints. Its
/// population starts from the evaluated points. The Pareto set is clustered into `batch`
/// clusters by k-means in the input space (normalized to the unit hypercube), and the Pareto
/// point nearest each centroid is evaluated. A batch of one is the Pareto point of smallest
/// posterior mean.
///
/// While no evaluated point is feasible, the first objective is the predicted constraint
/// violation (sum over the constraints of the excess of their posterior mean, or function
/// value, over their tolerance) instead of the posterior mean of the objective, without
/// constraints, and the population starts from the evaluated points of smallest violation.
/// Under constrained domination, the Pareto set would otherwise reduce to the point of
/// smallest predicted violation as long as no point is predicted feasible, hence a batch of
/// one point. The STREGO paper treats unconstrained problems only.
///
/// With `refinement` (the default), NSGA-II is NSMA, as in the STREGO paper: every 5
/// generations, the points of the first front of largest crowding distance are improved by a
/// few projected gradient steps on the posterior mean and the IVR (see
/// `crate::moo::nsma`). The refinement needs continuous variables, and is not done while no
/// point is feasible. The IVR needs the posterior covariance, hence single-cluster surrogates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MeanIvrGlobal {
    /// Number of points evaluated at each global step (default 3)
    pub batch: usize,
    /// NSGA-II population size (default 100)
    pub pop_size: usize,
    /// Number of NSGA-II generations (default 20)
    pub n_gen: usize,
    /// Gradient-based refinement of the front, NSGA-II being then NSMA (default true)
    #[serde(default = "refinement_default")]
    pub refinement: bool,
}

fn refinement_default() -> bool {
    true
}

impl Default for MeanIvrGlobal {
    fn default() -> Self {
        MeanIvrGlobal {
            batch: 3,
            pop_size: 100,
            n_gen: 20,
            refinement: true,
        }
    }
}

impl MeanIvrGlobal {
    /// Sets the number of points evaluated at each global step (at least 1)
    pub fn batch(mut self, batch: usize) -> Self {
        self.batch = batch;
        self
    }

    /// Sets the NSGA-II population size (at least 1)
    pub fn pop_size(mut self, pop_size: usize) -> Self {
        self.pop_size = pop_size;
        self
    }

    /// Sets the number of NSGA-II generations
    pub fn n_gen(mut self, n_gen: usize) -> Self {
        self.n_gen = n_gen;
        self
    }

    /// Sets whether the front is refined by gradient steps (NSMA)
    pub fn refinement(mut self, refinement: bool) -> Self {
        self.refinement = refinement;
        self
    }

    /// Check the settings consistency, returning an error message otherwise
    pub(crate) fn check(&self) -> std::result::Result<(), String> {
        if self.batch == 0 {
            Err("STREGO global batch should be at least 1".to_string())
        } else if self.pop_size == 0 {
            Err("STREGO global NSGA-II population size should be at least 1".to_string())
        } else {
            Ok(())
        }
    }
}

/// Indices of the batch of at most `k` points picked from a Pareto set (`points` in the unit
/// hypercube, `first_objective` their values of the exploitation objective): the point of
/// smallest `first_objective` for a batch of one, as in the STREGO reference implementation,
/// otherwise the points spread over the set given by [`kmeans_batch`].
pub(crate) fn front_batch(
    points: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    first_objective: &[f64],
    k: usize,
    rng: &mut Xoshiro256Plus,
) -> Vec<usize> {
    if k == 1 {
        (0..first_objective.len())
            .min_by(|&a, &b| first_objective[a].total_cmp(&first_objective[b]))
            .into_iter()
            .collect()
    } else {
        kmeans_batch(points, k, rng)
    }
}

/// Indices of at most `k` rows of `points` (e.g. coordinates in the unit hypercube) spread
/// over them: the k-means clustering of the points in `k` clusters (best of 10 runs, the
/// initial centroids drawn from `rng`), and the point nearest each centroid, in the order of the
/// centroids. All the points when there are no more than `k`. Ties are broken by index.
pub(crate) fn kmeans_batch(
    points: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    k: usize,
    rng: &mut Xoshiro256Plus,
) -> Vec<usize> {
    let n = points.nrows();
    if n <= k {
        return (0..n).collect();
    }
    let kmeans_rng = Xoshiro256Plus::seed_from_u64(rng.r#gen());
    let dataset = DatasetBase::from(points.to_owned());
    let centroids: Array2<f64> = match KMeans::params_with_rng(k, kmeans_rng)
        .n_runs(KMEANS_RUNS)
        .fit(&dataset)
    {
        Ok(model) => model.centroids().to_owned(),
        Err(err) => {
            log::warn!("k-means clustering failed ({err}): first {k} points taken");
            return (0..k).collect();
        }
    };
    let mut batch = Vec::with_capacity(k);
    for centroid in centroids.rows() {
        let nearest = (0..n)
            .map(|i| {
                let d: f64 = (&points.row(i) - &centroid).mapv(|v| v * v).sum();
                (i, d)
            })
            .fold(None, |best: Option<(usize, f64)>, (i, d)| match best {
                Some((_, bd)) if bd <= d => best,
                _ => Some((i, d)),
            });
        if let Some((i, _)) = nearest
            && !batch.contains(&i)
        {
            batch.push(i);
        }
    }
    batch
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_kmeans_batch_one_point_per_group() {
        // three separated groups, the middle point of each one being nearest its centroid
        let points = array![
            [0.0, 0.0],
            [0.02, 0.02],
            [0.04, 0.04],
            [0.5, 0.5],
            [0.52, 0.52],
            [0.54, 0.54],
            [0.96, 0.96],
            [0.98, 0.98],
            [1.0, 1.0],
        ];
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let mut batch = kmeans_batch(&points, 3, &mut rng);
        batch.sort();
        assert_eq!(batch, vec![1, 4, 7]);
    }

    #[test]
    fn test_front_batch_of_one_is_the_lowest_first_objective() {
        let points = array![[0., 0.], [0.5, 0.5], [1., 1.]];
        let mut rng = Xoshiro256Plus::seed_from_u64(0);
        // the middle point would be the k-means choice
        assert_eq!(front_batch(&points, &[2., 1., 0.5], 1, &mut rng), vec![2]);
        assert_eq!(front_batch(&points, &[0.5, 1., 0.5], 1, &mut rng), vec![0]);
        assert_eq!(kmeans_batch(&points, 1, &mut rng), vec![1]);
        assert_eq!(
            front_batch(&points, &[2., 1., 0.5], 3, &mut rng),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn test_kmeans_batch_few_points() {
        let points = array![[0.1, 0.2], [0.8, 0.9]];
        let mut rng = Xoshiro256Plus::seed_from_u64(0);
        assert_eq!(kmeans_batch(&points, 3, &mut rng), vec![0, 1]);
        assert_eq!(kmeans_batch(&points, 2, &mut rng), vec![0, 1]);
    }

    #[test]
    fn test_kmeans_batch_reproducible() {
        let points = Array2::from_shape_fn((40, 3), |(i, j)| ((i * 7 + j * 13) % 17) as f64 / 17.);
        let batch = |seed| kmeans_batch(&points, 4, &mut Xoshiro256Plus::seed_from_u64(seed));
        assert_eq!(batch(1), batch(1));
        assert_eq!(batch(1).len(), 4);
    }

    #[test]
    fn test_mean_ivr_global_check() {
        assert!(MeanIvrGlobal::default().check().is_ok());
        assert!(MeanIvrGlobal::default().batch(0).check().is_err());
        assert!(MeanIvrGlobal::default().pop_size(0).check().is_err());
    }
}
