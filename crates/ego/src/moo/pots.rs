//! Pareto optimal Thompson sampling (qPOTS, Renganathan and Carlson 2023, "qPOTS: Efficient batch
//! multiobjective Bayesian optimization via Pareto optimal Thompson sampling", arXiv 2310.15788)
//! on a finite candidate set: the points of a batch are picked among the Pareto set of joint
//! posterior samples of the objectives, by sequential maximin.

use crate::moo::pareto::non_dominated_fronts;
use ndarray::{ArrayBase, Data, Ix2};

/// Batch of at most `q` candidates picked by qPOTS from one joint posterior sample of each
/// objective `f` (one row per candidate, one column per objective) and the sampled constraint
/// `violations` of the candidates (zero when feasible), as `(candidate index, distance)` pairs
/// in pick order.
///
/// The `available` candidates are sorted into sampled fronts (constrained domination: the
/// sampled feasible candidates come first, see [`non_dominated_fronts`]); the first one is the
/// sampled Pareto set. Each pick is the point of the current front farthest from the evaluated
/// points and the points already picked (paper Eq. 6), the distance being computed between the
/// `units` coordinates of the candidates and the `evaluated` ones (e.g. coordinates in the unit
/// hypercube). When a front has no point left, the next one is used. A candidate at a zero
/// distance (a duplicate) is never picked. Ties are broken by index.
pub(crate) fn pots_batch(
    f: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    violations: &[f64],
    available: &[bool],
    units: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    evaluated: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    q: usize,
) -> Vec<(usize, f64)> {
    let rows: Vec<usize> = (0..f.nrows()).filter(|&i| available[i]).collect();
    if rows.is_empty() || q == 0 {
        return vec![];
    }
    let f_rows = f.select(ndarray::Axis(0), &rows);
    let v_rows: Vec<f64> = rows.iter().map(|&i| violations[i]).collect();
    let fronts = non_dominated_fronts(&f_rows, Some(&v_rows));

    // squared distance of each candidate to the evaluated points, then to the picks too
    let sq_dist = |i: usize, x: ndarray::ArrayView1<f64>| -> f64 {
        units
            .row(i)
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum()
    };
    let mut nearest: Vec<f64> = (0..f.nrows())
        .map(|i| {
            evaluated
                .rows()
                .into_iter()
                .map(|e| sq_dist(i, e))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();

    let mut picks = Vec::with_capacity(q);
    for front in fronts {
        let mut left: Vec<usize> = front.into_iter().map(|p| rows[p]).collect();
        while picks.len() < q {
            let best = left
                .iter()
                .enumerate()
                .filter(|&(_, &i)| nearest[i] > 0.)
                .fold(None, |best: Option<(usize, usize)>, (p, &i)| match best {
                    Some((_, b)) if nearest[b] >= nearest[i] => best,
                    _ => Some((p, i)),
                });
            let Some((p, k)) = best else {
                break;
            };
            left.swap_remove(p);
            picks.push((k, nearest[k].sqrt()));
            let xk = units.row(k).to_owned();
            for (i, d) in nearest.iter_mut().enumerate() {
                *d = d.min(sq_dist(i, xk.view()));
            }
        }
        if picks.len() == q {
            break;
        }
    }
    picks
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    // candidates on a line in [0, 1], objectives (x, 1 - x): all non-dominated
    fn line() -> (Array2<f64>, Array2<f64>) {
        let units = array![[0.], [0.25], [0.5], [0.75], [1.]];
        let f = ndarray::concatenate![ndarray::Axis(1), units.clone(), units.mapv(|v| 1. - v)];
        (f, units)
    }

    #[test]
    fn test_pots_maximin() {
        let (f, units) = line();
        // evaluated point at 0: the farthest is 1, then 0.5, then 0.25 (tie with 0.75, lower
        // index first)
        let picks = pots_batch(&f, &[0.; 5], &[true; 5], &units, &array![[0.]], 3);
        let indices: Vec<usize> = picks.iter().map(|p| p.0).collect();
        assert_eq!(indices, vec![4, 2, 1]);
        assert_eq!(picks[0].1, 1.);
        assert_eq!(picks[1].1, 0.5);
        assert_eq!(picks[2].1, 0.25);
    }

    #[test]
    fn test_pots_sampled_pareto_set_first() {
        // candidate 2 is dominated: picked last even if the farthest
        let f = array![[0., 1.], [1., 0.], [2., 2.], [0.5, 0.5]];
        let units = array![[0.1], [0.2], [1.], [0.15]];
        let picks = pots_batch(&f, &[0.; 4], &[true; 4], &units, &array![[0.]], 4);
        let indices: Vec<usize> = picks.iter().map(|p| p.0).collect();
        assert_eq!(indices, vec![1, 0, 3, 2]);
    }

    #[test]
    fn test_pots_infeasible_and_unavailable() {
        let (f, units) = line();
        // candidate 4 is unavailable, 3 is sampled infeasible: picked after the feasible ones,
        // 0 duplicates the evaluated point (zero distance): never picked
        let violations = [0., 0., 0., 1., 0.];
        let available = [true, true, true, true, false];
        let picks = pots_batch(&f, &violations, &available, &units, &array![[0.]], 4);
        let indices: Vec<usize> = picks.iter().map(|p| p.0).collect();
        assert_eq!(indices, vec![2, 1, 3]);
        let picks = pots_batch(&f, &[0.; 5], &[true; 5], &units, &array![[0.]], 5);
        assert_eq!(picks.len(), 4);
        assert!(picks.iter().all(|p| p.0 != 0));
    }

    #[test]
    fn test_pots_duplicates_within_batch() {
        // candidates 0 and 1 share their coordinates: only one is picked
        let f = array![[0., 1.], [0., 1.], [1., 0.]];
        let units = array![[0.5], [0.5], [1.]];
        let picks = pots_batch(&f, &[0.; 3], &[true; 3], &units, &array![[0.]], 3);
        let indices: Vec<usize> = picks.iter().map(|p| p.0).collect();
        assert_eq!(indices, vec![2, 0]);
    }
}
