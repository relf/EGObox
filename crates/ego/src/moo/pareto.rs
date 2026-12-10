//! Pareto dominance utilities (minimization of all objectives)

use crate::utils::{cstr_sum_at, first_argmin, is_feasible_at};
use ndarray::{Array1, ArrayBase, ArrayView1, Axis, Data, Ix1, Ix2, concatenate};

/// Whether `a` dominates `b`: `a` is not worse on any objective and better on at least one.
pub(crate) fn dominates(
    a: &ArrayBase<impl Data<Elem = f64>, Ix1>,
    b: &ArrayBase<impl Data<Elem = f64>, Ix1>,
) -> bool {
    let mut strictly_better = false;
    for (ai, bi) in a.iter().zip(b.iter()) {
        if ai > bi {
            return false;
        }
        if ai < bi {
            strictly_better = true;
        }
    }
    strictly_better
}

/// Indices of the non-dominated rows of `objs` among the given `candidates` (ascending order).
fn non_dominated_among(
    objs: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    candidates: &[usize],
) -> Vec<usize> {
    candidates
        .iter()
        .copied()
        .filter(|&i| {
            !candidates
                .iter()
                .any(|&j| j != i && dominates(&objs.row(j), &objs.row(i)))
        })
        .collect()
}

/// Indices of the non-dominated rows of `objs` (ascending order).
/// Rows with non finite values are never part of the front.
#[cfg(test)]
pub(crate) fn non_dominated_indices(objs: &ArrayBase<impl Data<Elem = f64>, Ix2>) -> Vec<usize> {
    let candidates: Vec<usize> = (0..objs.nrows())
        .filter(|&i| objs.row(i).iter().all(|v| v.is_finite()))
        .collect();
    non_dominated_among(objs, &candidates)
}

/// Indices of the constrained Pareto front of the data (ascending order).
///
/// * `y_data` holds `[obj_1, ..., obj_n_obj, cstr_1, ...]` rows (internal `<= 0` constraints),
/// * `c_data` holds the function constraint values,
/// * `cstr_tol` gives tolerances of the constraints of `y_data` followed by those of `c_data`.
///
/// Feasible points dominate infeasible ones: the front is the set of non-dominated feasible points.
/// When no point is feasible, the front reduces to the point with the smallest constraint violation.
/// Rows with non finite values and `excluded` rows (e.g. failed points with imputed values)
/// are never part of the front.
pub(crate) fn pareto_front_indices(
    y_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    c_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    n_obj: usize,
    cstr_tol: &Array1<f64>,
    excluded: &[usize],
) -> Vec<usize> {
    let finite: Vec<usize> = (0..y_data.nrows())
        .filter(|&i| {
            !excluded.contains(&i)
                && y_data.row(i).iter().all(|v| v.is_finite())
                && c_data.row(i).iter().all(|v| v.is_finite())
        })
        .collect();
    let feasible: Vec<usize> = finite
        .iter()
        .copied()
        .filter(|&i| is_feasible_at(&y_data.row(i), &c_data.row(i), n_obj, cstr_tol))
        .collect();
    if feasible.is_empty() {
        let violations = finite.iter().copied().map(|i| {
            let yc = concatenate![Axis(0), y_data.row(i), c_data.row(i)];
            (i, cstr_sum_at(&yc, n_obj, cstr_tol))
        });
        first_argmin(violations)
            .map(|i| vec![i])
            .unwrap_or_default()
    } else {
        let objs = y_data.slice(ndarray::s![.., ..n_obj]);
        non_dominated_among(&objs, &feasible)
    }
}

/// Constraint violation of each row: sum of the constraint values above their tolerance, over
/// the constraints of `y_data` (columns after the `n_obj` objectives) then those of `c_data`.
/// A row is feasible when its violation is zero, as in [`pareto_front_indices`].
// Used by NSGA-II (doc/nsga-roadmap.md, PR 2)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn constraint_violations(
    y_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    c_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    n_obj: usize,
    cstr_tol: &Array1<f64>,
) -> Vec<f64> {
    (0..y_data.nrows())
        .map(|i| {
            let yc = concatenate![Axis(0), y_data.row(i), c_data.row(i)];
            cstr_sum_at(&yc, n_obj, cstr_tol)
        })
        .collect()
}

/// Whether row `i` dominates row `j` under constrained domination (Deb et al. 2002):
/// a feasible row dominates an infeasible one, the smaller violation wins between infeasible
/// rows and objectives decide between feasible rows.
fn constrained_dominates(
    objs: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    violations: Option<&[f64]>,
    i: usize,
    j: usize,
) -> bool {
    match violations.map(|v| (v[i], v[j])) {
        Some((vi, vj)) if vi > 0. || vj > 0. => vi < vj,
        _ => dominates(&objs.row(i), &objs.row(j)),
    }
}

/// Successive non-dominated fronts of the rows of `objs` (fast non-dominated sort of
/// Deb et al. 2002), the best front first, each front in ascending index order.
///
/// With `violations` (one per row, zero when feasible, see [`constraint_violations`]), the
/// constrained domination is used: feasible rows come first, then infeasible rows by increasing
/// violation. Rows with non finite values are not compared: they form a last front of their own.
/// Every row is in exactly one front.
// Used by NSGA-II (doc/nsga-roadmap.md, PR 2)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn non_dominated_fronts(
    objs: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    violations: Option<&[f64]>,
) -> Vec<Vec<usize>> {
    if let Some(v) = violations {
        assert_eq!(v.len(), objs.nrows(), "one violation per row expected");
    }
    let (finite, non_finite): (Vec<usize>, Vec<usize>) = (0..objs.nrows()).partition(|&i| {
        objs.row(i).iter().all(|v| v.is_finite()) && violations.is_none_or(|v| v[i].is_finite())
    });

    // dominated[i]: rows dominated by row i, count[i]: number of rows dominating row i
    let mut dominated = vec![vec![]; objs.nrows()];
    let mut count = vec![0usize; objs.nrows()];
    for (k, &i) in finite.iter().enumerate() {
        for &j in &finite[k + 1..] {
            if constrained_dominates(objs, violations, i, j) {
                dominated[i].push(j);
                count[j] += 1;
            } else if constrained_dominates(objs, violations, j, i) {
                dominated[j].push(i);
                count[i] += 1;
            }
        }
    }

    let mut fronts = vec![];
    let mut front: Vec<usize> = finite.iter().copied().filter(|&i| count[i] == 0).collect();
    while !front.is_empty() {
        let mut next = vec![];
        for &i in &front {
            for &j in &dominated[i] {
                count[j] -= 1;
                if count[j] == 0 {
                    next.push(j);
                }
            }
        }
        next.sort_unstable();
        fronts.push(front);
        front = next;
    }
    if !non_finite.is_empty() {
        fronts.push(non_finite);
    }
    fronts
}

/// Crowding distance of each row of `front` (Deb et al. 2002), in the order of `front`: for each
/// objective, the gap between the two neighbours of the row along that objective, normalized by
/// the range of the objective over the front, summed over objectives. The rows with the extreme
/// values of an objective get an infinite distance, an objective with a zero range is ignored.
// Used by NSGA-II (doc/nsga-roadmap.md, PR 2)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn crowding_distances(
    objs: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    front: &[usize],
) -> Vec<f64> {
    let n = front.len();
    if n <= 2 {
        return vec![f64::INFINITY; n];
    }
    let mut distances = vec![0.; n];
    // positions in `front`, sorted by objective value then index (deterministic ties)
    let mut order: Vec<usize> = (0..n).collect();
    for k in 0..objs.ncols() {
        let value = |p: usize| objs[[front[p], k]];
        order.sort_by(|&a, &b| value(a).total_cmp(&value(b)).then(front[a].cmp(&front[b])));
        let (min, max) = (value(order[0]), value(order[n - 1]));
        if max <= min {
            continue;
        }
        distances[order[0]] = f64::INFINITY;
        distances[order[n - 1]] = f64::INFINITY;
        for w in order.windows(3) {
            distances[w[1]] += (value(w[2]) - value(w[0])) / (max - min);
        }
    }
    distances
}

/// Componentwise minimum (ideal point) and maximum (nadir point) of the given rows of `objs`
pub(crate) fn ideal_and_nadir(
    objs: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    rows: &[usize],
) -> (Array1<f64>, Array1<f64>) {
    let mut ideal = Array1::from_elem(objs.ncols(), f64::INFINITY);
    let mut nadir = Array1::from_elem(objs.ncols(), f64::NEG_INFINITY);
    for &i in rows {
        let row: ArrayView1<f64> = objs.row(i);
        ideal.zip_mut_with(&row, |m, &v| *m = m.min(v));
        nadir.zip_mut_with(&row, |m, &v| *m = m.max(v));
    }
    (ideal, nadir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn test_dominates() {
        assert!(dominates(&array![1., 2.], &array![2., 2.]));
        assert!(!dominates(&array![1., 2.], &array![1., 2.]));
        assert!(!dominates(&array![1., 3.], &array![2., 2.]));
    }

    #[test]
    fn test_non_dominated_indices() {
        let objs = array![
            [1., 3.],
            [2., 2.],
            [3., 1.],
            [2.5, 2.5],
            [f64::NAN, 0.],
            [3., 3.]
        ];
        assert_eq!(non_dominated_indices(&objs), vec![0, 1, 2]);
    }

    #[test]
    fn test_pareto_front_with_constraints() {
        // [f1, f2, c] with c <= 0 feasible
        let y = array![[1., 3., 0.5], [2., 2., -1.], [3., 1., -1.], [2.5, 2.5, -1.]];
        let c = Array2::zeros((4, 0));
        let tol = array![1e-4];
        assert_eq!(pareto_front_indices(&y, &c, 2, &tol, &[]), vec![1, 2]);
        // excluded rows are never part of the front
        assert_eq!(pareto_front_indices(&y, &c, 2, &tol, &[1]), vec![2, 3]);
    }

    #[test]
    fn test_pareto_front_with_function_constraints() {
        let y = array![[1., 3.], [2., 2.], [3., 1.]];
        let c = array![[-1.], [1.], [-1.]];
        let tol = array![1e-4];
        assert_eq!(pareto_front_indices(&y, &c, 2, &tol, &[]), vec![0, 2]);
    }

    #[test]
    fn test_pareto_front_without_feasible_point() {
        let y = array![[1., 3., 0.5], [2., 2., 0.2], [3., 1., 0.3]];
        let c = Array2::zeros((3, 0));
        let tol = array![1e-4];
        assert_eq!(pareto_front_indices(&y, &c, 2, &tol, &[]), vec![1]);
    }

    #[test]
    fn test_non_dominated_fronts() {
        let objs = array![
            [1., 3.],
            [2., 2.],
            [3., 1.],
            [2.5, 2.5],
            [3., 3.],
            [4., 4.],
            [2., 2.]
        ];
        let fronts = non_dominated_fronts(&objs, None);
        // duplicates (rows 1 and 6) share a front
        assert_eq!(fronts, vec![vec![0, 1, 2, 6], vec![3], vec![4], vec![5]]);
        assert_eq!(fronts[0], non_dominated_indices(&objs));
    }

    #[test]
    fn test_non_dominated_fronts_with_non_finite_values() {
        let objs = array![
            [1., 3.],
            [f64::NAN, 0.],
            [3., 1.],
            [4., 4.],
            [0., f64::INFINITY]
        ];
        assert_eq!(
            non_dominated_fronts(&objs, None),
            vec![vec![0, 2], vec![3], vec![1, 4]]
        );
        // a non finite violation too
        let violations = [0., 0., f64::NAN, 0., 0.];
        assert_eq!(
            non_dominated_fronts(&objs, Some(&violations)),
            vec![vec![0], vec![3], vec![1, 2, 4]]
        );
    }

    #[test]
    fn test_non_dominated_fronts_with_constraints() {
        // [f1, f2, c] with c <= 0 feasible
        let y = array![
            [1., 3., 0.5],
            [2., 2., -1.],
            [3., 1., -1.],
            [2.5, 2.5, -1.],
            [0., 0., 0.2],
            [5., 5., 0.2]
        ];
        let c = Array2::zeros((6, 0));
        let tol = array![1e-4];
        let violations = constraint_violations(&y, &c, 2, &tol);
        assert_eq!(violations[1], 0.);
        assert!(violations[0] > violations[4]);
        let objs = y.slice(ndarray::s![.., ..2]);
        let fronts = non_dominated_fronts(&objs, Some(&violations));
        // feasible fronts first, then infeasible rows by increasing violation
        // (rows 4 and 5 have the same violation whatever their objectives)
        assert_eq!(fronts, vec![vec![1, 2], vec![3], vec![4, 5], vec![0]]);
        assert_eq!(fronts[0], pareto_front_indices(&y, &c, 2, &tol, &[]));
    }

    #[test]
    fn test_non_dominated_fronts_with_function_constraints() {
        let y = array![[1., 3.], [2., 2.], [3., 1.]];
        let c = array![[-1.], [1.], [-1.]];
        let tol = array![1e-4];
        let violations = constraint_violations(&y, &c, 2, &tol);
        let fronts = non_dominated_fronts(&y, Some(&violations));
        assert_eq!(fronts, vec![vec![0, 2], vec![1]]);
        assert_eq!(fronts[0], pareto_front_indices(&y, &c, 2, &tol, &[]));
    }

    #[test]
    fn test_non_dominated_fronts_without_feasible_point() {
        let y = array![[1., 3., 0.5], [2., 2., 0.2], [3., 1., 0.3]];
        let c = Array2::zeros((3, 0));
        let tol = array![1e-4];
        let violations = constraint_violations(&y, &c, 2, &tol);
        let objs = y.slice(ndarray::s![.., ..2]);
        let fronts = non_dominated_fronts(&objs, Some(&violations));
        assert_eq!(fronts, vec![vec![1], vec![2], vec![0]]);
        assert_eq!(fronts[0], pareto_front_indices(&y, &c, 2, &tol, &[]));
    }

    #[test]
    fn test_non_dominated_fronts_partition_the_rows() {
        use ndarray_rand::RandomExt;
        use ndarray_rand::rand::SeedableRng;
        use ndarray_rand::rand_distr::Uniform;
        let mut rng = rand_xoshiro::Xoshiro256Plus::seed_from_u64(42);
        let objs = Array2::random_using((50, 3), Uniform::new(0., 1.), &mut rng);
        let fronts = non_dominated_fronts(&objs, None);
        let mut rows: Vec<usize> = fronts.iter().flatten().copied().collect();
        rows.sort_unstable();
        assert_eq!(rows, (0..50).collect::<Vec<_>>());
        // no row of a front dominates another row of the same front, and each row of a
        // front is dominated by some row of the previous front
        for (k, front) in fronts.iter().enumerate() {
            for &i in front {
                assert!(
                    front
                        .iter()
                        .all(|&j| !dominates(&objs.row(j), &objs.row(i)))
                );
                if k > 0 {
                    assert!(
                        fronts[k - 1]
                            .iter()
                            .any(|&j| dominates(&objs.row(j), &objs.row(i)))
                    );
                }
            }
        }
    }

    #[test]
    fn test_crowding_distances() {
        let objs = array![[0., 4.], [1., 2.], [9., 9.], [2., 1.], [4., 0.]];
        let front = [0, 1, 3, 4];
        let d = crowding_distances(&objs, &front);
        // f1 range 4, f2 range 4: row 1 gaps (2 - 0) / 4 + (4 - 1) / 4,
        // row 3 gaps (4 - 1) / 4 + (2 - 0) / 4
        assert_eq!(d[0], f64::INFINITY);
        assert_eq!(d[3], f64::INFINITY);
        assert!((d[1] - 1.25).abs() < 1e-12);
        assert!((d[2] - 1.25).abs() < 1e-12);
    }

    #[test]
    fn test_crowding_distances_constant_objective() {
        // the constant objective is ignored, f1 range 2
        let objs = array![[0., 1.], [1.5, 1.], [2., 1.]];
        let d = crowding_distances(&objs, &[2, 1, 0]);
        assert_eq!(d[0], f64::INFINITY);
        assert!((d[1] - 1.).abs() < 1e-12);
        assert_eq!(d[2], f64::INFINITY);
    }

    #[test]
    fn test_crowding_distances_small_fronts() {
        let objs = array![[0., 1.], [1., 0.]];
        assert_eq!(crowding_distances(&objs, &[0, 1]), vec![f64::INFINITY; 2]);
        assert_eq!(crowding_distances(&objs, &[1]), vec![f64::INFINITY]);
        assert!(crowding_distances(&objs, &[]).is_empty());
    }

    #[test]
    fn test_ideal_and_nadir() {
        let objs = array![[1., 3.], [2., 2.], [3., 1.], [9., 9.]];
        let (ideal, nadir) = ideal_and_nadir(&objs, &[0, 1, 2]);
        assert_eq!(ideal, array![1., 1.]);
        assert_eq!(nadir, array![3., 3.]);
    }
}
