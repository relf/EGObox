//! NSGA-II (Deb et al. 2002, "A fast and elitist multiobjective genetic algorithm: NSGA-II"):
//! the multi-objective evolutionary solver run on surrogate predictions
//! (see doc/nsga-roadmap.md).
//!
//! The population lives in the internal continuous (unfolded) space, as the infill optimizers
//! do: every point is projected on valid values (discrete values cast and, with a design space,
//! corrected) before evaluation, and kept projected. Objectives and constraints are evaluated in
//! batch on the whole population. All objectives are minimized and constraints are satisfied
//! when below their tolerance (Deb's constrained domination).

use crate::moo::nsma::{
    JacobianFn, Refinement, descent_direction, objective_subsets, quantile, weakly_dominated,
};
use crate::moo::pareto::{constraint_violations, crowding_distances, non_dominated_fronts};
use crate::utils::projected;

use egobox_doe::{Lhs, LhsKind, SamplingMethod};
use egobox_moe::{
    DesignSpace, HierarchicalSampling, MixintSampling, XType, as_continuous_limits, discrete,
};
use ndarray::{Array1, Array2, ArrayBase, ArrayView1, ArrayView2, Axis, Data, Ix2, concatenate};
use ndarray_rand::rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;
use std::collections::{HashMap, HashSet};

/// Batch evaluation of the rows of a population: one output row per input row
pub(crate) type BatchFn<'a> = &'a dyn Fn(&ArrayView2<f64>) -> Array2<f64>;

/// NSGA-II settings. The defaults are the NSMA settings of the STREGO paper, except the number
/// of generations, which depends on the use.
#[derive(Clone, Debug)]
pub(crate) struct Nsga2 {
    /// Number of points of the population, and of children made at each generation
    pub pop_size: usize,
    /// Number of generations
    pub n_gen: usize,
    /// Probability that a pair of parents is recombined by SBX, otherwise copied
    pub crossover_prob: f64,
    /// Distribution index of the SBX crossover: the larger, the closer children are to parents
    pub eta_c: f64,
    /// Distribution index of the polynomial mutation
    pub eta_m: f64,
    /// Probability that a variable of a child is mutated, `1/d` when `None`, `d` being the
    /// dimension of the internal space
    pub mutation_prob: Option<f64>,
    /// Box dominance (Laumanns et al. 2002) of relative size `eps`: points are compared by the
    /// boxes of their objective values, of width `eps` times the range of each objective over
    /// the sorted points. Differences smaller than a box, such as surrogate noise, then do not
    /// keep a point in a front. Exact comparisons when `None`.
    pub eps: Option<f64>,
    /// Gradient-based refinement of the first front (NSMA, see [`crate::moo::nsma`]), done
    /// when the problem gives the jacobian of its objectives, with one or two objectives and
    /// continuous variables only
    pub refinement: Option<Refinement>,
}

impl Default for Nsga2 {
    fn default() -> Self {
        Nsga2 {
            pop_size: 100,
            n_gen: 100,
            crossover_prob: 0.9,
            eta_c: 20.,
            eta_m: 20.,
            mutation_prob: None,
            eps: None,
            refinement: None,
        }
    }
}

/// Problem solved by NSGA-II, given in the internal continuous (unfolded) space of `xtypes`
/// (see [`egobox_moe::as_continuous_limits`])
pub(crate) struct Nsga2Problem<'a> {
    /// Objective values of the points, one column per objective
    pub objectives: BatchFn<'a>,
    /// Constraint values of the points (satisfied when below their tolerance), one column per
    /// constraint
    pub constraints: Option<BatchFn<'a>>,
    /// Tolerance of each constraint
    pub cstr_tol: Array1<f64>,
    /// Variable types: the bounds of the search space and the values to cast to
    pub xtypes: &'a [XType],
    /// Hierarchical design space, whose types are `xtypes`
    pub design_space: Option<&'a DesignSpace>,
    /// Jacobian of the objectives, for the gradient-based refinement (see
    /// [`Nsga2::refinement`])
    pub jacobian: Option<JacobianFn<'a>>,
}

impl Nsga2Problem<'_> {
    fn evaluate(&self, x: Array2<f64>) -> Population {
        let y = (self.objectives)(&x.view());
        let c = match self.constraints {
            Some(cstrs) => cstrs(&x.view()),
            None => Array2::zeros((x.nrows(), 0)),
        };
        assert_eq!(y.nrows(), x.nrows(), "one objective row per point expected");
        assert_eq!(
            c.nrows(),
            x.nrows(),
            "one constraint row per point expected"
        );
        assert!(
            self.cstr_tol.len() >= c.ncols(),
            "one tolerance per constraint expected"
        );
        let violations = constraint_violations(&y, &c, y.ncols(), &self.cstr_tol);
        Population {
            x,
            y,
            c,
            violations,
        }
    }

    fn projected(&self, x: &ArrayBase<impl Data<Elem = f64>, Ix2>) -> Array2<f64> {
        projected(self.xtypes, self.design_space, x)
    }
}

/// Evaluated points
#[derive(Clone, Debug)]
pub(crate) struct Population {
    /// Points in the internal space, projected on valid values
    pub x: Array2<f64>,
    /// Objective values
    pub y: Array2<f64>,
    /// Constraint values (no column without constraints)
    pub c: Array2<f64>,
    /// Constraint violation of each point, zero when feasible
    /// (see [`crate::moo::pareto::constraint_violations`])
    pub violations: Vec<f64>,
}

impl Population {
    fn select(&self, rows: &[usize]) -> Population {
        Population {
            x: self.x.select(Axis(0), rows),
            y: self.y.select(Axis(0), rows),
            c: self.c.select(Axis(0), rows),
            violations: rows.iter().map(|&i| self.violations[i]).collect(),
        }
    }

    fn append(self, other: Population) -> Population {
        Population {
            x: concatenate![Axis(0), self.x, other.x],
            y: concatenate![Axis(0), self.y, other.y],
            c: concatenate![Axis(0), self.c, other.c],
            violations: [self.violations, other.violations].concat(),
        }
    }

    /// Non-dominated fronts, with box dominance of relative size `eps` if any
    fn fronts(&self, eps: Option<f64>) -> Vec<Vec<usize>> {
        let violations = (self.c.ncols() > 0).then_some(self.violations.as_slice());
        match eps {
            Some(eps) => non_dominated_fronts(&boxes(&self.y, eps), violations),
            None => non_dominated_fronts(&self.y, violations),
        }
    }
}

/// Rows of a population kept by the environmental selection, with their rank (index of their
/// front) and crowding distance in the same order, the criteria of the binary tournament
struct Selection {
    rows: Vec<usize>,
    ranks: Vec<usize>,
    crowding: Vec<f64>,
}

impl Nsga2 {
    /// Minimizes the objectives of `problem` from an initial population made of the `seeds`
    /// (points of the internal space, at most `pop_size` of them used) completed by a Latin
    /// hypercube sampling, or a hierarchical sampling with a design space.
    ///
    /// Returns the first non-dominated front of the final population, without duplicates.
    /// With constraints, it holds only feasible points when some are found, otherwise the
    /// points of smallest violation.
    pub(crate) fn minimize(
        &self,
        problem: &Nsga2Problem,
        seeds: Option<&ArrayView2<f64>>,
        rng: &mut Xoshiro256Plus,
    ) -> Population {
        assert!(self.pop_size > 0, "population size should be positive");
        let xlimits = as_continuous_limits::<f64>(problem.xtypes);
        let dim = xlimits.nrows();
        let mut seen = HashSet::new();

        let seeds = match seeds {
            Some(s) => {
                assert_eq!(s.ncols(), dim, "seeds should be in the internal space");
                problem.projected(&clipped(s, &xlimits))
            }
            None => Array2::zeros((0, dim)),
        };
        let mut rows = unique_rows(&seeds, &mut seen);
        rows.truncate(self.pop_size);
        let seeds = seeds.select(Axis(0), &rows);
        let n_sampled = self.pop_size - seeds.nrows();
        let x = if n_sampled > 0 {
            let sampled = problem.projected(&initial_sample(problem, &xlimits, n_sampled, rng));
            let rows = unique_rows(&sampled, &mut seen);
            concatenate![Axis(0), seeds, sampled.select(Axis(0), &rows)]
        } else {
            seeds
        };

        // the population is kept in the order of the selection, whose ranks and crowding
        // distances are the criteria of the tournament
        let population = problem.evaluate(x);
        let mut selection = select(&population, self.pop_size, self.eps);
        let mut population = population.select(&selection.rows);
        let refinement = self.refinement.as_ref().filter(|_| {
            problem.jacobian.is_some()
                && problem.design_space.is_none()
                && !discrete(problem.xtypes)
                && !objective_subsets(population.y.ncols()).is_empty()
        });
        let mut refine_state = RefineState {
            theta_tol: refinement.map_or(0., |r| r.theta_tol),
            stationary: HashMap::new(),
        };
        for generation in 0..self.n_gen {
            let children = self.offspring(&population, &selection, &xlimits, rng);
            let children = problem.projected(&children);
            // points already evaluated are not evaluated again
            let rows = unique_rows(&children, &mut seen);
            let merged = population.append(problem.evaluate(children.select(Axis(0), &rows)));
            selection = select(&merged, self.pop_size, self.eps);
            population = merged.select(&selection.rows);
            if let Some(refinement) = refinement
                && generation % refinement.every.max(1) == 0
                && let Some(refined) = refine(
                    refinement,
                    &mut refine_state,
                    problem,
                    &xlimits,
                    &population,
                    &selection,
                    &mut seen,
                )
            {
                let merged = population.append(refined);
                selection = select(&merged, self.pop_size, self.eps);
                population = merged.select(&selection.rows);
            }
        }
        let first: Vec<usize> = (0..selection.ranks.len())
            .filter(|&k| selection.ranks[k] == 0)
            .collect();
        let front = population.select(&first);
        if self.eps.is_some() {
            // points sharing a box are not compared by the box dominance
            let exact = front.fronts(None).swap_remove(0);
            front.select(&exact)
        } else {
            front
        }
    }

    /// `pop_size` children of parents chosen by binary tournament, recombined by SBX and mutated
    fn offspring(
        &self,
        population: &Population,
        selection: &Selection,
        xlimits: &Array2<f64>,
        rng: &mut Xoshiro256Plus,
    ) -> Array2<f64> {
        let (n, dim) = population.x.dim();
        let mutation_prob = self.mutation_prob.unwrap_or(1. / dim as f64);
        let tournament = |rng: &mut Xoshiro256Plus| {
            let (i, j) = (rng.gen_range(0..n), rng.gen_range(0..n));
            let better = selection.ranks[i] < selection.ranks[j]
                || (selection.ranks[i] == selection.ranks[j]
                    && selection.crowding[i] > selection.crowding[j]);
            if better { i } else { j }
        };
        let mut children = Array2::zeros((self.pop_size, dim));
        let mut k = 0;
        while k < self.pop_size {
            let mut c1 = population.x.row(tournament(rng)).to_owned();
            let mut c2 = population.x.row(tournament(rng)).to_owned();
            if rng.r#gen::<f64>() < self.crossover_prob {
                sbx(&mut c1, &mut c2, xlimits, self.eta_c, rng);
            }
            for mut child in [c1, c2] {
                if k < self.pop_size {
                    polynomial_mutation(&mut child, xlimits, self.eta_m, mutation_prob, rng);
                    children.row_mut(k).assign(&child);
                    k += 1;
                }
            }
        }
        children
    }
}

/// State of the refinement over the generations
struct RefineState {
    /// Current tolerance on θ (see [`Refinement::theta_tol`])
    theta_tol: f64,
    /// Points (bits of their coordinates) found stationary, for each subset of the objectives
    stationary: HashMap<Vec<u64>, Vec<bool>>,
}

fn key(x: &ArrayView1<f64>) -> Vec<u64> {
    // adding 0 makes -0 and 0 equal
    x.iter().map(|v| (v + 0.).to_bits()).collect()
}

/// Gradient-based refinement of the first front of the selected `population` (see
/// [`crate::moo::nsma`]): returns the points found, if any, already recorded in `seen`
fn refine(
    refinement: &Refinement,
    state: &mut RefineState,
    problem: &Nsga2Problem,
    xlimits: &Array2<f64>,
    population: &Population,
    selection: &Selection,
    seen: &mut HashSet<Vec<u64>>,
) -> Option<Population> {
    let jacobian = problem.jacobian?;
    let m = population.y.ncols();
    let subsets = objective_subsets(m);
    let feasible_first: Vec<usize> = (0..population.x.nrows())
        .filter(|&k| selection.ranks[k] == 0 && population.violations[k] == 0.)
        .collect();
    let finite: Vec<f64> = feasible_first
        .iter()
        .map(|&k| selection.crowding[k])
        .filter(|d| d.is_finite())
        .collect();
    let threshold = quantile(&finite, refinement.crowding_quantile);
    let refined: Vec<usize> = feasible_first
        .into_iter()
        .filter(|&k| selection.crowding[k] >= threshold)
        .collect();

    // objectives divided by their range over the population, variables in the unit hypercube
    let scales: Vec<f64> = (0..m)
        .map(|j| {
            let (lo, hi) = population
                .y
                .column(j)
                .iter()
                .filter(|v| v.is_finite())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                });
            if hi > lo { hi - lo } else { 1. }
        })
        .collect();
    let scaled = |y: &ArrayView1<f64>| Array1::from_shape_fn(m, |j| y[j] / scales[j]);
    let mut f_all = Array2::from_shape_fn(population.y.dim(), |(i, j)| {
        population.y[[i, j]] / scales[j]
    });
    let lower = xlimits.column(0).to_owned();
    let range = &xlimits.column(1) - &xlimits.column(0);

    let mut found: Option<Population> = None;
    let (mut success, mut tried, mut theta_fault) = (false, false, true);
    for &p in &refined {
        for (s, subset) in subsets.iter().enumerate() {
            let start = population.x.row(p);
            if state
                .stationary
                .get(&key(&start))
                .is_some_and(|flags| flags[s])
            {
                continue;
            }
            // a point dominated for the subset by another one is not refined for it
            let target: Vec<f64> = subset.iter().map(|&j| f_all[[p, j]]).collect();
            let others = f_all.select(
                Axis(0),
                &(0..f_all.nrows()).filter(|&i| i != p).collect::<Vec<_>>(),
            );
            if weakly_dominated(&target, &others, subset) {
                continue;
            }
            tried = true;
            let mut x = start.to_owned();
            for _ in 0..refinement.max_iter {
                let Some(jac) = jacobian(&x.view()) else {
                    break;
                };
                let grads = Array2::from_shape_fn((subset.len(), x.len()), |(r, i)| {
                    jac[[subset[r], i]] * range[i] / scales[subset[r]]
                });
                if grads.iter().any(|g| !g.is_finite()) {
                    break;
                }
                let u = Array1::from_shape_fn(x.len(), |i| {
                    if range[i] > 0. {
                        ((x[i] - lower[i]) / range[i]).clamp(0., 1.)
                    } else {
                        0.
                    }
                });
                let (d, theta) = descent_direction(&grads, &u.mapv(|v| -v), &u.mapv(|v| 1. - v));
                if theta >= refinement.theta_stationarity {
                    state
                        .stationary
                        .entry(key(&x.view()))
                        .or_insert_with(|| vec![false; subsets.len()])[s] = true;
                }
                if theta >= state.theta_tol {
                    break;
                }
                theta_fault = false;
                // Armijo-type line search on the front
                let mut alpha = refinement.alpha0;
                let accepted = loop {
                    let x_new = Array1::from_shape_fn(x.len(), |i| {
                        lower[i] + range[i] * (u[i] + alpha * d[i]).clamp(0., 1.)
                    });
                    let x_new = problem.projected(&x_new.insert_axis(Axis(0)));
                    let new = (!seen.contains(&key(&x_new.row(0))))
                        .then(|| problem.evaluate(x_new.clone()));
                    if let Some(new) = new {
                        let f_new = scaled(&new.y.row(0));
                        let relaxed: Vec<f64> = subset
                            .iter()
                            .map(|&j| f_new[j] - refinement.beta * alpha * theta)
                            .collect();
                        if new.violations[0] == 0.
                            && f_new.iter().all(|v| v.is_finite())
                            && !weakly_dominated(&relaxed, &f_all, subset)
                        {
                            break Some((new, f_new));
                        }
                    }
                    alpha *= refinement.delta;
                    if alpha <= refinement.min_alpha {
                        break None;
                    }
                };
                let Some((new, f_new)) = accepted else {
                    break;
                };
                seen.insert(key(&new.x.row(0)));
                x = new.x.row(0).to_owned();
                f_all
                    .push_row(f_new.view())
                    .expect("one value per objective");
                found = Some(match found {
                    Some(points) => points.append(new),
                    None => new,
                });
                success = true;
            }
        }
    }
    if success || (tried && theta_fault) {
        state.theta_tol *= refinement.theta_dec_factor;
    }
    found
}

/// `n` points of the internal space: Latin hypercube sampling, each discrete level having the
/// same probability, or spread over the valid configurations of the design space
fn initial_sample(
    problem: &Nsga2Problem,
    xlimits: &Array2<f64>,
    n: usize,
    rng: &mut Xoshiro256Plus,
) -> Array2<f64> {
    let lhs = Lhs::new(xlimits)
        .kind(LhsKind::Classic)
        .with_rng(Xoshiro256Plus::seed_from_u64(rng.r#gen()));
    match problem.design_space {
        Some(ds) => HierarchicalSampling::new(lhs, ds.clone())
            .with_rng(Xoshiro256Plus::seed_from_u64(rng.r#gen()))
            .sample(n),
        None if discrete(problem.xtypes) => {
            MixintSampling::new(lhs, problem.xtypes.to_vec()).sample(n)
        }
        None => lhs.sample(n),
    }
}

/// Environmental selection of at most `n` rows: fronts are taken in turn while they fit, and the
/// first front that does not fit is cut, keeping its rows of largest crowding distance
fn select(population: &Population, n: usize, eps: Option<f64>) -> Selection {
    let mut selection = Selection {
        rows: vec![],
        ranks: vec![],
        crowding: vec![],
    };
    for (rank, front) in population.fronts(eps).into_iter().enumerate() {
        let room = n - selection.rows.len();
        if room == 0 {
            break;
        }
        // a NaN distance (non finite objectives) is the least preferred
        let distances: Vec<f64> = crowding_distances(&population.y, &front)
            .into_iter()
            .map(|d| if d.is_nan() { f64::NEG_INFINITY } else { d })
            .collect();
        let mut order: Vec<usize> = (0..front.len()).collect();
        if front.len() > room {
            order.sort_by(|&a, &b| distances[b].total_cmp(&distances[a]).then(a.cmp(&b)));
            order.truncate(room);
        }
        for p in order {
            selection.rows.push(front[p]);
            selection.ranks.push(rank);
            selection.crowding.push(distances[p]);
        }
    }
    selection
}

/// Box index of each objective value: `floor((y - min) / (eps * (max - min)))`, `min` and `max`
/// being taken over the finite values of the objective. An objective of zero range has a single
/// box; non finite values stay non finite.
fn boxes(y: &Array2<f64>, eps: f64) -> Array2<f64> {
    let mut boxes = y.clone();
    for mut col in boxes.columns_mut() {
        let (min, max) = col
            .iter()
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let width = eps * (max - min);
        col.mapv_inplace(|v| {
            if !v.is_finite() {
                v
            } else if width > 0. {
                ((v - min) / width).floor()
            } else {
                0.
            }
        });
    }
    boxes
}

/// Indices of the rows of `x` not in `seen`, which records them. Comparisons are exact.
fn unique_rows(x: &Array2<f64>, seen: &mut HashSet<Vec<u64>>) -> Vec<usize> {
    (0..x.nrows())
        .filter(|&i| {
            // adding 0 makes -0 and 0 equal
            let key: Vec<u64> = x.row(i).iter().map(|v| (v + 0.).to_bits()).collect();
            seen.insert(key)
        })
        .collect()
}

fn clipped(x: &ArrayView2<f64>, xlimits: &Array2<f64>) -> Array2<f64> {
    let mut x = x.to_owned();
    for (j, mut col) in x.columns_mut().into_iter().enumerate() {
        col.mapv_inplace(|v| v.clamp(xlimits[[j, 0]], xlimits[[j, 1]]));
    }
    x
}

/// Simulated binary crossover of `c1` and `c2` in place (Deb and Agrawal 1995, with the bounded
/// spread of Deb's NSGA-II implementation): each variable is recombined with probability 0.5,
/// children stay within `xlimits`
fn sbx(
    c1: &mut Array1<f64>,
    c2: &mut Array1<f64>,
    xlimits: &Array2<f64>,
    eta: f64,
    rng: &mut Xoshiro256Plus,
) {
    for j in 0..c1.len() {
        if rng.r#gen::<f64>() >= 0.5 {
            continue;
        }
        let (y1, y2) = (c1[j].min(c2[j]), c1[j].max(c2[j]));
        if y2 - y1 <= 1e-14 {
            continue;
        }
        let (lower, upper) = (xlimits[[j, 0]], xlimits[[j, 1]]);
        let u: f64 = rng.r#gen();
        // spread factor such that children do not cross the bound at `beta`
        let spread = |beta: f64| {
            let alpha = 2. - beta.powf(-(eta + 1.));
            if u <= 1. / alpha {
                (u * alpha).powf(1. / (eta + 1.))
            } else {
                (1. / (2. - u * alpha)).powf(1. / (eta + 1.))
            }
        };
        let low = 0.5 * ((y1 + y2) - spread(1. + 2. * (y1 - lower) / (y2 - y1)) * (y2 - y1));
        let high = 0.5 * ((y1 + y2) + spread(1. + 2. * (upper - y2) / (y2 - y1)) * (y2 - y1));
        let (low, high) = (low.clamp(lower, upper), high.clamp(lower, upper));
        if rng.r#gen::<bool>() {
            (c1[j], c2[j]) = (high, low);
        } else {
            (c1[j], c2[j]) = (low, high);
        }
    }
}

/// Polynomial mutation of `x` in place (Deb's NSGA-II implementation): each variable is mutated
/// with probability `prob` and stays within `xlimits`
fn polynomial_mutation(
    x: &mut Array1<f64>,
    xlimits: &Array2<f64>,
    eta: f64,
    prob: f64,
    rng: &mut Xoshiro256Plus,
) {
    for j in 0..x.len() {
        if rng.r#gen::<f64>() >= prob {
            continue;
        }
        let (lower, upper) = (xlimits[[j, 0]], xlimits[[j, 1]]);
        let range = upper - lower;
        if range <= 0. {
            continue;
        }
        let u: f64 = rng.r#gen();
        let power = 1. / (eta + 1.);
        let delta = if u < 0.5 {
            let xy = 1. - (x[j] - lower) / range;
            let val = 2. * u + (1. - 2. * u) * xy.powf(eta + 1.);
            val.powf(power) - 1.
        } else {
            let xy = 1. - (upper - x[j]) / range;
            let val = 2. * (1. - u) + 2. * (u - 0.5) * xy.powf(eta + 1.);
            1. - val.powf(power)
        };
        x[j] = (x[j] + delta * range).clamp(lower, upper);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moo::hypervolume::hypervolume;
    use crate::moo::pareto::non_dominated_indices;
    use approx::assert_abs_diff_eq;
    use ndarray::{Array, Zip, array, s};
    use std::f64::consts::PI;

    fn floats(dim: usize) -> Vec<XType> {
        vec![XType::Float(0., 1.); dim]
    }

    fn zdt(x: &ArrayView2<f64>, h: fn(f64) -> f64) -> Array2<f64> {
        let d = x.ncols() as f64;
        let mut y = Array2::zeros((x.nrows(), 2));
        Zip::from(y.rows_mut()).and(x.rows()).for_each(|mut y, x| {
            let g = 1. + 9. * x.slice(s![1..]).sum() / (d - 1.);
            y[0] = x[0];
            y[1] = g * h(x[0] / g);
        });
        y
    }

    type ZdtCase<'a> = (BatchFn<'a>, fn(f64) -> f64);

    fn zdt1(x: &ArrayView2<f64>) -> Array2<f64> {
        zdt(x, |r| 1. - r.sqrt())
    }

    fn zdt2(x: &ArrayView2<f64>) -> Array2<f64> {
        zdt(x, |r| 1. - r * r)
    }

    // f2 = g h(f1/g) with h(r) = 1 - sqrt(r) - r sin(10 pi f1): f1 = x1 = r g
    fn zdt3(x: &ArrayView2<f64>) -> Array2<f64> {
        let d = x.ncols() as f64;
        let mut y = Array2::zeros((x.nrows(), 2));
        Zip::from(y.rows_mut()).and(x.rows()).for_each(|mut y, x| {
            let g = 1. + 9. * x.slice(s![1..]).sum() / (d - 1.);
            let r = x[0] / g;
            y[0] = x[0];
            y[1] = g * (1. - r.sqrt() - r * (10. * PI * x[0]).sin());
        });
        y
    }

    fn dtlz2(x: &ArrayView2<f64>, n_obj: usize) -> Array2<f64> {
        let mut y = Array2::zeros((x.nrows(), n_obj));
        Zip::from(y.rows_mut()).and(x.rows()).for_each(|mut y, x| {
            let g: f64 = x
                .slice(s![n_obj - 1..])
                .iter()
                .map(|v| (v - 0.5).powi(2))
                .sum();
            for k in 0..n_obj {
                let mut f = 1. + g;
                for j in 0..n_obj - 1 - k {
                    f *= (x[j] * PI / 2.).cos();
                }
                if k > 0 {
                    f *= (x[n_obj - 1 - k] * PI / 2.).sin();
                }
                y[k] = f;
            }
        });
        y
    }

    /// Hypervolume wrt `ref_point` of the true front of a ZDT problem, from a dense sampling of
    /// `f1 -> f2` over [0, 1]
    fn zdt_front_hv(f2: impl Fn(f64) -> f64, ref_point: &Array1<f64>) -> f64 {
        let f1 = Array::linspace(0., 1., 10001);
        let front = Array2::from_shape_fn(
            (f1.len(), 2),
            |(i, k)| {
                if k == 0 { f1[i] } else { f2(f1[i]) }
            },
        );
        // dominated points of the sampling (ZDT3) do not contribute
        hypervolume(&front, ref_point)
    }

    fn solve(nsga2: &Nsga2, objectives: BatchFn, xtypes: &[XType], seed: u64) -> Population {
        let problem = Nsga2Problem {
            objectives,
            constraints: None,
            cstr_tol: Array1::zeros(0),
            xtypes,
            design_space: None,
            jacobian: None,
        };
        nsga2.minimize(&problem, None, &mut Xoshiro256Plus::seed_from_u64(seed))
    }

    fn assert_hv_close(front: &Population, true_hv: f64, ref_point: &Array1<f64>, rtol: f64) {
        let hv = hypervolume(&front.y, ref_point);
        assert!(
            (true_hv - hv) / true_hv < rtol,
            "hypervolume {hv} too far from the true front's {true_hv}"
        );
    }

    fn assert_non_dominated(front: &Population) {
        assert_eq!(
            non_dominated_indices(&front.y),
            (0..front.y.nrows()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_nsga2_zdt() {
        let nsga2 = Nsga2 {
            n_gen: 200,
            ..Nsga2::default()
        };
        let ref_point = array![1.1, 1.1];
        // objectives and true front f1 -> f2
        let problems: [ZdtCase; 3] = [
            (&zdt1, |f| 1. - f.sqrt()),
            (&zdt2, |f| 1. - f * f),
            (&zdt3, |f| 1. - f.sqrt() - f * (10. * PI * f).sin()),
        ];
        for (objectives, f2) in problems {
            let front = solve(&nsga2, objectives, &floats(10), 42);
            assert!(front.y.nrows() > 50, "front of {} points", front.y.nrows());
            assert_non_dominated(&front);
            assert_hv_close(&front, zdt_front_hv(f2, &ref_point), &ref_point, 0.02);
        }
    }

    /// Jacobian of ZDT1 (rows f1, f2), not finite at x0 = 0
    fn zdt1_jacobian(x: &ArrayView1<f64>) -> Option<Array2<f64>> {
        let d = x.len();
        let g = 1. + 9. * x.slice(s![1..]).sum() / (d - 1) as f64;
        let mut jac = Array2::zeros((2, d));
        jac[[0, 0]] = 1.;
        jac[[1, 0]] = -0.5 * (g / x[0]).sqrt();
        let dg = 1. - 0.5 * (x[0] / g).sqrt();
        for i in 1..d {
            jac[[1, i]] = dg * 9. / (d - 1) as f64;
        }
        Some(jac)
    }

    #[test]
    fn test_nsma_refinement_zdt1() {
        // 30 variables and 20 generations: NSGA-II alone stays far from the front, the
        // gradient refinement brings it much closer
        let ref_point = array![1.1, 1.1];
        let true_hv = zdt_front_hv(|f| 1. - f.sqrt(), &ref_point);
        let xtypes = floats(30);
        let nsga2 = Nsga2 {
            n_gen: 20,
            refinement: Some(Refinement::default()),
            ..Nsga2::default()
        };
        for seed in [0, 1, 2] {
            let run = |jacobian: Option<JacobianFn>| {
                let problem = Nsga2Problem {
                    objectives: &zdt1,
                    constraints: None,
                    cstr_tol: Array1::zeros(0),
                    xtypes: &xtypes,
                    design_space: None,
                    jacobian,
                };
                nsga2.minimize(&problem, None, &mut Xoshiro256Plus::seed_from_u64(seed))
            };
            let plain = run(None);
            let refined = run(Some(&zdt1_jacobian));
            assert_non_dominated(&refined);
            let (hv_plain, hv_refined) = (
                hypervolume(&plain.y, &ref_point),
                hypervolume(&refined.y, &ref_point),
            );
            println!("seed {seed}: hypervolume {hv_plain} -> {hv_refined} (front {true_hv})");
            assert!(
                hv_refined > hv_plain + 0.1 * (true_hv - hv_plain),
                "seed {seed}: hypervolume {hv_plain} -> {hv_refined} (front {true_hv})"
            );
        }
    }

    #[test]
    fn test_nsma_refinement_not_done_without_jacobian_or_with_discrete_variables() {
        let nsga2 = Nsga2 {
            n_gen: 10,
            refinement: Some(Refinement::default()),
            ..Nsga2::default()
        };
        let plain = Nsga2 {
            n_gen: 10,
            ..Nsga2::default()
        };
        let mut xtypes = floats(5);
        let same = |xtypes: &[XType], jacobian: Option<JacobianFn>| {
            let problem = Nsga2Problem {
                objectives: &zdt1,
                constraints: None,
                cstr_tol: Array1::zeros(0),
                xtypes,
                design_space: None,
                jacobian,
            };
            let a = nsga2.minimize(&problem, None, &mut Xoshiro256Plus::seed_from_u64(3));
            let b = plain.minimize(&problem, None, &mut Xoshiro256Plus::seed_from_u64(3));
            a.x == b.x
        };
        assert!(same(&xtypes, None));
        xtypes[4] = XType::Int(0, 3);
        assert!(same(&xtypes, Some(&zdt1_jacobian)));
    }

    #[test]
    fn test_nsga2_dtlz2() {
        let nsga2 = Nsga2 {
            n_gen: 200,
            ..Nsga2::default()
        };
        // The true front is the unit sphere in the positive orthant. A finite front misses part
        // of its hypervolume: 100 points evenly spread on it miss 0.9 % with 2 objectives, 105
        // points (simplex lattice projected on the sphere) miss 7.2 % with 3 objectives.
        for (n_obj, orthant_volume, rtol) in [(2, PI / 4., 0.02), (3, PI / 6., 0.2)] {
            let ref_point = Array1::from_elem(n_obj, 1.1);
            let true_hv = 1.1f64.powi(n_obj as i32) - orthant_volume;
            let objectives = |x: &ArrayView2<f64>| dtlz2(x, n_obj);
            let front = solve(&nsga2, &objectives, &floats(n_obj + 4), 42);
            assert_non_dominated(&front);
            let radii = front.y.map_axis(Axis(1), |y| y.dot(&y).sqrt());
            assert!(radii.mean().unwrap() < 1.02, "radii {radii}");
            assert_hv_close(&front, true_hv, &ref_point, rtol);
        }
    }

    // OSY (Osyczka and Kundu 1995): 6 variables, 6 constraints, the front lies on constraint
    // boundaries and spans f1 in [-274, -42]
    #[test]
    fn test_nsga2_constrained_osy() {
        let objectives = |x: &ArrayView2<f64>| {
            let mut y = Array2::zeros((x.nrows(), 2));
            Zip::from(y.rows_mut()).and(x.rows()).for_each(|mut y, x| {
                y[0] = -(25. * (x[0] - 2.).powi(2)
                    + (x[1] - 2.).powi(2)
                    + (x[2] - 1.).powi(2)
                    + (x[3] - 4.).powi(2)
                    + (x[4] - 1.).powi(2));
                y[1] = x.dot(&x);
            });
            y
        };
        let constraints = |x: &ArrayView2<f64>| {
            let mut c = Array2::zeros((x.nrows(), 6));
            Zip::from(c.rows_mut()).and(x.rows()).for_each(|mut c, x| {
                c[0] = 2. - x[0] - x[1];
                c[1] = x[0] + x[1] - 6.;
                c[2] = x[1] - x[0] - 2.;
                c[3] = x[0] - 3. * x[1] - 2.;
                c[4] = (x[2] - 3.).powi(2) + x[3] - 4.;
                c[5] = 4. - (x[4] - 3.).powi(2) - x[5];
            });
            c
        };
        let xtypes = [
            XType::Float(0., 10.),
            XType::Float(0., 10.),
            XType::Float(1., 5.),
            XType::Float(0., 6.),
            XType::Float(1., 5.),
            XType::Float(0., 10.),
        ];
        let problem = Nsga2Problem {
            objectives: &objectives,
            constraints: Some(&constraints),
            cstr_tol: Array1::zeros(6),
            xtypes: &xtypes,
            design_space: None,
            jacobian: None,
        };
        let nsga2 = Nsga2 {
            n_gen: 200,
            ..Nsga2::default()
        };
        let front = nsga2.minimize(&problem, None, &mut Xoshiro256Plus::seed_from_u64(42));
        assert!(front.y.nrows() > 20, "front of {} points", front.y.nrows());
        assert!(front.violations.iter().all(|&v| v == 0.));
        assert!(front.c.iter().all(|&c| c <= 0.));
        assert_eq!(front.c, constraints(&front.x.view()));
        let f1 = front.y.column(0);
        let (min, max) = (
            f1.fold(f64::INFINITY, |a, &b| a.min(b)),
            f1.fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
        );
        assert!(min < -200. && max > -60., "f1 in [{min}, {max}]");
    }

    #[test]
    fn test_nsga2_infeasible_problem() {
        // c = 1 - x0 >= 1 - 0.5: no feasible point, the smallest violation is at x0 = 0.5
        let objectives = |x: &ArrayView2<f64>| x.to_owned();
        let constraints = |x: &ArrayView2<f64>| x.slice(s![.., 0..1]).mapv(|v| 1. - v);
        let xtypes = [XType::Float(0., 0.5), XType::Float(0., 1.)];
        let problem = Nsga2Problem {
            objectives: &objectives,
            constraints: Some(&constraints),
            cstr_tol: Array1::zeros(1),
            xtypes: &xtypes,
            design_space: None,
            jacobian: None,
        };
        let nsga2 = Nsga2 {
            pop_size: 20,
            n_gen: 50,
            ..Nsga2::default()
        };
        let front = nsga2.minimize(&problem, None, &mut Xoshiro256Plus::seed_from_u64(0));
        assert!(front.violations.iter().all(|&v| v > 0.));
        assert_abs_diff_eq!(
            front.x.column(0).to_owned(),
            Array1::from_elem(front.x.nrows(), 0.5),
            epsilon = 1e-3
        );
    }

    // x0 float in [0, 1], x1 integer in [0, 4], x2 enum of 3 levels: levels 1 and 2 add 0.5 to
    // both objectives, so the front has level 0 and f1 + f2 = 2
    #[test]
    fn test_nsga2_mixed_integer() {
        let xtypes = [XType::Float(0., 1.), XType::Int(0, 4), XType::Enum(3)];
        let objectives = |x: &ArrayView2<f64>| {
            let mut y = Array2::zeros((x.nrows(), 2));
            Zip::from(y.rows_mut()).and(x.rows()).for_each(|mut y, x| {
                assert_eq!(
                    x.slice(s![2..]).sum(),
                    1.,
                    "points are cast before evaluation"
                );
                let penalty = 0.5 * (1. - x[2]);
                y[0] = x[0] + 0.25 * x[1] + penalty;
                y[1] = (1. - x[0]) + 0.25 * (4. - x[1]) + penalty;
            });
            y
        };
        let nsga2 = Nsga2 {
            pop_size: 50,
            n_gen: 50,
            ..Nsga2::default()
        };
        let front = solve(&nsga2, &objectives, &xtypes, 42);
        assert!(front.x.nrows() > 10);
        for x in front.x.rows() {
            assert!(x[1] == x[1].round() && (0. ..=4.).contains(&x[1]), "x {x}");
            assert_eq!(x.slice(s![2..]), array![1., 0., 0.]);
        }
        assert_abs_diff_eq!(
            front.y.sum_axis(Axis(1)),
            Array1::from_elem(front.y.nrows(), 2.),
            epsilon = 1e-12
        );
    }

    // x2 is included only when the enum x0 is at level 1: points stay corrected
    #[test]
    fn test_nsga2_design_space() {
        let xtypes = [XType::Enum(2), XType::Float(0., 1.), XType::Float(0., 1.)];
        let mut ds = DesignSpace::new(&xtypes);
        ds.decreed_var(2, 0, &[1.]).unwrap();
        // relaxed columns: x0 level 0, x0 level 1, x1, x2
        let objectives = |x: &ArrayView2<f64>| {
            let mut y = Array2::zeros((x.nrows(), 2));
            Zip::from(y.rows_mut()).and(x.rows()).for_each(|mut y, x| {
                let extra = if x[1] == 1. { x[3] } else { 0.25 };
                y[0] = x[2] + extra;
                y[1] = 1. - x[2] + extra;
            });
            y
        };
        let problem = Nsga2Problem {
            objectives: &objectives,
            constraints: None,
            cstr_tol: Array1::zeros(0),
            xtypes: &xtypes,
            design_space: Some(&ds),
            jacobian: None,
        };
        let nsga2 = Nsga2 {
            pop_size: 40,
            n_gen: 30,
            ..Nsga2::default()
        };
        let front = nsga2.minimize(&problem, None, &mut Xoshiro256Plus::seed_from_u64(42));
        assert_eq!(projected(&xtypes, Some(&ds), &front.x), front.x);
        // level 1 with x2 = 0 dominates level 0
        assert!(
            front.x.rows().into_iter().all(|x| x[1] == 1.),
            "x {}",
            front.x
        );
        assert!(front.x.column(3).iter().all(|&v| v < 0.05), "x {}", front.x);
    }

    #[test]
    fn test_nsga2_seeds() {
        let seeds = array![
            [0.2, 0., 0., 0.],
            [0.5, 0., 0., 0.],
            [0.8, 0., 0., 0.],
            [0.8, 0., 0., 0.],
            [1.5, -1., 0., 0.]
        ];
        let problem = Nsga2Problem {
            objectives: &zdt1,
            constraints: None,
            cstr_tol: Array1::zeros(0),
            xtypes: &floats(4),
            design_space: None,
            jacobian: None,
        };
        let nsga2 = Nsga2 {
            pop_size: 10,
            n_gen: 0,
            ..Nsga2::default()
        };
        let front = nsga2.minimize(
            &problem,
            Some(&seeds.view()),
            &mut Xoshiro256Plus::seed_from_u64(0),
        );
        // seeds are on the true front (the last one once clipped), without duplicates
        for seed in [
            [0.2, 0., 0., 0.],
            [0.5, 0., 0., 0.],
            [0.8, 0., 0., 0.],
            [1., 0., 0., 0.],
        ] {
            let n = front
                .x
                .rows()
                .into_iter()
                .filter(|x| x == Array1::from(seed.to_vec()))
                .count();
            assert_eq!(n, 1, "seed {seed:?} in front {}", front.x);
        }
    }

    #[test]
    fn test_nsga2_reproducible() {
        let nsga2 = Nsga2 {
            pop_size: 20,
            n_gen: 10,
            ..Nsga2::default()
        };
        let front = |seed| solve(&nsga2, &zdt1, &floats(5), seed).x;
        assert_eq!(front(7), front(7));
        assert_ne!(front(7), front(8));
    }

    // f1 = x0 - 1e-5 x1 and f2 = 1 - sqrt(x0) + x1: at x0 = 0, x1 trades a negligible f1 gain for
    // a large f2 loss, a tail of the exact front which box dominance removes
    #[test]
    fn test_nsga2_box_dominance() {
        let objectives = |x: &ArrayView2<f64>| {
            let mut y = Array2::zeros((x.nrows(), 2));
            Zip::from(y.rows_mut()).and(x.rows()).for_each(|mut y, x| {
                y[0] = x[0] - 1e-5 * x[1];
                y[1] = 1. - x[0].sqrt() + x[1];
            });
            y
        };
        let tail = |eps| {
            let nsga2 = Nsga2 {
                pop_size: 50,
                n_gen: 100,
                eps,
                ..Nsga2::default()
            };
            let front = solve(&nsga2, &objectives, &floats(2), 42);
            assert_non_dominated(&front);
            front.y.column(1).iter().filter(|&&f2| f2 > 1.01).count()
        };
        assert!(tail(None) > 5, "tail of {} points", tail(None));
        assert_eq!(tail(Some(1e-3)), 0);
    }

    #[test]
    fn test_boxes() {
        let y = array![[0., 5.], [0.25, 5.], [1., 5.], [f64::NAN, 5.]];
        let b = boxes(&y, 0.5);
        assert_eq!(b.column(0).slice(s![..3]), array![0., 0., 2.]);
        assert!(b[[3, 0]].is_nan());
        assert_eq!(b.column(1), array![0., 0., 0., 0.]);
    }

    #[test]
    fn test_select_cuts_by_crowding() {
        // one front of 5 points on a line, cut to 3: the extremes and the most isolated point
        let y = array![[0., 1.], [0.1, 0.9], [0.2, 0.8], [0.6, 0.4], [1., 0.]];
        let population = Population {
            x: y.clone(),
            c: Array2::zeros((5, 0)),
            violations: vec![0.; 5],
            y,
        };
        let selection = select(&population, 3, None);
        assert_eq!(selection.rows, vec![0, 4, 3]);
        assert_eq!(selection.ranks, vec![0; 3]);
        assert_eq!(selection.crowding[..2], [f64::INFINITY; 2]);
        assert_abs_diff_eq!(selection.crowding[2], 1.6, epsilon = 1e-12);

        let selection = select(&population, 10, None);
        assert_eq!(selection.rows, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn test_operators_stay_in_bounds() {
        let xlimits = array![[0., 1.], [-2., 2.], [3., 3.]];
        let mut rng = Xoshiro256Plus::seed_from_u64(0);
        let in_bounds = |x: &Array1<f64>| {
            x.iter()
                .zip(xlimits.rows())
                .all(|(v, l)| l[0] <= *v && *v <= l[1])
        };
        for _ in 0..1000 {
            let mut c1 = array![rng.r#gen::<f64>(), 4. * rng.r#gen::<f64>() - 2., 3.];
            let mut c2 = array![1., -2., 3.];
            sbx(&mut c1, &mut c2, &xlimits, 20., &mut rng);
            assert!(in_bounds(&c1) && in_bounds(&c2), "{c1} {c2}");
            polynomial_mutation(&mut c1, &xlimits, 20., 1., &mut rng);
            assert!(in_bounds(&c1), "{c1}");
        }
    }
}
