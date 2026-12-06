//! Infill within each configuration of a hierarchical design space.
//!
//! A *configuration* is a combination of values of the meta variables (see
//! [`egobox_moe::Role::META`]): it decides which variables are included and
//! which values they can take. A continuous meta variable takes one of its
//! intervals (see [`DesignSpace::intervals`]) rather than a value. Each local
//! search of the infill criterion stays within one configuration: it
//! optimizes the included variables that are not discrete meta variables, the
//! others keeping the values of the configuration's anchor point. Continuous
//! meta variables are optimized within the interval of the configuration.
//! Configurations are alternatives: the best criterion value wins (see
//! `optimize_infill_criterion_in_configurations`).

use super::multistart::{ConfigurationMultiStarter, MultiStarter};
use crate::EgorSolver;
use crate::types::*;

use egobox_moe::{DesignSpace, Role, XType};
use log::info;
use ndarray::{Array1, Array2, ArrayBase, ArrayView1, Axis, Data, Ix2};
use ndarray_rand::rand::seq::index;
use ndarray_rand::rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;
use serde::{Serialize, de::DeserializeOwned};

/// Maximum number of configurations enumerated: above it, the infill criterion
/// is optimized over the whole space, as without configurations
const MAX_CONFIGURATIONS: usize = 1000;
/// Maximum number of configurations searched by one infill optimization
const MAX_SEARCHED: usize = 10;
/// Number of searched configurations taken from the best training points, when
/// there are more than [`MAX_SEARCHED`] configurations (the others are random)
const N_BEST_SEARCHED: usize = 5;

/// A local search of the infill criterion within one configuration
pub(crate) struct ConfigurationSearch {
    /// Internal (unfolded) columns optimized: those of the included variables
    /// that are not discrete meta variables. Empty when there is nothing to
    /// optimize.
    pub active: Vec<usize>,
    /// Point of the configuration, in the internal space, giving the values of
    /// the other columns: its best training point, or a sampled point
    pub anchor: Array1<f64>,
    /// Starting points of the local search, within the configuration
    pub multistarter: Box<dyn MultiStarter + Send>,
}

/// Internal columns of each variable: (first column, number of columns)
pub(crate) fn columns(xtypes: &[XType]) -> Vec<(usize, usize)> {
    let mut start = 0;
    xtypes
        .iter()
        .map(|xtype| {
            let width = match xtype {
                XType::Enum(n) => *n,
                _ => 1,
            };
            start += width;
            (start - width, width)
        })
        .collect()
}

/// Indices of the meta variables of `ds`
fn meta_variables(ds: &DesignSpace) -> Vec<usize> {
    (0..ds.xtypes().len())
        .filter(|&i| ds.role(i).contains(Role::META))
        .collect()
}

/// Whether variable `i` of `ds` is continuous
fn is_continuous(ds: &DesignSpace, i: usize) -> bool {
    matches!(ds.xtypes()[i], XType::Float(_, _))
}

/// Index of the interval holding `v` among the `intervals` of a continuous
/// variable (see [`DesignSpace::intervals`])
fn interval_index(intervals: &[(f64, f64)], v: f64) -> usize {
    intervals[1..].iter().take_while(|(a, _)| *a <= v).count()
}

/// `xlimits`, in the internal space, with the row of each continuous variable
/// of `values` restricted to the interval holding its value. The interval is
/// closed: the end of an interval that is not the last one belongs to the
/// next one, so the bound is the value just below it.
pub(crate) fn restricted_to_intervals(
    ds: &DesignSpace,
    xlimits: &Array2<f64>,
    values: &[(usize, f64)],
) -> Array2<f64> {
    let cols = columns(ds.xtypes());
    let mut limits = xlimits.to_owned();
    for &(i, v) in values {
        let intervals = ds.intervals(i);
        if intervals.len() < 2 {
            continue;
        }
        let k = interval_index(&intervals, v);
        let (a, b) = intervals[k];
        let b = if k + 1 < intervals.len() {
            b.next_down()
        } else {
            b
        };
        limits[[cols[i].0, 0]] = a;
        limits[[cols[i].0, 1]] = b;
    }
    limits
}

/// Values of the included continuous meta variables at the valid point `x`
/// given in folded space
pub(crate) fn continuous_meta_values(ds: &DesignSpace, x: ArrayView1<f64>) -> Vec<(usize, f64)> {
    let (_, included) = ds
        .correct_get_included(&x.insert_axis(Axis(0)))
        .expect("valid point");
    meta_variables(ds)
        .into_iter()
        .filter(|&i| is_continuous(ds, i) && included[[0, i]])
        .map(|i| (i, x[i]))
        .collect()
}

/// A linear constraint `x[other] + offset - x[var] <= 0` of the infill
/// optimization, from an order relation of the design space (see
/// `DesignSpace::at_least`), on internal columns
pub(crate) struct RelationCstr {
    /// Internal column of the variable giving the lower bound
    pub other: usize,
    /// Internal column of the bounded variable
    pub var: usize,
    pub offset: f64,
}

/// Linear constraints of the order relations of `ds` for a local search of the
/// `active` internal columns from the internal point `anchor`: those whose two
/// variables are included at the anchor and which involve an active column.
///
/// Inclusion must stay that of the anchor during the search, i.e. no discrete
/// meta variable is optimized (configuration searches, where continuous meta
/// variables stay within an interval): otherwise none is returned, the
/// correction alone enforcing the relations.
pub(crate) fn relation_constraints(
    ds: &DesignSpace,
    active: &[usize],
    anchor: &[f64],
) -> Vec<RelationCstr> {
    if ds.order_relations().is_empty() {
        return vec![];
    }
    let cols = columns(ds.xtypes());
    let meta_active = meta_variables(ds).iter().any(|&i| {
        if is_continuous(ds, i) {
            return false;
        }
        let (start, width) = cols[i];
        (start..start + width).any(|c| active.contains(&c))
    });
    if meta_active {
        return vec![];
    }
    let (_, included) = ds
        .correct_get_included_unfolded(
            &ndarray::ArrayView2::from_shape((1, anchor.len()), anchor).unwrap(),
        )
        .expect("valid anchor");
    ds.order_relations()
        .iter()
        .filter(|r| included[[0, r.var]] && included[[0, r.other]])
        .map(|r| RelationCstr {
            other: cols[r.other].0,
            var: cols[r.var].0,
            offset: r.offset,
        })
        .filter(|c| active.contains(&c.other) || active.contains(&c.var))
        .collect()
}

/// Internal columns of the included variables that are not discrete meta
/// variables, at the valid point `x` given in folded space
pub(crate) fn active_columns(ds: &DesignSpace, x: ArrayView1<f64>) -> Vec<usize> {
    let (_, included) = ds
        .correct_get_included(&x.insert_axis(Axis(0)))
        .expect("valid point");
    let meta = meta_variables(ds);
    columns(ds.xtypes())
        .into_iter()
        .enumerate()
        .filter(|(i, _)| included[[0, *i]] && (!meta.contains(i) || is_continuous(ds, *i)))
        .flat_map(|(_, (start, width))| start..start + width)
        .collect()
}

impl<SB, C> EgorSolver<SB, C>
where
    SB: SurrogateBuilder + Serialize + DeserializeOwned,
    C: CstrFn,
{
    /// Local searches of the infill criterion, one per searched configuration
    /// of the meta variables, given the evaluated data.
    ///
    /// `None` without hierarchical design space, or when there are too many
    /// configurations to enumerate: the infill criterion is then optimized
    /// over the whole space. No random number is drawn in that case.
    ///
    /// The searches replace CoEGO's activity: CoEGO is rejected with a design
    /// space, so the two never apply together.
    pub(crate) fn configuration_searches(
        &self,
        x_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        y_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        c_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        cstr_tol: &Array1<f64>,
        rng: &mut Xoshiro256Plus,
    ) -> Option<Vec<ConfigurationSearch>> {
        let ds = self.config.design_space.as_ref()?;
        let Some(configurations) = ds.meta_configurations(MAX_CONFIGURATIONS) else {
            info!(
                "More than {MAX_CONFIGURATIONS} configurations: infill criterion optimized over the whole space"
            );
            return None;
        };
        let meta = meta_variables(ds);
        let intervals: Vec<Vec<(f64, f64)>> = meta.iter().map(|&i| ds.intervals(i)).collect();
        // Values of the meta variables, interval indices for continuous ones
        let key = |x: ArrayView1<f64>| -> Vec<f64> {
            meta.iter()
                .zip(&intervals)
                .map(|(&i, intervals)| {
                    if intervals.is_empty() {
                        x[i]
                    } else {
                        interval_index(intervals, x[i]) as f64
                    }
                })
                .collect()
        };

        // Evaluated points of each configuration
        let keys: Vec<Vec<f64>> = configurations.iter().map(|c| key(c.view())).collect();
        let mut rows: Vec<Vec<usize>> = vec![vec![]; configurations.len()];
        let x_folded = self.config.to_user_space(x_data);
        for (r, x) in x_folded.rows().into_iter().enumerate() {
            let k = key(x);
            if let Some(c) = keys.iter().position(|ck| *ck == k) {
                rows[c].push(r);
            }
        }
        // Best evaluated point of each configuration, if any
        let best: Vec<Option<usize>> = rows
            .iter()
            .map(|rs| {
                (!rs.is_empty()).then(|| {
                    let y = y_data.select(Axis(0), rs);
                    let c = c_data.select(Axis(0), rs);
                    rs[self.observed_best_index(&y, &c, cstr_tol)]
                })
            })
            .collect();

        let searched = self.searched_configurations(&best, y_data, c_data, cstr_tol, rng);
        let searches = searched
            .into_iter()
            .map(|c| {
                let configuration = &configurations[c];
                // Included meta variables fixed to the configuration's values
                let (_, included) = ds
                    .correct_get_included(&configuration.view().insert_axis(Axis(0)))
                    .expect("valid configuration");
                let fixed: Vec<(usize, f64)> = meta
                    .iter()
                    .filter(|&&i| included[[0, i]])
                    .map(|&i| (i, configuration[i]))
                    .collect();
                let mut multistarter = ConfigurationMultiStarter::new(
                    &self.xlimits,
                    ds,
                    &fixed,
                    Xoshiro256Plus::seed_from_u64(rng.r#gen()),
                );
                let anchor = match best[c] {
                    Some(r) => x_data.row(r).to_owned(),
                    None => multistarter.sample_one(),
                };
                multistarter.set_anchor(anchor.clone());
                ConfigurationSearch {
                    active: active_columns(ds, configuration.view()),
                    anchor,
                    multistarter: Box::new(multistarter),
                }
            })
            .collect();
        Some(searches)
    }

    /// Indices of the configurations searched: all of them when they are at
    /// most [`MAX_SEARCHED`], otherwise those of the [`N_BEST_SEARCHED`] best
    /// evaluated points (`best` gives the best evaluated point of each
    /// configuration) completed with random ones
    fn searched_configurations(
        &self,
        best: &[Option<usize>],
        y_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        c_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        cstr_tol: &Array1<f64>,
        rng: &mut Xoshiro256Plus,
    ) -> Vec<usize> {
        let n = best.len();
        if n <= MAX_SEARCHED {
            return (0..n).collect();
        }
        // Configurations ranked by their best evaluated point
        let mut candidates: Vec<(usize, usize)> = best
            .iter()
            .enumerate()
            .filter_map(|(c, r)| r.map(|r| (c, r)))
            .collect();
        let mut searched = vec![];
        while searched.len() < N_BEST_SEARCHED && !candidates.is_empty() {
            let rows: Vec<usize> = candidates.iter().map(|(_, r)| *r).collect();
            let y = y_data.select(Axis(0), &rows);
            let c = c_data.select(Axis(0), &rows);
            let k = self.observed_best_index(&y, &c, cstr_tol);
            searched.push(candidates.remove(k).0);
        }
        // Completed with random other configurations
        let others: Vec<usize> = (0..n).filter(|c| !searched.contains(c)).collect();
        let n_random = (MAX_SEARCHED - searched.len()).min(others.len());
        searched.extend(
            index::sample(rng, others.len(), n_random)
                .iter()
                .map(|k| others[k]),
        );
        searched
    }
}

/// Configuration of a single point: its active columns, for local searches
/// around it (TREGO's local step)
pub(crate) fn local_configuration_search(
    ds: &DesignSpace,
    x: &Array1<f64>,
    x_folded: ArrayView1<f64>,
    multistarter: Box<dyn MultiStarter + Send>,
) -> ConfigurationSearch {
    ConfigurationSearch {
        active: active_columns(ds, x_folded),
        anchor: x.to_owned(),
        multistarter,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cstr, EgorConfig};
    use egobox_doe::{Lhs, SamplingMethod};
    use egobox_moe::{HierarchicalSampling, MixintGpMixtureParams, as_continuous_limits};
    use ndarray::array;
    use std::collections::HashSet;

    type Solver = EgorSolver<MixintGpMixtureParams, Cstr>;

    fn solver(ds: &DesignSpace) -> Solver {
        let config = EgorConfig::default()
            .design_space(Some(ds.clone()))
            .check()
            .unwrap();
        EgorSolver::new(config)
    }

    /// The MLP design space of the reference: optimizer (2 levels) and layers
    /// (1 to 3) are meta, no 3 layers with Adam, no 40 or 45 units with ASGD
    fn mlp() -> DesignSpace {
        let units = XType::Ord(vec![25., 30., 35., 40., 45.]);
        let float = XType::Float(0., 1.);
        let mut ds = DesignSpace::new(&[
            float.clone(),    // 0: learning rate (column 0)
            XType::Enum(3),   // 1: activation (columns 1 to 3)
            XType::Enum(2),   // 2: optimizer (columns 4, 5)
            float.clone(),    // 3: ASGD decay (column 6)
            float.clone(),    // 4: ASGD power update (column 7)
            float.clone(),    // 5: ASGD average start (column 8)
            float.clone(),    // 6: Adam running average 1 (column 9)
            float.clone(),    // 7: Adam running average 2 (column 10)
            float,            // 8: Adam numerical stability (column 11)
            XType::Int(1, 3), // 9: layers (column 12)
            units.clone(),    // 10: units of layer 1 (column 13)
            units.clone(),    // 11: units of layer 2 (column 14)
            units,            // 12: units of layer 3 (column 15)
        ]);
        for var in 3..=5 {
            ds.decreed_var(var, 2, &[0.]).unwrap();
        }
        for var in 6..=8 {
            ds.decreed_var(var, 2, &[1.]).unwrap();
        }
        ds.decreed_var(10, 9, &[1., 2., 3.])
            .unwrap()
            .decreed_var(11, 9, &[2., 3.])
            .unwrap()
            .decreed_var(12, 9, &[3.])
            .unwrap()
            .forbid(9, &[3.], 2, &[1.])
            .unwrap();
        for var in 10..=12 {
            ds.forbid(var, &[40., 45.], 2, &[0.]).unwrap();
        }
        ds
    }

    /// `n` valid points of `ds` in the internal space
    fn sample(ds: &DesignSpace, n: usize) -> Array2<f64> {
        let lhs = Lhs::new(&as_continuous_limits::<f64>(ds.xtypes()))
            .with_rng(Xoshiro256Plus::seed_from_u64(0));
        HierarchicalSampling::new(lhs, ds.clone())
            .with_rng(Xoshiro256Plus::seed_from_u64(0))
            .sample(n)
    }

    #[test]
    fn test_mlp_configuration_searches() {
        let ds = mlp();
        let solver = solver(&ds);
        let x_data = sample(&ds, 20);
        // Objective: the learning rate
        let y_data = x_data.column(0).to_owned().insert_axis(Axis(1));
        let c_data = Array2::zeros((20, 0));
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let mut searches = solver
            .configuration_searches(&x_data, &y_data, &c_data, &Array1::zeros(0), &mut rng)
            .unwrap();

        // One search per configuration: ASGD with 1 to 3 layers, Adam with 1 or 2
        assert_eq!(searches.len(), 5);
        let configurations: HashSet<(usize, usize)> = searches
            .iter()
            .map(|g| (g.anchor[5] as usize, g.anchor[12] as usize))
            .collect();
        assert_eq!(
            configurations,
            HashSet::from([(0, 1), (0, 2), (0, 3), (1, 1), (1, 2)])
        );
        for search in searches.iter_mut() {
            // Anchors are valid points
            let anchor = search.anchor.clone().insert_axis(Axis(0));
            assert_eq!(solver.projected(&anchor), anchor);
            // Anchors are the best evaluated points of their configuration
            let same: Vec<f64> = x_data
                .rows()
                .into_iter()
                .filter(|x| x[5] == search.anchor[5] && x[12] == search.anchor[12])
                .map(|x| x[0])
                .collect();
            if let Some(best) = same.iter().cloned().reduce(f64::min) {
                assert_eq!(search.anchor[0], best);
            }
            // Optimized columns: included variables that are not meta
            let adam = search.anchor[5] == 1.;
            let layers = search.anchor[12] as usize;
            let mut expected = vec![0, 1, 2, 3];
            expected.extend(if adam { [9, 10, 11] } else { [6, 7, 8] });
            expected.extend(13..13 + layers);
            assert_eq!(search.active, expected);
            // Starting points: the anchor first, then points of the configuration
            let starts = search.multistarter.multistart(4, &search.active);
            assert_eq!(
                starts.row(0),
                crate::solver::coego::get_active_x(Axis(0), &search.anchor, &search.active)
            );
            assert_eq!(starts.dim(), (4, search.active.len()));
        }
    }

    #[test]
    fn test_ten_configurations_searched() {
        // 15 configurations of m: the best evaluated ones and random others
        let mut ds = DesignSpace::new(&[XType::Int(0, 14), XType::Float(0., 1.)]);
        let values: Vec<f64> = (0..14).map(f64::from).collect();
        ds.decreed_var(1, 0, &values).unwrap();
        let solver = solver(&ds);
        // Points with m = 0 to 7, the objective decreasing with m
        let x_data = Array2::from_shape_fn((8, 2), |(i, j)| if j == 0 { i as f64 } else { 0.5 });
        let y_data = Array2::from_shape_fn((8, 1), |(i, _)| -(i as f64));
        let mut rng = Xoshiro256Plus::seed_from_u64(0);
        let searches = solver
            .configuration_searches(
                &x_data,
                &y_data,
                &Array2::zeros((8, 0)),
                &Array1::zeros(0),
                &mut rng,
            )
            .unwrap();
        assert_eq!(searches.len(), MAX_SEARCHED);
        let searched: HashSet<usize> = searches.iter().map(|g| g.anchor[0] as usize).collect();
        assert_eq!(searched.len(), MAX_SEARCHED);
        // The 5 best evaluated configurations are searched
        assert!((3..8).all(|m| searched.contains(&m)), "{searched:?}");
    }

    #[test]
    fn test_no_search_without_design_space() {
        let config = EgorConfig::default()
            .xtypes(&[XType::Float(0., 1.)])
            .check()
            .unwrap();
        let solver: Solver = EgorSolver::new(config);
        let mut rng = Xoshiro256Plus::seed_from_u64(0);
        let x = array![[0.5]];
        let searches = solver.configuration_searches(
            &x,
            &x,
            &Array2::zeros((1, 0)),
            &Array1::zeros(0),
            &mut rng,
        );
        assert!(searches.is_none());
        // No random number drawn: other runs are unchanged
        assert_eq!(
            rng.r#gen::<u64>(),
            Xoshiro256Plus::seed_from_u64(0).r#gen::<u64>()
        );
    }

    #[test]
    fn test_threshold_configuration_searches() {
        // y is included from x = 0.5 on: two configurations, one per interval
        // of x, which stays optimized within its interval
        let mut ds = DesignSpace::new(&[XType::Float(0., 1.), XType::Float(0., 1.)]);
        ds.decreed_var_in_range(1, 0, 0.5..).unwrap();
        let solver = solver(&ds);
        let x_data = sample(&ds, 10);
        let y_data = x_data.column(0).to_owned().insert_axis(Axis(1));
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let mut searches = solver
            .configuration_searches(
                &x_data,
                &y_data,
                &Array2::zeros((10, 0)),
                &Array1::zeros(0),
                &mut rng,
            )
            .unwrap();
        assert_eq!(searches.len(), 2);
        searches.sort_by(|a, b| a.anchor[0].total_cmp(&b.anchor[0]));
        for (search, upper) in searches.iter_mut().zip([false, true]) {
            // Anchors are the best evaluated points of their interval
            let best = x_data
                .column(0)
                .iter()
                .copied()
                .filter(|&x| (x >= 0.5) == upper)
                .reduce(f64::min)
                .unwrap();
            assert_eq!(search.anchor[0], best);
            assert_eq!(search.active, if upper { vec![0, 1] } else { vec![0] });
            let bounds = search.multistarter.xbounds(&search.active);
            let (a, b) = if upper {
                (0.5, 1.)
            } else {
                (0., 0.5f64.next_down())
            };
            assert_eq!(bounds.row(0).to_vec(), vec![a, b]);
            let starts = search.multistarter.multistart(5, &search.active);
            assert!(starts.column(0).iter().all(|&x| (a..=b).contains(&x)));
        }
    }

    #[test]
    fn test_relation_constraints() {
        // m in {0, 1, 2} meta; l >= m + 1; w decreed by m, w >= l - 1
        let mut ds = DesignSpace::named(&[
            ("m", XType::Int(0, 2)),
            ("l", XType::Float(1., 4.)),
            ("w", XType::Float(0., 4.)),
        ])
        .unwrap();
        ds.at_least("l", "m", 1.).unwrap();
        ds.decreed_var("w", "m", &[1., 2.]).unwrap();
        ds.at_least("w", "l", -1.).unwrap();
        let pairs = |cstrs: Vec<RelationCstr>| -> Vec<(usize, usize, f64)> {
            cstrs.iter().map(|c| (c.other, c.var, c.offset)).collect()
        };
        // m = 1: both relations, l and w optimized
        assert_eq!(
            pairs(relation_constraints(&ds, &[1, 2], &[1., 2., 2.])),
            vec![(0, 1, 1.), (1, 2, -1.)]
        );
        // m = 0: w excluded
        assert_eq!(
            pairs(relation_constraints(&ds, &[1], &[0., 2., 0.])),
            vec![(0, 1, 1.)]
        );
        // only w optimized: the relation on l with fixed m and l is kept for w
        assert_eq!(
            pairs(relation_constraints(&ds, &[2], &[2., 3., 2.])),
            vec![(1, 2, -1.)]
        );
        // meta variable optimized: inclusion may change, no constraint
        assert!(relation_constraints(&ds, &[0, 1, 2], &[1., 2., 2.]).is_empty());
    }
}
