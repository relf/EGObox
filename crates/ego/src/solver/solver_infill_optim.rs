use crate::optimizers::*;
use crate::types::*;

use crate::moo::criterion::MooCriterion;
use crate::{DEFAULT_CSTR_TOL, EgorSolver};

use egobox_moe::MixtureGpSurrogate;
use log::{debug, info};
use ndarray::{Array, Array1, Array2};

use rayon::prelude::*;
use serde::{Serialize, de::DeserializeOwned};

use super::acquisition::{Acquisition, PofWeighting, infill_objective};
use super::coego;
use super::configurations::{ConfigurationSearch, relation_constraints};
use super::multistart::MultiStarter;

/// Minimal probability of viability required for an infill point
/// when viability failsafe strategy is used
const MIN_PROBA_OF_VIABILITY: f64 = 0.25;

/// Number of bisection iterations to repair an infill point violating function constraints
const FCSTR_REPAIR_ITERS: usize = 30;

/// Result of a configuration search: (criterion value, point found, anchor of
/// its configuration)
type SearchResult = (f64, Array1<f64>, Array1<f64>);

/// Zero the components of `grad`, a gradient with respect to the `active`
/// internal columns, along the `excluded` internal columns: excluded variables
/// of a hierarchical design space are fixed at their default value
fn zero_excluded(grad: &mut [f64], active: &[usize], excluded: &[usize]) {
    if excluded.is_empty() {
        return;
    }
    for (g, col) in grad.iter_mut().zip(active) {
        if excluded.contains(col) {
            *g = 0.;
        }
    }
}

/// Bisection on the segment from `x_ref` (feasible) to `x` (infeasible): returns the feasible
/// point found closest to `x` after `n_iter` halvings
fn repair_on_segment(
    x_ref: &Array1<f64>,
    x: &Array1<f64>,
    mut feasible: impl FnMut(&[f64]) -> bool,
    n_iter: usize,
) -> Array1<f64> {
    let point = |t: f64| x_ref + &((x - x_ref) * t);
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..n_iter {
        let mid = 0.5 * (lo + hi);
        if feasible(&point(mid).to_vec()) {
            lo = mid
        } else {
            hi = mid
        }
    }
    point(lo)
}

pub(crate) struct InfillOptProblem<'a, CstrFn> {
    pub obj_model: &'a dyn MixtureGpSurrogate,
    pub cstr_models: &'a [Box<dyn MixtureGpSurrogate>],
    pub cstr_funcs: &'a [CstrFn],
    pub cstr_tols: &'a Array1<f64>,
    pub viability_model: Option<Box<dyn MixtureGpSurrogate>>,
    pub alpha: Option<f64>,
    pub infill_data: &'a InfillObjData<f64>,
    pub actives: &'a Array2<usize>,
    /// Multi-objective criterion replacing the mono-objective infill criterion (if any)
    pub moo_criterion: Option<&'a MooCriterion<'a>>,
}

impl<'a, CstrFn> InfillOptProblem<'a, CstrFn> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        obj_model: &'a dyn MixtureGpSurrogate,
        cstr_models: &'a [Box<dyn MixtureGpSurrogate>],
        cstr_funcs: &'a [CstrFn],
        cstr_tols: &'a Array1<f64>,
        viability_model: Option<Box<dyn MixtureGpSurrogate>>,
        alpha: Option<f64>,
        infill_data: &'a InfillObjData<f64>,
        actives: &'a Array2<usize>,
        moo_criterion: Option<&'a MooCriterion<'a>>,
    ) -> Self {
        Self {
            obj_model,
            cstr_models,
            cstr_funcs,
            cstr_tols,
            viability_model,
            alpha,
            infill_data,
            actives,
            moo_criterion,
        }
    }
}

impl<SB, C> EgorSolver<SB, C>
where
    SB: SurrogateBuilder + Serialize + DeserializeOwned,
    C: CstrFn,
{
    /// Find best x promising points by optimizing the chosen infill criterion
    /// The optimized value of the criterion is returned together with the
    /// optimum location
    /// Returns (infill_obj, x_opt)
    pub(crate) fn optimize_infill_criterion<MS>(
        &self,
        infill_optpb: InfillOptProblem<impl CstrFn>,
        mut multistarter: MS,
        current_best: (Array1<f64>, Array1<f64>, Array1<f64>),
    ) -> (f64, Array1<f64>)
    where
        MS: MultiStarter,
    {
        let mut infill_data = infill_optpb.infill_data.clone();
        let x_ref = current_best.0.to_owned();
        let mut best_point = (current_best.1[0], current_best.0.to_owned());
        let mut current_best_point = current_best.0.to_owned();

        // Groups of active components (CoEGO) are chained: each one is optimized
        // from the optimum of the previous one
        for (i, active) in infill_optpb.actives.outer_iter().enumerate() {
            let active = active.to_vec();
            if i == 0 {
                info!("Optimize infill criterion...");
            }
            if let Some((value, x_active)) =
                self.optimize_in_group(&infill_optpb, &active, &infill_data, &mut multistarter)
            {
                let mut xopt_coop = current_best_point.to_vec();
                coego::set_active_x(&mut xopt_coop, &active, &x_active.to_vec());
                infill_data.xbest = xopt_coop.clone();
                let xopt_coop = Array1::from(xopt_coop);
                best_point = (value, xopt_coop.to_owned());
                current_best_point = xopt_coop;
            }
        }
        // The infill criterion value is kept as is: the repaired point is very close
        let (value, x) = best_point;
        let x = self.repair_fcstrs_violation(
            x,
            &x_ref,
            infill_optpb.cstr_funcs,
            infill_optpb.cstr_models.len(),
            infill_optpb.cstr_tols,
            &mut infill_data,
        );
        (value, x)
    }

    /// Find the best promising point by optimizing the infill criterion within
    /// each configuration of a hierarchical design space (see [`ConfigurationSearch`]).
    ///
    /// Configurations are alternatives: each search starts from its own
    /// anchor, over its own active components, and the best criterion value
    /// wins. Returns (infill_obj, x_opt), `current_best` when every search
    /// failed.
    ///
    /// The configuration searches replace CoEGO's groups of active components
    /// (`infill_optpb.actives` is not used): the two are exclusive, CoEGO being
    /// rejected with a design space.
    pub(crate) fn optimize_infill_criterion_in_configurations(
        &self,
        infill_optpb: InfillOptProblem<impl CstrFn>,
        searches: Vec<ConfigurationSearch>,
        current_best: (Array1<f64>, Array1<f64>, Array1<f64>),
    ) -> (f64, Array1<f64>) {
        debug_assert!(
            !self.config.activity_strategy.is_cooperative(),
            "configuration searches and CoEGO are exclusive"
        );
        info!(
            "Optimize infill criterion in {} configuration(s)...",
            searches.len()
        );
        // Searches are independent (own anchor, data and seeded multistarter):
        // run in parallel, their starts being parallel too, then the best one is
        // picked in their order, so that results don't depend on scheduling.
        let results: Vec<Option<SearchResult>> = searches
            .into_par_iter()
            .map(|mut search| {
                let mut infill_data = infill_optpb.infill_data.clone();
                infill_data.xbest = search.anchor.to_vec();
                self.optimize_in_group(
                    &infill_optpb,
                    &search.active,
                    &infill_data,
                    search.multistarter.as_mut(),
                )
                .map(|(value, x_active)| {
                    let mut x = search.anchor.to_vec();
                    coego::set_active_x(&mut x, &search.active, &x_active.to_vec());
                    (value, Array1::from(x), search.anchor)
                })
            })
            .collect();
        let best = results
            .into_iter()
            .flatten()
            .reduce(|best, r| if r.0 < best.0 { r } else { best });
        let (value, x, x_ref) = best.unwrap_or_else(|| {
            (
                current_best.1[0],
                current_best.0.to_owned(),
                current_best.0.to_owned(),
            )
        });
        // The repair needs a feasible reference in the same configuration
        let mut infill_data = infill_optpb.infill_data.clone();
        infill_data.xbest = x_ref.to_vec();
        let x = self.repair_fcstrs_violation(
            x,
            &x_ref,
            infill_optpb.cstr_funcs,
            infill_optpb.cstr_models.len(),
            infill_optpb.cstr_tols,
            &mut infill_data,
        );
        (value, x)
    }

    /// Optimize the infill criterion over the `active` components, the other
    /// ones being taken from `infill_data.xbest`.
    ///
    /// Returns the best (value, values of the active components) found, or
    /// `None` when the optimization failed. With no active component, the
    /// criterion is evaluated at `infill_data.xbest`.
    fn optimize_in_group<MS: MultiStarter + ?Sized>(
        &self,
        infill_optpb: &InfillOptProblem<impl CstrFn>,
        active: &[usize],
        infill_data: &InfillObjData<f64>,
        multistarter: &mut MS,
    ) -> Option<(f64, Array1<f64>)> {
        let InfillOptProblem {
            obj_model,
            cstr_models,
            cstr_funcs,
            cstr_tols,
            viability_model,
            alpha,
            moo_criterion,
            ..
        } = infill_optpb;
        let (obj_model, cstr_models, cstr_funcs, alpha, moo_criterion) = (
            *obj_model,
            *cstr_models,
            *cstr_funcs,
            *alpha,
            *moo_criterion,
        );
        let cstr_tols_vec = cstr_tols.to_vec();
        let active = active.to_vec();
        {
            let viab_model = viability_model
                .as_deref()
                .filter(|_| self.config.feasibility_infill.is_enabled());

            // Infill objective: the multi-objective criterion if any, the infill criterion
            // otherwise. When `weighted` (`cstr_infill`), it is weighted by the probability
            // of feasibility (PoF) of the metamodelized constraints, otherwise it is used
            // as is and the metamodelized constraints are handled by the optimizer.
            let mono = self.mono_acquisition(obj_model, viab_model, alpha);
            let acquisition: &dyn Acquisition = match moo_criterion {
                Some(criterion) => criterion,
                None => &mono,
            };
            let pof = PofWeighting {
                models: cstr_models,
                tols: &cstr_tols_vec,
                feasibility_first: self.config.feasibility_first,
            };
            let make_obj = |weighted: bool| {
                let active = active.clone();
                let pof = weighted.then_some(&pof);
                move |x: &[f64],
                      gradient: Option<&mut [f64]>,
                      params: &mut InfillObjData<f64>|
                      -> f64 {
                    let mut xcoop = params.xbest.clone();
                    coego::set_active_x(&mut xcoop, &active, x);

                    // Defensive programming COBYLA may pass NaNs
                    if xcoop.iter().any(|x| x.is_nan()) {
                        return f64::INFINITY;
                    }
                    // Hierarchical design space: evaluated at the corrected point
                    let excluded = self.config.correct_point(&mut xcoop);

                    let (obj, g_obj) =
                        infill_objective(acquisition, pof, &xcoop, params, gradient.is_some());
                    if let (Some(grad), Some(g_obj)) = (gradient, g_obj) {
                        let mut g_obj = g_obj.to_vec();
                        excluded.iter().for_each(|&j| g_obj[j] = 0.);
                        grad[..].copy_from_slice(&coego::get_active_grad(&g_obj, &active));
                    }
                    obj
                }
            };
            let obj = make_obj(self.config.cstr_infill);

            // Nothing to optimize: the criterion at the anchor
            if active.is_empty() {
                let mut data = infill_data.clone();
                return Some((obj(&[], None, &mut data), Array1::zeros(0)));
            }

            // Metamodelized constraints, only used when the infill criterion
            // is not the constrained one (i.e. not already weighted by PoF)
            let cstrs: Vec<_> = (0..self.config.n_internal_cstr())
                .map(|i| {
                    let active = active.to_vec();
                    let cstr = move |x: &[f64],
                                     gradient: Option<&mut [f64]>,
                                     params: &mut InfillObjData<f64>|
                          -> f64 {
                        let InfillObjData { xbest: xcoop, .. } = params;
                        let mut xcoop = xcoop.clone();
                        coego::set_active_x(&mut xcoop, &active, x);
                        let excluded = self.config.correct_point(&mut xcoop);

                        let scale_cstr = params.scale_cstr.as_ref().expect("constraint scaling")[i];
                        let mut gradient = gradient;
                        let value =
                            if self.config.cstr_strategy == ConstraintStrategy::MeanConstraint {
                                Self::scaled_mean_cstr(
                                    &*cstr_models[i],
                                    &xcoop,
                                    gradient.as_deref_mut(),
                                    scale_cstr,
                                    &active,
                                )
                            } else {
                                Self::scaled_upper_trust_bound_cstr(
                                    &*cstr_models[i],
                                    &xcoop,
                                    gradient.as_deref_mut(),
                                    scale_cstr,
                                    &active,
                                )
                            };
                        if let Some(grad) = gradient {
                            zero_excluded(grad, &active, &excluded);
                        }
                        value
                    };

                    Box::new(cstr) as Box<dyn OptFn<InfillObjData<f64>> + Sync>
                })
                .collect();

            // Function constraints get full points: active components set to the
            // optimized variables, the other ones to the current point values.
            // Being exact, they are handled in user units (see `repair_fcstrs_violation`)
            let fcstrs: Vec<_> = cstr_funcs
                .iter()
                .map(|cstr| {
                    let active = active.clone();
                    move |x: &[f64],
                          gradient: Option<&mut [f64]>,
                          params: &mut InfillObjData<f64>|
                          -> f64 {
                        let mut xcoop = params.xbest.clone();
                        coego::set_active_x(&mut xcoop, &active, x);
                        match gradient {
                            Some(grad) => {
                                let mut gcoop = vec![0.; xcoop.len()];
                                let value = cstr(&xcoop, Some(&mut gcoop), params);
                                grad.copy_from_slice(&coego::get_active_grad(&gcoop, &active));
                                value
                            }
                            None => cstr(&xcoop, None, params),
                        }
                    }
                })
                .collect();

            // Constraints always handled by the optimizer: function constraints
            // and viability constraint (if viability strategy)
            let mut other_cstr_refs: Vec<_> = fcstrs
                .iter()
                .map(|cstr| cstr as &(dyn OptFn<InfillObjData<f64>> + Sync))
                .collect::<Vec<_>>();

            // If viability strategy, we add the corresponding constraint
            let viability_cstr =
                |x: &[f64], gradient: Option<&mut [f64]>, params: &mut InfillObjData<f64>| -> f64 {
                    let mut gradient = gradient;
                    if let Some(viab_model) = &viability_model {
                        let active = active.to_vec();
                        let InfillObjData { xbest: xcoop, .. } = params;
                        let mut xcoop = xcoop.clone();
                        coego::set_active_x(&mut xcoop, &active, x);
                        let excluded = self.config.correct_point(&mut xcoop);
                        let pov = Self::scaled_mean_cstr(
                            &**viab_model,
                            &xcoop,
                            gradient.as_deref_mut(),
                            1.0,
                            &active,
                        );
                        // Constraint is MIN_PROBA_OF_VIABILITY - pov: negate pov gradient,
                        // and zero it where clamping makes the constraint flat
                        if let Some(grad) = gradient {
                            if (0.0..=1.0).contains(&pov) {
                                grad.iter_mut().for_each(|g| *g = -*g);
                                zero_excluded(grad, &active, &excluded);
                            } else {
                                grad.fill(0.0);
                            }
                        }
                        MIN_PROBA_OF_VIABILITY - pov.clamp(0.0, 1.0)
                    } else {
                        // If no viability model is provided, consider the point as feasible by default
                        if let Some(grad) = gradient {
                            grad.fill(0.0);
                        }
                        -1.0
                    }
                };
            if self.config.failsafe_strategy == FailsafeStrategy::Viability {
                other_cstr_refs.push(&viability_cstr as &(dyn OptFn<InfillObjData<f64>> + Sync));
            }

            // Order relations of a hierarchical design space as linear constraints,
            // within a configuration (otherwise, and with L-BFGS-B which handles
            // bounds only, the correction alone enforces them)
            let relations = match &self.config.design_space {
                Some(ds) if self.config.infill_optimizer != InfillOptimizer::Lbfgsb => {
                    relation_constraints(ds, &active, &infill_data.xbest)
                }
                _ => vec![],
            };
            let relation_cstrs: Vec<_> = relations
                .iter()
                .map(|c| {
                    let active = active.clone();
                    let (pos_other, pos_var) = (
                        active.iter().position(|&j| j == c.other),
                        active.iter().position(|&j| j == c.var),
                    );
                    move |x: &[f64],
                          gradient: Option<&mut [f64]>,
                          params: &mut InfillObjData<f64>|
                          -> f64 {
                        let mut xcoop = params.xbest.clone();
                        coego::set_active_x(&mut xcoop, &active, x);
                        if let Some(grad) = gradient {
                            grad.fill(0.);
                            pos_other.into_iter().for_each(|k| grad[k] = 1.);
                            pos_var.into_iter().for_each(|k| grad[k] = -1.);
                        }
                        xcoop[c.other] + c.offset - xcoop[c.var]
                    }
                })
                .collect();
            other_cstr_refs.extend(
                relation_cstrs
                    .iter()
                    .map(|c| c as &(dyn OptFn<InfillObjData<f64>> + Sync)),
            );

            // We merge metamodelized constraints and function constraints
            let cstr_refs: Vec<_> = if self.config.cstr_infill {
                // When constrained infill criterion is used
                // internal infill criterion optimizer does not
                // handle metamodelized constraints
                other_cstr_refs.clone()
            } else {
                cstrs
                    .iter()
                    .map(|c| c.as_ref())
                    .chain(other_cstr_refs.iter().copied())
                    .collect()
            };

            // Limits of activated components
            let xbounds = multistarter.xbounds(&active).to_owned();

            // Data of the optimizer for `n_cstrs` constraints, the relation ones
            // being last: their scales (they are in user units) set to 1 after
            // the scales of the other constraints, kept at their indices
            let data_for = |n_cstrs: usize| -> InfillObjData<f64> {
                let mut data = infill_data.clone();
                if !relation_cstrs.is_empty() {
                    let n_before = n_cstrs - relation_cstrs.len();
                    let scales = data.scale_cstr.take().unwrap_or_default();
                    let mut scales: Vec<f64> = scales.iter().take(n_before).copied().collect();
                    scales.resize(n_cstrs, 1.);
                    data.scale_cstr = Some(Array1::from(scales));
                }
                data
            };

            let mut res = self.multistart_minimize(
                &obj,
                &cstr_refs,
                &data_for(cstr_refs.len()),
                &xbounds,
                &active,
                multistarter,
            );

            if res.is_none() && !self.config.cstr_infill && !cstrs.is_empty() {
                // No point satisfying the metamodelized constraints was found
                // (typically when no feasible point is known yet): fall back to
                // the infill criterion weighted by the probability of feasibility
                // which reduces to maximizing the PoF when no feasible point is known
                info!(
                    "Infill optimization failed to satisfy constraint models, retry with constrained infill criterion"
                );
                let pof_obj = make_obj(true);
                res = self.multistart_minimize(
                    &pof_obj,
                    &other_cstr_refs,
                    &data_for(other_cstr_refs.len()),
                    &xbounds,
                    &active,
                    multistarter,
                );
            }

            res.or_else(|| {
                if infill_data.feasibility {
                    // A feasible point is known: keep current best point which will be
                    // rejected as too close to existing data, eventually leading
                    // to solver convergence
                    return None;
                }
                // Last chance when no feasible point is known yet: rather than returning
                // the current best point (hence rejected and stopping the solver),
                // pick the best random starting point regarding the infill objective
                info!("Infill optimization failed, pick best random point");
                let x_start = multistarter.multistart(self.config.n_start, &active);
                let mut data = infill_data.clone();
                let res = x_start
                    .outer_iter()
                    .map(|x| (obj(&x.to_vec(), None, &mut data), x.to_owned()))
                    .fold((f64::INFINITY, x_start.row(0).to_owned()), |a, b| {
                        if b.0 < a.0 { b } else { a }
                    });
                Some(res)
            })
        }
    }

    /// Point satisfying the function constraints within their tolerances: `x` when it does
    /// or when `x_ref` does not, otherwise the point found by bisection on the segment from
    /// `x_ref` to `x`. Indeed the infill optimizer may stop slightly outside the feasible domain.
    fn repair_fcstrs_violation(
        &self,
        x: Array1<f64>,
        x_ref: &Array1<f64>,
        cstr_funcs: &[impl CstrFn],
        n_cstr_models: usize,
        cstr_tols: &Array1<f64>,
        params: &mut InfillObjData<f64>,
    ) -> Array1<f64> {
        let mut feasible = |x: &[f64]| {
            cstr_funcs.iter().enumerate().all(|(k, cstr)| {
                let tol = cstr_tols
                    .get(n_cstr_models + k)
                    .copied()
                    .unwrap_or(DEFAULT_CSTR_TOL);
                cstr(x, None, params) <= tol
            })
        };
        if cstr_funcs.is_empty() || feasible(&x.to_vec()) {
            return x;
        }
        if !feasible(&x_ref.to_vec()) {
            debug!(
                "Infill point {x} violates function constraints, no feasible point to repair it"
            );
            return x;
        }
        let repaired = repair_on_segment(x_ref, &x, feasible, FCSTR_REPAIR_ITERS);
        info!("Infill point {x} violates function constraints, repaired to {repaired}");
        repaired
    }

    /// Minimize `obj` subject to `cstrs` from several starting points,
    /// retrying with new starting points on failure.
    /// Returns the best (value, x) found or None if all attempts failed
    fn multistart_minimize<MS: MultiStarter + ?Sized>(
        &self,
        obj: &(dyn OptFn<InfillObjData<f64>> + Sync),
        cstrs: &[&(dyn OptFn<InfillObjData<f64>> + Sync)],
        infill_data: &InfillObjData<f64>,
        xbounds: &Array2<f64>,
        active: &[usize],
        multistarter: &mut MS,
    ) -> Option<(f64, Array1<f64>)> {
        let algorithm = match self.config.infill_optimizer {
            InfillOptimizer::Slsqp => crate::optimizers::Algorithm::Slsqp,
            InfillOptimizer::Cobyla => crate::optimizers::Algorithm::Cobyla,
            // Bound constraints only: configuration checks ensure there is no other constraint
            InfillOptimizer::Lbfgsb => crate::optimizers::Algorithm::Lbfgsb,
        };
        let n_max_optim = 3;
        for _ in 0..n_max_optim {
            let mut x_start = multistarter.multistart(self.config.n_start, active);
            // Hierarchical design space (full activity, CoEGO being rejected):
            // starting points corrected, e.g. midpoints mixing two configurations
            if self.config.design_space.is_some() && x_start.ncols() == self.xlimits.nrows() {
                x_start = self.projected(&x_start);
            }
            let res = (0..x_start.nrows())
                .into_par_iter()
                .map(|i| {
                    // interrupted: remaining starts skipped, the caller drops the result
                    if self.cancellation.is_cancelled() {
                        return (f64::INFINITY, Array::ones((xbounds.nrows(),)));
                    }
                    Optimizer::new(algorithm, obj, cstrs, infill_data, xbounds)
                        .xinit(&x_start.row(i))
                        .max_eval((10 * x_start.len()).min(INFILL_MAX_EVAL_DEFAULT))
                        .ftol_rel(1e-4)
                        .ftol_abs(1e-4)
                        .cancellation(&self.cancellation)
                        .minimize()
                })
                .reduce(
                    || (f64::INFINITY, Array::ones((xbounds.nrows(),))),
                    |a, b| if b.0 < a.0 { b } else { a },
                );
            if self.cancellation.is_cancelled() {
                return None;
            }
            if res.0.is_finite() {
                return Some(res);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn test_repair_on_segment_reaches_boundary() {
        let feasible = |x: &[f64]| x[0] - 17. <= 1e-4;
        let repaired = repair_on_segment(&array![3.], &array![17.0005], feasible, 30);
        assert!(feasible(&repaired.to_vec()));
        assert_abs_diff_eq!(repaired[0], 17.0001, epsilon = 1e-6);
    }

    #[test]
    fn test_repair_on_segment_keeps_feasible_reference() {
        let repaired = repair_on_segment(&array![0., 0.], &array![1., 1.], |_| false, 30);
        assert_eq!(repaired, array![0., 0.]);
    }
}
