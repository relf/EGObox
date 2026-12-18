//! Selection of the next points to evaluate in a global EGO step: surrogates training,
//! infill criterion optimization for each point of a batch, portfolio of GP variance weights,
//! and Thompson Sampling (joint posterior samples on a candidate set).

use crate::criteria::ivr::{IVR_REFERENCE_POINTS, IntegratedVarianceReduction};
use crate::criteria::{MeanIvrGlobal, ThompsonSampling, front_batch};
use crate::errors::Result;
use crate::moo::criterion::MooCriterion;
use crate::moo::ehvi::EhviCriterion;
use crate::moo::eim::EimCriterion;
use crate::moo::logehvi::LogEhviCriterion;
use crate::moo::nsga2::{BatchFn, Nsga2, Nsga2Problem};
use crate::moo::nsma::{JacobianFn, Refinement};
use crate::moo::pareto::{constraint_violations, pareto_front_indices};
use crate::moo::qehvi::{QEhviCriterion, fd_steps};
use crate::solver::multistart::{MiddlePickerMultiStarter, SeededMultiStarter};
use crate::solver::solver_infill_optim::InfillOptProblem;
use crate::solver::surrogate_set::{DataClustering, SurrogateSet};
use crate::solver::thompson::{self, CstrSampler, JointSampler};
use crate::utils::{
    GP_VAR_PORTFOLIO_MAX_POINTS, distinct_indices, duplicates, is_update_ok, select_from_portfolio,
};
use crate::{EgorSolver, EgorState, TsRegionState, types::*};

use egobox_doe::SamplingMethod;
use egobox_moe::MixtureGpSurrogate;
use log::{debug, info};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Zip, concatenate, s};
use ndarray_rand::rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;
use rayon::prelude::*;
use serde::{Serialize, de::DeserializeOwned};

/// Number of starting points of the infill optimization of a log multi-objective criterion
/// taken among the best points of a sample (the other ones are picked between data points)
const LOG_CRITERION_START_SEEDS: usize = 5;

/// Weights of the GP standard deviation used by the GP variance portfolio: the GP variance
/// is not believed and weighted to generate possibly several clusters hence several points
/// to add (logspace(0.1, 100., 13) with 1. moved in front)
const GP_VAR_PORTFOLIO_SIGMA_WEIGHTS: [f64; 13] = [
    1.,
    0.1,
    0.1778279410038923,
    0.31622776601683794,
    0.5623413251903491,
    1.7782794100389228,
    3.1622776601683795,
    5.623413251903491,
    10.,
    17.78279410038923,
    31.622776601683793,
    56.23413251903491,
    100.,
];

/// Data and status of the optimization the next points are selected from
pub(crate) struct SelectionInputs<'a, CF: CstrFn> {
    /// Whether surrogates are trained for the first time (clustering is generated)
    pub(crate) init: bool,
    /// Current iteration
    pub(crate) iter: u64,
    /// Whether surrogates clustering is regenerated
    pub(crate) recluster: bool,
    /// Components activity (cooperative strategy)
    pub(crate) activity: &'a Array2<usize>,
    /// Evaluated points
    pub(crate) x_data: ArrayView2<'a, f64>,
    /// Output values (internal layout) surrogates are trained on
    pub(crate) y_data: ArrayView2<'a, f64>,
    /// Function constraints values
    pub(crate) c_data: ArrayView2<'a, f64>,
    /// Points where the evaluation failed
    pub(crate) x_fail: Option<&'a Array2<f64>>,
    /// Internal constraints tolerances
    pub(crate) cstr_tol: &'a Array1<f64>,
    /// Index of the current best point
    pub(crate) best_index: usize,
    /// Whether a feasible point is found
    pub(crate) feasibility: bool,
    /// Function constraints
    pub(crate) fcstrs: &'a [CF],
    /// Function constraints specifications
    pub(crate) fcstr_specs: Option<&'a [CstrSpec]>,
    /// Trust regions of Thompson Sampling candidates, the initial ones when empty
    /// (see [`crate::criteria::ThompsonSampling::trust_regions`])
    pub(crate) ts_regions: &'a [TsRegionState],
}

impl<'a, CF: CstrFn> SelectionInputs<'a, CF> {
    /// Inputs of an iteration starting from `state`, given the data `(x_data, y_data, c_data)`
    /// surrogates are trained on, the index of their best point and the function constraints.
    /// Surrogates are neither trained for the first time nor reclustered.
    pub(crate) fn from_state(
        state: &'a EgorState<f64>,
        (x_data, y_data, c_data): (
            ArrayView2<'a, f64>,
            ArrayView2<'a, f64>,
            ArrayView2<'a, f64>,
        ),
        best_index: usize,
        (fcstrs, fcstr_specs): (&'a [CF], Option<&'a [CstrSpec]>),
    ) -> Self {
        SelectionInputs {
            init: false,
            iter: state.get_iter(),
            recluster: false,
            activity: &state.coego.activity,
            x_data,
            y_data,
            c_data,
            x_fail: state.surrogate.x_fail.as_ref(),
            cstr_tol: &state.doe.cstr_tol,
            best_index,
            feasibility: state.feasibility,
            fcstrs,
            fcstr_specs,
            ts_regions: &state.ts_regions,
        }
    }
}

/// Thompson Sampling candidate set and the joint posterior distributions of the surrogates on it
struct TsCandidates {
    /// Candidate points
    xc: Array2<f64>,
    /// Function constraints values at the candidates
    c: Array2<f64>,
    /// Their columns, the function constraints "samples"
    fcstr_values: Vec<Array1<f64>>,
    /// Samplers of the objective models
    obj_samplers: Vec<JointSampler>,
    cstr_samplers: Vec<CstrSampler>,
    /// Candidates which may still be selected
    available: Vec<bool>,
}

/// Seed offset of the reference points of the integrated variance reduction (STREGO global
/// phase), mixed with the configuration seed so that they are the same at each global step
const IVR_REFERENCE_SEED: u64 = 0x5354_5245_474f; // "STREGO"

/// Points selected so far in a batch, the GP standard deviation being weighted by `sigma_weight`
struct Batch {
    /// Imputed failed points of the initial DOE, if any, then selected points
    points: Candidates,
    /// Number of imputed failed points
    n_imputed: usize,
    sigma_weight: f64,
}

impl Batch {
    /// Points selected by the infill criterion optimization
    fn selected_x(&self) -> ArrayView2<'_, f64> {
        self.points.x.slice(s![self.n_imputed.., ..])
    }

    /// Imputed failed points
    fn imputed(&self) -> Candidates {
        self.points.select(&(0..self.n_imputed).collect::<Vec<_>>())
    }

    /// Points selected by the infill criterion optimization
    fn selected(&self) -> Candidates {
        self.points
            .select(&(self.n_imputed..self.points.x.nrows()).collect::<Vec<_>>())
    }
}

/// Portfolio of candidate points the next points are selected from
enum Portfolio {
    /// Default: one infill criterion optimization, the GP standard deviation not weighted
    Single,
    /// GP variance portfolio (see `RuntimeFlags::use_gp_var_portfolio`): one infill
    /// criterion optimization per GP standard deviation weight
    GpVariance,
    /// Thompson Sampling: the minimizer of each joint posterior sample on a candidate set
    ThompsonSampling,
}

impl<SB, C> EgorSolver<SB, C>
where
    SB: SurrogateBuilder + Serialize + DeserializeOwned,
    C: CstrFn,
{
    /// Returns next promising x points together with virtual (predicted) y values
    /// from `surrogates` (taking into account qei strategy if q_parallel)
    /// and the infill criterion value. `surrogates` are trained beforehand if needed.
    pub(crate) fn select_candidates(
        &self,
        inputs: &SelectionInputs<impl CstrFn>,
        surrogates: &mut SurrogateSet,
        rng: &mut Xoshiro256Plus,
    ) -> Result<Candidates> {
        if let Some(settings) = self.config.iteration_strategy.global_batch() {
            return self.select_mean_ivr_candidates(settings, inputs, surrogates, rng);
        }
        if self.config.is_per_objective() && self.config.moo_strategy() == crate::MooStrategy::Pots
        {
            return self.select_pots_candidates(inputs, surrogates, rng);
        }
        if let Some(ts) = self.config.infill_criterion.thompson_sampling() {
            return self.select_ts_candidates(ts, inputs, surrogates, rng);
        }
        let kind = if self.config.runtime_flags.use_gp_var_portfolio
            && self.config.qei_config.batch == 1
        {
            Portfolio::GpVariance
        } else {
            Portfolio::Single
        };
        let sigma_weights: &[f64] = match kind {
            Portfolio::GpVariance => &GP_VAR_PORTFOLIO_SIGMA_WEIGHTS,
            _ => &[1.],
        };
        // qEHVI: surrogates of the actual data only (no virtual points), the points
        // already selected in the batch (after imputed failed points) entering the criterion
        let qehvi = self.config.is_per_objective()
            && self.config.moo_strategy() == crate::MooStrategy::QEhvi;

        let (x_data, y_data) = (&inputs.x_data, &inputs.y_data);
        let mut portfolio = vec![];
        for (j, &sigma_weight) in sigma_weights.iter().enumerate() {
            debug!("Make surrogate with {x_data}");
            let mut batch = Batch {
                points: Candidates::empty(x_data.ncols(), y_data.ncols(), inputs.c_data.ncols()),
                n_imputed: 0,
                sigma_weight,
            };

            for i in 0..self.config.qei_config.batch {
                let (xt, yt) = if i == 0 || qehvi {
                    (x_data.to_owned(), y_data.to_owned())
                } else {
                    (
                        concatenate![Axis(0), x_data.to_owned(), batch.points.x.to_owned()],
                        concatenate![Axis(0), y_data.to_owned(), batch.points.y.to_owned()],
                    )
                };
                self.train_for_point(inputs, surrogates, &xt, &yt, i, j == 0)?;

                if inputs.iter == 0
                    && i == 0
                    && self.config.failsafe_strategy == FailsafeStrategy::Imputation
                    && let Some(x_fail) = inputs.x_fail
                {
                    // we have to predict penalization on these points and add them to data
                    batch.points = self.impute_failed_points(inputs, &surrogates.models, x_fail);
                    batch.n_imputed = x_fail.nrows();
                }

                if i == 0 && j == 0 {
                    self.save_models(&surrogates.models, inputs.iter);
                }

                match self.select_point(inputs, &surrogates.models, &batch, (&xt, &yt), rng)? {
                    Some(point) => batch.points.append(point),
                    None => break,
                }
            }
            portfolio.push(batch);
        }
        if portfolio.len() > 1 {
            Ok(self.select_from(&kind, portfolio, &inputs.x_data))
        } else {
            // Fallback to default returning one or several points (in case of qEI strategy)
            Ok(portfolio.remove(0).points)
        }
    }

    /// Surrogates trained once on the evaluated points, as Thompson Sampling and qPOTS do,
    /// and the imputed failed points of the initial DOE if any, with their number
    fn train_once(
        &self,
        inputs: &SelectionInputs<impl CstrFn>,
        surrogates: &mut SurrogateSet,
    ) -> Result<(Candidates, usize)> {
        let (x_data, y_data) = (&inputs.x_data, &inputs.y_data);
        self.train_for_point(
            inputs,
            surrogates,
            &x_data.to_owned(),
            &y_data.to_owned(),
            0,
            true,
        )?;
        let imputed = if inputs.iter == 0
            && self.config.failsafe_strategy == FailsafeStrategy::Imputation
            && let Some(x_fail) = inputs.x_fail
        {
            (
                self.impute_failed_points(inputs, &surrogates.models, x_fail),
                x_fail.nrows(),
            )
        } else {
            (
                Candidates::empty(x_data.ncols(), y_data.ncols(), inputs.c_data.ncols()),
                0,
            )
        };
        self.save_models(&surrogates.models, inputs.iter);
        Ok(imputed)
    }

    /// STREGO global phase (see [`MeanIvrGlobal`]): surrogates are trained once, the batch
    /// points are picked from the Pareto set of the posterior mean and the integrated variance
    /// reduction of the objective surrogate, after the imputed failed points if any
    fn select_mean_ivr_candidates(
        &self,
        settings: &MeanIvrGlobal,
        inputs: &SelectionInputs<impl CstrFn>,
        surrogates: &mut SurrogateSet,
        rng: &mut Xoshiro256Plus,
    ) -> Result<Candidates> {
        let (mut points, _) = self.train_once(inputs, surrogates)?;
        for member in self.mean_ivr_batch(settings, inputs, &surrogates.models, rng)? {
            points.append(member);
        }
        Ok(points)
    }

    /// Points of the STREGO global batch: NSGA-II minimizes the posterior mean of the objective
    /// model and maximizes its integrated variance reduction over reference points (the same at
    /// each global step, drawn from the configuration seed), subject to the posterior means of
    /// the constraint models and to the function constraints, from the evaluated points; the
    /// Pareto points duplicating evaluated points are dropped, the batch being the points
    /// nearest the k-means centroids of the others in the unit hypercube of the domain (the
    /// point of smallest posterior mean for a batch of one), each one with the opposite of its
    /// posterior mean as infill value.
    ///
    /// While no evaluated point is feasible, the posterior mean is replaced by the constraint
    /// violation of the constraint posterior means and function constraints, without
    /// constraints: under the constrained domination, the Pareto set would otherwise reduce to
    /// the point of smallest predicted violation as long as no point is predicted feasible.
    fn mean_ivr_batch(
        &self,
        settings: &MeanIvrGlobal,
        inputs: &SelectionInputs<impl CstrFn>,
        models: &[Box<dyn MixtureGpSurrogate>],
        rng: &mut Xoshiro256Plus,
    ) -> Result<Vec<Candidates>> {
        let (obj_models, cstr_models) = models.split_at(self.config.n_obj_models());
        let obj_model = obj_models[0].as_ref();
        let mut reference_rng =
            Xoshiro256Plus::seed_from_u64(self.config.seed.unwrap_or(0) ^ IVR_REFERENCE_SEED);
        let ivr = IntegratedVarianceReduction::new(IntegratedVarianceReduction::reference_points(
            &self.config.xtypes,
            self.config.design_space.as_ref(),
            IVR_REFERENCE_POINTS,
            &mut reference_rng,
        ));
        let fcstrs = crate::types::affine_fcstrs(inputs.fcstrs, inputs.fcstr_specs);
        let n_cstr = cstr_models.len() + fcstrs.len();
        let cstr_tol: Array1<f64> = (0..n_cstr)
            .map(|i| {
                inputs
                    .cstr_tol
                    .get(i)
                    .copied()
                    .unwrap_or(crate::DEFAULT_CSTR_TOL)
            })
            .collect();
        let nan = |n: usize| Array1::from_elem(n, f64::NAN);
        let constraints = |x: &ArrayView2<f64>| {
            let means: Vec<Array1<f64>> = cstr_models
                .par_iter()
                .map(|model| model.predict(x).unwrap_or_else(|_| nan(x.nrows())))
                .collect();
            let mut c = Array2::zeros((x.nrows(), n_cstr));
            for (j, mean) in means.iter().enumerate() {
                c.column_mut(j).assign(mean);
            }
            if !fcstrs.is_empty() {
                c.slice_mut(s![.., cstr_models.len()..])
                    .assign(&self.evaluate_fcstrs(&fcstrs, x));
            }
            c
        };
        // no feasible point yet: the predicted violation replaces the posterior mean
        let infeasible = n_cstr > 0 && !inputs.feasibility;
        let violation = |x: &ArrayView2<f64>| {
            let c = constraints(x);
            Array1::from_iter(c.rows().into_iter().map(|row| {
                row.iter()
                    .zip(cstr_tol.iter())
                    .map(|(&c, &tol)| {
                        if c.is_nan() {
                            f64::NAN
                        } else {
                            (c - tol).max(0.)
                        }
                    })
                    .sum::<f64>()
            }))
        };
        let objectives = |x: &ArrayView2<f64>| {
            let (first, ivr_values) = rayon::join(
                || {
                    if infeasible {
                        violation(x)
                    } else {
                        obj_model.predict(x).unwrap_or_else(|_| nan(x.nrows()))
                    }
                },
                || ivr.values(obj_model, x),
            );
            let ivr_values = ivr_values.unwrap_or_else(|_| nan(x.nrows()));
            ndarray::stack![Axis(1), first, ivr_values.mapv(|v| -v)]
        };
        // gradients of the posterior mean and of -IVR (NSMA refinement)
        let jacobian = |x: &ArrayView1<f64>| -> Option<Array2<f64>> {
            let x2 = x.view().insert_axis(Axis(0));
            let dmean = obj_model.predict_gradients(&x2).ok()?;
            let (_, divr) = ivr.value_with_gradient(obj_model, x).ok()?;
            Some(ndarray::stack![Axis(0), dmean.row(0), divr.mapv(|v| -v)])
        };
        let problem = Nsga2Problem {
            objectives: &objectives,
            constraints: (n_cstr > 0 && !infeasible).then_some(&constraints as BatchFn),
            cstr_tol: cstr_tol.clone(),
            xtypes: &self.config.xtypes,
            design_space: self.config.design_space.as_ref(),
            jacobian: (settings.refinement && !infeasible).then_some(&jacobian as JacobianFn),
        };
        // the evaluated points seed the population, the best ones first: smallest
        // objective, or smallest violation when no point is feasible
        let x_evaluated = self.projected(&inputs.x_data);
        let rank_values: Vec<f64> = if infeasible {
            constraint_violations(&inputs.y_data, &inputs.c_data, 1, inputs.cstr_tol)
        } else {
            inputs.y_data.column(0).to_vec()
        };
        let mut order: Vec<usize> = (0..x_evaluated.nrows()).collect();
        order.sort_by(|&a, &b| rank_values[a].total_cmp(&rank_values[b]).then(a.cmp(&b)));
        order.truncate(settings.pop_size);
        let seeds = x_evaluated.select(Axis(0), &order);
        let nsga2 = Nsga2 {
            pop_size: settings.pop_size,
            n_gen: settings.n_gen,
            refinement: settings.refinement.then(Refinement::default),
            ..Nsga2::default()
        };
        let front = nsga2.minimize(&problem, Some(&seeds.view()), rng);

        let new: Vec<usize> = duplicates(&front.x, &self.xlimits, &x_evaluated)
            .into_iter()
            .enumerate()
            .filter_map(|(i, dup)| (!dup).then_some(i))
            .collect();
        if new.is_empty() {
            info!("STREGO global batch: no Pareto point which is not evaluated yet");
            return Ok(vec![]);
        }
        let x_front = front.x.select(Axis(0), &new);
        let units = thompson::unit_coordinates(&self.xlimits, &x_front.view());
        let first: Vec<f64> = new.iter().map(|&i| front.y[[i, 0]]).collect();
        let batch = front_batch(&units, &first, settings.batch, rng);
        info!(
            "STREGO global batch: {} points from a Pareto set of {} points{}",
            batch.len(),
            x_front.nrows(),
            if infeasible {
                " (no feasible point: predicted violation and IVR)"
            } else {
                ""
            }
        );
        let x_batch = x_front.select(Axis(0), &batch);
        let means = if infeasible {
            obj_model
                .predict(&x_batch.view())
                .unwrap_or_else(|_| nan(batch.len()))
        } else {
            batch.iter().map(|&k| front.y[[new[k], 0]]).collect()
        };
        Ok(batch
            .into_iter()
            .enumerate()
            .filter_map(|(b, k)| {
                let mean = means[b];
                debug!("+++++++  STREGO xk = {}, mean = {mean}", x_front.row(k));
                self.candidate(&x_front.row(k), &inputs.y_data, models, &fcstrs, -mean)
            })
            .collect())
    }

    /// qPOTS (see [`crate::MooStrategy::Pots`]): surrogates are trained once, the batch points
    /// are picked from the sampled Pareto set of one joint posterior sample of the models on a
    /// candidate set, after the imputed failed points if any
    fn select_pots_candidates(
        &self,
        inputs: &SelectionInputs<impl CstrFn>,
        surrogates: &mut SurrogateSet,
        rng: &mut Xoshiro256Plus,
    ) -> Result<Candidates> {
        let (mut points, _) = self.train_once(inputs, surrogates)?;
        for member in self.pots_samples(inputs, &surrogates.models, rng)? {
            points.append(member);
        }
        Ok(points)
    }

    /// Points of the qPOTS batch: one joint posterior sample of each objective and constraint
    /// model on a candidate set, LHS points and perturbations of the points of the Pareto set
    /// of the data (see [`thompson::candidate_set`] and
    /// [`Self::sampling_candidates`]), the points picked by [`crate::moo::pots::pots_batch`] in
    /// the unit hypercube of the domain, each one with its distance as infill value
    fn pots_samples(
        &self,
        inputs: &SelectionInputs<impl CstrFn>,
        models: &[Box<dyn MixtureGpSurrogate>],
        rng: &mut Xoshiro256Plus,
    ) -> Result<Vec<Candidates>> {
        let (obj_models, cstr_models) = models.split_at(self.config.n_obj_models());
        let n_candidates = ThompsonSampling::default().n_candidates(self.xlimits.nrows());
        // local candidates around each point of the Pareto set of the data, as fronts often
        // lie on the bounds of some variables, which global candidates hardly reach
        let excluded = self.config.imputed_rows(&inputs.x_data, inputs.x_fail);
        let mut front = pareto_front_indices(
            &inputs.y_data,
            &inputs.c_data,
            self.config.n_obj(),
            inputs.cstr_tol,
            &excluded,
        );
        if front.is_empty() {
            front.push(inputs.best_index);
        }
        let xc = thompson::candidate_set(
            &self.xlimits,
            inputs.x_data.select(Axis(0), &front).view(),
            n_candidates,
            rng,
            self.config.design_space.as_ref(),
        );
        let fcstrs = crate::types::affine_fcstrs(inputs.fcstrs, inputs.fcstr_specs);
        let x_evaluated = self.projected(&inputs.x_data);
        let set = self.sampling_candidates(
            xc,
            obj_models,
            cstr_models,
            &fcstrs,
            inputs.cstr_tol,
            &x_evaluated,
        )?;
        let n_cstr = cstr_models.len();
        let tols: Vec<f64> = (0..n_cstr + set.c.ncols())
            .map(|i| {
                inputs
                    .cstr_tol
                    .get(i)
                    .copied()
                    .unwrap_or(crate::DEFAULT_CSTR_TOL)
            })
            .collect();
        let mut scales = thompson::violation_scales(cstr_models, &set.xc);
        scales.extend(thompson::value_scales(&set.c));

        // one joint sample per objective, then per constraint
        let samples: Vec<Array1<f64>> = set.obj_samplers.iter().map(|s| s.sample(rng)).collect();
        let views: Vec<ArrayView1<f64>> = samples.iter().map(|s| s.view()).collect();
        let f = ndarray::stack(Axis(1), &views).expect("one sample per objective");
        let mut g = thompson::sample_constraints(&set.cstr_samplers, rng);
        g.extend(set.fcstr_values.iter().cloned());
        let violations: Vec<f64> = (0..set.xc.nrows())
            .map(|i| thompson::sampled_violation(&g, &tols, &scales, i))
            .collect();

        let picks = crate::moo::pots::pots_batch(
            &f,
            &violations,
            &set.available,
            &thompson::unit_coordinates(&self.xlimits, &set.xc.view()),
            &thompson::unit_coordinates(&self.xlimits, &x_evaluated.view()),
            self.config.batch_size(),
        );
        info!(
            "qPOTS: {} points picked among {} candidates",
            picks.len(),
            set.xc.nrows()
        );
        Ok(picks
            .into_iter()
            .filter_map(|(k, distance)| {
                debug!(
                    "+++++++  qPOTS xk = {}, distance = {distance}",
                    set.xc.row(k)
                );
                self.candidate(&set.xc.row(k), &inputs.y_data, models, &fcstrs, distance)
            })
            .collect())
    }

    /// Thompson Sampling: surrogates are trained once, then each of the `draws` joint
    /// posterior samples on a candidate set gives a candidate point (its minimizer),
    /// the batch points being selected from these candidates in draw order
    fn select_ts_candidates(
        &self,
        ts: &ThompsonSampling,
        inputs: &SelectionInputs<impl CstrFn>,
        surrogates: &mut SurrogateSet,
        rng: &mut Xoshiro256Plus,
    ) -> Result<Candidates> {
        let (imputed, n_imputed) = self.train_once(inputs, surrogates)?;
        let members = self.thompson_samples(ts, inputs, &surrogates.models, rng)?;
        if members.is_empty() {
            return Ok(imputed);
        }
        let all_imputed: Vec<usize> = (0..n_imputed).collect();
        let portfolio = members
            .into_iter()
            .map(|member| {
                let mut points = imputed.select(&all_imputed);
                points.append(member);
                Batch {
                    points,
                    n_imputed,
                    sigma_weight: 1.,
                }
            })
            .collect();
        Ok(self.select_from(&Portfolio::ThompsonSampling, portfolio, &inputs.x_data))
    }

    /// Candidate points of the `draws` joint posterior samples of the `models` on a candidate
    /// set (see [`thompson::candidate_set`]), or on the candidate sets of the trust regions
    /// (see [`thompson::trust_region_candidates`]), each set being sampled independently: the
    /// minimizer of each objective sample among the points feasible for the constraint samples
    /// (see [`thompson::sampled_argmin`]), the best one over the sets (see
    /// [`thompson::sampled_best`]), sampled without replacement (a candidate is selected once,
    /// candidates duplicating evaluated points are not selected). Candidate set points
    /// violating function constraints are removed beforehand, unless none satisfies them:
    /// function constraints are then handled as constraint samples (least violation).
    /// Mixed-integer candidates are projected on discrete values.
    fn thompson_samples(
        &self,
        ts: &ThompsonSampling,
        inputs: &SelectionInputs<impl CstrFn>,
        models: &[Box<dyn MixtureGpSurrogate>],
        rng: &mut Xoshiro256Plus,
    ) -> Result<Vec<Candidates>> {
        let (obj_models, cstr_models) = models.split_at(self.config.n_obj_models());
        let tol = |i: usize| {
            inputs
                .cstr_tol
                .get(i)
                .copied()
                .unwrap_or(crate::DEFAULT_CSTR_TOL)
        };
        let n_candidates = ts.n_candidates(self.xlimits.nrows());
        let n_draws = ts.n_draws();
        // Candidate sets: one per trust region, or the global one
        let n_regions = self.config.ts_trust_regions();
        let candidate_sets: Vec<Array2<f64>> = if n_regions > 0 {
            // no regions in the state (ask-and-tell): the initial ones
            let mut initial = vec![];
            let regions = if inputs.ts_regions.is_empty() {
                let merits = thompson::merits(
                    &inputs.y_data,
                    &inputs.c_data,
                    self.config.n_obj(),
                    inputs.cstr_tol,
                );
                let units = thompson::unit_coordinates(&self.xlimits, &inputs.x_data);
                thompson::update_regions(&mut initial, n_regions, &units, &merits, ts.batch_size());
                &initial[..]
            } else {
                inputs.ts_regions
            };
            // shaped by the objective GP lengthscales, if one per variable
            let experts = obj_models[0].experts();
            let theta = (experts.len() == 1).then(|| experts[0].theta());
            regions
                .iter()
                .enumerate()
                .map(|(k, region)| {
                    info!(
                        "Thompson Sampling: trust region {k} at x[{}], length {}",
                        region.center, region.length
                    );
                    thompson::trust_region_candidates(
                        &self.xlimits,
                        inputs.x_data.row(region.center),
                        region.length,
                        theta,
                        n_candidates,
                        rng,
                    )
                })
                .collect()
        } else {
            vec![thompson::candidate_set(
                &self.xlimits,
                inputs.x_data.row(inputs.best_index).insert_axis(Axis(0)),
                n_candidates,
                rng,
                self.config.design_space.as_ref(),
            )]
        };

        // Function constraints: candidates violating them are removed, when none satisfies
        // them, they are kept and the least violation is selected
        let transformed_fcstrs = crate::types::affine_fcstrs(inputs.fcstrs, inputs.fcstr_specs);
        let n_cstr = cstr_models.len();
        // Evaluated points, to skip candidates duplicating them
        let x_evaluated = self.projected(&inputs.x_data);
        let mut sets = Vec::with_capacity(candidate_sets.len());
        for xc in candidate_sets {
            sets.push(self.sampling_candidates(
                xc,
                &obj_models[..1],
                cstr_models,
                &transformed_fcstrs,
                inputs.cstr_tol,
                &x_evaluated,
            )?);
        }
        info!(
            "Thompson Sampling: {} samples on {} candidate points",
            n_draws,
            sets.iter().map(|set| set.xc.nrows()).sum::<usize>()
        );
        let n_fcstr = sets[0].c.ncols();
        let tols: Vec<f64> = (0..n_cstr + n_fcstr).map(tol).collect();
        // Scales of the violations, common to the candidate sets for their samples to compare
        let (x_all, c_all) = if sets.len() == 1 {
            (sets[0].xc.clone(), sets[0].c.clone())
        } else {
            let xs: Vec<_> = sets.iter().map(|set| set.xc.view()).collect();
            let cs: Vec<_> = sets.iter().map(|set| set.c.view()).collect();
            (
                concatenate(Axis(0), &xs).unwrap(),
                concatenate(Axis(0), &cs).unwrap(),
            )
        };
        let mut scales = thompson::violation_scales(cstr_models, &x_all);
        scales.extend(thompson::value_scales(&c_all));

        let mut members = vec![];
        for _ in 0..n_draws {
            // best selection over the candidate sets: (set, index, sampled merit, sampled value)
            let mut best: Option<(usize, usize, (u8, f64), f64)> = None;
            for (r, set) in sets.iter().enumerate() {
                let f = set.obj_samplers[0].sample(rng);
                let mut g = thompson::sample_constraints(&set.cstr_samplers, rng);
                g.extend(set.fcstr_values.iter().cloned());
                if let Some((k, merit)) =
                    thompson::sampled_best(&f, &g, &tols, &scales, &set.available)
                    && best.is_none_or(|(_, _, best_merit, _)| thompson::lower(merit, best_merit))
                {
                    best = Some((r, k, merit, f[k]));
                }
            }
            let Some((r, k, _, fk)) = best else {
                info!("No more TS candidate point available");
                break;
            };
            let xk = sets[r].xc.row(k).to_owned();
            for set in sets.iter_mut() {
                let xk_dups = duplicates(&set.xc, &self.xlimits, &xk.view().insert_axis(Axis(0)));
                for (avail, dup) in set.available.iter_mut().zip(xk_dups) {
                    *avail &= !dup;
                }
            }
            debug!("+++++++  TS xk = {xk}, sampled value = {fk}");
            members.extend(self.candidate(
                &xk.view(),
                &inputs.y_data,
                models,
                &transformed_fcstrs,
                -fk,
            ));
        }
        Ok(members)
    }

    /// Candidate set `xc` prepared for joint posterior sampling: projected on valid values
    /// (mixed-integer), points violating the function constraints `fcstrs` removed unless none
    /// satisfies them (their values are then sampled as constraints, least violation), joint
    /// samplers of the objective models `obj_models` and of the constraint models, candidates
    /// duplicating the evaluated points `x_evaluated` unavailable. `cstr_tol` gives the
    /// tolerances of the constraint models then of the function constraints.
    fn sampling_candidates(
        &self,
        xc: Array2<f64>,
        obj_models: &[Box<dyn MixtureGpSurrogate>],
        cstr_models: &[Box<dyn MixtureGpSurrogate>],
        fcstrs: &[impl CstrFn],
        cstr_tol: &Array1<f64>,
        x_evaluated: &Array2<f64>,
    ) -> Result<TsCandidates> {
        let tol = |i: usize| cstr_tol.get(i).copied().unwrap_or(crate::DEFAULT_CSTR_TOL);
        let n_cstr = cstr_models.len();
        let n_obj = self.config.n_obj_models();
        // Expanded `Eq`/`Btw` constraint specifications: the second constraint is an
        // affine transform of the first one, so is its sample
        let mapping = self
            .config
            .cstr_specs
            .as_ref()
            .map(|specs| output_mapping(n_obj, specs));
        // Mixed-integer: candidates projected on discrete values, as surrogates and
        // objective see them, so that duplicates are detected
        let xc = self.projected(&xc);
        let (xc, c) = if fcstrs.is_empty() {
            let c = Array2::zeros((xc.nrows(), 0));
            (xc, c)
        } else {
            let c = self.evaluate_fcstrs(fcstrs, &xc);
            let feasible: Vec<usize> = (0..xc.nrows())
                .filter(|&i| {
                    c.row(i)
                        .iter()
                        .enumerate()
                        .all(|(j, cj)| *cj <= tol(n_cstr + j))
                })
                .collect();
            if feasible.is_empty() {
                info!("No TS candidate point satisfies the function constraints: least violation");
                (xc, c)
            } else {
                (xc.select(Axis(0), &feasible), c.select(Axis(0), &feasible))
            }
        };
        // The joint posterior distributions of the models on the candidates (covariance
        // and its factorization, the cost of TS) are computed in parallel
        let cstr_samplers = || {
            cstr_models
                .par_iter()
                .enumerate()
                .map(|(i, model)| match mapping.as_ref().map(|m| &m[n_obj + i]) {
                    Some(InternalCstrKind::Derived {
                        source,
                        scale,
                        offset,
                    }) => Ok(CstrSampler::Affine {
                        source: source - n_obj,
                        scale: *scale,
                        offset: *offset,
                    }),
                    _ => JointSampler::new(model.as_ref(), &xc).map(CstrSampler::Joint),
                })
                .collect::<std::result::Result<Vec<_>, _>>()
        };
        let obj_samplers = || {
            obj_models
                .par_iter()
                .map(|model| JointSampler::new(model.as_ref(), &xc))
                .collect::<std::result::Result<Vec<_>, _>>()
        };
        let (obj_samplers, cstr_samplers) = rayon::join(obj_samplers, cstr_samplers);
        // Sampling without replacement: candidates already selected by a previous sample
        // or duplicating an evaluated point are not available
        let mut available: Vec<bool> = duplicates(&xc, &self.xlimits, x_evaluated)
            .into_iter()
            .map(|dup| !dup)
            .collect();
        if !available.contains(&true) {
            info!("All TS candidate points duplicate evaluated points");
            available.fill(true);
        }
        Ok(TsCandidates {
            obj_samplers: obj_samplers?,
            cstr_samplers: cstr_samplers?,
            // Function constraints values are the same for all samples
            fcstr_values: c.columns().into_iter().map(|v| v.to_owned()).collect(),
            xc,
            c,
            available,
        })
    }

    /// Points selected from the `portfolio` batches, after imputed failed points if any
    /// (the same for all batches). `x_data` are the evaluated points.
    fn select_from(
        &self,
        kind: &Portfolio,
        portfolio: Vec<Batch>,
        x_data: &ArrayView2<f64>,
    ) -> Candidates {
        let mut points = portfolio[0].imputed();
        let mut members: Vec<Candidates> = portfolio
            .iter()
            .map(Batch::selected)
            .filter(|selected| selected.x.nrows() > 0)
            .collect();
        if members.is_empty() {
            return points;
        }
        if !matches!(kind, Portfolio::ThompsonSampling) {
            // Mixed-integer: members projected on discrete values, as the objective sees
            // them, members duplicating a better one or an evaluated point are dropped
            // (TS candidates are projected and distinct already)
            for member in members.iter_mut() {
                member.x = self.projected(&member.x);
            }
            let xdat = concatenate(
                Axis(0),
                &members
                    .iter()
                    .map(|m| m.x.row(0).insert_axis(Axis(0)))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let ranks: Vec<f64> = members.iter().map(|m| m.infill_value).collect();
            let kept = distinct_indices(&xdat, &self.xlimits, &ranks, &self.projected(x_data));
            members = members
                .into_iter()
                .enumerate()
                .filter_map(|(i, m)| kept.contains(&i).then_some(m))
                .collect();
        }
        let (ranks, max_points, fill_wrt): (Vec<f64>, usize, _) = match kind {
            // Draw order: the first sample is the Thompson sample, the next ones (sampled
            // without replacement) bring diversity in the batch.
            // Sampled minima are not compared as it would favour the most optimistic sample.
            Portfolio::ThompsonSampling => (
                (0..members.len()).map(|i| -(i as f64)).collect(),
                self.config.batch_size(),
                Some(x_data),
            ),
            _ => (
                members.iter().map(|m| m.infill_value).collect(),
                GP_VAR_PORTFOLIO_MAX_POINTS,
                None,
            ),
        };
        debug!(
            "Portfolio: {:?}",
            members
                .iter()
                .map(|m| m.x.row(0).to_vec())
                .collect::<Vec<_>>()
        );
        let selected = select_from_portfolio(members, &self.xlimits, &ranks, max_points, fill_wrt);
        points.append(selected);
        points
    }

    /// Train `surrogates` on `(xt, yt)` before selecting the `i`-th point of a batch.
    /// Theta hyperparameters are only optimized with the `first_weight` of the portfolio.
    fn train_for_point(
        &self,
        inputs: &SelectionInputs<impl CstrFn>,
        surrogates: &mut SurrogateSet,
        xt: &Array2<f64>,
        yt: &Array2<f64>,
        i: usize,
        first_weight: bool,
    ) -> Result<()> {
        log::debug!("activity: {:?}", inputs.activity);
        let do_clustering: DataClustering = ((inputs.init && i == 0) || inputs.recluster).into();

        // The fast (incremental) path is the default strategy; see
        // `must_optimize_theta` for when a full retrain is triggered instead.
        // Otherwise the fast path is attempted, itself able to escalate to a
        // full theta-optimized retraining should the incoming point(s) turn
        // out to be a poor surprise for the current surrogate, i.e. its
        // z-score exceeds `ZSCORE_THETA_OPTIM_THRESHOLD` (see
        // `update_models`'s z-score check).
        let point_index = self.point_index(inputs.iter) + i;
        let spec = self.train_spec(
            do_clustering,
            xt,
            inputs.activity,
            point_index,
            first_weight,
        );
        // Persisted models are already trained on the evaluated points at
        // the end of the previous iteration: they are not retrained on the
        // very same data.
        self.update_surrogates(surrogates, xt, yt, spec)
    }

    /// Failed points of the initial DOE with output values penalized by `models`
    /// (failsafe imputation strategy)
    fn impute_failed_points(
        &self,
        inputs: &SelectionInputs<impl CstrFn>,
        models: &[Box<dyn MixtureGpSurrogate>],
        x_fail: &Array2<f64>,
    ) -> Candidates {
        info!(
            "Impute failed initial points ({} points)...",
            x_fail.nrows()
        );
        let mut y_pen_imputed = Array2::zeros((x_fail.nrows(), self.config.n_surrogates()));
        let (obj_models, cstr_models) = models.split_at(self.config.n_obj_models());
        Zip::from(y_pen_imputed.rows_mut())
            .and(x_fail.rows())
            .for_each(|mut y_row, xfail| {
                let y_pred =
                    self.compute_penalized_point(&xfail, obj_models, cstr_models, &inputs.y_data);
                y_row.assign(&y_pred);
            });
        Candidates {
            x: x_fail.to_owned(),
            y: Array2::from_elem((x_fail.nrows(), inputs.y_data.ncols()), f64::NAN),
            c: self.evaluate_fcstrs(
                &crate::types::affine_fcstrs(inputs.fcstrs, inputs.fcstr_specs),
                x_fail,
            ),
            y_penalized: y_pen_imputed,
            infill_value: f64::INFINITY,
        }
    }

    /// Save `models` in the output directory, if any
    fn save_models(&self, models: &[Box<dyn MixtureGpSurrogate>], iter: u64) {
        use crate::{EGOR_GP_FILENAME, EGOR_INITIAL_GP_FILENAME, utils::gp_recorder};

        if let Some(outdir) = self.config.outdir.as_ref() {
            let filename = if iter == 0 {
                EGOR_INITIAL_GP_FILENAME
            } else {
                EGOR_GP_FILENAME
            };
            let filepath = std::path::Path::new(outdir).join(filename);
            match gp_recorder::save_gp_models(&filepath, models) {
                Ok(_) => log::info!("GP models saved to {:?}", filepath),
                Err(err) => log::info!("Cannot save GP models: {:?}", err),
            };
        }
    }

    /// Select the next point of the `batch` by optimizing the infill criterion built from
    /// `models` trained on `(xt, yt)`. Returns the point with its virtual (predicted) values,
    /// or `None` when no point can be selected.
    fn select_point(
        &self,
        inputs: &SelectionInputs<impl CstrFn>,
        models: &[Box<dyn MixtureGpSurrogate>],
        batch: &Batch,
        (xt, yt): (&Array2<f64>, &Array2<f64>),
        rng: &mut Xoshiro256Plus,
    ) -> Result<Option<Candidates>> {
        let (x_data, y_data, c_data) = (&inputs.x_data, &inputs.y_data, &inputs.c_data);
        let cstr_tol = inputs.cstr_tol;
        let best_index = inputs.best_index;

        let (obj_models, cstr_models) = models.split_at(self.config.n_obj_models());
        let obj_model = &obj_models[0];
        debug!("... surrogates trained");

        let ybest = y_data.row(best_index).to_owned();
        let xbest = x_data.row(best_index).to_owned();
        let cbest = c_data.row(best_index).to_owned();

        // fmin and xbest are kept the same for all q points
        // Would it be best to update them with regard to predicted virtual points?
        // Keep it simple: For the moment we keep them fixed to the current best observed point
        let (mut infill_data, sampling) = self.infill_obj_data(
            inputs,
            obj_model.as_ref(),
            cstr_models,
            batch.sigma_weight,
            rng,
        );
        let moo_criterion = if self.config.is_per_objective() {
            match self.moo_criterion(inputs, obj_models, batch, yt, rng) {
                Some(criterion) => Some(criterion),
                None => return Ok(None),
            }
        } else {
            None
        };
        // Starting points of the infill optimization from the best points of a sample
        let mut start_seeds = None;
        if let Some(criterion) = moo_criterion.as_ref() {
            let sample = sampling.sample(self.scaling_sample_size());
            let scale = if criterion.composition().is_log() {
                // Log criteria are not scaled (whatever the mono-objective infill criterion).
                // Far from the front, their landscape has many local maxima (where the
                // uncertainty is the largest) instead of being flat as linear criteria are:
                // the infill optimization also starts from the best points of the sample.
                start_seeds = Some(criterion.best_points(&sample, LOG_CRITERION_START_SEEDS));
                1.
            } else {
                criterion.scaling(&sample)
            };
            info!(
                "{} criterion ({} front points) scaling is updated to {scale}",
                criterion.name(),
                criterion.front_size()
            );
            infill_data.scale_infill_obj = scale;
        }

        let transformed_fcstrs = crate::types::affine_fcstrs(inputs.fcstrs, inputs.fcstr_specs);
        let cstr_funcs = self.infill_fcstrs(&transformed_fcstrs);

        let viability_model = self.viability_model(xt, inputs.x_fail)?;

        let sub_rng = Xoshiro256Plus::seed_from_u64(rng.r#gen());
        let xsamples = x_data.to_owned();
        // Hierarchical design space: one local search per configuration
        // (no random number drawn otherwise)
        let searches = self.configuration_searches(x_data, y_data, c_data, cstr_tol, rng);

        let infill_optpb = InfillOptProblem {
            obj_model: obj_model.as_ref(),
            cstr_models,
            cstr_funcs: &cstr_funcs,
            cstr_tols: cstr_tol,
            viability_model,
            alpha: self.config.feasibility_infill.alpha(),
            infill_data: &infill_data,
            actives: inputs.activity,
            moo_criterion: moo_criterion.as_ref(),
        };

        // best point of the sample, proposed instead of an evaluated point (see below)
        let best_sampled = start_seeds
            .as_ref()
            .filter(|seeds| seeds.nrows() > 0)
            .map(|seeds| seeds.row(0).to_owned());
        let current_best = (xbest, ybest, cbest);
        let (infill_obj, xk) = match searches {
            Some(searches) => self.optimize_infill_criterion_in_configurations(
                infill_optpb,
                searches,
                current_best,
            ),
            None => {
                let multistarter = MiddlePickerMultiStarter::new(&self.xlimits, &xsamples, sub_rng);
                match start_seeds {
                    Some(seeds) => self.optimize_infill_criterion(
                        infill_optpb,
                        SeededMultiStarter::new(multistarter, seeds),
                        current_best,
                    ),
                    None => {
                        self.optimize_infill_criterion(infill_optpb, multistarter, current_best)
                    }
                }
            }
        };
        debug!("+++++++  xk = {xk}");
        // A log criterion resolves the tiny improvement that the residual uncertainty of the
        // surrogates at evaluated points (nugget) still gives, typically at an extreme point of
        // the front: when its maximum is found at an evaluated point, which would be rejected
        // again and again, the best point of the sample is proposed instead.
        let (infill_obj, xk) = match (best_sampled, moo_criterion.as_ref()) {
            (Some(x_sampled), Some(criterion)) if !is_update_ok(xt, &xk) => {
                info!(
                    "{} maximum found at an evaluated point, best sampled point proposed instead",
                    criterion.name()
                );
                (-criterion.value(&x_sampled.to_vec()), x_sampled)
            }
            _ => (infill_obj, xk),
        };

        // infill objective was minimized while infill criterion itself
        // is expected to be maximized hence the negative sign here
        Ok(self.candidate(&xk.view(), y_data, models, &transformed_fcstrs, -infill_obj))
    }

    /// Candidate point `xk` with its virtual output values (see [`QEiStrategy`]), its
    /// penalized values (used should its evaluation fail) and its function constraints
    /// values as stored in data (unscaled). `None` when its values cannot be predicted.
    fn candidate(
        &self,
        xk: &ArrayView1<f64>,
        y_data: &ArrayView2<f64>,
        models: &[Box<dyn MixtureGpSurrogate>],
        fcstrs: &[impl CstrFn],
        infill_value: f64,
    ) -> Option<Candidates> {
        let (obj_models, cstr_models) = models.split_at(self.config.n_obj_models());
        match self.compute_virtual_point(xk, y_data, obj_models, cstr_models) {
            Ok(yk) => {
                let yk = Array2::from_shape_vec((1, self.config.n_surrogates()), yk).unwrap();
                let yk_pen = self.compute_penalized_point(xk, obj_models, cstr_models, y_data);
                let xk = xk.to_owned().insert_axis(Axis(0));
                let ck = self.evaluate_fcstrs(fcstrs, &xk);
                Some(Candidates {
                    x: xk,
                    y: yk,
                    c: ck,
                    y_penalized: yk_pen.insert_axis(Axis(0)),
                    infill_value,
                })
            }
            Err(err) => {
                info!("Error while getting virtual point: {err}");
                None
            }
        }
    }

    /// Multi-objective criterion (EIM, EHVI, qEHVI, LogEHVI) wrt the Pareto front of the data `yt`,
    /// including virtual points of the batch so far (actual data only with qEHVI).
    /// Returns `None` when the qEHVI criterion is not available.
    fn moo_criterion<'a>(
        &self,
        inputs: &SelectionInputs<impl CstrFn>,
        obj_models: &'a [Box<dyn MixtureGpSurrogate>],
        batch: &Batch,
        yt: &Array2<f64>,
        rng: &mut Xoshiro256Plus,
    ) -> Option<MooCriterion<'a>> {
        let n_obj = self.config.n_obj();
        let ct = if self.config.moo_strategy() == crate::MooStrategy::QEhvi {
            inputs.c_data.to_owned()
        } else {
            concatenate![Axis(0), inputs.c_data.to_owned(), batch.points.c.to_owned()]
        };
        // failed points with imputed values are never part of the front
        let excluded = self.config.imputed_rows(&inputs.x_data, inputs.x_fail);
        let front = pareto_front_indices(yt, &ct, n_obj, inputs.cstr_tol, &excluded);
        let objs = yt.slice(s![.., ..n_obj]);
        let criterion = match self.config.moo_strategy() {
            crate::MooStrategy::QEhvi if batch.selected_x().nrows() > 0 => {
                match QEhviCriterion::new(
                    obj_models,
                    &objs,
                    &front,
                    &batch.selected_x(),
                    fd_steps(&self.config.xtypes),
                    rng.r#gen(),
                ) {
                    Ok(criterion) => MooCriterion::QEhvi(criterion),
                    Err(err) => {
                        log::error!(
                            "qEHVI criterion not available, batch stopped at {} points: {err}",
                            batch.selected_x().nrows()
                        );
                        return None;
                    }
                }
            }
            crate::MooStrategy::Ehvi | crate::MooStrategy::QEhvi => {
                MooCriterion::Ehvi(EhviCriterion::new(obj_models, &objs, &front))
            }
            crate::MooStrategy::LogEhvi => {
                MooCriterion::LogEhvi(LogEhviCriterion::new(obj_models, &objs, &front))
            }
            _ => MooCriterion::Eim(EimCriterion::new(
                obj_models,
                &objs,
                &front,
                self.config.moo.eim_aggregation,
            )),
        };
        Some(criterion)
    }
}
