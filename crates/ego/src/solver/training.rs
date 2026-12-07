//! Surrogate models training: clustering, theta hyperparameters, full or incremental updates,
//! viability model.

use crate::EgorSolver;
use crate::FullActivity;
use crate::errors::{EgoError, Result};
use crate::solver::coego;
use crate::solver::surrogate_set::{DataClustering, SurrogateSet, ThetaOptimization, TrainSpec};
use crate::types::*;

use egobox_gp::ThetaTuning;

use egobox_moe::AffinedSurrogate;
use egobox_moe::{Clustering, CorrelationSpec, MixtureGpSurrogate, NbClusters, RegressionSpec};
use log::{debug, info};
use ndarray::{Array1, Array2, ArrayBase, Axis, Data, Ix1, Ix2, Zip, concatenate, s};
use rayon::prelude::*;
use serde::{Serialize, de::DeserializeOwned};

/// Minimum number of training points required before considering
/// the surrogate data-starved wrt to the dimension of the problem.
const MIN_POINTS_THRESHOLD: usize = 50;

/// Below `MIN_POINTS_DIM_FACTOR * dim` training points, the surrogate is
/// considered data-starved: theta hyperparameters are always (re)optimized
/// from scratch instead of reused/incrementally updated.
const MIN_POINTS_DIM_FACTOR: usize = 2;

/// z-score threshold on the newly added point(s) prediction error
/// `(y_new - y_pred).abs() / var_pred.sqrt()`, above which the incremental
/// "fast path" model update is abandoned in favor of a full retraining with
/// theta optimization: a large z-score means the current hyperparameters no
/// longer explain the data well.
const ZSCORE_THETA_OPTIM_THRESHOLD: f64 = 1.0;

/// Trained surrogate models with their theta hyperparameters (one row per expert)
type TrainedModels = (Vec<Box<dyn MixtureGpSurrogate>>, Vec<Array2<f64>>);

impl<SB, C> EgorSolver<SB, C>
where
    SB: SurrogateBuilder + Serialize + DeserializeOwned,
    C: CstrFn,
{
    /// Name of the k-th surrogate model used in logs
    fn model_name(&self, k: usize) -> String {
        let n_obj_models = self.config.n_obj_models();
        if k >= n_obj_models {
            format!("Constraint[{}]", k - n_obj_models + 1)
        } else if n_obj_models == 1 {
            "Objective".to_string()
        } else {
            format!("Objective[{}]", k + 1)
        }
    }

    /// Whether we have to recluster the data
    pub(crate) fn needs_reclustering(&self, added: usize, prev_added: usize) -> bool {
        self.config.gp.n_clusters.is_auto()
            && (added != 0 && added.is_multiple_of(10) && added - prev_added > 0)
    }

    /// Copy of the surrogate builder configured with the GP settings,
    /// the given number of clusters and recombination
    pub(crate) fn configured_builder(
        &self,
        n_clusters: NbClusters,
        recombination: egobox_moe::Recombination<f64>,
    ) -> SB {
        let mut builder = self.surrogate_builder.clone();
        builder.set_kpls_dim(self.config.gp.kpls_dim);
        builder.set_regression_spec(self.config.gp.regression_spec);
        builder.set_correlation_spec(self.config.gp.correlation_spec);
        builder.set_n_clusters(n_clusters);
        builder.set_recombination(recombination);
        builder.set_optim_params(self.config.gp.n_start, self.config.gp.max_eval);
        builder.set_noise_ratio(self.config.gp.noise_ratio.clone());
        builder.set_theta_optimizer(self.config.gp.theta_optimizer);
        builder.set_cancellation(self.cancellation.clone());
        // With a hierarchical design space, the algebraic kernel when the GP
        // options allow it (see `ValidEgorConfig::check`)
        builder.set_design_space(self.config.design_space.clone());
        builder
    }

    /// Theta tuning from the configured initial theta: optimized within the configured
    /// bounds, or fixed
    pub(crate) fn configured_theta_tuning(&self, theta: ThetaOptimization) -> ThetaTuning<f64> {
        match theta {
            ThetaOptimization::Enabled => {
                let bounds = crate::utils::theta_bounds(&self.config.gp.theta_tuning);
                ThetaTuning::Full {
                    init: crate::utils::clamp_theta_init(
                        self.config.gp.theta_tuning.init(),
                        &bounds,
                    ),
                    bounds,
                }
            }
            ThetaOptimization::Disabled => self.config.gp.theta_tuning.to_fixed(),
        }
    }

    /// Theta tunings of the clusters from their theta `inits` (one row per cluster):
    /// optimized within the configured `bounds` from the inits, or fixed to them
    fn theta_tunings(
        inits: &Array2<f64>,
        theta: ThetaOptimization,
        bounds: &Array1<(f64, f64)>,
    ) -> Vec<ThetaTuning<f64>> {
        inits
            .outer_iter()
            .map(|init| match theta {
                ThetaOptimization::Enabled => ThetaTuning::Full {
                    init: crate::utils::clamp_theta_init(&init.to_owned(), bounds),
                    bounds: bounds.to_owned(),
                },
                ThetaOptimization::Disabled => ThetaTuning::Fixed(init.to_owned()),
            })
            .collect()
    }

    /// Build the `k`-th surrogate model given training data and surrogate builder.
    /// Clustering is regenerated when `spec.clustering` asks for it, otherwise the
    /// previous `clustering` is reused. `theta_inits` allows to reuse previous theta
    /// without fully retraining the surrogates, when `spec.theta` does not require
    /// their optimization (faster execution at the cost of surrogate quality)
    fn make_clustered_surrogate(
        &self,
        k: usize,
        xt: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        yt: &ArrayBase<impl Data<Elem = f64>, Ix1>,
        spec: TrainSpec,
        clustering: Option<&Clustering>,
        theta_inits: Option<&Array2<f64>>,
    ) -> Result<(Box<dyn MixtureGpSurrogate>, Array2<f64>)> {
        let model_name = self.model_name(k);
        let mut builder = self.configured_builder(
            self.config.gp.n_clusters.clone(),
            self.config.gp.recombination,
        );
        let mut model = None;

        let dim = self.config.gp.kpls_dim.unwrap_or(xt.ncols());

        let mut best_theta_inits = if let Some(inits) = theta_inits {
            inits.to_owned()
        } else {
            let nb = self.config.gp.n_clusters.n_or_else_one();
            let mut inits = Array2::zeros((nb, dim));
            let default_init = self.config.gp.theta_tuning.init();
            Zip::from(inits.rows_mut()).for_each(|mut r| r.assign(default_init));
            inits
        };

        let theta_bounds = crate::utils::theta_bounds(&self.config.gp.theta_tuning);

        // KPLS takes priority: full theta optimization in PLS-reduced space,
        // otherwise the activity strategy determines the variables whose theta are optimized
        let kpls = self.config.gp.kpls_dim.is_some();
        let actives = if kpls {
            FullActivity.activity(spec.actives.len())
        } else {
            spec.actives.to_owned()
        };
        let partial_optim = spec.theta == ThetaOptimization::Enabled && !kpls;

        for (i, active) in actives.outer_iter().enumerate() {
            // Hyperparameters of the first objective model are logged
            let log_tunings = |tunings: &[ThetaTuning<f64>]| {
                if i == 0 && k == 0 {
                    match spec.theta {
                        ThetaOptimization::Enabled => {
                            info!("{model_name} model hyperparameters optim init >>> {tunings:?}")
                        }
                        ThetaOptimization::Disabled => {
                            info!("{model_name} model hyperparameters reused >>> {tunings:?}")
                        }
                    }
                }
            };
            let gp = match (spec.clustering, clustering) {
                (DataClustering::Regenerate, _) => {
                    let theta_tunings = match self.config.gp.n_clusters {
                        NbClusters::Auto { max: _ } => {
                            if !self.config.activity_strategy.supports_auto_clustering() {
                                log::warn!(
                                    "Automated clustering not available with cooperative activity strategy"
                                )
                            }
                            // The number of clusters is not known yet: a single tuning,
                            // used for all clusters, from the configured initial theta
                            vec![self.configured_theta_tuning(spec.theta)]
                        }
                        NbClusters::Fixed { nb: _ } => {
                            let mut tunings =
                                Self::theta_tunings(&best_theta_inits, spec.theta, &theta_bounds);
                            if partial_optim {
                                coego::partial_tunings(&active.to_vec(), &mut tunings);
                            }
                            log_tunings(&tunings);
                            tunings
                        }
                    };
                    builder.set_theta_tunings(&theta_tunings);

                    if i == 0 {
                        info!("{model_name} clustering and training...");
                    }
                    let gp = builder.train(xt.view(), yt.view())?;

                    if i == 0 {
                        info!(
                            "... {} trained ({} / {})",
                            model_name,
                            gp.n_clusters(),
                            gp.recombination()
                        );
                    }
                    gp
                }
                (DataClustering::Fixed, Some(clustering)) => {
                    let mut tunings =
                        Self::theta_tunings(&best_theta_inits, spec.theta, &theta_bounds);
                    if partial_optim {
                        self.config
                            .activity_strategy
                            .adjust_theta_tuning(&active.to_vec(), &mut tunings);
                    }
                    log_tunings(&tunings);
                    builder.set_theta_tunings(&tunings);
                    builder.train_on_clusters(xt.view(), yt.view(), clustering)?
                }
                (DataClustering::Fixed, None) => {
                    return Err(EgoError::InternalError(format!(
                        "{model_name}: no clustering to reuse"
                    )));
                }
            };

            best_theta_inits = Array2::from_shape_vec(
                (gp.experts().len(), gp.experts()[0].theta().len()),
                gp.experts()
                    .iter()
                    .flat_map(|expert| expert.theta().to_vec())
                    .collect(),
            )
            .expect("Theta initialization failure");

            if self.config.activity_strategy.is_cooperative()
                && !self.config.gp.n_clusters.is_mono()
            {
                log::warn!(
                    "Cooperative activity theta update wrt likelihood not implemented in multi-cluster setting"
                );
            }
            model = Some(gp)
        }
        Ok((model.expect("Surrogate model is trained"), best_theta_inits))
    }

    /// Viability surrogate trained on `x_train` (safe points) and `x_fail` (failed points),
    /// when the failsafe strategy or the feasibility infill strategy requires it
    /// and there are failed points. Errors when its training fails or is interrupted.
    pub(crate) fn viability_model(
        &self,
        x_train: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        x_fail: Option<&Array2<f64>>,
    ) -> Result<Option<Box<dyn MixtureGpSurrogate>>> {
        let required = self.config.failsafe_strategy == FailsafeStrategy::Viability
            || self.config.feasibility_infill.is_enabled();
        match x_fail {
            Some(x_fail) if required && x_fail.nrows() > 0 => {
                info!(
                    "Build viability surrogate with {} safe and {} failed points...",
                    x_train.nrows(),
                    x_fail.nrows()
                );
                self.train_viability_surrogate(x_train, x_fail).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// Train GP model for viability surrogate (binary classification)
    /// given training data and surrogate builder.
    /// The GP settings of the objective and constraints models do not apply: the viability
    /// model has its own (single cluster, constant regression, absolute exponential correlation).
    pub(crate) fn train_viability_surrogate(
        &self,
        x_data: &ArrayBase<impl Data<Elem = f64>, Ix2>,
        x_fail: &ArrayBase<impl Data<Elem = f64>, Ix2>,
    ) -> Result<Box<dyn MixtureGpSurrogate>> {
        let mut builder = self.surrogate_builder.clone();
        builder.set_cancellation(self.cancellation.clone());
        builder.set_design_space(self.config.design_space.clone());

        // Use kpls reduction if nx>10
        if x_data.ncols() > 10 {
            builder.set_kpls_dim(Some(10));
        }

        builder.set_regression_spec(RegressionSpec::CONSTANT);
        builder.set_correlation_spec(CorrelationSpec::ABSOLUTEEXPONENTIAL);
        builder.set_n_clusters(NbClusters::Fixed { nb: 1 });
        builder.set_recombination(egobox_moe::Recombination::Hard);

        let xt = concatenate(Axis(0), &[x_data.view(), x_fail.view()]).unwrap();

        let mut yt = Array1::ones(x_data.nrows() + x_fail.nrows());
        yt.slice_mut(s![x_data.nrows()..]).fill(0.0); // failed points labeled as 0.0

        info!("Viability GP training...");
        let gp = builder.train(xt.view(), yt.view())?;
        info!(
            "... Viability GP trained ({} / {})",
            gp.n_clusters(),
            gp.recombination()
        );
        Ok(gp)
    }

    /// Train all output columns in parallel (no deduplication).
    fn train_all_columns(
        &self,
        xt: &Array2<f64>,
        yt: &Array2<f64>,
        spec: TrainSpec,
        surrogates: &SurrogateSet,
    ) -> Result<TrainedModels> {
        let models_and_inits = (0..self.config.n_surrogates())
            .into_par_iter()
            .map(|k| {
                self.make_clustered_surrogate(
                    k,
                    xt,
                    &yt.slice(s![.., k]).to_owned(),
                    spec,
                    surrogates.clusterings[k].as_ref(),
                    surrogates.theta_inits[k].as_ref(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(models_and_inits.into_iter().unzip())
    }

    /// Train only primary constraint columns and derive transformed ones
    /// via [`AffinedSurrogate`] wrappers.
    fn train_with_mapping(
        &self,
        mapping: &[InternalCstrKind],
        xt: &Array2<f64>,
        yt: &Array2<f64>,
        spec: TrainSpec,
        surrogates: &SurrogateSet,
    ) -> Result<TrainedModels> {
        let primary_indices: Vec<usize> = mapping
            .iter()
            .enumerate()
            .filter_map(|(i, kind)| matches!(kind, InternalCstrKind::Primary).then_some(i))
            .collect();

        let primary_results: Vec<(usize, Box<dyn MixtureGpSurrogate>, Array2<f64>)> =
            primary_indices
                .into_par_iter()
                .map(|k| {
                    let (model, inits) = self.make_clustered_surrogate(
                        k,
                        xt,
                        &yt.slice(s![.., k]).to_owned(),
                        spec,
                        surrogates.clusterings[k].as_ref(),
                        surrogates.theta_inits[k].as_ref(),
                    )?;
                    Ok((k, model, inits))
                })
                .collect::<Result<_>>()?;

        let mut models: Vec<Option<Box<dyn MixtureGpSurrogate>>> =
            (0..mapping.len()).map(|_| None).collect();
        let mut inits: Vec<Option<Array2<f64>>> = (0..mapping.len()).map(|_| None).collect();

        for (k, model, init) in primary_results {
            models[k] = Some(model);
            inits[k] = Some(init);
        }

        for (k, kind) in mapping.iter().enumerate() {
            if let InternalCstrKind::Derived {
                source,
                scale,
                offset,
            } = kind
            {
                let source_model = models[*source].as_ref().unwrap();
                let cloned = source_model.clone();
                models[k] = Some(Box::new(AffinedSurrogate::new(cloned, *scale, *offset)));
                inits[k] = inits[*source].clone();
            }
        }

        Ok((
            models.into_iter().map(|o| o.unwrap()).collect(),
            inits.into_iter().map(|o| o.unwrap()).collect(),
        ))
    }

    /// Retrain surrogates from scratch (the "slow path"), whatever clustering/theta
    /// optimization settings are given, and store the resulting models/inits.
    fn retrain_from_scratch(
        &self,
        surrogates: &mut SurrogateSet,
        xt: &Array2<f64>,
        yt: &Array2<f64>,
        spec: TrainSpec,
    ) -> Result<Vec<Option<Array2<f64>>>> {
        let mapping = self
            .config
            .cstr_specs
            .as_ref()
            .map(|s| output_mapping(self.config.n_obj_models(), s));

        let (models_new, inits) = if let Some(ref mapping) = mapping {
            self.train_with_mapping(mapping, xt, yt, spec, surrogates)?
        } else {
            self.train_all_columns(xt, yt, spec, surrogates)?
        };

        surrogates.models = models_new;
        Ok(inits.into_iter().map(Some).collect())
    }

    /// Check whether the point(s) about to be added trigger the z-score guard:
    /// for each output `k`, compare the new `y` value(s) to the current model
    /// prediction `y_pred +- sqrt(var_pred)`. A z-score
    /// `(y_new - y_pred).abs() / var_pred.sqrt()` greater than
    /// `ZSCORE_THETA_OPTIM_THRESHOLD` means the new point is a poor surprise
    /// for the current surrogate, so its hyperparameters can no longer be
    /// trusted as-is.
    fn zscore_exceeds_threshold(
        &self,
        models: &[Box<dyn MixtureGpSurrogate>],
        xt: &Array2<f64>,
        yt: &Array2<f64>,
    ) -> bool {
        for (k, model) in models.iter().enumerate() {
            let (xt_model, _yt_model) = model.training_data();
            let n_old = xt_model.nrows();
            let n_new = xt.nrows();
            if n_new <= n_old {
                continue;
            }
            let x_new = xt.slice(s![n_old..n_new, ..]);
            let y_new = yt.slice(s![n_old..n_new, k]);

            let (y_pred, var_pred) = match model.predict_valvar(&x_new.view()) {
                Ok(pv) => pv,
                Err(err) => {
                    info!("z-score check: prediction failed for model {k}: {err}, skipping");
                    continue;
                }
            };

            for i in 0..y_new.len() {
                let std_pred = var_pred[i].max(0.0).sqrt();
                let err = (y_new[i] - y_pred[i]).abs();
                let zscore = if std_pred > f64::EPSILON {
                    err / std_pred
                } else if err > f64::EPSILON {
                    f64::INFINITY
                } else {
                    0.0
                };
                if zscore > ZSCORE_THETA_OPTIM_THRESHOLD {
                    info!(
                        "New point z-score={zscore:.3} > {ZSCORE_THETA_OPTIM_THRESHOLD} for model {k}: triggering theta optimization"
                    );
                    return true;
                }
            }
        }
        false
    }

    /// Whether theta hyperparameters must be fully (re)optimized (as opposed to
    /// reused as-is / via the fast incremental-update path), given the current
    /// training set size and clustering state.
    ///
    /// True while the surrogate is still data-starved
    /// (`nb_points < max(MIN_POINTS_DIM_FACTOR * dim, MIN_POINTS_THRESHOLD)`),
    /// whenever the clustering itself is (re)generated, or -- only relevant for
    /// q-points batches (`batch > 1`), where the incoming points i>0 within a
    /// batch are Kriging-believer virtual (predicted, not evaluated) values, for
    /// which the z-score check is not meaningful -- on the legacy periodic
    /// `optmod` override, kept as a fallback in that case. `point_index` is the
    /// global point index (`iter * batch [+ i]`) used for that periodic check.
    pub(crate) fn must_optimize_theta(
        &self,
        do_clustering: DataClustering,
        nb_points: usize,
        dim: usize,
        point_index: usize,
    ) -> bool {
        if self.config.gp.theta_tuning.is_fixed() {
            return false;
        }
        let periodic_optim = self.config.qei_config.batch > 1
            && self.config.qei_config.optmod > 1
            && point_index.is_multiple_of(self.config.qei_config.optmod);
        do_clustering == DataClustering::Regenerate
            || nb_points < (MIN_POINTS_DIM_FACTOR * dim).max(MIN_POINTS_THRESHOLD)
            || periodic_optim
    }

    /// Bring `surrogates` models in line with the whole training data `(x_data, y_data)`
    /// (see `must_optimize_theta` for the full-retrain-vs-fast-path decision)
    /// then sync their clusterings/theta inits with the resulting models.
    /// `point_index` is the global point index used by `must_optimize_theta`.
    pub(crate) fn refresh_models(
        &self,
        surrogates: &mut SurrogateSet,
        x_data: &Array2<f64>,
        y_data: &Array2<f64>,
        actives: &Array2<usize>,
        do_clustering: DataClustering,
        point_index: usize,
    ) -> Result<()> {
        let spec = self.train_spec(do_clustering, x_data, actives, point_index, true);
        self.update_surrogates(surrogates, x_data, y_data, spec)
    }

    /// Specification of the training of the models on `x_data`: theta hyperparameters are
    /// optimized when `theta_optim_allowed` and required (see [`Self::must_optimize_theta`])
    pub(crate) fn train_spec<'a>(
        &self,
        clustering: DataClustering,
        x_data: &Array2<f64>,
        actives: &'a Array2<usize>,
        point_index: usize,
        theta_optim_allowed: bool,
    ) -> TrainSpec<'a> {
        let dim = self.config.gp.kpls_dim.unwrap_or(x_data.ncols());
        let optimize_theta = theta_optim_allowed
            && self.must_optimize_theta(clustering, x_data.nrows(), dim, point_index);
        TrainSpec {
            clustering,
            theta: optimize_theta.into(),
            actives,
        }
    }

    /// Train `surrogates` models on `(xt, yt)` as specified by `spec`, then sync their
    /// clusterings/theta inits with the resulting models.
    ///
    /// With a fixed clustering, models already trained on all `xt` rows are
    /// left untouched: retraining on the very same data is pointless.
    pub(crate) fn update_surrogates(
        &self,
        surrogates: &mut SurrogateSet,
        xt: &Array2<f64>,
        yt: &Array2<f64>,
        spec: TrainSpec,
    ) -> Result<()> {
        let inits = if surrogates.is_up_to_date(spec.clustering, xt.nrows()) {
            debug!("Surrogates already up to date with {} points", xt.nrows());
            vec![None; surrogates.models.len()]
        } else {
            info!(
                "Update surrogates with {} points... clustering={:?} optimize_theta={:?}",
                xt.nrows(),
                spec.clustering,
                spec.theta
            );
            self.update_models(surrogates, xt, yt, spec)?
        };
        surrogates.sync(&inits);
        Ok(())
    }

    /// Update the surrogate models with new data.
    /// When clustering is fixed and theta optimization is disabled, attempts
    /// an incremental update of existing models before falling back to full retraining.
    /// Before performing this incremental "fast path" update, the new point(s) z-score
    /// is checked against the current models: a large z-score (see
    /// `ZSCORE_THETA_OPTIM_THRESHOLD`) means the surrogate hyperparameters are no
    /// longer trustworthy, so a full theta-optimized retraining is triggered instead.
    fn update_models(
        &self,
        surrogates: &mut SurrogateSet,
        xt: &Array2<f64>,
        yt: &Array2<f64>,
        spec: TrainSpec,
    ) -> Result<Vec<Option<Array2<f64>>>> {
        if spec.clustering == DataClustering::Regenerate || spec.theta == ThetaOptimization::Enabled
        {
            // Slow path: retrain from scratch
            return self.retrain_from_scratch(surrogates, xt, yt, spec);
        }

        // Fast path candidate: incremental update.
        let models = &mut surrogates.models;
        if !models.is_empty() {
            // Check the incoming point(s) against the current surrogate before
            // committing to the cheap incremental update: a large z-score means
            // the fast path is no longer trustworthy, so escalate to a full
            // theta-optimized retraining instead of adding the point as-is.
            if self.zscore_exceeds_threshold(models, xt, yt) {
                let spec = TrainSpec {
                    theta: ThetaOptimization::Enabled,
                    ..spec
                };
                return self.retrain_from_scratch(surrogates, xt, yt, spec);
            }

            let mut update_failed = false;
            let old_models: Vec<Box<dyn MixtureGpSurrogate>> = std::mem::take(models);
            let mut results = Vec::with_capacity(old_models.len());
            let mut old_models = old_models.into_iter().enumerate();
            for (k, model) in old_models.by_ref() {
                let (xt_model, _yt_model) = model.training_data();
                let n_old = xt_model.nrows();
                let n_new = xt.nrows();
                if n_new > n_old {
                    let x_new = xt.slice(s![n_old..n_new, ..]);
                    let y_new = yt.slice(s![n_old..n_new, k]);
                    match model.update(&x_new.view(), &y_new.view()) {
                        Ok(updated) => {
                            results.push(updated);
                        }
                        Err(err) => {
                            info!("Incremental update failed for model {k}: {err}, retraining...");
                            update_failed = true;
                            results.push(model);
                            break;
                        }
                    }
                } else {
                    results.push(model);
                }
            }
            // models not updated yet are kept, should retraining fail
            results.extend(old_models.map(|(_, model)| model));
            *models = results;
            if !update_failed {
                return Ok(vec![None; models.len()]);
            }
        }

        // Fall through to slow path: retrain from scratch
        self.retrain_from_scratch(surrogates, xt, yt, spec)
    }
}
