# Changes

## Unreleased

* STREGO global phase solved by NSMA, as in the STREGO paper: every 5 generations, the points of the first NSGA-II
  front of largest crowding distance are improved by projected gradient steps on the posterior mean and the IVR
  (`MeanIvrGlobal::refinement`, default true; continuous variables). New posterior covariance gradients:
  `GaussianProcess::predict_covariance_with_gradients` (egobox-gp) and
  `GpSurrogateExt::predict_covariance_with_gradients` (egobox-moe)
  by @relf in <https://github.com/relf/EGObox/pull/636>
* STREGO: a global batch of one point is the Pareto point of smallest posterior mean, as in the STREGO reference
  implementation, instead of the point nearest the centroid of the Pareto set
  by @relf in <https://github.com/relf/EGObox/pull/635>
* STREGO with constraints: while no evaluated point is feasible, the global phase selects its batch from the Pareto
  set minimizing the predicted constraint violation and maximizing the IVR, without constraints. Before, constrained
  domination reduced the Pareto set to the point of smallest predicted violation, hence a batch of one point
  by @relf in <https://github.com/relf/EGObox/pull/634>
* TREGO with constraints: while the best point is infeasible, the sufficient decrease is tested on the sum of the
  constraint violations instead of the objective, and reaching a feasible point is a success. Before, steps reducing
  the violation counted as failures, and the trust region shrank without limit until a feasible point was found
  by @relf in <https://github.com/relf/EGObox/pull/633>
* STREGO global phase: `TregoStrategy::mean_ivr(MeanIvrGlobal)` makes the global steps of TREGO select a batch of
  points (3 by default) from the Pareto set minimizing the posterior mean and maximizing the integrated variance
  reduction (IVR) of the objective surrogate, approximated by NSGA-II (population 100, 20 generations), the batch
  being the Pareto points nearest the centroids of a k-means clustering in the input space (Diouane et al. 2026).
  `TregoStrategy::strego()` gives STREGO with the settings of the paper (one global step, then one local step
  minimizing the posterior mean of a local GP, trust region factors 0.5 and 0.7), for noisy as well as noise-free
  objectives (single-cluster surrogates). Python: `TregoConfig.strego()` and the `TregoConfig` options
  `mean_ivr_batch`, `local_gp`, `local_gp_min_points`, `local_mean`, `beta_uncertain` and `beta_empty`
  by @relf in <https://github.com/relf/EGObox/pull/632>
* Multi-objective: new `MooStrategy::Pots` (Python `MooStrategy.POTS`), Pareto optimal Thompson sampling (qPOTS,
  Renganathan and Carlson 2023) on a finite candidate set, for batches of any size: at each iteration, one joint
  posterior sample of each objective and constraint surrogate is drawn on candidate points (Latin hypercube points
  and perturbations of the points of the current Pareto set), and the batch points are picked by sequential maximin (farthest from the evaluated points and the points already
  picked) among the non-dominated sampled feasible candidates, then among the next sampled fronts if needed. The
  surrogates are trained once per iteration, without virtual points, and no infill criterion is optimized. Requires
  single-cluster surrogates
  by @relf in <https://github.com/relf/EGObox/pull/630>
* Multi-objective: new `MooStrategy::LogEhvi` (Python `MooStrategy.LOG_EHVI`), the logarithm of the Expected
  Hypervolume Improvement (LogEHVI, Ament et al. 2023): the closed form of EHVI computed in log space, with its
  analytic gradient. Where the predictions are dominated by the Pareto front by more than a few standard deviations,
  EHVI and its gradient underflow to zero, while LogEHVI keeps them informative for the infill optimizer, as LogEI
  does for EI. With the constrained infill criterion, the log of the probability of feasibility is added to it. As its
  landscape far from the front has many local maxima, the infill optimization also starts from the best points of a
  random sample, the best one being proposed when the maximum found is an evaluated point. Same box decomposition and
  limits as EHVI, which stays the default strategy for 2 or 3 objectives
  by @relf in <https://github.com/relf/EGObox/pull/629>
* Multi-objective: `ParetoResult::predicted_front(&PredictedFrontConfig)` (Python
  `BelfegorOptim.predicted_front(pop_size, n_gen, seed)`) gives a dense Pareto front predicted by the surrogates of
  the final state: NSGA-II minimizes the surrogate means of the objectives, subject to the surrogate means of the
  constraints, from the Pareto set and Latin hypercube points. `PredictedFront` holds the points, their predicted
  objectives and standard deviations, sorted by the first objective, and whether they are predicted feasible. Not
  available after ParEGO, which keeps no surrogate per objective; function constraints are not applied. The
  surrogates are predicted in parallel. The `belfegor_pymoo.py` example plots it with `--predicted`
  by @relf in <https://github.com/relf/EGObox/pull/628>

## Version 1.3.0 - 10/12/2026

This release extends the algebraic kernel of hierarchical design spaces to every correlation model and to KPLS,
adds trust regions (TuRBO/SCBO) and batches to the Thompson Sampling infill strategy, now drawing its candidates in a
trust region by default, adds scrambled Sobol' sampling, and fixes GP hyperparameters checks, KPLS weights and
several `Egor` infill criterion gradients. The Python API changes are additive, except the deprecated
`TregoConfig.sigma0`; breaking changes are Rust only (crates: `egobox-ego` 0.46.0, `egobox-gp` 0.40.0, `egobox-moe`
0.40.0, `egobox-gpx` 0.9.0, `egobox-doe` 0.35.3). Binary GP model files and hot start checkpoints of 1.2.0 no longer
load. `egobox-doe` 0.35.3 makes the 1.2.0 Rust crates build from crates.io again. See
[release notes](doc/release-notes-1.3.0.md) for details.

* **Compatibility**: binary GP model files (`.bin`, e.g. `egor_gp.bin`) and `Egor` hot start checkpoints saved by
  1.2.0 or earlier no longer load: GP models now save their theta groups (`GpParams::theta_groups`), needed to
  predict. JSON GP model files still load, hierarchical models of 1.2.0 included, and predict the same.
  `egobox-gp` and `egobox-moe` are bumped to 0.40.0 for this format change (their API is unchanged)
  by @relf in <https://github.com/relf/EGObox/pull/604>
* **Compatibility**: `Egor` hot start checkpoints saved before the TS trust regions (`EgorState::ts_regions`) no
  longer load
  by @relf in <https://github.com/relf/EGObox/pull/623>
* **Behaviour change**: `InfillStrategy::TS` (Python `InfillStrategy.TS`) draws its candidates in a trust region by
  default with continuous variables: results differ from 1.2.0, `ThompsonSampling::default().trust_regions(0)` gives
  the global candidates back
  by @relf in <https://github.com/relf/EGObox/pull/623>
* **Compatibility**: a qEI batch (`configure_qei(|qei| qei.batch(q))`, q > 1) with Thompson Sampling is refused, use
  `infill_criterion(Box::new(ThompsonSampling::default().batch(q)))` (Python is unchanged). TS batches no longer
  re-optimize hyperparameters every `optmod` points: the z-score trigger applies, as with a single point
  by @relf in <https://github.com/relf/EGObox/pull/623>
* **Breaking changes**: `egobox-ego` 0.46.0 removes its dead public API: `RunInfo` and the `run_info` setters,
  `EgorConfig::default_doe`, `no_outdir`, `runtime_flags` (use `configure_runtime_flags`), `GpConfig::no_kpls`
  (use `kpls_dim(None)`), `EgoError::InvalidValue`, `LinfaError`, `LoadBinaryError` and `NoMorePointToAddError`,
  `internal_cstr_mapping`, `transform_function_constraints` (use `transform_constraints_at(c, 0, specs)`) and the
  `Default` of `MooStrategy`. `RuntimeFlags::use_state_recorder` is renamed `use_state_recording`.
  `InternalCstrKind`, `n_internal_cstrs`, `function_cstr_affine_mapping` and `ProblemFunc` are internal.
  `EgorServiceFactory` loses its unused constraint type parameter. The crate root re-exports items explicitly,
  adding `NbClusters`, `Recombination` and `ThetaTuning`. No change in Python
  by @relf in <https://github.com/relf/EGObox/pull/618>
* **Breaking changes**: `egobox-ego` checkpoints no longer save state that was never read: `EgorState::prev_param`,
  `prev_best_param`, `prev_cost`, `prev_best_cost`, `DoeState::lhs_optim` and `SurrogateState::infill_data` are
  removed, and `EgorState::counts` (only `"cost_count"`) becomes `cost_count: u64` (`get_func_counts` removed).
  `TregoStrategy::sigma0`, never used, is removed: the initial trust region radius is `0.5 * 0.2^(1/nx)` (20% of the
  design space volume, as in the TREGO paper). **Deprecations**: Python `TregoConfig.sigma0` (argument, attribute,
  `trego` dict key) is ignored, as it always was, and emits a `DeprecationWarning`
  by @relf in <https://github.com/relf/EGObox/pull/619>
* Hierarchical design spaces: the algebraic kernel works with every correlation model (squared exponential,
  absolute exponential, Matérn 3/2 and 5/2, or several of them), in `Egor`, `Gpx` and `HierarchicalGpMixture`.
  `egobox-gp`: the correlation model is applied to the Euclidean norm of the differences of each group of
  `GpParams::theta_groups`, whatever the model (it was column by column, which only the squared exponential one
  combines Euclidean-wise). `algebraic_kernel_unsupported_option` keeps its signature, its correlation argument
  being ignored
  by @relf in <https://github.com/relf/EGObox/pull/604>
* Hierarchical design spaces: the algebraic kernel works with KPLS (`kpls_dim`), the PLS reduction being applied
  over the variables: one theta per PLS component, and the PLS rotation reduced to one weight per variable (root
  sum of squares of the rows of its columns), so that each variable keeps its Euclidean distance. A `kpls_dim` not
  smaller than the number of variables is ignored. Only several clusters and sparse GPs still fall back to the
  mixed-integer GP trained on corrected points; `Egor`'s viability surrogate, which uses KPLS from 10 inputs, now
  uses the algebraic kernel too. `egobox-gp`: `GpParams::theta_groups` and `kpls_dim` can be combined (`kpls_dim` at
  most the number of groups). `algebraic_kernel_unsupported_option` keeps its signature, its `kpls_dim` argument
  being ignored. Python: `Gpx` passes `kpls_dim` to the hierarchical mixture
  by @relf in <https://github.com/relf/EGObox/pull/605>
* Sobol' sampling: `egobox-doe` provides `Sobol`, the start of a Sobol' sequence with the direction numbers of
  Joe and Kuo (2008), for up to `SOBOL_MAX_DIM` (1111) dimensions, scrambled by default (linear matrix scramble and
  random digital shift, drawn at each `sample` call from the random generator), balanced when the number of samples
  is a power of 2. `egobox-moe`: `MixintContext::create_sobol_sampling`. Python: `Sampling.SOBOL` method of
  `sampling()`, for continuous, mixed-integer and hierarchical design spaces
  by @relf in <https://github.com/relf/EGObox/pull/622>
* Thompson Sampling: `ThompsonSampling::trust_regions(m)` draws the candidates in `m` trust regions, as TuRBO and
  SCBO do (Eriksson et al., 2019; Eriksson and Poloczek, 2021), for high dimension where global candidates are too
  sparse. Each region is a box of side 0.8 (relative to the domain ranges) around its best point, stretched along
  the variables of large GP lengthscales, each candidate replacing about 20 components of that point with the ones of
  a scrambled Sobol' point of the box. The side is halved after `ceil(max(4, nx) / batch)` iterations without
  improving the region's best point, doubled after 3 improvements (up to 1.6), restarted below `0.5^7`. Several
  regions (TuRBO-m) start at distinct good points; each posterior sample selects the best candidate over the
  regions. Their state, `EgorState::ts_regions` (`TsRegionState`), is resumed by hot start. Not supported with
  hierarchical design spaces nor several objectives. **One region by default** with continuous variables and a single
  objective (also Python `InfillStrategy.TS`): better than or equal to global candidates on all benchmark cases
  (2D–10D, 30 seeds), `trust_regions(0)` sets global candidates, still the default with discrete variables
  by @relf in <https://github.com/relf/EGObox/pull/623>
* Thompson Sampling: `ThompsonSampling::batch(q)` sets the number of points per iteration (1 by default): TS handles
  its batches itself, without the qEI configuration (Kriging believer virtual points, `optmod` periodic
  hyperparameters optimization). Python `QEiConfig(batch=q)` sets it with `InfillStrategy.TS`, as before
  by @relf in <https://github.com/relf/EGObox/pull/623>
* Thompson Sampling: the posterior distributions of the surrogates on the candidates are computed in parallel
  (MOPTA08, 124D with 68 constraints: 5× faster iterations), GP correlation matrices between many points being
  computed by blocks of rows to bound their memory
  by @relf in <https://github.com/relf/EGObox/pull/623>
* **Fixes** (GP hyperparameters): a theta init or bounds of the wrong length (neither one value nor one per input,
  theta group or PLS component), or a `ThetaTuning::Partial` active component out of range, is an error instead
  of a panic, in `egobox-gp` (full and sparse GPs) and in `Egor`, whose configuration check now validates them
  (e.g. one theta init per input with `kpls_dim` was a panic). Python raises `ValueError` for them, including GP
  errors on invalid values (`RuntimeError` before). A fixed theta given as one value, and the initial value of a
  partial tuning, are used for every component: the model's `theta()` has one value per component (it kept the
  single value). `GaussianProcess::predict_kth_derivatives` is the column of `predict_gradients`: it computed
  the derivative of `exp(-θ d²)` instead of the squared exponential `exp(-½ θ² d²)` of egobox, ignoring PLS
  weights and other correlation models
  by @relf in <https://github.com/relf/EGObox/pull/606>
* **Fixes** (KPLS): the PLS weights apply to the coordinates the correlation model works in. With
  `GpParams::unscaled_columns` (hierarchical design spaces with `kpls_dim`), the PLS of standardized inputs was
  applied to columns only centered: PLS now scales the unscaled columns of each theta group together, to a unit total
  variance, and the weights are expressed in their centered units, so that the weight of a variable doesn't depend on
  how its embedding is oriented or scaled (hierarchical Goldstein: normalized test RMSE 3 to 7% lower, all PLS
  dimensions). Sparse GPs, which don't normalize their inputs, applied the PLS weights of standardized inputs to raw
  differences, weighting each input by its standard deviation: the weights are now expressed in input units, so that
  the model doesn't depend on the scale of the inputs (10-D inputs with ranges from 1e-2 to 1e3: normalized test RMSE
  0.83 to 0.27). Saved models load and predict as before; training gives different weights
  by @relf in <https://github.com/relf/EGObox/pull/607>
* **Fixes**: `egobox-ego` `WB2Criterion(Some(s))` used a scale of 1 whatever `s` (the built-in WB2 and WB2S
  strategies are not affected)
  by @relf in <https://github.com/relf/EGObox/pull/613>
* **Fixes**: `egobox-ego` EI gradient with a viability model (feasible infill strategies): it was null where the
  probability of viability is null, and used the gradient of the viability prediction where it is clamped
  by @relf in <https://github.com/relf/EGObox/pull/614>
* **Fixes**: `egobox-ego` LogEI gradient where the GP variance vanishes (e.g. constant values): it was `f64::MIN` in
  every component, driving SLSQP and L-BFGS-B to the bounds of the domain, and is now null. On a flat objective, new
  points are proposed instead of rejected bound points until `SolverConverged`
  by @relf in <https://github.com/relf/EGObox/pull/615>
* **Fixes**: `egobox-ego` a failure of the viability model training (Viability failsafe strategy, feasible infill
  strategies) panicked: it stops the run with the best point found as the other GP training failures, and the
  training can be interrupted
  by @relf in <https://github.com/relf/EGObox/pull/616>
* **Fixes**: `egobox-ego` a `cstr_tol` longer than the number of constraints is rejected when `Egor` or `EgorService`
  is built (it was rejected when the run started, and ignored by the service); `target(f64::NEG_INFINITY)` means no
  target, as the default value, and is no longer rejected with several objectives
  by @relf in <https://github.com/relf/EGObox/pull/617>
* `egobox-ego`: remove dead code (the vendored `sort_axis` module, the unused infill optimizer constraint tolerance)
  and unused dependencies (`linfa-pls`, `rawpointer`; `anyhow`, `finitediff` and `linfa-linalg` are dev-dependencies)
  by @relf in <https://github.com/relf/EGObox/pull/608>
* `egobox-ego`: one copy of the solver step logic duplicated by the global and TREGO local steps (bookkeeping of the
  evaluated points, infill value log which TREGO printed with the value of the previous iteration)
  by @relf in <https://github.com/relf/EGObox/pull/609>
* `egobox-ego`: solver implementation split by concern (surrogate training, noisy values, local step) and infill
  criterion optimization constraints built by one function per constraint family
  by @relf in <https://github.com/relf/EGObox/pull/610>
* `egobox-ego`: shared helpers in the infill criteria, multi-objective and utility modules; the Thompson sampling
  criterion no longer depends on the solver module
  by @relf in <https://github.com/relf/EGObox/pull/611>
* `egobox-ego`: configuration checks split by area; iteration strategies are no longer identified by name
  (`IterationStrategy::has_local_steps`), any strategy with local steps being rejected with Thompson sampling
  by @relf in <https://github.com/relf/EGObox/pull/612>
* `egobox-ego` tests: test functions shared by the unit tests and by the integration tests, run helpers and
  table-driven tests in the `egor.rs` test suite, per-test output directories, and `#[serial]` only where tests
  share state
  by @relf in <https://github.com/relf/EGObox/pull/620>
* Upgrade `basin` to 4.1. **Compatibility**: `Egor` hot start checkpoints saved before no longer load (checkpoint
  format and basin version change). GP model files are unchanged
  by @relf in <https://github.com/relf/EGObox/pull/624>
* **Fixes** (crates.io): `egobox-doe` 0.35.3 is published with `linfa` 0.9. The `egobox-doe` 0.35.2 on crates.io was
  built with `linfa` 0.8, while 1.2.0 moved to `linfa` 0.9 (#581) without publishing it again: `egobox-gp` 0.39.0,
  `egobox-moe` 0.39.0, `egobox-ego` 0.45.0 and `egobox-gpx` 0.8.0 didn't compile from crates.io. They resolve
  `egobox-doe` 0.35.3 and build again. Users of `egobox-doe` alone get `linfa` 0.9 types (`Float`)
  by @relf in <https://github.com/relf/EGObox/pull/625>

## Version 1.2.0 - 01/12/2026

This release brings hierarchical design spaces, where some variables are only included for some values of others,
to `Egor` and `Gpx`, an exact Thompson Sampling infill strategy, and opt-in L-BFGS-B optimizers of the GP
hyperparameters and of the infill criterion. The Python API changes are additive; breaking changes are Rust only
(crates: `egobox-ego` 0.45.0, `egobox-moe` 0.39.0, `egobox-gp` 0.39.0, `egobox-gpx` 0.8.0, `egobox-doe` 0.35.2
unchanged). Binary GP model files and hot start checkpoints of 1.1.0 no longer load. See
[release notes](doc/release-notes-1.2.0.md) for details.

* **Compatibility**: binary GP model files (`.bin`, e.g. `egor_gp.bin`) and `Egor` hot start checkpoints saved by
  1.1.0 or earlier no longer load: `theta_optimizer` and `feasibility_first` are now saved with the configuration,
  and a resumed run uses the checkpointed values like the other settings. JSON GP model files still load, with
  COBYLA and `feasibility_first = false`
  by @relf in <https://github.com/relf/EGObox/pull/580>
* **Behaviour change**: `Egor` default theta bounds are `[1e-2, 1e1]` whatever the dimension. From 10
  inputs upwards, they depended on the dimension (Appriou et al. 2024) with no benefit in paired benchmarks, the
  fixed bounds doing better on Michalewicz 10D/20D, Rosenbrock and Ackley. Results with the default settings are
  unchanged below 10 inputs. With `NbClusters::Auto`, the configured theta init and bounds are now used instead of
  the GP defaults, and the theta init is clamped within the bounds. With about 100 inputs or more, a higher lower
  bound such as `2e-2` may do better (`GpConfig(theta_bounds=...)`). Breaking change (`egobox-gp` 0.39.0):
  `CorrelationModel::theta_influence_factors` is removed
  by @relf in <https://github.com/relf/EGObox/pull/563>
* **Breaking changes** (Rust crates `egobox-gp` 0.39.0, `egobox-moe` 0.39.0, `egobox-ego` 0.45.0, `egobox-gpx`
  0.8.0): the `c-cobyla` and `c-slsqp` features (C-ported NLopt optimizers), deprecated in 1.1.0, are removed
  from these crates and from the Python package build. The Basin optimizers, used by default since 0.38.0, are
  the only ones
  by @relf in <https://github.com/relf/EGObox/pull/575>
* **Deprecation** (`egobox-gp`): `GP_COBYLA_MIN_EVAL` and `GP_COBYLA_MAX_EVAL` are renamed
  `GP_OPTIM_MIN_EVAL` and `GP_OPTIM_MAX_EVAL` as they bound the evaluations budget of every GP hyperparameters optimizer. The former names are deprecated
  by @relf in <https://github.com/relf/EGObox/pull/580>
* Hierarchical design spaces (Saves et al. 2026, Modeling hierarchical spaces: a review and unified framework for
  surrogate-based architecture design, SMO 69:65, <https://doi.org/10.1007/s00158-026-04249-2>), where some
  variables are only included for some values of others. `egobox-moe`: `DesignSpace`, with variables given by name
  or by index, declares decreed variables (`decreed_var`, And/Or conditions with `decreed_var_when`, thresholds of
  continuous variables with `decreed_var_in_range`), forbidden combinations of discrete values (`forbid`) and lower
  bounds of continuous variables given by other variables (`at_least`). It gives the roles of the variables
  (`Role`: meta, decreed, partially decreed), counts the valid configurations (`n_valid`, `n_declared`), corrects
  points to valid ones with excluded variables at a default value (`correct_get_included`), exports the role graph
  in the Graphviz DOT language (`to_dot`), and is serialized (JSON, binary). `HierarchicalSampling` spreads samples
  over the valid configurations. `HierarchicalGpMixture` uses the algebraic kernel of the reference (a decreed
  continuous, integer or ordinal variable embedded on the unit circle, one theta per variable), with the squared
  exponential correlation, one cluster, no KPLS and full GPs. `egobox-gp`: tied thetas
  (`GpParams::theta_groups`) and columns left unscaled (`GpParams::unscaled_columns`). `egobox-ego`:
  `EgorBuilder::min_within_design_space` and `EgorServiceFactory::min_within_design_space` only evaluate valid
  points (a given DoE is corrected), search the infill criterion within each configuration of the meta variables
  (continuous meta variables within their interval, order relations as linear infill constraints), and use the
  algebraic kernel when some variable is decreed, the mixed-integer imputation surrogate otherwise or with
  unsupported surrogate options. CoEGO is rejected with a design space. Python: `DesignSpace` (same declarations,
  `correct`, `to_dot`) accepted in place of `xspecs` by `Egor`, `Belfegor`, `Gpx.builder()`, `lhs()` and
  `sampling()`, and `from_smt()` converting a design space declared with SMT (`smt.design_space`,
  `smt_design_space_ext`) or an adsg-core graph. Without a design space, `Egor` and `Gpx` are unchanged. See
  `doc/hierarchical-design-space-roadmap.md` for the design and the remaining optional steps
  by @relf in <https://github.com/relf/EGObox/pull/601>
* Thompson Sampling infill strategy: `InfillStrategy::TS` (Python `InfillStrategy.TS`), exact on a discrete
  candidate set. At each iteration, joint samples of the surrogates posterior are drawn on a candidate set (a LHS of
  the domain completed with points around the best point, `ThompsonSampling::candidates`, `min(100 * nx, 1000)` by
  default), the minimizer of each sample being a candidate point. The posterior covariance is factorized once per
  iteration, samples are drawn from the optimizer random generator (reproducible given the seed, consistent with
  hot start), `ThompsonSampling::draws` per iteration (`max(10, 4 * batch)` by default), without replacement
  (a candidate is selected once, candidates duplicating evaluated points are not selected) so that batches are full.
  The batch points (`QEiConfig::batch`) are selected from these candidates in draw order, one per cluster first.
  Constraint surrogates are sampled as well (SCBO rule: best objective sample among the points feasible for the
  constraint samples, or least total violation, each constraint scaled by its largest predicted magnitude; `Eq` and
  `Btw` specifications sampled once), points violating function constraints are removed from the candidate set
  (least violation when none satisfies them). Mixed-integer candidates are projected on discrete values. Requires single-cluster surrogates, not supported with TREGO, CoEGO, `cstr_infill`, feasible infill
  strategies, the Viability failsafe strategy, the GP variance portfolio nor several objectives other than ParEGO
  (`InvalidConfigError`, Python `ValueError`). Settings other than the default ones are given with
  `EgorConfig::infill_criterion(Box::new(ThompsonSampling::default().draws(n).candidates(m)))`: they are saved
  with the criterion, the configuration layout of hot start checkpoints is unchanged.
  Breaking change (`egobox-ego`): new `InfillStrategy` variant
  by @relf in <https://github.com/relf/EGObox/pull/584>
* L-BFGS-B optimizer of GP hyperparameters: `ThetaOptimizer::Lbfgsb` (Python `ThetaOptimizer.LBFGSB`) maximizes
  the likelihood wrt theta, and the noise ratio when estimated, with the L-BFGS-B solver of basin and the analytic
  gradient of the likelihood (squared exponential, absolute exponential and Matern kernels). Opt-in, COBYLA remains
  the default: `GpParams::theta_optimizer`, `GpMixtureParams::theta_optimizer`, `GpConfig::theta_optimizer`, Python
  `GpConfig(theta_optimizer=...)` and `GpMix(theta_optimizer=...)`. L-BFGS-B gets half of the COBYLA evaluations
  budget, an evaluation also computing the gradient, and steps of at most half a decade per hyperparameter: it
  trains in about the COBYLA time and reaches a likelihood at least as high on the `theta_optimizer` bench. Sparse
  GPs keep COBYLA. The optimizer is saved with GP models and in hot start checkpoints
  by @relf in <https://github.com/relf/EGObox/pull/580>
* L-BFGS-B infill optimizer: `InfillOptimizer::Lbfgsb` (Python `InfillOptimizer.LBFGSB`) optimizes the infill
  criterion with the L-BFGS-B solver of basin and the analytic gradient of the criterion. Opt-in, handling bound
  constraints only: with constraints, it requires the constrained infill criterion (`cstr_infill`) where constraint
  surrogates are taken into account through the probability of feasibility. Configurations with function
  constraints, the `Viability` failsafe strategy or with constraints but without `cstr_infill` are rejected
  (`InvalidConfigError`, Python `ValueError`).
  The TREGO local posterior mean search, which handles constraint surrogates as optimizer constraints, uses SLSQP
  instead. Breaking change (`egobox-ego` 0.45.0): new `InfillOptimizer` variant
  by @relf in <https://github.com/relf/EGObox/pull/582>
* GP variance portfolio (`use_gp_var_portfolio` runtime flag): points are selected from the portfolio by clustering
  them in the unit hypercube with a DBSCAN tolerance adapted to their spreading (1.1 times the median nearest
  neighbor distance, within [0.15, 0.45]) instead of `sqrt(dim)` in the original space, which mostly gave one
  cluster. Isolated points are kept, each cluster is represented by its point of best infill value, and at most
  the 3 best points are added per iteration
  by @relf in <https://github.com/relf/EGObox/pull/583>
* GP variance portfolio: with the `Imputation` failsafe strategy, points are selected from the portfolio among
  the points found by the infill optimizations instead of the imputed failed points of the initial DOE
  by @relf in <https://github.com/relf/EGObox/pull/584>
* Mixed-integer optimization: points to evaluate are projected on discrete values before being added, so that a
  discrete configuration already evaluated, or selected twice in a batch, is not evaluated again (all infill
  strategies, TREGO local steps). It happened with WB2/WB2S, whose mean term does not vanish at evaluated points,
  and with the GP variance portfolio, whose members are also made distinct before being selected
  by @relf in <https://github.com/relf/EGObox/pull/584>
* Mixture of experts with a single cluster and smooth recombination (Egor's default): the gradients of the
  predicted values and variances are no longer NaN away from the training points. The derivative of the constant
  cluster probability was computed from the gaussian mixture densities, which underflow there (0/0), e.g. with
  fewer training points than dimensions, giving NaN gradients to the infill criterion optimizer
  by @relf in <https://github.com/relf/EGObox/pull/594>
* Binary GP model files (`.bin`, `save()`, Python `Gpx.save()`, `Egor` GP files, `gpx fit`) are encoded with
  postcard, as Basin checkpoints, instead of the unmaintained bincode. Breaking change (`egobox-moe` 0.39.0,
  `egobox-ego` 0.45.0): `MoeError` and `EgoError` `SaveBinaryError` and `LoadBinaryError` hold a `postcard::Error`
  by @relf in <https://github.com/relf/EGObox/pull/581>
* `blas` feature confined to `egobox-gp` linear algebra by @relf in <https://github.com/relf/EGObox/pull/577>:
  * Fix: `blas` on `egobox-moe` and `egobox-ego` did not enable it on `egobox-gp`, so GP training used the pure
    Rust backend unless `egobox-gp/blas` was also requested; it is now forwarded
  * Breaking change (`egobox-moe` 0.39.0): `MoeError::LinalgBlasError` is removed, the Gaussian mixture uses
    `linfa-linalg` with either backend. GP LAPACK errors are reported as `MoeError::GpError`
  * `egobox-moe` and `egobox-ego` no longer depend on `ndarray-linalg`
* Cargo manifests: unused dependencies removed (`env_logger` and `ndarray-npy` in `egobox-moe`, `typetag` in
  `egobox-gp`, `argmin_testfunctions` in the Python bindings), `clap` (`egobox-ego` examples) and `ndarray-npy`
  (`egobox-gp` tests and benches) moved to dev-dependencies, unused `workspace.package` fields and the `homepage`
  fields redundant with `repository` removed.
  Breaking change (`egobox-gp`): the implicit `typetag` feature is removed (no effect, `typetag` was not used)
  by @relf in <https://github.com/relf/EGObox/pull/585>
* Update dependencies: `linfa` 0.9 (`linfa-pls`, `linfa-clustering`), PyO3 0.30 and `numpy` 0.30, `basin` 3.5.
  `ndarray` stays at 0.16
  by @relf in <https://github.com/relf/EGObox/pull/581>

## Version 1.1.0 - 19/11/2026

This release makes interruption reliable and prompt: Ctrl-C, termination signals and the new Python
`InterruptFlag` stop `minimize`, `fit` and `suggest` at once, and keep a consistent result and hot start
checkpoint. It also restores the constrained infill behaviour of 0.37.9 by default. The Python API changes are
additive; breaking changes are Rust only (crates: `egobox-ego` 0.44.0, `egobox-moe` 0.38.0, `egobox-gp` 0.38.0,
`egobox-gpx` 0.7.0). See [release notes](doc/release-notes-1.1.0.md) for details.

* **Compatibility**: `Egor` hot start checkpoints saved by 1.0.1 or earlier no longer load (basin 3 checkpoint
  format and new `SurrogateState::pending_update`). GP model files of 1.0.1 still load
* **Behaviour change**: with `cstr_infill`, the infill criterion weighted by the probability of feasibility is
  used from the first iteration again, as up to 0.37.9. `EgorConfig::feasibility_first(true)` (Python
  `feasibility_first=True`) restores the 0.38.0 to 1.0.1 behaviour (probability of feasibility alone until a
  feasible point is found) by @relf in <https://github.com/relf/EGObox/pull/564>
* **Breaking changes** (Rust only):
  * `egobox-ego` 0.44.0:
    * The `EgorSolver` methods deprecated in 0.43.0 (`ego_step`, `trego_step`, `select_next_points`,
      `refresh_infill_data`, `eval_obj`, `eval_*infill_obj*`, ...) are removed, use `Egor` or `EgorService`
      by @relf in <https://github.com/relf/EGObox/pull/574>
    * New `EgoError::Interrupted` variant by @relf in <https://github.com/relf/EGObox/pull/567>
    * `EgorServiceApi::suggest()` returns a `Result` (interruption, GP training failure instead of a panic)
      by @relf in <https://github.com/relf/EGObox/pull/572>
  * `egobox-gp` 0.38.0: new `GpError::Interrupted` variant by @relf in <https://github.com/relf/EGObox/pull/571>
  * `egobox-moe` 0.38.0: `find_best_number_of_clusters()` takes a `Cancellation` argument, and `GpError`
    changes by @relf in <https://github.com/relf/EGObox/pull/571>
  * `egobox-gpx` 0.7.0: exposes the `egobox-moe` 0.38 types
* **Deprecations**: the `c-cobyla` and `c-slsqp` features (C-ported NLopt optimizers) of `egobox-gp`,
  `egobox-moe`, `egobox-ego`, `egobox-gpx` and the Python package are deprecated and will be removed in the next
  breaking release. The Basin optimizers, used by default, need no feature
* **Known issue** (Rust): `blas` on `egobox-moe` / `egobox-ego` does not enable `egobox-gp/blas`, so GP training
  keeps the pure Rust backend (also enable `egobox-gp/blas`). Fixed in the next breaking release, which also
  removes `MoeError::LinalgBlasError` and the `ndarray-linalg` features of these crates, see
  <https://github.com/relf/EGObox/pull/577>
* Interruption:
  * Python: Ctrl-C stops `minimize`, `GpMix.fit`, `SparseGpMix.fit` and `suggest` at once instead of after
    the GP training or infill optimization in progress by @relf in <https://github.com/relf/EGObox/pull/572>
  * Python: new `egx.InterruptFlag` given as `interrupt=` to `minimize`, `suggest` and `fit`, to stop them
    from another thread or from the objective. `fit` and `suggest` then raise the new `egx.Interrupted`
    exception by @relf in <https://github.com/relf/EGObox/pull/573>
  * GP training and infill optimization check the interruption (Ctrl-C, signals, `Egor::interrupt_check()`):
    new `egobox_gp::Cancellation` in GP, sparse GP and mixture parameters,
    `SurrogateBuilder::set_cancellation()`, `EgorServiceApi::interrupt_check()`. An iteration interrupted
    before its point is evaluated is dropped; interrupted while the models are updated, the point is kept and
    the update is done first on hot start (`SurrogateState::pending_update`)
    by @relf in <https://github.com/relf/EGObox/pull/571>
  * An evaluation interrupted in the objective drops the iteration instead of recording a failed point, so a
    hot start does it again exactly by @relf in <https://github.com/relf/EGObox/pull/567>
  * Rust: the signal handler is installed only while `Egor` runs (`ctrlc` dependency removed), a host handler
    is left alone, SIGTERM, SIGHUP, SIGUSR1 and SIGUSR2 also stop a run on Unix (e.g. SLURM
    `--signal=B:USR1@120`), and a second signal terminates the process
    by @relf in <https://github.com/relf/EGObox/pull/568>
  * Ctrl-C terminates the `gpx` command installed with the Python package at once
    by @relf in <https://github.com/relf/EGObox/pull/569>
* Output files and models are written to a temporary file renamed into place
  (`egobox_moe::write_atomically()`): a killed process no longer leaves a truncated file
  by @relf in <https://github.com/relf/EGObox/pull/570>
* Upgrade basin to 3.3 by @relf in <https://github.com/relf/EGObox/pull/555>
* Fix Python `minimize` interruption edge cases: result lost on a second Ctrl-C, `RuntimeError` instead of
  `KeyboardInterrupt` during the initial DOE, `SystemExit` from a signal handler swallowed
  by @relf in <https://github.com/relf/EGObox/pull/566>
* Fix Python `Gpx.fit()` panicking with `ENUM` variables by @relf in <https://github.com/relf/EGObox/pull/559>
* Internal: dead code removed from theta bounds (#562), test suite trimmed (#556), CI build cache (#557),
  snapshot fixtures recorded in CI for Windows too (#565)

## Version 1.0.1 - 06/11/2026

Bug-fix release. The Python API has no breaking change; breaking changes are Rust only (crates:
`egobox-ego` 0.43.0, `egobox-moe` 0.37.0, `egobox-gp` 0.37.2, `egobox-gpx` 0.6.1). See
[release notes](doc/release-notes-1.0.1.md) for details, including compatibility notes on binary model files
and results for a given seed.

* **Compatibility**: GP models and `Egor` hot-start checkpoints saved in binary format by previous versions
  no longer load, in Rust and Python (JSON models and configurations still load)
* **Breaking changes** (Rust only):
  * `egobox-ego` 0.43.0: `SurrogateState`, `TregoState` and `TregoStrategy` gain fields and are now
    `#[non_exhaustive]` (no struct literal outside the crate, use `Default` and builders)
  * `egobox-moe` 0.37.0: `SurrogateBuilder::set_noise_ratio()` is a new required method for implementations
    outside the crate
* **Deprecations** (Rust only): `EgorSolver` methods which are internal steps of the solver (`ego_step`,
  `trego_step`, `select_next_points`, `refresh_infill_data`, `eval_obj`, `eval_*infill_obj*`, ...) are
  deprecated and will be removed in the next breaking release, use `Egor` or `EgorService` instead
  by @relf in <https://github.com/relf/EGObox/pull/530>
* Noisy functions:
  * Full GP can estimate a homoscedastic noise as the noise-to-signal ratio `tau^2 / sigma^2`, fixed or
    optimized with theta (`GpParams::noise_ratio()`, `GpMixtureParams::noise_ratio()`,
    `GpConfig::noise_ratio()`), fitted value given by `GaussianProcess::noise_ratio()` and `noise_variance()`.
    No noise by default by @relf in <https://github.com/relf/EGObox/pull/500>
  * With noise modeled (mono-objective), `Egor` selects the best point from the surrogate posterior means
    instead of the observed values, uses the estimated best value in infill criteria, and TREGO tests the
    sufficient decrease on estimated values with milder trust region contractions after uncertain or empty
    local phases (`TregoStrategy::beta_uncertain()`, `beta_empty()`), following STREGO (Diouane et al. 2026)
    by @relf in <https://github.com/relf/EGObox/pull/504>
  * Ask-and-tell interface: `suggest()` follows the same rule and new `EgorServiceApi::best_index()` gives
    the best evaluated point by @relf in <https://github.com/relf/EGObox/pull/505>
* TREGO local steps can follow the STREGO local phase (opt-in): objective GP trained only on the points
  around the best point (`TregoStrategy::local_gp()`, `local_gp_min_points()`) and/or minimization of
  the objective posterior mean instead of the infill criterion (`TregoStrategy::local_mean()`)
  by @relf in <https://github.com/relf/EGObox/pull/506>
* Model files: `egobox_moe::save_models()` saves several models in one file, `egobox_moe::load_models()`
  loads models whatever the format (binary or JSON) and the content (several models, a single `GpMixture`
  or `MixintGpMixture`). `egobox_ego::load_gp_models()` and `gpx` use them, so `load_gp_models()` also
  loads single model and JSON files by @relf in <https://github.com/relf/EGObox/pull/544>
* Constraint specs with several objectives: `egobox_ego::transform_constraints_at()` transforms raw
  constraint values given `n_obj` leading objective columns by @relf in <https://github.com/relf/EGObox/pull/548>
* GP performance, following GpFlash (Marchildon 2026):
  * Fused posterior value, variance and gradients predictions (`predict_valvar_with_gradients()`):
    infill criteria gradients 1.6–1.8× faster by @relf in <https://github.com/relf/EGObox/pull/491>
  * Matérn 3/2 and 5/2 correlations in O(d) instead of O(d²) without KPLS: Matérn fits 1.4–5.5× faster
    by @relf in <https://github.com/relf/EGObox/pull/492>
  * Pairwise distances transformed once per GP fit: squared and absolute exponential fits 1.3–2.6× faster
    by @relf in <https://github.com/relf/EGObox/pull/494>
* Fix variance gradients of smooth recombination mixtures (panic or wrong cluster indices with several
  clusters) and the gradient of the upper trust bound constraint strategy
  by @relf in <https://github.com/relf/EGObox/pull/491>
* Fix TREGO local steps panicking with the viability failsafe strategy (`FailsafeStrategy::Viability`), and
  function constraints receiving internal continuous space points in local steps (discrete values not
  folded, gradients not mapped back) by @relf in <https://github.com/relf/EGObox/pull/508>
* Fix CoEGO gradients given in increasing index order instead of the (shuffled) activity order of the
  optimized variables, permuting SLSQP gradients, and function constraints receiving only the active
  components of the point by @relf in <https://github.com/relf/EGObox/pull/509>
* Fix I/O errors: `load_gp_models()` returns the decoding error instead of an empty list, and
  `save_gp_models()`, the files written in the output directory and `MixintGpMixture` training on given
  clusters return errors instead of panicking by @relf in <https://github.com/relf/EGObox/pull/510>
* Fix automatic clustering (`NbClusters::auto()`) panicking with less than 5 training points
  by @relf in <https://github.com/relf/EGObox/pull/512>
* Fix seeded `Egor` runs not reproducible with the GP variance portfolio or several clusters: portfolio
  points are ordered and the configured seed seeds the clustering (new provided method
  `SurrogateBuilder::set_rng()`) by @relf in <https://github.com/relf/EGObox/pull/513>
* Fix GP fitting in single precision (`f32`) panicking on unsound float conversions
  by @relf in <https://github.com/relf/EGObox/pull/514>
* Fix Python `Egor` initial DOE (`x_doe`, `y_doe`) with an `ENUM` variable: panic or silently misread DOE.
  `x_doe` is converted to the solver continuous space, and `ENUM` columns are checked to hold category
  indices by @relf in <https://github.com/relf/EGObox/pull/538>
* Fix GP and sparse GP fit panic with a single training point: an `InvalidValueError` is returned instead
  by @relf in <https://github.com/relf/EGObox/pull/532>
* Fix function constraints values of points added by global steps, stored divided by the infill scaling,
  and penalized values of failed points when some selected points are rejected. Function constraints are
  evaluated after the objective as in TREGO local steps, handled in user units by the infill optimization,
  and an infill point slightly violating them (beyond `cstr_tol`) is moved back to the feasible side
  by @relf in <https://github.com/relf/EGObox/pull/524>
* Fix sparse GP fit panic when theta bounds or a fixed theta are given per dimension
  by @relf in <https://github.com/relf/EGObox/pull/531>
* Fix sparse GP fixed theta ignored with C COBYLA (`c-cobyla` feature): theta, variance and noise variance
  were all set to 10. A fixed theta is no longer optimized, only variances are
  by @relf in <https://github.com/relf/EGObox/pull/534>
* Fix mixture of experts selection (several regression models allowed, e.g. `RegressionSpec::ALL`) never
  choosing linear or quadratic trends in dimension 2 or more, and panicking when a cross-validation fold
  has not enough points for the trend. With the `blas` feature, a GP fit with less points than its trend
  terms returns an error instead of panicking, as without it by @relf in <https://github.com/relf/EGObox/pull/537>
* Fix `gpx` loading of a model saved by Python `Gpx.save()`: JSON file rejected, binary file read as its
  inner mixture without the mixed-integer input handling. `AffinedSurrogate::save()` returns an error
  instead of panicking when the file cannot be created by @relf in <https://github.com/relf/EGObox/pull/539>
* Fix seeded sparse GP mixtures (`GpType::SparseGp`, Python `SparseGpMix`) not reproducible for about half
  of the seeds, experts being seeded from entropy, and sparse GP fit panicking when a likelihood trial gives
  a non positive definite inducing points covariance (rejected instead). Sparse GP mixtures trained with a
  given seed give different results than before by @relf in <https://github.com/relf/EGObox/pull/541>
* Fix GP and sparse GP surrogates (experts of mixtures) `save()` panicking when the file cannot be created:
  an error is returned instead by @relf in <https://github.com/relf/EGObox/pull/544>
* Fix Python Ctrl-C handling: after a `GpMix`/`SparseGpMix` fit, Ctrl-C during `minimize` exited the
  interpreter, and after a `minimize`, Ctrl-C during a fit or in plain Python code was ignored. Python
  signal handling is now kept: Ctrl-C stops `minimize` after the current iteration with the `INTERRUPT`
  status (also when raised within the objective or a function constraint), and raises `KeyboardInterrupt`
  elsewhere. New `Egor::interrupt_check()` replaces the Ctrl-C handler of a run by a custom check
  by @relf in <https://github.com/relf/EGObox/pull/546>
* Fix infill criterion gradient ignoring the GP standard deviation weight of the GP variance portfolio
  (`use_gp_var_portfolio`): gradient-based infill optimization (SLSQP, the default) used the gradient of
  the unweighted criterion for the weights other than 1 by @relf in <https://github.com/relf/EGObox/pull/549>
* Fix constrained infill criterion gradient (`cstr_infill`) when there is no constraint surrogate (function
  constraints only) and no feasible point yet: the criterion value is a constant, while its gradient was the
  unconstrained criterion one. It is null now by @relf in <https://github.com/relf/EGObox/pull/550>
* Fix `Egor` panicking with "GP training failure" in long runs: once the optimum is found, infill points
  accumulate next to it until the GP correlation matrix is numerically singular. The optimization now stops
  with the best point found and the new termination reason `SolverExit(GP_TRAINING_ERROR)`
  (`ExitStatus.UNEXPECTED_EXIT` in Python), a warning naming the failure
  by @relf in <https://github.com/relf/EGObox/pull/552>
* Fix mixture cluster size checks counting array elements instead of points. Each cluster of a multi-cluster
  mixture needs at least 3 points and enough points for the least demanding allowed regression trend: with
  `RegressionSpec::ALL` from dimension 5, clusters a constant trend fits are no longer rejected, and with only
  linear or quadratic trends allowed, a too small cluster is reported as a `ClusteringError` instead of
  failing in the GP fit. The automatic cluster-number search no longer accepts 2-point clusters
  by @relf in <https://github.com/relf/EGObox/pull/553>

## Version 1.0.0 - 12/10/2026

This release stabilizes the Python API: the names deprecated in 0.38.0 are removed. It also brings
experimental multi-objective optimization: Rust `Egor` approximates the (constrained) Pareto front of several
objectives, and the new Python `Belfegor` optimizer exposes it. Mono-objective optimization is unchanged,
Rust API changes are additive (crates: `egobox-ego` 0.42.0, `egobox-moe` 0.36.2, `egobox-gp` 0.37.1).
See [release notes](doc/release-notes-1.0.0.md) for details and the [multi-objective plan](https://github.com/relf/EGObox/blob/1.0.1/doc/moo-plan.md)
for implementation notes.

* **Breaking changes** (Python):
  * Remove the names deprecated in 0.38.0: `n_start`, `max_eval`, `nz`, `z`, `optmod`, `n_gl_steps`, `d`, `doe`,
    `cstr_tol`, `CstrSpec.btw`, `get_result()`, `get_result_index()`, positional `sampling(method, ...)`
    (see the release notes for their replacements). `Egor` positional arguments after `n_cstr` move up one slot
  * `Gpx` / `SparseGpx` `thetas`, `variances` and `likelihoods` are read-only properties (`gpx.thetas`
    instead of `gpx.thetas()`)
* Multi-objective optimization (experimental):
  * `EgorConfig::n_obj()`, `EgorConfig::configure_moo()` and `Egor::run_pareto()` returning a `ParetoResult`
    (Pareto set/front and compromise point, the latter being also returned by `run()`), with the ParEGO
    strategy (Knowles 2006) by @relf in <https://github.com/relf/EGObox/pull/476>
  * `MooStrategy::Eim`: one surrogate per objective and Expected Improvement Matrix criterion
    (Zhan et al. 2017) with Euclidean, maximin or hypervolume aggregation (`MooConfig::eim_aggregation()`)
    by @relf in <https://github.com/relf/EGObox/pull/477>
  * `MooStrategy::Ehvi`: Expected Hypervolume Improvement criterion (Emmerich et al. 2006) in closed form,
    up to 8 objectives (large fronts approximated by a spread subset of their points), and stop when the
    Pareto front hypervolume stalls (`MooConfig::hv_stop()`)
    by @relf in <https://github.com/relf/EGObox/pull/478>
  * Ask-and-tell interface (`EgorServiceBuilder` with `n_obj > 1`), failsafe imputation with EIM/EHVI
    (failed points never in the Pareto front) and constant liar batches on the ideal point
    by @relf in <https://github.com/relf/EGObox/pull/479>
  * Default strategy depending on the number of objectives (EHVI for 2 or 3, ParEGO beyond, see
    `MooConfig::strategy()`), documentation and benches by @relf in <https://github.com/relf/EGObox/pull/480>
  * `MooStrategy::QEhvi`: batch Expected Hypervolume Improvement (Daulton et al. 2020) for batches of points,
    sequential greedy under the joint posterior of the objective surrogates (Monte Carlo estimate,
    single-cluster surrogates, batches of at most 4 points), with `GaussianProcess::predict_covariance()`
    and `GpSurrogateExt::predict_covariance()` giving the posterior covariance between points
    by @relf in <https://github.com/relf/EGObox/pull/481>
  * Constraints, function constraints, mixed-integer variables, batches and warm/hot start work with several
    objectives; TREGO, CoEGO and `target` are not supported
* Python `Belfegor` multi-objective optimizer (experimental), facade of the `Egor` binding with `n_obj` and
  `moo_config` (`MooConfig` with strategy and batch size, `MooStrategy`, `EimAggregation`): `minimize()`
  returns a `BelfegorOptim` holding a `ParetoResult` (Pareto front and compromise point), with `suggest()`,
  `pareto_result()` and `pareto_indices()`. New examples `zdt1.py` and `belfegor_pymoo.py` (pymoo test
  problems with quality metrics). Rust `ParetoResult::x_opt` / `y_opt` (compromise point) and
  `find_pareto_front_indices()` / `find_compromise_index()` helpers
  by @relf in <https://github.com/relf/EGObox/pull/482>
* `EgorState::param` and `EgorState::cost` (current point) now hold the first evaluated point of the
  iteration and its evaluated value (instead of the first proposed point and its surrogate prediction)
  by @relf in <https://github.com/relf/EGObox/pull/476>
* Fix gradient of the probability of feasibility (used with `cstr_infill`) when a non-zero constraint
  tolerance is set by @relf in <https://github.com/relf/EGObox/pull/477>

## Version 0.38.1 - 07/10/2026

* Fix function constraints (`fcstrs`) with mixed-integer inputs: they now receive `x` in folded discrete space
  and their gradient is mapped back to the continuous relaxed space
* Fix mixed-integer enum folding/unfolding when an enum follows another enum or a non-enum variable follows an enum
  (affects objective inputs and mixed-integer sampling results)
* Fix `Egor` panic when the objective fails (NaN) at every initial DOE point: `run()` now returns an
  `ObjectiveFunctionError`
* Fix mixed-integer sampling fairness: integer, ordered and enum levels are now sampled with equal probability
  (bounds of integer/ordered variables were under-sampled). It applies to `MixintContext`
  LHS/random sampling, Python `lhs`/`sampling` and `Egor` initial DOE
* Fix `Egor` warm start with function constraints (`fcstrs`): saved function constraint values were read back
  as objective/constraint outputs, making the first iteration panic

## Version 0.38.0 - 01/10/2026

This release speeds up the optimization loop (incremental surrogate updates, pure Rust optimizers by default)
and cleans up the Python API. Old Python names still work with a `DeprecationWarning` and will be removed in the
next release. See [release notes](doc/release-notes-0.38.0.md) for details.

* **Breaking changes**:
  * Remove deprecated Rust methods (`EgorConfig::q_batch()`, `qei_strategy()`, `q_optmod()`, ...), runtime flags
    and Python `Egor(outdir=, warm_start=, hot_start=)` by @relf in <https://github.com/relf/EGObox/pull/456>
  * Remove run recorder, keep state recording for debug/demo by @relf in <https://github.com/relf/EGObox/pull/455>
  * Refactor mixed integer GP mixture, remove `load_gp_models` by @relf in <https://github.com/relf/EGObox/pull/457>
  * Remove `nlopt` optional dependency by @relf in <https://github.com/relf/EGObox/pull/458>
  * Use `basin` optimizers by default, C-ported COBYLA/SLSQP behind `c-cobyla`/`c-slsqp` features
    by @relf in <https://github.com/relf/EGObox/pull/459>, <https://github.com/relf/EGObox/pull/460>
  * Make `persistent` feature permanent in `ego` and `moe` by @relf in <https://github.com/relf/EGObox/pull/462>
  * With `cstr_specs`, `OptimResult.y_opt`/`y_doe` hold raw constraint values (`1 + n_cstr` columns)
    by @relf in <https://github.com/relf/EGObox/pull/475>
* Use adaptive surrogate update strategy (GP update without theta optimization when possible)
  by @relf in <https://github.com/relf/EGObox/pull/454>
* Use fast model update in TREGO local step by @relf in <https://github.com/relf/EGObox/pull/461>
* Fix best point `nan` when failsafe strategy is imputation by @relf in <https://github.com/relf/EGObox/pull/464>
* Fix `Egor` stopping at iteration 1 when no initial point is feasible by @relf in <https://github.com/relf/EGObox/pull/465>
* Accept one-element array as function constraint returned value
* Add cookbook recipe for constrained engineering problems by @relf in <https://github.com/relf/EGObox/pull/463>
* Python API:
  * Raise standard exceptions instead of `PanicException` by @relf in <https://github.com/relf/EGObox/pull/466>
  * Fix stubs, silent bugs, docs and input shapes consistency by @relf in <https://github.com/relf/EGObox/pull/467>,
    <https://github.com/relf/EGObox/pull/468>, <https://github.com/relf/EGObox/pull/469>, <https://github.com/relf/EGObox/pull/470>
  * Add `theta_`/`infill_` prefixed options, `best_result()`/`best_index()`, result unpacking
    `x_opt, y_opt = egor.minimize(...)` by @relf in <https://github.com/relf/EGObox/pull/471>
  * Add `Egor(x_doe=, y_doe=)`, per-constraint tolerance `CstrSpec.leq(bound, tol=...)`, `predict(x, return_std=True)`,
    `nx`/`ny` properties, optional `sampling` method, long enum aliases, renamed abbreviations
  * Add `(g, grad_g)` / `{"fun": g, "jac": grad_g}` forms for `fcstrs`, `Egor(seed=, verbose=)` defaults
    by @relf in <https://github.com/relf/EGObox/pull/473>
  * Deprecate `Egor(cstr_tol=...)`, fix `best_index()`/`best_result()` with `cstr_specs`
    by @relf in <https://github.com/relf/EGObox/pull/474>
  * Deprecated: `n_start`, `max_eval`, `nz`, `z`, `optmod`, `n_gl_steps`, `d`, `doe`, `cstr_tol`, `CstrSpec.btw`,
    `get_result()`, `get_result_index()`, positional `sampling(method, ...)`
  * Upcoming breaking change: `Gpx.thetas()`, `variances()`, `likelihoods()` become properties

## Version 0.37.9 - 22/09/2026

* Add an optional `basin` optimizer backend by @relf in https://github.com/relf/EGObox/pull/453
* Add `GaussianProcess::update()` for incremental training without full refit by @relf in https://github.com/relf/EGObox/pull/452
* Fix `warm_start` with non canonical constraints by @relf in https://github.com/relf/EGObox/pull/450
* Publish `egobox` crate to mirror the Python package, adjust `gpx` short option names

## Version 0.37.8 - 07/09/2026

* Add Python 3.14 distribution
* Rename package `egobox-gpx`
* Accept int for `FeasibleInfillStrategy` in Python API

## Version 0.37.7 - 31/08/2026

* Add the configuration of objective-error handling by @relf in https://github.com/relf/EGObox/pull/447
* Add Expected Feasible Improvement variants by @relf in https://github.com/relf/EGObox/pull/442
* Add a [companion website](https://relf.github.io/EGObox) with examples and cookbook by @relf in https://github.com/relf/EGObox/pull/443
* Refactor Python packaging, upgrade to PyO3 0.29 by @relf in https://github.com/relf/EGObox/pull/445
* Format/Lint with ruff 0.16 by @relf in https://github.com/relf/EGObox/pull/446
* [`gpx`] Use `;` as csv separator by @relf in https://github.com/relf/EGObox/pull/438
* Add experimental agent skills and mcp server by @relf in https://github.com/relf/EGObox/pull/440

## Version 0.37.6 - 10/06/2026

* Upgrade to PyO3 0.28 by @relf in https://github.com/relf/EGObox/pull/431
* Bundle `gpx` cli with `egobox` package by @relf in https://github.com/relf/EGObox/pull/432
* Python API accepts simple types int/dict for enum/struct by @relf in https://github.com/relf/EGObox/pull/437

## Version 0.37.5 - 01/06/2026

* Add fonction constraint specs handling by @relf in https://github.com/relf/EGObox/pull/429
* Refactor LogEI vs feasibility logic  by @relf in https://github.com/relf/EGObox/pull/430

## Version 0.37.4 - 26/05/2026

* Update dependencies: specially `cobyla 1.0.2` and `slsqp 1.0.1` 

## Version 0.37.3 - 28/04/2026

* Fix Rust structures export for Python import by @relf in <https://github.com/relf/EGObox/pull/421>

## Version 0.37.2 - 11/04/2026

* Implement timeout feature by @relf in <https://github.com/relf/EGObox/pull/411>
* Add `__version__` attribute to the `egobox` module by @relf in <https://github.com/relf/EGObox/pull/412>
* Handle other constraint formats (not only `c <= 0`) by @relf in <https://github.com/relf/EGObox/pull/414>
* Avoid double training in case of eq or btw constraint by @relf in <https://github.com/relf/EGObox/pull/415>

## Version 0.37.1 - 08/04/2026

* Keep backward compatibility with constructor options by @relf in <https://github.com/relf/EGObox/pull/409>
* Fix Python examples  by @relf in <https://github.com/relf/EGObox/pull/410>

## Version 0.37.0 - 07/04/2026

This release introduces breaking changes in the Python API: `seed`, `verbose`, `warm_start` and `hot_start`
are moved from the `Egor` constructor to the `minimize()` method (see <https://github.com/relf/EGObox/pull/406>)
which now retuns a new structure containing previous `result` structure and
a `status` of the optimization execution (see <https://github.com/relf/EGObox/pull/397>)

* **Breaking changes**:
  * Move arguments from `Egor` constructor to `minimize()` method by @relf in <https://github.com/relf/EGObox/pull/406>
  * Add optimization run status as an output of `minimize()` by @relf in <https://github.com/relf/EGObox/pull/397>
* Add `verbose` option to control log level (disable notebooks logging) by @relf in <https://github.com/relf/EGObox/pull/392>
* Make CoEGO and KPLS compatible by @relf in <https://github.com/relf/EGObox/pull/398>
* Fix `Egor` GP config when `n_start` option is zeroed by @relf in <https://github.com/relf/EGObox/pull/403>
* Improve Matern kernels runtime performance by @relf in <https://github.com/relf/EGObox/pull/405>
* Remove unused coego check by @relf in <https://github.com/relf/EGObox/pull/400>

## Version 0.36.1 - 18/02/2026

This release adds the following features:

* Handling of errors of objective function as part of the hidden constraint handling
* `Gpx` is now able to handle mixed integer variables

While the Python API remains backward compatible, Rust `ego` and `gp` contain some breaking changes see details below:

* Refactoring: move `SurrogateBuilder` and mixed integer moe from `ego` to `moe` by @relf in <https://github.com/relf/EGObox/pull/382>
* Rework regression and correlation models method names by @relf in <https://github.com/relf/EGObox/pull/383>
* Refactor `ego` module internals by @relf in <https://github.com/relf/EGObox/pull/384>
* Refactor ego strategies by @relf in <https://github.com/relf/EGObox/pull/385>
* Refactor internal variable activity handling by @relf in <https://github.com/relf/EGObox/pull/386>
* Handle objective function crash by @relf in <https://github.com/relf/EGObox/pull/387>
* `GpMix` accepts now `xspecs` to create `Gpx` from mixed-integer variables by @relf in <https://github.com/relf/EGObox/pull/388>

## Version 0.36.0 - 05/02/2026

This release introduces hidden constraint management.
When objective function evaluation fails (i.e. returns NaN) we can consider we hit an hidden constraint
(aka unknown or crash constraint).
Such evaluation outcome are now handled to keep the optimizer going, so wrt a choosen failsafe strategy:

* `Rejection`: the point is ignored but the optimizer may be stuck in a bad region
* `Imputation`: an imputed value is assigned to move the optimizer away from the bad region
* `Viability`: a probaility of viability is computed to constrained the optimization

See this [paper](<https://hal.science/hal-04462408v2/file/DTIS2024-018-DTIS2024-018%20posprint-Accept%C3%A9e.pdf>) for reference.

Implementation details:

* Implementation of hidden constraints handling by @relf in <https://github.com/relf/EGObox/pull/377>
* Add probability of viability constraint as failsafe strategy by @relf in <https://github.com/relf/EGObox/pull/378>

## Version 0.35.0 - 14/01/2026

* Refactor parallel evaluation API (aka qEI) by @relf in <https://github.com/relf/EGObox/pull/364>
* Fix ask-and-tell `get_result()` function when optimization is constrained by @relf in <https://github.com/relf/EGObox/pull/367>
* Add TREGO demonstration on rosenbrock 2D by @relf in <https://github.com/relf/EGObox/pull/368>

## Version 0.34.3 - 07/01/2026

* Restore TREGO activation backward compatibility in Python API by @relf in <https://github.com/relf/EGObox/pull/362>

## Version 0.34.2 - 05/01/2026

* Add TREGO configuration allowing to choose nb of global/local steps and other parameters by @relf in <https://github.com/relf/EGObox/pull/359>

## Version 0.34.1 - 22/12/2025

* Fix TREGO implementation by @relf in <https://github.com/relf/EGObox/pull/351>

## Version 0.34.0 - 17/11/2025

* **Breaking changes**:
  * Add Egor configuration validation by @relf in <https://github.com/relf/EGObox/pull/335>
  * Use Logarithm of Expected Improvement (LogEI) as the default infill strategy by @relf in <https://github.com/relf/EGObox/pull/336>
  * Enable middle points picker heuristic by @relf in <https://github.com/relf/EGObox/pull/334>
  * Add new surrogate API functions to optimize GP usage in Egor optimizer by @relf in <https://github.com/relf/EGObox/pull/332>
* Add Egor examples on rosenbrock, michalewicz and ackley test functions by @relf in <https://github.com/relf/EGObox/pull/325>
* Parallelize distance calculations and eliminate allocations in hot paths by @Copilot in <https://github.com/relf/EGObox/pull/328>

## Version 0.33.0 - 11/10/2025

This release implements Gaussian process models quality assessment with metrics computations (Q2, PVA, IAE alpha).
See Marrel, A., & Iooss, B. (2024).
[Probabilistic surrogate modeling by Gaussian process: A review on recent insights in estimation and validation.](https://www.sciencedirect.com/science/article/pii/S0951832024001686?casa_token=l-YuUssKYfsAAAAA:WpEZkMh7bf0Ago2rDi0I_E5BydKDTmjluPOP0KfAratwka89IRqu09U1J6OnpG1gc_8FIafRzA)
Reliability Engineering & System Safety, 247, 110094.

## Version 0.32.0 - 22/08/2025

This release removes experimental or deprecated features so **breaking changes** below:

* Remove experimental GBNM internal optimizer by @relf in <https://github.com/relf/EGObox/pull/285>
* GP/SGP 'predict()' and 'predict_var()' return a one-dimensional array by @relf in <https://github.com/relf/EGObox/pull/286>
* Remove deprecated features by @relf in <https://github.com/relf/EGObox/pull/287>

## Version 0.31.0 - 11/07/2025

* Improve `LogEI` criterion computation by @relf in <https://github.com/relf/EGObox/pull/281> and <https://github.com/relf/EGObox/pull/283>
* Improve hyperparameters theta bounds handling by @relf in <https://github.com/relf/EGObox/pull/272>
* Implement `LogCEI` criterion by @relf in <https://github.com/relf/EGObox/pull/284>

## Version 0.30.0 - 27/06/2025

* Refactor GP configuration from Egor optimizer by @relf in <https://github.com/relf/EGObox/pull/273>
* Improve Egor Python API: `to_specs` is now useless and deprecated by @relf in <https://github.com/relf/EGObox/pull/282>
* Add new optim multistart strategy based on picking points in-between training points by @relf in <https://github.com/relf/EGObox/pull/279>
* Add pyi file generation using pyo3-stub-gen by @relf in <https://github.com/relf/EGObox/pull/276>
* Fix MoE (hard) gradients, py source dir and theta init by @relf in <https://github.com/relf/EGObox/pull/278>
* Add link to an [example](<https://github.com/relf/EGObox/tree/master/doc#solve-an-analytical-mdo-problem-with-a-hidden-optimum>) of EGObox optimizer usage (MDO course 2025) by @jomorlier in <https://github.com/relf/EGObox/pull/280>

## Version 0.29.0 - 14/05/2025

* Add experimental Global Bounded Nelder-Mead infill criterion optimizer  by @relf in <https://github.com/relf/EGObox/pull/264>
* Add Rust simple examples by @relf in <https://github.com/relf/EGObox/pull/266>
* Adjust bounds for GP/SGP theta hyperparameters optimization by @relf in <https://github.com/relf/EGObox/pull/258>
* Make GP max nb of likelihood evaluations in hyperparameter optimization configurable by @relf in <https://github.com/relf/EGObox/pull/262>
* Make CoEGO activity matrix more balanced by @relf in <https://github.com/relf/EGObox/pull/265>
* Fix MOE smooth derivatives test which fails from time to time by @relf in <https://github.com/relf/EGObox/pull/260>
* Refactor infill criterion optimization by @relf in <https://github.com/relf/EGObox/pull/259>
* Remove last resort LHS optimization by @relf in <https://github.com/relf/EGObox/pull/261>

## Version 0.28.0 - 17/04/2025

This release contains an implementation of the CoEGO [1] algorithm in a CCBO [2] setting where expensive objective evaluations are done only when all partial optimization problems are solved.

1. Zhan, Dawei, et al., [A cooperative approach to efficient global optimization](https://link.springer.com/article/10.1007/s10898-023-01316-6). Journal of Global Optimization 88.2 (2024): 327-357
2. Lisa Pretsch et al., Bayesian optimization of cooperative components for multi-stage aero-structural compressor blade design. 2024

See also some breaking changes description in optimizer options in PR #253

* CoEGO implementation and refactoring by @relf in <https://github.com/relf/EGObox/pull/253>
* Prepare release 0.28.0 by @relf in <https://github.com/relf/EGObox/pull/254>

## Version 0.27.0 - 13/03/2025

* `ego`:
  * Implement upper trusted bound criterion for constraint handling by @relf in <https://github.com/relf/EGObox/pull/245>
  * Implement constrained infill criterion by @relf in <https://github.com/relf/EGObox/pull/246>
* `moe`: Relax number of points required wrt regression spec by @relf in <https://github.com/relf/EGObox/pull/244>

## Version 0.26.0 - 14/02/2025

* `ego`: Manage constraints as functions by @relf in <https://github.com/relf/EGObox/pull/242>

## Version 0.25.0 - 19/12/2024

* `gp`: **Breaking change** - Change GP training Rust API to use one dimensional array by @relf in <https://github.com/relf/EGObox/pull/222>
* `doe`: Fix optimized LHS ESE algorithm  by @relf in <https://github.com/relf/EGObox/pull/219>
* `egobox::Gpx`: Exception raised if training output data is not one-dimensional by @relf in <https://github.com/relf/EGObox/pull/218>
* `moe`: Refactor `predict_smooth` by @relf in <https://github.com/relf/EGObox/pull/221>
* Update to numpy crate 0.22.1 to fix win32 compilation by @relf in <https://github.com/relf/EGObox/pull/216>

## Version 0.24.0 - 12/11/2024

* `moe`: Save/Load surrogates in binary format by @relf in <https://github.com/relf/EGObox/pull/213>
* Fix badge link by @relf in <https://github.com/relf/EGObox/pull/201>
* Upgrade to PyO3 0.22 by @relf in <https://github.com/relf/EGObox/pull/203>

## Version 0.23.0 - 01/10/2024

* Add EGObox logo by @relf in <https://github.com/relf/EGObox/pull/193>
* `gp`: Add training infos getters at Python level by @relf in <https://github.com/relf/EGObox/pull/196>
* `ego`:
  * Add checkpointing and hot start by @relf in <https://github.com/relf/EGObox/pull/197>
  * Do not activate TREGO by default by @relf in <https://github.com/relf/EGObox/pull/198>
  * Improve hot start API by @relf in <https://github.com/relf/EGObox/pull/199>
  
## Version 0.22.0 - 04/09/2024

* `ego`:
  * Save config and optim history by @relf in <https://github.com/relf/EGObox/pull/190>
  * Move the DOE save after the algo the iteration (fixes #182) by @relf in <https://github.com/relf/EGObox/pull/185>
* Maintainance by @relf in <https://github.com/relf/EGObox/pull/183>

## Version 0.21.1 - 31/07/2024

* `gp`: Fix variance gradient computation by @relf in <https://github.com/relf/EGObox/pull/177>

## Version 0.21.0 - 09/07/2024

* `ego`:
  * Implement [TREGO algorithm](https://arxiv.org/abs/2101.06808) by @relf in <https://github.com/relf/EGObox/pull/173>
  * Fix added point count in TREGO local step by @relf in <https://github.com/relf/EGObox/pull/174>
  * Fix WB2S criteria scaling factor and fmin computation by @relf in <https://github.com/relf/EGObox/pull/175>
* Prepare release 0.21 by @relf in <https://github.com/relf/EGObox/pull/176>

## Version 0.20.0 - 25/06/2024

* `gp`:
  * Save original parameters in trained `gp` models  by @relf in <https://github.com/relf/EGObox/pull/166>
  * Implement cross validation metric for surrogates by @relf in <https://github.com/relf/EGObox/pull/167>
* `ego`:
  * Make `n_optmod` option available in Python by @relf in <https://github.com/relf/EGObox/pull/161>
  * Better `Egor` solver state handling by @relf in <https://github.com/relf/EGObox/pull/168>
  * Refactor `ego` module by @relf in <https://github.com/relf/EGObox/pull/169>
* Add dependabot cargo ecosystem check by @relf in <https://github.com/relf/EGObox/pull/163>

## Version 0.19.0 - 15/05/2024

* `ego`:
  * Allow to reuse surrogate trainings (reuse previous hyperparameters) from a previous iteration by @relf in <https://github.com/relf/EGObox/pull/157>
  * Fix hot start mechanism due to bad loaded DOE exploitation by @relf in <https://github.com/relf/EGObox/pull/156>
  * Adjust log messages by @relf in <https://github.com/relf/EGObox/pull/158>
  * Log Egor configuration by @relf in <https://github.com/relf/EGObox/pull/159>
* `gp`:
  * Allow fixed hyperparameters theta for GP and Sparse GP by @relf in <https://github.com/relf/EGObox/pull/155>
* `egobox`:
  * Upgrade to pyo3 0.21 by @relf in <https://github.com/relf/EGObox/pull/152>
  * Upgrade dependencies by @relf in <https://github.com/relf/EGObox/pull/153>

## Version 0.18.1 - 10/04/2024

* Fix GP mixture with kpls option on Griewank test function by @relf in <https://github.com/relf/EGObox/pull/150>

## Version 0.18.0 - 08/04/2024

* [Breaking changes] `gp`, `moe`, `egobox` (Python): Rename `predict_derivatives()` as `predict_gradients()` by @relf in <https://github.com/relf/EGObox/pull/148>

## Version 0.17.0 - 04/04/2024

* [Breaking changes] `gp` API renaming by @relf in <https://github.com/relf/EGObox/pull/145>
  * `predict_values()` is renamed `predict()`
  * `predict_variances()` is renamed `predict_var()`
  * `predict_variance_derivatives()` is renamed `predict_var_derivatives()`
   Derivatives predictions (`predict_derivatives()` and `predict_var_derivatives()`) are made available in Python.
* Refactor Mixture of Experts by @relf in <https://github.com/relf/EGObox/pull/146>
  Factorize code between full GP and sparse GP implementations

## Version 0.16.0 - 07/03/2024

* Add `Gpx` accessors by @relf in <https://github.com/relf/EGObox/pull/140>
* Fix `LHS` maximin bug by @relf in <https://github.com/relf/EGObox/pull/141>
* `doe`: Improve classic, centered and maximin LHS performances by @relf in <https://github.com/relf/EGObox/pull/138>
* `doe`: Improve optimized LHS performances (1.25x speedup) by @relf in <https://github.com/relf/EGObox/pull/136>
* Rework (mostly internal) API to avoid awkward &Option by @relf in <https://github.com/relf/EGObox/pull/134>
* Add Python bindings for all LHS flavours by @relf in <https://github.com/relf/EGObox/pull/135>

## Version 0.15.0 - 02/01/2024

* `gp`: Implement sparse gaussian process methods (cf. `SparseGaussianProcess`)
* Python binding: `SparseGpMix`, see notebooks/tutorial
* GP/SGP API
  * hyperparameter tuning : initial theta guess and bounds can be specified (`theta_init`, `theta_bounds`)
  * `n_start` controls the number of optimization multistart
* In GP/SGP `rayon` is used to make parallel optimization multistart

## Version 0.14.0 - 13/12/2023

* `ego`: Fix ask-and-tell interface `suggest()` method in presence of discrete variable to work
in discrete not in continuous space
A few API breaking changes:
* `EgorConfig::xtypes` not an option anymore
* `EgorSolver::new_with_xtypes()` renamed `new` as `new` with xlimits is removed, use `to_xtypes` to convert `xlimits`
* `EgorConfig::no_discrete` attribute removed, use `EgorConfig::discrete()` method
* `SurrogateBuilder::new_with_xtypes_rng` renamed `new_with_xtypes`

## Version 0.13.0 - 30/11/2023

* `ego`: API refactoring to enable `ask-and-tell` interface
  * Configuration of Egor is factorize out in `EgorConfig`
  * `EgorBuilder` gets a `configure` method to tune the configuration
  * `EgorService` structure represent `Egor` when used as service
  * Python `Egor` API changes:
    * function under optimization is now given via `minimize(fun, max_iters-...)` method
    * new method `suggest(xdoe, ydoe)` allows to ask for x suggestion and tell current function evaluations
    * new method `get_result(xdoe, ydoe)` to get the best evaluation (ie minimum) from given ones

## Version 0.12.0 - 10/11/2023

* `gp` uses pure Rust COBYLA by @relf in <https://github.com/relf/EGObox/pull/110,https://github.com/relf/EGObox/pull/113>
* `ego` as pure Rust implementation (`nlopt` is now optional) by @relf in <https://github.com/relf/EGObox/pull/112>
* `egobox` Python module: Simplify mixed-integer type declaration by @relf in <https://github.com/relf/EGObox/pull/115>
* Upgrade dependencies by @relf in <https://github.com/relf/EGObox/pull/114>
* Upgrade edition 2021 by @relf in <https://github.com/relf/EGObox/pull/109>
* CI maintainance by @relf in <https://github.com/relf/EGObox/pull/111>
* Bump actions/checkout from 2 to 4 by @dependabot in <https://github.com/relf/EGObox/pull/107>
* Bump actions/setup-python from 2 to 4 by @dependabot in <https://github.com/relf/EGObox/pull/108>

## Version 0.11.0 - 20/09/2023

* Automate Python package build and upload on Pypi from Github CI by @relf in <https://github.com/relf/EGObox/pull/104>
* Fix FullFactorial when asked nb iof samples is small wrt x dimension
by @relf in <https://github.com/relf/EGObox/pull/105>
* Make mixed-integer sampling methods available in Python by @relf in <https://github.com/relf/EGObox/pull/106>

## Version 0.10.0 - 22/06/2023

* `gp`, `moe` and `egobox` Python module:
  * Added Gaussian process sampling (#97)
  * Added string representation (#98)

* `egobox` Python module:
  * Change recombination enum to respect Python uppercase convention (#98)

* Notebooks and documentation updates (#97, #98, #99)

## Version 0.9.0 - 02/06/2023

* `ego`:
  * Infill criterion is now a trait object in `EgorSolver` structure (#92)
  * `Egor` and `EgorSolver` API: methods taking argument of type Option\<T\>
  now take argument of type T (#94)
  * `EgorBuilder::min_within_mixed_space()` is now `EgorBuilder::min_within_mixint_space()` (#96)
  * `egobox-ego` library doc updated (#95)

* `egobox` Python module: Upgrade to PyO3 0.18 (#91)

## Version 0.8.2 - 31/03/2023

* `ego`:
  * Fix Egor solver best iter computation (#89)

## Version 0.8.1 - 28/03/2023

* `ego`:
  * Make objective and constraints training in parallel (#86)
  * Lock mopta execution to allow concurrent computations (#84)
  * Fix and adjust infill criterion optimmization retries strategy (#87)
* `moe`:
  * Fix k-fold cross-validation (#85)  

## Version 0.8.0 - 10/03/2023

* `ego`:
  * Renaming `XType`, `XSpec` for consistency (#82)
  * Export history in optimization result (#81)
  * Use nb iter instead of nb eval, rename q_parallel as q_points (#79)
  * Warn when inf or nan detected during obj scaling computation (#78)
  * Parallelize constraint scales computations (#73)
  * Parallelize multistart optimizations (#76)
  * Handle GMM errors during MOE training (#75)
  * Handle possible errors from GMM clustering (#74)
  * Upgrade argmin 0.8.0 (#72)
  * Add mopta08 test case as example (#71)
  * Fix scaling check for infinity (#70)
  * Use kriging surrogate by default (#69)

## Version 0.7.0 - 11/01/2023

* `gp`:
  * Add analytic derivatives computations (#54, #55, #56, #58, #60). All derivatives available for all mean/correlation models are implemented.
  * Refactor `MeanModel` and `CorrelationModel` methods:
    * `apply()` renamed to `value()`
    * `jac()` renamed to `jacobian()`
  * Fix prediction computation when using linear regression (#52)
* `ego`:
  * Refactor `Egor` using [`argmin 0.7.0` solver framework](http://argmin-rs.org) `EgorSolver` can be used with `argmin::Executor` and benefit from observers and checkpointing features (#67)
  * `Egor` use kriging setting by default (i.e. one cluster with constant mean and squared exponential correlation model)
* Add [notebook on Manuau Loa CO2 example](https://github.com/relf/EGObox/blob/master/notebooks/Gpx_MaunaLoaCO2.ipynb) to show `GpMix`/`Gpx` surrogate model usage (#62)
* Use xoshiro instead of isaac random generator (#63)
* Upgrade `ndarray 0.15`, `linfa 0.6.1`, `PyO3 0.17` (#57, #64)

## Version 0.6.0 - 2022-11-14

* `gp`: Kriging derivatives predictions are implemented (#44, #45), derivatives for Gp with linear regression are implemented (#47)
  * `predict_derivatives`: prediction of the output derivatives y wtr the input x
  * `predict_variance_derivatives`: prediction of the derivatives of the output variance wrt the input x
* `moe`: as for `gp`, derivatives methods for smooth and hard predictions are implemented  (#46)
* `ego`: when available derivatives are used to optimize the infill criterion with slsqp (#44)  
* `egobox` Python binding: add `GpMix`/`Gpx` in Python `egobox` module, the Python binding of `egobox-moe::Moe` (#31)

## Version 0.5.0 - 2022-10-07

* Add Egor `minimize` interruption capability (Ctrl+C) from Python (#30)
* Minor performance improvement in moe clustering (#29)
* Improvements following JOSS submission review (#34, #36, #38, #39, #40, #42)

## Version 0.4.0 - 2022-07-09

* Generate Python `egobox` module for Linux (#20)
* Improve `Egor` robustness by adding LHS optimization (#21)
* Improve `moe` with automatic number of clusters determination (#22)
* Use `linfa 0.6.0` making BLAS dependency optional (#23)
* Improve `Egor` by implementing automatic reclustering every 10-points addition (#25)
* Fix `Egor` parallel infill strategy (qEI): bad objectives and constraints gp models updste (#26)

## Version 0.3.0 - 2022-05-05

Improve mixture of experts (#15)

* Implement moe save/load (feature persistent)
* Rename GpSurrogate to Surrogate
* Remove `fit_for_predict`
* Implement `ParamGuard` for `MoeParams`
* Implement `Fit` for `MoeParams`
* Rename `MoeParams` setters

Refactor `moe`/`ego` relation (#16)

* Move `MoeFit` as `SurrogateBuilder` from `moe` to `ego`
* Implement `SurrogateBuilder` for `Moe`
* `Moe` uses `linfa::Fit` trait
* Rename `Evaluator` as `PreProcessor`

Refactor `MixintEgor` (#17)

* Rename `PreProcessor::eval` to `run`
* Implement `linfa::Fit` for `MixintMoeParams`, use `linfa::Dataset`
* Rename `SurrogateParams` to `MoeBuilder`
* Rename `n_parallel` to `q_parallel` (qEI stategy)

## Version 0.2.1 - 2022-04-13

* Improve documentation
* `egobox` Python module: rename egobox `Optimizer` class to `Egor`

## Version 0.2.0 - 2022-03-24

* Add hot start
* Add constraint handling
* Add mixed-integer optimization capability
* Add Python binding with PyO3

## Version 0.1.0 - 2021-11-18

Initial release

* `doe`: `LHS`, `FullFactorial`, `Random sampling`
* `gp`: Gaussian Process models with 3 regression models (constant, linear quadratic) and 4 correlation models (squared exponential, absolute exponential, matern32, matern52)
* `moe`: Mixture of Experts: find the bests mix of gps given a number of clusters
regarding smooth or hard recombination
* `ego`: Contains egor optimizer which is a super EGO algorithm implemented on top of the previous elements.
It implements several infill strategy: EI, WB2, WB2S and use either COBYLA or SLSQP for internal optimization.
