# EGObox 1.3.0 release notes

This release brings trust regions to Thompson Sampling, a wider algebraic kernel for hierarchical design spaces,
scrambled Sobol' sampling, and a series of fixes in the GP hyperparameters and in the `Egor` infill criteria.

* **Thompson Sampling trust regions** (#623): `InfillStrategy.TS` draws its candidates in a trust region (TuRBO,
  SCBO) by default with continuous variables, and computes the posterior samples in parallel. TS handles its
  batches itself.
* **Hierarchical design spaces** (#604, #605): the algebraic kernel works with every correlation model and with
  KPLS (`kpls_dim`).
* **Sobol' sampling** (#622): `Sampling.SOBOL`, a scrambled Sobol' sequence.
* **Fixes** (#606, #607, #613 to #617): theta lengths are checked instead of panicking, KPLS weights, EI and LogEI
  gradients, `WB2Criterion` scale, viability model training failures, constraint tolerance checks.
* **Python**: the API changes are additive, `TregoConfig.sigma0` is deprecated. Read
  [Compatibility](#compatibility) before upgrading.
* **Rust**: `egobox-ego` has breaking changes, see [Rust API](#rust-api).

Rust crates:
- `egobox-ego` 0.46.0;
- `egobox-gp` 0.40.0 and `egobox-moe` 0.40.0 (binary model format change, API unchanged);
- `egobox-gpx` 0.9.0;
- `egobox-doe` 0.35.3, built with `linfa` 0.9: the 1.2.0 crates on crates.io build again with it, see
  [Other changes](#other-changes).

## Compatibility

* **Binary GP model files and hot start checkpoints.** Binary GP model files (`.bin`: `Gpx.save()`, `Egor`
  GP files such as `egor_gp.bin`, `gpx fit`) and `Egor` hot start checkpoints saved by 1.2.0 or earlier no
  longer load (#604, #619, #623, #624). GP models now save their theta groups, checkpoints save the TS trust regions
  and no longer save unused state, and `basin` 4.1 changes the checkpoint format. Train the models again, or start
  the runs again, possibly warm started from their `egor_doe.npy` file (`warm_start=True`).
* **JSON GP model files** saved by 1.2.0 still load, hierarchical models included, and predict the same.
* **Results for a given seed.**
  * `InfillStrategy.TS` with continuous variables and a single objective draws its candidates in a trust region
    (#623): results differ from 1.2.0. With discrete variables, hierarchical design spaces or several objectives,
    the candidates stay global.
  * GP models trained with `kpls_dim` get different PLS weights (#607): with sparse GPs and with hierarchical design
    spaces.
  * Hierarchical design spaces with a correlation model other than the squared exponential one now use the
    algebraic kernel (#604), and so do those with `kpls_dim` (#605), instead of the mixed-integer GP trained on
    corrected points.
* **Errors**: invalid GP hyperparameters values (theta init or bounds of the wrong length, invalid values) raise
  `ValueError` instead of a panic or a `RuntimeError` (#606).

## For Python users

* **`InfillStrategy.TS`** (#623):
  * With continuous variables and a single objective, the candidates are drawn in one trust region, a box around
    its best point stretched along the variables of large GP lengthscales, shrunk after failures, enlarged after
    successes, and restarted when too small. On the benchmark cases (2D to 10D, 30 seeds) it does better than or
    equal to global candidates. Python has no setting for it: global candidates are only available from Rust.
  * Batches: `QEiConfig(batch=q)` sets the number of points per iteration, as before. TS fills the batch itself,
    and the hyperparameters are re-optimized on the z-score trigger as with a single point, not every `optmod`
    points.
  * The posterior samples are computed in parallel: on MOPTA08 (124D, 68 constraints) iterations are 5 times
    faster.
  * The state of the trust regions is resumed by hot start.
* **Hierarchical design spaces** (#604, #605): `Egor`, `Gpx` and `GpMix` use the algebraic kernel with every
  correlation model (or several of them), and with `kpls_dim`, the PLS reduction being applied over the variables.
  Only several clusters and sparse GPs still fall back to the mixed-integer GP trained on corrected points.
  `Egor`'s viability surrogate, which uses KPLS from 10 inputs, uses the algebraic kernel too.
* **`Sampling.SOBOL`** (#622) in `sampling()`: a scrambled Sobol' sequence (up to 1111 dimensions), balanced when the
  number of samples is a power of 2, for continuous, mixed-integer and hierarchical design spaces.
* **Deprecation** (#619): `TregoConfig.sigma0` (argument, attribute, `trego` dict key), which was always ignored,
  emits a `DeprecationWarning`. The initial trust region radius of TREGO is `0.5 * 0.2^(1/nx)`.
* **Fixes:**
  * GP hyperparameters (#606): a theta init or bounds of the wrong length, or an out of range active component of a
    partial tuning, raise `ValueError` instead of a panic, also when `Egor` is configured.
  * KPLS (#607): the PLS weights no longer depend on how the inputs are scaled (sparse GPs: normalized test RMSE
    0.83 to 0.27 on 10-D inputs of ranges from 1e-2 to 1e3) or on how a hierarchical variable is embedded
    (hierarchical Goldstein: normalized test RMSE 3 to 7% lower).
  * EI gradient with a viability model (`feasible_infill_strategy`, `FailsafeStrategy.VIABILITY`) (#614).
  * LogEI gradient where the GP variance vanishes (#615): on a flat objective, new points are proposed instead of
    the bounds of the domain.
  * A failure of the viability model training stops the run with the best point found instead of a panic (#616).
  * A `cstr_tol` longer than the number of constraints is rejected when `Egor` is built (#617).

## Rust API

### Breaking changes

* `egobox-ego` 0.46.0:
  * Dead public API removed (#618): `RunInfo` and the `run_info` setters, `EgorConfig::default_doe`, `no_outdir`,
    `runtime_flags` (use `configure_runtime_flags`), `GpConfig::no_kpls` (use `kpls_dim(None)`),
    `EgoError::InvalidValue`, `LinfaError`, `LoadBinaryError` and `NoMorePointToAddError`,
    `internal_cstr_mapping`, `transform_function_constraints` (use `transform_constraints_at(c, 0, specs)`) and the
    `Default` of `MooStrategy`. `RuntimeFlags::use_state_recorder` is renamed `use_state_recording`.
    `InternalCstrKind`, `n_internal_cstrs`, `function_cstr_affine_mapping` and `ProblemFunc` are internal.
    `EgorServiceFactory` loses its unused constraint type parameter. The crate root re-exports items explicitly,
    adding `NbClusters`, `Recombination` and `ThetaTuning`.
  * Checkpoint state never read is removed (#619): `EgorState::prev_param`, `prev_best_param`, `prev_cost`,
    `prev_best_cost`, `DoeState::lhs_optim`, `SurrogateState::infill_data`; `EgorState::counts` becomes
    `cost_count: u64` (`get_func_counts` removed); `TregoStrategy::sigma0` is removed.
  * New `EgorState::ts_regions` (#623).
  * A qEI batch (`configure_qei(|qei| qei.batch(q))`, q > 1) with Thompson Sampling is refused (#623): use
    `infill_criterion(Box::new(ThompsonSampling::default().batch(q)))`.
* `egobox-gp` 0.40.0 and `egobox-moe` 0.40.0: their API is unchanged (checked with `cargo semver-checks`), the
  binary format of their models changes (#604). `egobox-gpx` 0.9.0 depends on them.

### New APIs

* `egobox-ego`: `ThompsonSampling::trust_regions(m)` (`trust_regions(0)` for global candidates, the default with
  discrete variables) and `ThompsonSampling::batch(q)` (#623).
* `egobox-gp`: `GpParams::theta_groups` can be combined with `kpls_dim` (at most the number of groups) (#605), and
  any correlation model applies to the Euclidean norm of the differences of each group (#604).
* `egobox-doe`: `Sobol` and `SOBOL_MAX_DIM` (#622). `egobox-moe`: `MixintContext::create_sobol_sampling`.

### Other changes

* **Fixes**: `GaussianProcess::predict_kth_derivatives` is the column of `predict_gradients` (#606);
  `WB2Criterion(Some(s))` uses the scale `s` (#613).
* **crates.io build of 1.2.0** (#625): the `egobox-doe` 0.35.2 on crates.io was built with `linfa` 0.8, while 1.2.0
  moved to `linfa` 0.9 (#581) without publishing it again, so `egobox-gp` 0.39.0, `egobox-moe` 0.39.0,
  `egobox-ego` 0.45.0 and `egobox-gpx` 0.8.0 didn't compile from crates.io. `egobox-doe` 0.35.3 is built with
  `linfa` 0.9: those crates resolve it and build again. Users of `egobox-doe` alone get `linfa` 0.9 types (`Float`).
* **Dependencies**: `basin` 4.1 (#624). `egobox-ego` no longer depends on `linfa-pls` and `rawpointer`; `anyhow`,
  `finitediff` and `linfa-linalg` are dev-dependencies (#608).

## Internal

* `egobox-ego` refactoring (#608 to #612): dead code removed, one copy of the solver step logic, solver split by
  concern, shared helpers in criteria and multi-objective modules, configuration checks split by area.
* `egobox-ego` tests (#620, #621): shared test functions, run helpers, table-driven tests, per-test output
  directories.
