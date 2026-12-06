# EGObox 1.2.0 release notes

This release brings hierarchical design spaces, an exact Thompson Sampling infill strategy, and opt-in
gradient-based optimizers.

* **Hierarchical design spaces** (#601): some variables are only included for some values of others, e.g. the
  radius of a second propeller only exists with two motors. `Egor` only evaluates valid points and `Gpx` uses
  the algebraic kernel of hierarchical spaces (Saves et al. 2026).
* **Thompson Sampling** (#584): `InfillStrategy.TS`, exact on a discrete candidate set, gives full batches
  of distinct points with a single GP training per iteration.
* **L-BFGS-B** (#580, #582): opt-in optimizers of the GP hyperparameters and of the infill criterion, using
  analytic gradients. COBYLA stays the default.
* **Python**: the API changes are additive. Read [Compatibility](#compatibility) before upgrading.
* **Rust**: the crates have breaking changes, see [Rust API](#rust-api).

Rust crates:
- `egobox-ego` 0.45.0;
- `egobox-moe` 0.39.0;
- `egobox-gp` 0.39.0;
- `egobox-gpx` 0.8.0;
- `egobox-doe` 0.35.2 is unchanged.

## Compatibility

* **Binary GP model files and hot start checkpoints.** Binary GP model files (`.bin`: `Gpx.save()`, `Egor`
  GP files such as `egor_gp.bin`, `gpx fit`) and `Egor` hot start checkpoints saved by 1.1.0 or earlier no
  longer load (#580, #581). The configuration now saves `theta_optimizer` and `feasibility_first`, and binary
  files are encoded with postcard instead of the unmaintained bincode. Train the models again, or start the
  runs again, possibly warm started from their `egor_doe.npy` file (`warm_start=True`).
* **JSON GP model files** saved by 1.1.0 still load, with COBYLA and `feasibility_first = False`.
* **Results for a given seed.**
  * From 10 inputs, the default theta bounds of `Egor` change (#563): see [Theta bounds](#theta-bounds).
    Below 10 inputs results are unchanged.
  * Mixed-integer runs no longer evaluate a discrete configuration twice (#584): later points of runs which
    did, mostly with WB2/WB2S or the GP variance portfolio, change.
  * Runs with the GP variance portfolio (`use_gp_var_portfolio`) select other points (#583, #584).
* Without a design space, `Egor` and `Gpx` are unchanged by the hierarchical design spaces.

## For Python users

* **`egx.DesignSpace`** (#601): declares the variables (as `xspecs`, optionally with `names`), then the
  hierarchy. It is given in place of `xspecs` to `Egor`, `Belfegor`, `Gpx.builder()`, `lhs()` and
  `sampling()`.

  ```python
  import egobox as egx

  radius = egx.XSpec(egx.XType.FLOAT, [0.5, 2.0])
  ds = egx.DesignSpace(
      [egx.XSpec(egx.XType.INT, [0, 2]), radius, radius],
      names=["motors", "radius_1", "radius_2"],
  )
  ds.decreed_var("radius_1", "motors", [1, 2])
  ds.decreed_var("radius_2", "motors", [2])
  res = egx.Egor(ds, seed=42).minimize(fun, max_iters=30)
  ```

  * Declarations: decreed variables (`decreed_var`, `decreed_var_in_range` for thresholds of a continuous
    variable), forbidden combinations of discrete values (`forbid`), and lower bounds of a continuous variable
    given by another one (`at_least`).
  * `n_valid()` counts the valid configurations, `correct(x)` corrects points to valid ones and tells which
    variables are included, and `to_dot()` gives the role graph in the Graphviz DOT language.
  * `Egor` only evaluates valid points (a given `x_doe` is corrected), and searches the infill criterion
    within each configuration of the meta variables. With decreed variables, the GP models use the algebraic
    kernel of hierarchical spaces when the GP configuration allows it (squared exponential correlation only,
    one cluster, no `kpls_dim`), the mixed-integer GP trained on corrected points otherwise.
    `coego_n_coop` is rejected with a design space.
  * `lhs()` and `sampling()` spread the samples over the valid configurations.
  * `egx.from_smt()` converts a design space declared with SMT (`smt.design_space`, `smt_design_space_ext`)
    or an adsg-core graph.
  * See the `Egor_Hierarchical_Tutorial.ipynb` notebook and the `hierarchical_mlp.py` example.
* **`InfillStrategy.TS`** (#584): Thompson Sampling. At each iteration, joint samples of the GP posterior are
  drawn on a candidate set (a LHS of the domain completed with points around the best point), the minimizer of
  each sample being a candidate point. Batches (`QEiConfig(batch=...)`) are filled with distinct points, and
  constraint surrogates are sampled as well. No infill criterion optimization is run.
  * Requires a single-cluster GP. TS is rejected (`ValueError`) with `trego`, `coego_n_coop`, `cstr_infill`,
    `feasible_infill_strategy`, `FailsafeStrategy.VIABILITY` and the GP variance portfolio.
  * TS follows the GP belief: give it an initial DOE spread over the domain. On xsinx from a 3-point DOE it
    found the optimum 2 times out of 10 seeds (LogEI 10/10), from a 5-point DOE 10/10.
  * Reproducible given `seed`.
* **`GpConfig(theta_optimizer=egx.ThetaOptimizer.LBFGSB)`** (#580), also on `Gpx.builder()` and `GpMix`:
  L-BFGS-B maximizes the likelihood with its analytic gradient (squared exponential, absolute exponential
  and Matern kernels), in about the COBYLA time.
  * It reaches a likelihood at least as high as COBYLA, which does not always give a better optimization:
    see [L-BFGS-B benchmark](#l-bfgs-b-benchmark).
  * Sparse GPs keep COBYLA.
* **`Egor(infill_optimizer=egx.InfillOptimizer.LBFGSB)`** (#582): L-BFGS-B optimizes the infill criterion
  with its analytic gradient. It handles bound constraints only.
  * With constraint surrogates, it requires `cstr_infill=True`: the constraints are taken into account
    through the probability of feasibility.
  * It is rejected (`ValueError`) with function constraints (`fcstrs`), with `FailsafeStrategy.VIABILITY`,
    and with constraint surrogates but without `cstr_infill`.
* **GP variance portfolio** (#583): points are selected from the portfolio by clustering them in the unit
  hypercube, with a DBSCAN tolerance adapted to their spreading, instead of `sqrt(dim)` in the original space
  which mostly gave one cluster. Isolated points are kept and at most the 3 best points are added per
  iteration. With `FailsafeStrategy.IMPUTATION`, points are selected among the points found by the infill
  optimizations instead of the imputed failed points (#584).
* **Fixes:**
  * Mixed-integer optimization (#584): points are projected on discrete values before being added, so a
    discrete configuration already evaluated, or selected twice in a batch, is not evaluated again. It
    happened with WB2/WB2S and with the GP variance portfolio.
  * Mixtures with a single cluster and smooth recombination, the `Egor` default (#594): the gradients of the
    predicted values and variances are no longer NaN away from the training points (e.g. with fewer training
    points than dimensions), where they spoiled the gradient-based infill optimization.
* **Build from source:** the deprecated `c-cobyla` and `c-slsqp` features are removed (#575). The wheels on
  PyPI did not use them.

### Theta bounds

`Egor` uses the default theta bounds `[1e-2, 1e1]` whatever the dimension (#563). From 10 inputs upwards, the
bounds depended on the dimension (Appriou et al. 2024), with a factor that does not hold since the GP
standardizes its inputs. Benchmarks paired by seed showed no benefit, the fixed bounds doing better on
Michalewicz 10D/20D, Rosenbrock and Ackley.
* With about 100 inputs or more, a higher lower bound such as `2e-2` did better on MOPTA08 (124 inputs):
  `GpConfig(theta_bounds=[[2e-2, 1e1]])`.
* With an automatic number of clusters (`n_clusters` zero or negative), the configured `theta_init` and `theta_bounds` were
  ignored: they are now used.
* `theta_init` is clamped within `theta_bounds`.

### L-BFGS-B benchmark

Egor defaults (squared exponential), 20 seeds paired between optimizers of the GP hyperparameters; lower is
better. Run times are within 0.88 to 1.00 times the COBYLA ones.

| Problem | Median COBYLA | Median L-BFGS-B | L-BFGS-B better | Wilcoxon p |
|---|---|---|---|---|
| Rosenbrock 2-D | 6.8e-6 | 7.3e-6 | 13/20 | 0.105 |
| Rosenbrock 6-D | 18.3 | 24.7 | 9/20 | 0.812 |
| G24 | −5.508 | −5.508 | 9/20 | 0.841 |
| Styblinski–Tang 4-D | −137.3 | −130.5 | 9/20 | 0.409 |
| Styblinski–Tang 10-D | −243.5 | −247.9 | 9/20 | 0.430 |
| Styblinski–Tang 20-D | −483.8 | −386.2 | 2/20 | < 0.001 |
| Styblinski–Tang 20-D KPLS 3 | −465 | −477 | 11/20 | 1.000 |
| Ackley 5-D | 13.91 | 12.83 | 11/20 | 0.546 |
| Ackley 10-D | 14.22 | 10.62 | 15/20 | 0.033 |
| Ackley 20-D | 15.27 | 16.94 | 7/20 | 0.105 |

L-BFGS-B does better on Ackley 10-D and worse on Styblinski–Tang 20-D: a higher likelihood does not mean a
better Bayesian optimization with about 80 points in 20-D. That is why it stays opt-in.

## Rust API

### Breaking changes

* `egobox-gp` 0.39.0:
  * The `c-cobyla` and `c-slsqp` features are removed (#575).
  * `CorrelationModel::theta_influence_factors()` is removed (#563).
  * The implicit `typetag` feature is removed, `typetag` being unused (#585).
* `egobox-moe` 0.39.0:
  * The `c-cobyla` and `c-slsqp` features are removed (#575).
  * `MoeError::LinalgBlasError` is removed (#577): the Gaussian mixture uses `linfa-linalg` with either
    backend, and GP LAPACK errors are reported as `MoeError::GpError`. The `ndarray-linalg` dependency is
    removed.
  * `MoeError::SaveBinaryError` and `LoadBinaryError` hold a `postcard::Error` (#581).
* `egobox-ego` 0.45.0:
  * The `c-cobyla` and `c-slsqp` features are removed (#575).
  * New `InfillOptimizer::Lbfgsb` (#582) and `InfillStrategy::TS` (#584) variants.
  * `EgoError::SaveBinaryError` and `LoadBinaryError` hold a `postcard::Error` (#581).
  * The `ndarray-linalg` dependency is removed (#577).
* `egobox-gpx` 0.8.0: the `c-cobyla` feature is removed, and it exposes the `egobox-moe` 0.39 types.

### Deprecations

`egobox_gp::GP_COBYLA_MIN_EVAL` and `GP_COBYLA_MAX_EVAL` are renamed `GP_OPTIM_MIN_EVAL` and
`GP_OPTIM_MAX_EVAL`, as they bound the evaluations budget of every GP hyperparameters optimizer (#580).

### New APIs

* Hierarchical design spaces (#601):
  * `egobox-moe`: `DesignSpace` (`decreed_var`, `decreed_var_when` for And/Or conditions,
    `decreed_var_in_range`, `forbid`, `at_least`, roles, `n_valid`, `n_declared`, `correct_get_included`,
    `to_dot`, serde), `HierarchicalSampling` and `HierarchicalGpMixture` (algebraic kernel, a decreed
    continuous, integer or ordinal variable being embedded on the unit circle).
  * `egobox-gp`: tied thetas (`GpParams::theta_groups`) and columns left unscaled
    (`GpParams::unscaled_columns`).
  * `egobox-ego`: `EgorBuilder::min_within_design_space` and `EgorServiceFactory::min_within_design_space`.
* `ThetaOptimizer` (#580): `GpParams::theta_optimizer`, `GpMixtureParams::theta_optimizer`,
  `MixintGpMixtureParams::theta_optimizer`, `GpConfig::theta_optimizer`, and
  `SurrogateBuilder::set_theta_optimizer()` (provided, no-op by default). The optimizer is saved with GP
  models and in hot start checkpoints.
* Thompson Sampling settings (#584): `EgorConfig::infill_criterion(Box::new(ThompsonSampling::default()
  .draws(n).candidates(m)))`, saved with the criterion: the configuration layout of hot start checkpoints is
  unchanged by TS.

### Other changes

* **`blas` feature** (#577): `blas` on `egobox-moe` and `egobox-ego` did not enable it on `egobox-gp`, so GP
  training used the pure Rust backend unless `egobox-gp/blas` was also requested. It is now forwarded.
* **Dependencies** (#581, #585): `linfa` 0.9, PyO3 0.30 and `numpy` 0.30, `basin` 3.5, postcard instead of
  bincode. `ndarray` stays at 0.16. Unused dependencies are removed, and dependencies only used by examples,
  tests and benches are moved to dev-dependencies.

## Internal

* The C-ported optimizers CI jobs are removed with the features (#575).
* The Basin integration documents are removed from `doc/`.
* `doc/hierarchical-design-space-roadmap.md` lists the optional steps not done yet: CoEGO within configurations,
  KPLS with a design space, a categorical correlation kernel for ENUM variables.
