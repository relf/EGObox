+++
title = "Python API"
weight = 50
+++

# Python API

This page summarizes the Python API signatures from `python/egobox/egobox.pyi` for:

- `Egor` constructor, `Egor.minimize(...)` and `Egor.suggest(...)` (ask-and-tell)
- [Interruption](#interruption) of `minimize`, `fit` and `suggest` (`InterruptFlag`)
- `Belfegor` constructor and `Belfegor.minimize(...)` (multi-objective)
- `Gpx.builder(...)` and `Gpx` instance and static methods
- `SparseGpx.builder(...)` and `SparseGpx` methods
- [XSpecs](#xspecs) and hierarchical [DesignSpace](#designspace) input specifications
- [Sampling](#sampling) functions `sampling(...)` and `lhs(...)`
- [`gpx` command line](#gpx-command-line) tool

Default values are copied from the stub.

## Egor constructor

Signature:

```python
Egor(
    xspecs,
    gp_config=None,
    n_cstr=0,
    cstr_specs=None,
    infill_n_start=20,
    n_doe=0,
    x_doe=None,
    y_doe=None,
    infill_strategy=InfillStrategy.LOG_EI,
    feasible_infill_strategy=FeasibleInfillStrategy.NONE,
    cstr_infill=False,
    cstr_strategy=ConstraintStrategy.MC,
    qei_config=None,
    infill_optimizer=InfillOptimizer.COBYLA,
    trego=None,
    coego_n_coop=0,
    target=None,
    failsafe_strategy=FailsafeStrategy.REJECTION,
    seed=None,
    verbose=None,
    feasibility_first=False,
)
```

| Name | Type | Default value | Description |
| --- | --- | --- | --- |
| `xspecs` | `[XSpec]` or `DesignSpace` | required | Input variable specifications (`XSpec` list-like), one per dimension. The simplest form is [[lower1, upper1], [lower2, upper2], ...] which supposes a continuous range for each dimension. Otherwise see [XSpecs](#xspecs) for more details. A hierarchical [DesignSpace](#designspace), where some variables are only included for some values of others, is also accepted: the function is then only evaluated at valid points. |
| `gp_config` | `Optional[GpConfig \| dict]` | `None` (`GpConfig()`) | GP configuration used by the optimizer. See [GpConfig](#gpconfig) for details. |
| `n_cstr` | `int` | `0` | Number of surrogate-modeled constraints returned by `fun`. |
| `cstr_specs` | `Optional[Sequence[CstrSpec]]` | `None` | Optional constraint semantics for surrogate constraints. Possible values per item: `CstrSpec.leq(bound)`, `CstrSpec.geq(bound)`, `CstrSpec.eq(value)`, `CstrSpec.between(lower, upper)`, each with an optional `tol`, the absolute feasibility tolerance (default `1e-4`). When given, `n_cstr` is inferred. |
| `infill_n_start` | `int` | `20` | Number of multistart runs for infill optimization. |
| `n_doe` | `int` | `0` | Initial DOE size (auto-computed when `0`, if DOE not provided). |
| `x_doe` | `Optional[NDArray[float64]]` | `None` | Initial DOE inputs `(ns, nx)`, evaluated when `y_doe` is not given. |
| `y_doe` | `Optional[NDArray[float64]]` | `None` | Initial DOE outputs `(ns, 1 + n_cstr)` corresponding to `x_doe`. |
| `infill_strategy` | `InfillStrategy` | `InfillStrategy.LOG_EI` | Infill criterion. Possible values: `InfillStrategy.LOG_EI`, `InfillStrategy.EI`, `InfillStrategy.WB2`, `InfillStrategy.WB2S`, `InfillStrategy.TS` (Thompson Sampling, exact on a discrete candidate set: requires a single-cluster GP, not compatible with `cstr_infill`, `feasible_infill_strategy`, `trego`, `coego_n_coop` nor `FailsafeStrategy.VIABILITY`, see the [cookbook](../cookbook#recipe-13-batch-thompson-sampling)). |
| `feasible_infill_strategy` | `FeasibleInfillStrategy` | `FeasibleInfillStrategy.NONE` | Feasibility-aware infill mode. Possible values: `FeasibleInfillStrategy.NONE`, `FeasibleInfillStrategy.EFI_P` (alias `EFI_PROBABILITY`), `FeasibleInfillStrategy.EFI_FE` (alias `EFI_FEASIBILITY_ENHANCED`). |
| `cstr_infill` | `bool` | `False` | Enables constrained infill with probability-of-feasibility factor. Possible values: `True`, `False`. |
| `cstr_strategy` | `ConstraintStrategy` | `ConstraintStrategy.MC` | Constraint handling strategy. Possible values: `ConstraintStrategy.MC` (alias `MEAN_CONSTRAINT`), `ConstraintStrategy.UTB` (alias `UPPER_TRUST_BOUND`). |
| `qei_config` | `Optional[QEiConfig \| dict]` | `None` (`QEiConfig()`) | Parallel/qEI batch configuration. See [QEiConfig](#qeiconfig) for details. |
| `infill_optimizer` | `InfillOptimizer` | `InfillOptimizer.COBYLA` | Internal optimizer for infill criterion. Possible values: `InfillOptimizer.COBYLA`, `InfillOptimizer.SLSQP`, `InfillOptimizer.LBFGSB` (gradient based, bound constraints only: requires `cstr_infill=True` with constraints, no `fcstrs`, no `FailsafeStrategy.VIABILITY`, see the [cookbook](../cookbook#recipe-15-gradient-based-l-bfgs-b-optimizers)). |
| `trego` | `Optional[Any]` | `None` | TREGO toggle/config. Possible values: `None`, `False`, `True` (uses `TregoConfig()` defaults), `TregoConfig(...)`, or a dict with keys `n_global_local_steps`, `radius_bounds`, `alpha`, `beta`, `beta_uncertain`, `beta_empty`, `local_gp`, `local_gp_min_points`, `local_mean`, `mean_ivr_batch` (`sigma0` is deprecated and ignored). `TregoConfig.strego()` gives STREGO. |
| `coego_n_coop` | `int` | `0` | Number of cooperative groups for CoEGO (high-dimensional mode). |
| `target` | `Optional[float]` | `None` | Known optimum used as stopping criterion: the optimization stops once an objective value lower than or equal to `target` is found. No target when `None`. |
| `failsafe_strategy` | `FailsafeStrategy` | `FailsafeStrategy.REJECTION` | Failure handling for NaN objective values. Possible values: `FailsafeStrategy.REJECTION`, `FailsafeStrategy.IMPUTATION`, `FailsafeStrategy.VIABILITY`. |
| `seed` | `Optional[int]` | `None` | Default RNG seed of `minimize()` and `suggest()`, overridden by their own `seed`. |
| `verbose` | `Optional[Any]` | `None` | Default logging verbosity of `minimize()` and `suggest()`, overridden by the `minimize()` `verbose`. |
| `feasibility_first` | `bool` | `False` | With `cstr_infill`, while no feasible point is known, only the probability of feasibility drives the infill. When `False`, the infill criterion weighted by the probability of feasibility is used from the first iteration. No effect without `cstr_infill`. |

With a hierarchical `DesignSpace` as `xspecs`, a given `x_doe` is corrected to valid points, and the infill
criterion is optimized within each configuration of the meta variables. With decreed variables, the GP models
use the algebraic kernel of hierarchical spaces when the GP configuration allows it (squared exponential
correlation only, one cluster, no `kpls_dim`), otherwise they are trained on the corrected points.
CoEGO (`coego_n_coop`) is not supported.

### GpConfig

| Name | Type | Default value | Description |
| --- | --- | --- | --- |
| `regr_spec` | `int` | `RegressionSpec.CONSTANT` (`1`) | Regression basis bitflags. Possible flag values: `RegressionSpec.CONSTANT` (`1`), `RegressionSpec.LINEAR` (`2`), `RegressionSpec.QUADRATIC` (`4`), bitwise combinations allowed. |
| `corr_spec` | `int` | `CorrelationSpec.SQUARED_EXPONENTIAL` (`1`) | Correlation kernel bitflags. Possible flag values: `CorrelationSpec.SQUARED_EXPONENTIAL` (`1`), `CorrelationSpec.ABSOLUTE_EXPONENTIAL` (`2`), `CorrelationSpec.MATERN32` (`4`), `CorrelationSpec.MATERN52` (`8`), bitwise combinations allowed. |
| `kpls_dim` | `Optional[int]` | `None` | No PLS projection by default. |
| `n_clusters` | `int` | `1` | Single expert/cluster by default. |
| `recombination` | `Recombination` | `Recombination.HARD` | Expert recombination mode. Possible values: `Recombination.HARD`, `Recombination.SMOOTH`. |
| `theta_init` | `Optional[Sequence[float]]` | `None` | `1e-1` for all components, clamped within theta bounds. |
| `theta_bounds` | `Optional[Sequence[Sequence[float]]]` | `None` | `[1e-2, 1e1]` for all components. |
| `theta_n_start` | `int` | `10` | GP hyperparameter optimization multistart. |
| `theta_max_eval` | `int` | `50` | Max likelihood evaluations for hyperparameter optimization. |
| `theta_optimizer` | `ThetaOptimizer` | `ThetaOptimizer.COBYLA` | Optimizer of the GP hyperparameters maximizing the likelihood. Possible values: `ThetaOptimizer.COBYLA` (gradient free), `ThetaOptimizer.LBFGSB` (gradient based, using the analytic gradient of the likelihood, see the [cookbook](../cookbook#recipe-15-gradient-based-l-bfgs-b-optimizers)). Not used by sparse GPs. |

### QEiConfig

| Name | Type | Default value | Description |
| --- | --- | --- | --- |
| `batch` | `int` | `1` | One point per iteration (sequential EGO). |
| `strategy` | `QEiStrategy` | `QEiStrategy.KB` | qEI strategy. Possible values: `QEiStrategy.KB`, `QEiStrategy.KBLB`, `QEiStrategy.KBUB`, `QEiStrategy.CLMIN` (long name aliases `KRIGING_BELIEVER`, `KRIGING_BELIEVER_LOWER_BOUND`, `KRIGING_BELIEVER_UPPER_BOUND`, `CONSTANT_LIAR_MINIMUM`). |
| `optim_every` | `int` | `1` | Re-optimize hyperparameters every point. |

### TregoConfig

When `trego=True` in `Egor(...)`, the Python binding activates TREGO with `TregoConfig()` defaults.

| Name | Type | Default value | Description |
| --- | --- | --- | --- |
| `n_global_local_steps` | `tuple[int, int]` | `(1, 4)` | Number of global and local steps `(n_global_steps, n_local_steps)`. |
| `radius_bounds` | `tuple[float, float]` | `(1e-6, 1.0)` | Trust-region radius bounds `(dmin, dmax)`. |
| `alpha` | `float` | `1.0` | Acceptance threshold coefficient in `rho(sigma) = alpha * sigma^2`. |
| `beta` | `float` | `0.9` | Trust-region contraction factor. |
| `sigma0` | `Optional[float]` | `None` | Deprecated and ignored (emits a `DeprecationWarning`). |
| `beta_uncertain` | `Optional[float]` | `None` | Contraction factor after an uncertain failure of a local phase (GP modeling noise), `sqrt(beta)` when `None`. |
| `beta_empty` | `Optional[float]` | `None` | Contraction factor after a local phase adding no point (GP modeling noise), `sqrt(beta)` when `None`. |
| `local_gp` | `bool` | `False` | Local steps model the objective with a GP trained only on the points around the best point. |
| `local_gp_min_points` | `int` | `10` | Minimal number of training points of the local GP. |
| `local_mean` | `bool` | `False` | Local steps minimize the posterior mean instead of the infill criterion. |
| `mean_ivr_batch` | `Optional[int]` | `None` | When set, global steps select a batch of this size by the STREGO global phase: NSMA (NSGA-II with gradient steps, population 100, 20 generations) on the posterior mean and the integrated variance reduction of the objective surrogate, the batch being the Pareto points nearest the centroids of a k-means clustering in the input space, or the Pareto point of smallest posterior mean for a batch of 1 (single-cluster GP, qEI batch of 1). |

The initial trust-region radius is `0.5 * 0.2^(1/nx)`, the trust region covering 20% of the volume of the design space, as in the TREGO paper.

`TregoConfig.strego()` gives STREGO (Diouane et al. 2026), for noisy as well as noise-free objectives: `n_global_local_steps=(1, 1)`, `alpha=0.5`, `beta=0.5`, `beta_uncertain=beta_empty=0.7`, `local_gp=True`, `local_mean=True`, `mean_ivr_batch=3`.

## Egor.minimize

Signature:

```python
Egor.minimize(
    fun,
    fcstrs=None,
    fcstr_specs=None,
    max_iters=20,
    run_info=None,
    outdir=None,
    warm_start=False,
    hot_start=None,
    seed=None,
    timeout=None,
    verbose=None,
    stop_on_error=False,
    interrupt=None,
)
```

| Name | Type | Default value | Description |
| --- | --- | --- | --- |
| `fun` | `typing.Any` | required | Objective/constraint callable evaluated by the optimizer. fun: callable with signature `fun(x: np.ndarray) -> np.ndarray` where `x` is a 2D array of shape `(n_points, n_variables)` and return value is a 2D array with shape `(n_points, 1 + n_constraints)` containing [obj, cstr1, cstr2, ...] evaluations. |
| `fcstrs` | `Optional[Sequence[typing.Any]]` | `None` | Optional function constraints `g(x) <= 0` (cheap constraints, not surrogate-modeled). Possible values per item: `(g, grad_g)`, `{"fun": g, "jac": grad_g}`, or `g(x, return_grad)`. The gradient is only used with `InfillOptimizer.SLSQP`. |
| `fcstr_specs` | `Optional[Sequence[CstrSpec]]` | `None` | Optional semantics for `fcstrs` constraints. Possible values per item: `CstrSpec.leq(bound)`, `CstrSpec.geq(bound)`, `CstrSpec.eq(value)`, `CstrSpec.between(lower, upper)`. |
| `max_iters` | `int` | `20` | Iteration budget. |
| `run_info` | `Optional[Any]` | `None` | Optional run metadata (`RunInfo`) for checkpoint naming/tracking. |
| `outdir` | `Optional[str]` | `None` | Directory for history/checkpoint artifacts and warm start lookup. |
| `warm_start` | `bool` | `False` | Loads initial DOE from `outdir`. Possible values: `True`, `False`. |
| `hot_start` | `Optional[Any]` | `None` | Resume from checkpoint and optionally extend iteration budget. Possible values: `None`, `True` (interpreted as 0), or non-negative integer. |
| `seed` | `Optional[int]` | `None` | RNG seed for reproducibility. Defaults to the `Egor(seed=...)` value. |
| `timeout` | `Optional[float]` | `None` | Optional time limit in seconds. |
| `verbose` | `Optional[Any]` | `None` | Logging verbosity. Possible values: `None`, integer level, or `Verbose` enum (`ERROR`, `WARNING`, `INFO`, `DEBUG`, `TRACE`). Defaults to the `Egor(verbose=...)` value. |
| `stop_on_error` | `bool` | `False` | Terminates the optimization when `fun` raises an error. Otherwise, the error is handled according to `failsafe_strategy`. |
| `interrupt` | `Optional[InterruptFlag]` | `None` | The optimization is interrupted once this flag is set, from another thread or from within `fun`: the result obtained so far is returned with `status.exit == ExitStatus.INTERRUPT`. See [Interruption](#interruption). |

It returns an `EgorOptim` with `result` (an `OptimResult` holding `x_opt`, `y_opt`, `x_doe`, `y_doe`) and `status`.
The result fields are also available directly on the returned object, which can be unpacked as `(x_opt, y_opt)`:

```python
res = egor.minimize(fun, max_iters=20)
res.x_opt, res.y_opt  # same as res.result.x_opt, res.result.y_opt
x_opt, y_opt = egor.minimize(fun, max_iters=20)
```

`Egor.best_result(x_doe, y_doe)` and `Egor.best_index(y_doe)` give the best point of a given DOE.

## Egor.suggest

`Egor.suggest` gives the next points to evaluate given the previous evaluations (ask-and-tell interface),
when the evaluation loop is driven by the caller, e.g. a scheduler or an external framework.

Signature:

```python
Egor.suggest(x_doe, y_doe, seed=None, interrupt=None)
```

| Name | Type | Default value | Description |
| --- | --- | --- | --- |
| `x_doe` | `NDArray[float64]` | required | `(ns, nx)` points already evaluated. |
| `y_doe` | `NDArray[float64]` | required | `(ns, 1 + n_cstr)` values of objective and constraints at `x_doe`. |
| `seed` | `Optional[int]` | `None` | RNG seed for reproducibility. Defaults to the `Egor(seed=...)` value. |
| `interrupt` | `Optional[InterruptFlag]` | `None` | The suggestion is interrupted (`egx.Interrupted` raised) once this flag is set. |

It returns the `(batch, nx)` points to evaluate next, `batch` being `QEiConfig.batch` (1 by default).

```python
import numpy as np
import egobox as egx

def fun(x):  # objective to minimize, x of shape (n, 1)
    return (x - 3.5) * np.sin((x - 3.5) / np.pi)

egor = egx.Egor([[0.0, 25.0]], seed=42)
x_doe = egx.lhs([[0.0, 25.0]], 5, seed=42)
y_doe = fun(x_doe)
for _ in range(10):
    x_new = egor.suggest(x_doe, y_doe)
    x_doe = np.vstack([x_doe, x_new])
    y_doe = np.vstack([y_doe, fun(x_new)])
res = egor.best_result(x_doe, y_doe)
print(res.x_opt, res.y_opt)
```

## Interruption

`minimize`, `suggest` and the surrogate `fit` methods can be stopped at once, also while GP models are
trained or the infill criterion is optimized:

* **Ctrl-C** (`KeyboardInterrupt`): `minimize` returns the result obtained so far with
  `status.exit == ExitStatus.INTERRUPT`; `fit` and `suggest` raise `KeyboardInterrupt`. An iteration
  interrupted before its point is evaluated is dropped, so that a hot start goes on as if the optimization
  had not been interrupted. Called from another thread than the main one, or with a custom SIGINT handler,
  Ctrl-C is acted on after the current computation.
* **`egx.InterruptFlag`**, given as `interrupt=` argument, stops a call from another thread (GUI, supervising
  thread, timer) or from within `fun`, which Ctrl-C cannot do. `minimize` stops as with Ctrl-C, while `fit`
  and `suggest` raise `egx.Interrupted` (an `Exception` subclass). An evaluation of `fun` in progress is not
  interrupted: `fun` may check the flag.

`InterruptFlag` has the `threading.Event` methods `set()`, `clear()` and `is_set()`. egobox never clears the
flag: call `clear()` before reusing it.

```python
import threading
import egobox as egx

flag = egx.InterruptFlag()
threading.Timer(60.0, flag.set).start()  # interrupt after one minute
res = egx.Egor(xspecs).minimize(fun, max_iters=100, interrupt=flag)
print(res.status.exit)  # ExitStatus.INTERRUPT when stopped by the flag
```

## Belfegor (multi-objective, experimental)

`Belfegor` approximates the Pareto front of several objectives, all minimized: `fun(x)` returns
`[obj_1, ..., obj_n_obj, cstr_1, ... cstr_k]` columns (`ny = n_obj + n_cstr`). It shares the `Egor`
options which apply to several objectives (`trego`, `coego_n_coop` and `target` are not available).

Signature:

```python
Belfegor(
    xspecs,
    n_obj=2,
    moo_config=None,
    gp_config=None,
    n_cstr=0,
    cstr_specs=None,
    infill_n_start=20,
    n_doe=0,
    x_doe=None,
    y_doe=None,
    infill_strategy=InfillStrategy.LOG_EI,
    feasible_infill_strategy=FeasibleInfillStrategy.NONE,
    cstr_infill=False,
    cstr_strategy=ConstraintStrategy.MC,
    infill_optimizer=InfillOptimizer.COBYLA,
    failsafe_strategy=FailsafeStrategy.REJECTION,
    seed=None,
    verbose=None,
    feasibility_first=False,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `n_obj` | `int` | `2` | Number of objectives, the first columns returned by `fun`. |
| `moo_config` | `Optional[MooConfig \| dict]` | `None` | Multi-objective configuration, see `MooConfig` below. |

The other parameters are the `Egor` ones, `xspecs` accepting a hierarchical [DesignSpace](#designspace) as well. `infill_strategy` and `feasible_infill_strategy` apply to the
scalarized objective of `MooStrategy.PAREGO`. Batches of points are set with `MooConfig(batch=...)`
(there is no `qei_config`).

### MooConfig

```python
MooConfig(
    strategy=None,
    batch=1,
    eim_aggregation=EimAggregation.EUCLIDEAN,
    hv_stop=None,
    rho=0.05,
    n_divisions=None,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `strategy` | `Optional[MooStrategy]` | `None` | `PAREGO` (scalarization, single surrogate), `EIM` (expected improvement matrix), `EHVI` (expected hypervolume improvement, at most 8 objectives), `LOG_EHVI` (EHVI computed in log space, which does not vanish far from the front, at most 8 objectives), `QEHVI` (batch EHVI, single-cluster surrogates) or `POTS` (Pareto optimal Thompson sampling: batch points picked by maximin among the Pareto set of joint posterior samples on a candidate set, batches of any size, single-cluster surrogates). `None` gives `EHVI` for 2 or 3 objectives, `PAREGO` beyond. |
| `batch` | `int` | `1` | Number of points evaluated at each iteration. With `QEHVI` (at most 4 points) the batch points are selected by qEHVI, with `POTS` (any size) by qPOTS, otherwise by the Kriging believer heuristic (each point maximizes the criterion, the previous points of the batch being added with their predicted values). |
| `eim_aggregation` | `EimAggregation` | `EUCLIDEAN` | Aggregation used by `EIM`: `EUCLIDEAN`, `MAXIMIN` or `HYPERVOLUME`. |
| `hv_stop` | `Optional[tuple[float, int]]` | `None` | `(tol, n_iters)`: stop when the hypervolume of the feasible front improves by less than `tol` (relative) over the last `n_iters` iterations (`ExitStatus.SOLVER_CONVERGED`). |
| `rho` | `float` | `0.05` | ParEGO augmented Tchebycheff coefficient. |
| `n_divisions` | `Optional[int]` | `None` | ParEGO number of divisions of the weight simplex lattice (10 for 2 objectives, 4 for 3, 3 beyond). |

A dict with the same keys is also accepted.

### Belfegor.minimize

`Belfegor.minimize(fun, fcstrs=None, fcstr_specs=None, max_iters=20, run_info=None, outdir=None, warm_start=False, hot_start=None, seed=None, timeout=None, verbose=None, stop_on_error=False, interrupt=None)`
takes the `Egor.minimize` parameters and returns a `BelfegorOptim` with `result` (a `ParetoResult` holding
`x_pareto`, `y_pareto`, `x_opt`, `y_opt`, `x_doe`, `y_doe`) and `status`. `x_pareto`/`y_pareto` is the
(constrained) Pareto front approximation and `x_opt`/`y_opt` its compromise point. The result fields are
also available directly on the returned object, which can be unpacked as `(x_pareto, y_pareto)`:

```python
res = belfegor.minimize(fun, max_iters=20)
res.x_pareto, res.y_pareto  # same as res.result.x_pareto, res.result.y_pareto
x_pareto, y_pareto = belfegor.minimize(fun, max_iters=20)
```

`Belfegor.suggest(x_doe, y_doe)` gives the next points to evaluate (ask-and-tell), and
`Belfegor.pareto_result(x_doe, y_doe)` / `Belfegor.pareto_indices(y_doe)` give the Pareto front of a given DOE.

## Gpx.builder

Signature:

```python
Gpx.builder(
    xspecs=None,
    regr_spec=1,
    corr_spec=1,
    kpls_dim=None,
    n_clusters=1,
    recombination=Recombination.HARD,
    theta_init=None,
    theta_bounds=None,
    theta_n_start=10,
    theta_max_eval=50,
    theta_optimizer=ThetaOptimizer.COBYLA,
    seed=None,
    verbose=None,
)
```

It returns a `GpMix` builder whose `fit(xt, yt, interrupt=None)` method gives a trained `Gpx`.

| Name | Type | Default value | Description |
| --- | --- | --- | --- |
| `xspecs` | `Optional[[XSpec] \| DesignSpace]` | `None` | Optional input variable specification (`XSpec`-like), required with discrete variables. With a hierarchical [DesignSpace](#designspace) having decreed variables, the GP uses the algebraic kernel of hierarchical spaces (one theta per variable), which requires the squared exponential correlation, one cluster and no `kpls_dim`. |
| `regr_spec` | `int` | `1` | Regression basis bitflags (`RegressionSpec`). Possible flag values: `CONSTANT` (`1`), `LINEAR` (`2`), `QUADRATIC` (`4`), bitwise combinations allowed. |
| `corr_spec` | `int` | `1` | Correlation kernel bitflags (`CorrelationSpec`). Possible flag values: `SQUARED_EXPONENTIAL` (`1`), `ABSOLUTE_EXPONENTIAL` (`2`), `MATERN32` (`4`), `MATERN52` (`8`), bitwise combinations allowed. |
| `kpls_dim` | `Optional[int]` | `None` | PLS projection dimension for high-dimensional inputs. |
| `n_clusters` | `int` | `1` | Number of local experts/clusters in the mixture. |
| `recombination` | `Recombination` | `Recombination.HARD` | Expert recombination policy. Possible values: `Recombination.HARD`, `Recombination.SMOOTH`. |
| `theta_init` | `Optional[Sequence[float]]` | `None` | Initial GP hyperparameter guess. |
| `theta_bounds` | `Optional[Sequence[Sequence[float]]]` | `None` | Search bounds for GP hyperparameter optimization. |
| `theta_n_start` | `int` | `10` | Hyperparameter optimization multistart count. |
| `theta_max_eval` | `int` | `50` | Max likelihood evaluations during hyperparameter optimization. |
| `theta_optimizer` | `ThetaOptimizer` | `ThetaOptimizer.COBYLA` | Optimizer of the GP hyperparameters. Possible values: `ThetaOptimizer.COBYLA`, `ThetaOptimizer.LBFGSB`. See [GpConfig](#gpconfig). |
| `seed` | `Optional[int]` | `None` | RNG seed for reproducibility. |
| `verbose` | `Optional[Any]` | `None` | Optional logging verbosity. Possible values: `None`, integer level, or `Verbose` enum (`ERROR`, `WARNING`, `INFO`, `DEBUG`, `TRACE`). |

## Gpx methods

```python
def __repr__(self) -> str
def __str__(self) -> str
def save(self, filename: str) -> bool
@staticmethod
def load(filename: str) -> Gpx
def predict(self, x: NDArray[float64], return_std: bool = False) -> NDArray[float64] | tuple[NDArray[float64], NDArray[float64]]
def predict_var(self, x: NDArray[float64]) -> NDArray[float64]
def predict_gradients(self, x: NDArray[float64]) -> NDArray[float64]
def predict_var_gradients(self, x: NDArray[float64]) -> NDArray[float64]
def sample(self, x: NDArray[float64], n_traj: int) -> NDArray[float64]
def dims(self) -> tuple[int, int]
nx: int  # read-only property, number of inputs
ny: int  # read-only property, number of outputs
def update(self, x_new: NDArray[float64], y_new: NDArray[float64]) -> Gpx  # new Gpx trained with the added points
def training_data(self) -> tuple[NDArray[float64], NDArray[float64]]
thetas: NDArray[float64]  # read-only property, optimized hyperparameters (n_clusters, nx or kpls_dim)
variances: NDArray[float64]  # read-only property, variance of each expert (n_clusters,)
likelihoods: NDArray[float64]  # read-only property, reduced likelihood of each expert (n_clusters,)
```

`update` keeps the hyperparameters: a single-expert model is updated by Cholesky rank-1 updates, a mixture
assigns the new points to its clusters and refits its experts with fixed theta.

## SparseGpx.builder

Sparse GPs approximate a full GP with a set of inducing points, to train on large datasets (thousands of
points), see the [SparseGpx tutorial](../tutorials).

Signature:

```python
SparseGpx.builder(
    corr_spec=1,
    theta_init=None,
    theta_bounds=None,
    kpls_dim=None,
    theta_n_start=10,
    n_inducing=None,
    inducing=None,
    method=SparseMethod.FITC,
    seed=None,
    verbose=None,
)
```

It returns a `SparseGpMix` builder whose `fit(xt, yt, interrupt=None)` method gives a trained `SparseGpx`.

| Name | Type | Default value | Description |
| --- | --- | --- | --- |
| `corr_spec` | `int` | `1` | Correlation kernel bitflags (`CorrelationSpec`), as for `Gpx.builder`. |
| `theta_init` | `Optional[Sequence[float]]` | `None` | Initial GP hyperparameter guess, `1e-1` for all components by default. |
| `theta_bounds` | `Optional[Sequence[Sequence[float]]]` | `None` | Search bounds for GP hyperparameter optimization, `[1e-2, 1e1]` for all components by default. |
| `kpls_dim` | `Optional[int]` | `None` | PLS projection dimension for high-dimensional inputs. |
| `theta_n_start` | `int` | `10` | Hyperparameter optimization multistart count. |
| `n_inducing` | `Optional[int]` | `None` | Number of inducing points, randomly picked among the training inputs. Used when `inducing` is not given. |
| `inducing` | `Optional[NDArray[float64]]` | `None` | `(n_inducing, nx)` locations of the inducing points, taking precedence over `n_inducing`. One of `n_inducing` or `inducing` is required. |
| `method` | `SparseMethod` | `SparseMethod.FITC` | Sparse approximation. Possible values: `SparseMethod.FITC` (Fully Independent Training Conditional, faster), `SparseMethod.VFE` (Variational Free Energy, more accurate). |
| `seed` | `Optional[int]` | `None` | RNG seed for reproducibility. |
| `verbose` | `Optional[Any]` | `None` | Optional logging verbosity, as for `Gpx.builder`. |

`SparseGpx` has the `Gpx` methods and properties above, except `update`. The hyperparameters are optimized
with COBYLA (`ThetaOptimizer` is not used by sparse GPs).

## XSpecs

`xspecs` passed to `Egor(...)` or `Gpx.builder(...)` is a sequence of `XSpec`, one per input dimension (`len(xspecs) == nx`).

Note: When using continuous variables only, the simplest form is a list of `[lower, upper]` pairs, e.g. `[[0.0, 1.0], [1.0, 10.0], [-5.0, 5.0]]`. Otherwise, use `XSpec(...)` for more complex variable types.

Signature:

```python
XSpec(xtype: XType, xlimits: Sequence[float] = [], tags: Sequence[str] = [])
```

| Field | Type | Description |
| --- | --- | --- |
| `xtype` | `XType` | Variable kind. Possible values: `XType.FLOAT`, `XType.INT`, `XType.ORD`, `XType.ENUM`. |
| `xlimits` | `Sequence[float]` | Domain encoding, interpreted from `xtype` (see table below). |
| `tags` | `Sequence[str]` | Optional labels for enum categories (documentation labels only; optimization uses category indices). |

`xlimits` meaning by `xtype`:

| `XType` | `xlimits` format | Example |
| --- | --- | --- |
| `FLOAT` | `[lower: float, upper: float]` | `XSpec(XType.FLOAT, [0.0, 1.0])` |
| `INT` | `[lower: int, upper: int]` | `XSpec(XType.INT, [1, 10])` |
| `ORD` | ordered list of allowed values | `XSpec(XType.ORD, [0.1, 0.5, 1.0])` |
| `ENUM` | either `[n_categories]` or explicit `tags=[...]` | `XSpec(XType.ENUM, [3])` or `XSpec(XType.ENUM, tags=["red", "green", "blue"])` |

Full mixed-type example:

```python
xspecs = [
    XSpec(XType.FLOAT, [0.0, 1.0]),
    XSpec(XType.INT, [1, 8]),
    XSpec(XType.ORD, [0.2, 0.5, 1.0]),
    XSpec(XType.ENUM, tags=["small", "medium", "large"]),
]
```
## DesignSpace

A hierarchical design space, where some variables, said *decreed*, are only *included* for some values of
other variables, said *meta*, and *excluded* otherwise: e.g. the number of units of the third layer of a
neural network only exists with three layers. Value constraints forbid combinations of values of two
discrete variables, and order relations bound a continuous variable from below by another one. It follows
Saves et al. (2026), [Modeling hierarchical spaces: a review and unified framework for surrogate-based
architecture design](https://doi.org/10.1007/s00158-026-04249-2), Structural and Multidisciplinary
Optimization, 69, 65.

A `DesignSpace` is given in place of `xspecs` to `Egor`, `Belfegor`, `Gpx.builder`, `sampling` and `lhs`.
Points keep one column per variable, an `ENUM` variable being given by its category index, and excluded
variables are set to a default value (see `correct`).

Signature:

```python
DesignSpace(xspecs, names=None)
```

| Name | Type | Default value | Description |
| --- | --- | --- | --- |
| `xspecs` | `[XSpec]` | required | Specifications of the `nx` variables, see [XSpecs](#xspecs). |
| `names` | `Optional[Sequence[str]]` | `None` | Unique names of the variables, `x0`, `x1`, ... by default. Variables are given by name or by index to the methods below. |

The declarations return the design space itself, so they can be chained. They raise `ValueError`, leaving
the design space unchanged, when a variable is unknown, a value is invalid, or the declaration creates a
cycle of decrees or leaves no valid configuration.

| Method | Description |
| --- | --- |
| `decreed_var(decreed, meta, values)` | `decreed` is included only when the discrete (`INT`, `ORD` or `ENUM`) variable `meta` is included and takes one of `values` (integers for `INT`, levels for `ORD`, category indices for `ENUM`). Several declarations for the same decreed variable are combined with AND. |
| `decreed_var_in_range(decreed, meta, lower=None, upper=None)` | `decreed` is included only when the continuous (`FLOAT`) variable `meta` is included and `lower <= meta < upper`, a missing bound leaving that side unbounded. |
| `forbid(var1, values1, var2, values2)` | Forbids that the discrete variable `var1` takes one of `values1` while `var2` takes one of `values2`, when both are included. |
| `at_least(var, other, offset=0.0)` | The continuous variable `var` takes values at least `other + offset` when both are included, e.g. `p_min <= p_input`. |
| `n_declared()` | Number of combinations of values of the discrete variables, ignoring decrees and value constraints. |
| `n_valid()` | Number of valid configurations of the discrete variables, excluded variables not being counted. |
| `correct(x)` | Returns the points `x` corrected to valid ones, each included discrete variable cast to the nearest value it can take and each excluded variable set to a default value (lower bound, smallest `ORD` level or first `ENUM` category), and a boolean array telling which variables are included. |
| `to_dot()` | Role graph of the design space in the Graphviz DOT language, to check the declarations (render it with `dot -Tpng` or `graphviz.Source`). |
| `names`, `nx` | Read-only properties: names and number of variables. |

Example: the radius of each motor is only included when there are enough motors.

```python
import egobox as egx

radius = egx.XSpec(egx.XType.FLOAT, [0.5, 2.0])
ds = egx.DesignSpace(
    [egx.XSpec(egx.XType.INT, [0, 2]), radius, radius],
    names=["motors", "radius_1", "radius_2"],
)
ds = ds.decreed_var("radius_1", "motors", [1, 2]).decreed_var("radius_2", "motors", [2])
print(ds.n_valid())  # 3 configurations: 0, 1 or 2 motors
```

See the [hierarchical example](https://github.com/relf/EGObox/blob/master/python/examples/hierarchical_mlp.py), the
[cookbook recipe](../cookbook#recipe-14-hierarchical-conditional-variables) and the
[hierarchical tutorial](../tutorials).

### from_smt

`egx.from_smt(design_space)` converts a design space declared with [SMT](https://smt.readthedocs.io) to a
`DesignSpace`. Accepted inputs:

- `smt.design_space.DesignSpace`: variables and decreed variables;
- `ConfigSpaceDesignSpaceImpl` and `AdsgDesignSpaceImpl` of the `smt_design_space_ext` package: variables,
  decreed variables, value constraints, and order relations between continuous variables;
- an adsg-core graph (`ADSG`), converted by `smt_design_space_ext` first.

SMT, `smt_design_space_ext` and adsg-core are not dependencies of egobox. `FloatVariable` and
`IntegerVariable` become `FLOAT` and `INT`, `CategoricalVariable` becomes `ENUM` (category index), and
`OrdinalVariable` becomes `ORD`, whose levels are the values when they are all numbers: points then hold the
value, whereas SMT points hold its index. Excluded variables are set to their lower bound by `correct`,
whereas SMT sets a `FLOAT` to the middle of its bounds.

## Sampling

```python
sampling(xspecs, n_samples, method=Sampling.LHS, seed=None)
lhs(xspecs, n_samples, seed=None)  # same as sampling(..., method=Sampling.LHS)
```

They return `(n_samples, nx)` samples of the input space given by `xspecs` (see [XSpecs](#xspecs)), e.g. to
build an initial DOE (`Egor(x_doe=...)`) or training data. With a hierarchical [DesignSpace](#designspace),
samples are valid points spread over the valid configurations of the discrete variables, excluded variables
being at their default value.

| `Sampling` | Description |
| --- | --- |
| `LHS` | Optimized Latin Hypercube Sampling (Enhanced Stochastic Evolutionary algorithm), the default. |
| `LHS_CLASSIC` | Each sample is chosen randomly within its latin hypercube interval. |
| `LHS_CENTERED` | Each sample is the middle of its latin hypercube interval. |
| `LHS_MAXIMIN` | The minimal distance between samples is maximized. |
| `LHS_CENTERED_MAXIMIN` | Centered LHS whose minimal distance between samples is maximized. |
| `FULL_FACTORIAL` | Points of a regular grid. |
| `RANDOM` | Uniform random sampling. |

## gpx command line

The `gpx` command, installed with the Python package, trains and uses GP surrogates from tabular data
(`.csv` or `.npy` files) without writing Python code. It also reads the models saved by `Gpx.save()` and the
GP files written by `Egor` in its `outdir`.

| Command | Description |
| --- | --- |
| `gpx fit` | Fit GP surrogates from training data, the last columns of each row being the outputs, and save the model (`.json` or `.bin`). |
| `gpx predict` | Predict the outputs, and optionally the variances, of input samples with a saved model. |
| `gpx qa` | Assess the quality of saved models by leave-one-out or K-fold cross validation. |
| `gpx spec` | Display the input/output specifications of a saved model. |
| `gpx py` | Generate a Python helper script with the model inlined. |

Run `gpx <command> --help` for the options, and see the [gpx CLI tutorial](../tutorials).
