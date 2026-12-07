# egobox-ego refactoring: PR roadmap

**Status: complete.** All the refactorings (#608 to #612, #618 to #620) and bug fixes
(#613 to #617) are merged, for egobox-ego 0.46.0 (not yet released).

## Context
A review of `crates/ego` (about 20k lines of source, 9.5k of them outside
tests) looked for large files and functions, duplication, API and type
cleanups, and dead code. Its main findings:
- `solver/solver_impl.rs` (1540 lines) mixed five concerns. The global step
  and the TREGO local step duplicated the bookkeeping of the evaluated
  points, and the copies had drifted: TREGO logged the infill value of the
  previous iteration. `make_clustered_surrogate` (194 lines) and
  `optimize_in_group` (318 lines) were hard to follow.
- Dead code with a cost: the vendored unsafe `utils/sort_axis.rs`, reached
  only through an unreachable fallback; an unused `linfa-pls` dependency; the
  infill optimizer constraint tolerance, never set since #261.
- Dead public API: `RunInfo` is stored but never read since #455. There are
  also setters without callers, error variants never constructed, and
  internals leaked through glob re-exports.
- Dead fields in the saved state (`EgorState::prev_*`,
  `SurrogateState::infill_data`, `DoeState::lhs_optim`), and a TREGO option,
  `sigma0`, that has never been read since TREGO was added (#173).
- A few behaviour bugs, fixed separately (see the last section).

The work is split into PRs that can each be reviewed on their own. PRs 1 to 5
and 8 change no result. PRs 6 and 7 break the API and the checkpoint format,
together with a single version bump. The bug fixes come last.

## Status
| PR | Branch | Status |
|---|---|---|
| 1. Dead code and dependencies | `refactor/ego-dead-code` | merged, #608 |
| 2. Duplicated solver step logic | `refactor/ego-solver-dedup` | merged, #609 |
| 3. Solver file layout | `refactor/ego-solver-layout` | merged, #610 |
| 4. Shared helpers | `refactor/ego-shared-helpers` | merged, #611 |
| 5. Configuration checks | `refactor/ego-config-check` | merged, #612 |
| 6. Dead public API, 0.46.0 | `refactor/ego-public-api` | merged, #618 |
| 7. Dead checkpoint fields | `refactor/ego-checkpoint-fields` | merged, #619 |
| 8. `egor.rs` test suite | `refactor/ego-tests` | merged, #620 |
| B1. Fixed WB2 scale | `fix/wb2-fixed-scale` | merged, #613 |
| B2. EI gradient with viability | `fix/ei-gradient-pov` | merged, #614 |
| B3. LogEI gradient, null variance | `fix/logei-gradient-degenerate` | merged, #615 |
| B4. Viability training failure | `fix/viability-training-failure` | merged, #616 |
| B5. Configuration validation | `fix/config-validation` | merged, #617 |

The branches are stacked: each one starts from the previous one. After a PR
is merged, the next branch is rebased onto `master`. Each PR adds its
CHANGELOG entry once its number is known.

## Ground rules
- **No change of results (PRs 1 to 5 and 8).**
  - Record the snapshots with `EGOBOX_UPDATE_SNAPSHOTS=1` on `master` and on
    the branch, on the same machine, and `cmp` the two `.npy` sets.
  - Restore the fixtures with `git checkout` afterwards. Fixtures are recorded
    by CI and are never committed from a local run.
  - About 14 snapshot tests fail on a juno node even on `master`, so compare
    the two recordings rather than relying on pass/fail.
- **Checkpoints.**
  - A checkpoint loads only into a solver with the same `type_name`, module
    path included. `EgorSolver`, `EgorState` and `ValidEgorConfig` therefore
    stay defined where they are; moving `impl` blocks between files is fine.
  - Postcard is positional, so serialized fields change in PR 7 only.
- **Semver.**
  - PRs 1 to 5 and 8 only touch private items or items of private modules
    that are not re-exported.
  - Check with `cargo semver-checks -p egobox-ego --baseline-rev 1.2.0`.
- **Unchanged numerics.** A helper that would reorder floating-point
  operations, or change NaN or edge-case handling, is left out of these PRs.

## PRs

### 1. Dead code, stale docs, dependencies (#608)
- `find_best_result_index`: the fallback that sorts the points by objective
  is removed.
  - It ran only when the argmin of the constraint violation sums fails.
  - That column holds finite sums or `+inf`, never NaN, so the argmin fails
    only on empty data, where the fallback itself panicked.
  - `utils/sort_axis.rs` and `rawpointer` are removed with it.
- Infill optimizer facade:
  - the `cstr_tol` field and its test are removed;
  - `optimizers::Algorithm` is folded into `InfillOptimizer`;
  - the starting point becomes a constructor argument.
- `logspace` and the unused `branin` test function are removed, as are the
  private `discrete` re-export and commented-out code.
  `non_dominated_indices` becomes test only.
- Dependencies:
  - `linfa-pls` is dropped from `egobox-ego`: PLS lives in `egobox-gp`.
    `egobox-moe` also declares it without using it; that is not handled here.
  - `anyhow`, `finitediff` and `linfa-linalg` become dev-dependencies.
- Stale docs and typos are fixed. Utilities that are not re-exported become
  crate-visible.

### 2. One copy of the duplicated solver step logic
- `record_evaluation` and `log_infill_value` are shared by `global_step` and
  `trego_step_with`. This fixes the stale value TREGO logged.
- `LocalSearch` holds the trust region and the infill data of a local step.
  `InfillOptProblem` is built as a struct literal.
- `make_clustered_surrogate`:
  - Theta tunings are built by shared helpers. The conversion to partial
    tunings, `coego::partial_tunings`, is shared with `CooperativeActivity`.
  - When the clustering is regenerated, Partial tunings are still built, and
    Full ones when it is reused: merging the two paths could move results.
  - A missing clustering to reuse is an error instead of a panic.
  - The hyperparameters of the first objective model are logged with several
    objectives too.
- New helpers:
  - `train_spec`, `estimated_best_index` and `point_index`;
  - `SelectionInputs::from_state` and `candidate`;
  - `EgoError::or_interrupted` and `on_training_error`.
- The local infill data no longer clones the whole state.

### 3. Solver file layout by concern
- First commit, code moved only:
  - `training.rs`: surrogate training and the viability model;
  - `noisy.rs`: noisy values estimation;
  - `trego.rs`: the whole local step;
  - `solver_impl.rs` (700 lines) keeps the constructor, ask-and-tell, the
    global step and the bookkeeping.
- Second commit: `optimize_in_group` is split into one function per
  constraint family (surrogate, function, viability, order relations), with
  `coego::coop_point` for the cooperative point.

### 4. Shared helpers in criteria, moo and utils
- New helpers:
  - `as_row`, the one-row view of a point;
  - `pov_and_alpha` for EI;
  - `Normalization::from_finite_rows` and `apply_rows`;
  - `ideal_and_reference_point`;
  - `first_argmin`, shared by the compromise point, the least infeasible point
    and the Thompson sampling selection;
  - one rank order in the portfolio.
- The default number of Thompson sampling candidates moves to
  `criteria/ts.rs`, which no longer depends on `solver`.
- Left out, because the numerics would change:
  - `logei_helper.rs` uses `INV_SQRT_2 = 0.7071067811865475`, one ulp below
    `std::f64::consts::FRAC_1_SQRT_2`.
  - The four "largest magnitude, else 1" scales (`compute_cstr_scales`,
    `thompson::{violation,value}_scales`, `MooCriterion::scaling`,
    `compute_infill_obj_scale`) differ in their NaN handling and thresholds.

### 5. Configuration checks
- `EgorConfig::check()` is split into one check per area, keeping the same
  messages. The MOO settings are checked by `MooConfig::check`.
- Strategies are no longer compared by name:
  - `composition().is_log()` for LogEI;
  - `IterationStrategy::has_local_steps()`, true unless overridden and false
    for the standard EGO strategy. Thompson sampling therefore rejects any
    strategy with local steps, not only TREGO.
- One check of the `fcstr_specs` length, through
  `function_cstr_affine_mapping`.
- The run-time check rejecting local steps with several objectives stays: a
  configuration loaded from a checkpoint does not go through `check()`.
- Configuration-only tests move to `egor_config.rs`, without `#[serial]`.

### 6. Dead public API, egobox-ego 0.46.0 (breaking)
- `RunInfo`: remove it and both `run_info` setters.
  - It has named no output since #455; the run recorder was its last reader.
  - Python stops passing it but keeps its own `RunInfo`, returned in
    `RunStatus`.
  - Fix the Python docs that say it names checkpoint files
    (`python/src/egor.rs`, `python/src/belfegor.rs`, `python/src/types.rs`).
  - Update the ackley, michalewicz and rosenbrock examples.
- Setters without callers: remove `EgorConfig::default_doe`, `no_outdir` and
  `runtime_flags`, `GpConfig::no_kpls`, and
  `RuntimeFlags::use_state_recorder`. Grep each one first.
- `types.rs`:
  - remove `internal_cstr_mapping`;
  - remove `transform_function_constraints`, whose callers switch to
    `transform_constraints_at(c, 0, specs)`;
  - make `untransform_constraints` test only;
  - make the internal items crate-visible, as long as no public signature uses
    them.
- `errors.rs`:
  - remove `LoadBinaryError`, `LinfaError` and `InvalidValue`, dropping
    Python's match arm on `InvalidValue`;
  - replace `NoMorePointToAddError` with private control flow.
- Drop the unused type parameter `C` of `EgorServiceFactory` and
  `EgorServiceApi`. `EgorSolver.phantom` becomes crate-visible.
- `lib.rs`:
  - explicit re-exports instead of globs;
  - re-export `NbClusters`, `Recombination` and `ThetaTuning`, which the
    `GpConfig` setters take;
  - remove `MooStrategy`'s `Default` (ParEGO) if nothing uses it.
- Bump `egobox-ego` to 0.46.0, update the dependency in `python/Cargo.toml`,
  and add a CHANGELOG entry.

### 7. Dead checkpoint fields (breaking, same 0.46.0)
- Delete the fields rather than `#[serde(skip)]` them:
  - postcard is positional, so skipping breaks checkpoints the same way;
  - skipping would only keep dead fields and the code that maintains them.

  The checkpoint format is already broken since #604, so users see a single
  break.
- `EgorState`:
  - remove `prev_param`, `prev_cost`, `prev_best_param` and
    `prev_best_cost`;
  - `counts: HashMap<String, u64>` (only `"cost_count"`) becomes a
    `cost_count: u64` field;
  - remove the accessors without callers;
  - remove `SurrogateState::infill_data` and `DoeState::lhs_optim`.
- `TregoStrategy::sigma0`, never read:
  - in #173, the state started from its own hard-coded 0.1;
  - since #351 the initial radius is `0.5 * 0.2^(1/nx)`.

  Remove it in Rust. In Python, deprecate `TregoConfig.sigma0` instead
  (argument, attribute and `trego` dict key ignored with a
  `DeprecationWarning`), so that nothing breaks.
- In a separate commit, re-record the ego compat fixtures with
  `EGOBOX_UPDATE_COMPAT_FIXTURES=1`.

### 8. `egor.rs` test suite
- Shared test functions:
  - a `#[cfg(test)]` module for `xsinx`, the `g24` family, `sphere`,
    `mixsinx` and `branin_with_nans`;
  - `tests/common` for the integration tests.
- Table-driven tests: the failsafe and objective-error tests, and the G24 and
  xsinx convergence skeletons.
- Test hygiene:
  - a temp-dir helper instead of manual removals;
  - distinct output directories;
  - `AtomicUsize` instead of a temp file to count calls;
  - no `println!` or `dbg!`;
  - `#[serial]` only where needed.
- Remove the `feasibility_first` checkpoint test duplicated in
  `execution_contract.rs`. Make `cstr_pof::test_pofs_grad` assert what it
  computes.

## Bug fixes, one PR each, after the refactorings
These may move snapshots. Take the failing fixtures from the CI artifacts
(`snapshots-linux-default`, `snapshots-windows-default`).
- **B1.** `WB2Criterion(Some(s))` uses 1.0, because `compute_scaling` skips
  `scaling()`. Use the fixed scale, and add WB2 unit tests.
- **B2.** The EI gradient is zero when the probability of viability is at most
  ε while the value is not (alpha = 0). Add a finite-difference test with a
  viability model.
- **B3.** The LogEI gradient for a null variance is `f64::MIN`: return zeros.
- **B4.** Viability GP training panics. Use `exit_on_training_failure`, and
  build the model from `configured_builder` so that it gets cancellation and
  the design space.
- **B5.** Check the upper bound of the `cstr_tol` length in `check()`. Use one
  "no target" value: `f64::MIN` in the configuration, `NEG_INFINITY` in the
  executor.
- **To discuss:** the surrogate constraints of the infill subproblem ignore
  `cstr_tol`, as they did before #261.

## Out of scope
- Grouping the 30 fields of `ValidEgorConfig` into sub-structs: it breaks the
  API, Python and checkpoints.
- Turning `InfillCriterion` into an enum: users can implement the public
  trait.
- Removing the `F: Float` generic of `EgorState`, `OptimResult` and
  `InfillObjData`.
- Cutting the per-iteration deep clones of the state and models. This is
  efficiency work: `executor.rs`, `ego_iteration`, `global_step` retries.
- Unifying the value and gradient computations of EI, LogEI, PoF and the MOO
  criteria: they reorder floating-point operations.

## Verification
- `cargo fmt --all -- --check`
- `conda run -n base cargo clippy --all-targets -- -D warnings`, as the
  workspace includes the pyo3 crate.
- `cargo test --release -p egobox-ego --no-fail-fast`, then
  `cargo test --release -p egobox-ego --doc`.
- The bitwise snapshot comparison with `master` (see Ground rules).
- `cargo test --release -p egobox-ego --test compat`: unchanged until PR 7,
  then passing once the fixtures are re-recorded.
- `cargo semver-checks -p egobox-ego --baseline-rev 1.2.0`: clean for PRs 1
  to 5 and 8.
- Python, for PRs 6 and 7, from `python/` in the conda `base` env:
  - `maturin develop --release`;
  - regenerate the stubs with `stub_gen`;
  - `pytest tests/`;
  - `mypy.stubtest egobox.egobox --allowlist stubtest_allowlist.txt`.
