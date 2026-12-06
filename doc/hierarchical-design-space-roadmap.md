# Hierarchical design spaces in Egor: PR roadmap

## Context
Saves et al. 2026, "Modeling hierarchical spaces: a review and unified
framework for surrogate-based architecture design", Struct Multidisc Optim
69:65 (doi:10.1007/s00158-026-04249-2), describes design spaces where some
variables exist only for some values of other variables, and a GP kernel for
such spaces, implemented in SMT. This roadmap splits the work needed for Egor
to optimize over these spaces into PRs that can each be reviewed and tested on
their own. Egor's current behaviour doesn't change until PR 4.

The optional PRs 13 to 15, on PLS and categorical correlations with a design
space, build on Saves 2026, "Development of Partial Least Squares Regression
for Correlation Matrices: Theory and Applications" (hal-05835102v2), called
the RN-PLS paper below. Its implementation is announced in SMT and in
github.com/Paul-Saves/pls-categorical-formalization. SMT's earlier
categorical KPLS (`HOMO_HSPHERE` with `cat_kernel_comps`) is the heuristic
that paper fixes.

`DesignSpace` and hierarchical sampling go in `egobox-moe`, next to `XType`
(`crates/moe/src/xtypes.rs`) and `MixintSampling`
(`crates/moe/src/mixint/sampling.rs`). `egobox-doe` stays continuous-only and
is not changed.

## Branch and PR workflow
PRs 0 to 10 were developed on the `hierarchical` branch described below,
merged into `master` (#601) and released in 1.2.0. The remaining optional PRs
target `master`.

The work happens on a reference branch, `hierarchical`, as EGMDO does with
`egmdo`:
- `hierarchical` starts from `master`. Each PR in this roadmap targets
  `hierarchical`, is squash-merged into it, and has a title starting with
  `Hierarchical:`.
- PR 0 opens the branch:
  - it adds this roadmap;
  - it adds `hierarchical` to the `pull_request` and `push` branches of
    `.github/workflows/test.yml` and `.github/workflows/pytest.yml`, so that
    PRs to the branch run the tests (`egmdo` has the same change).

  Snapshot fixtures for new tests are then recorded by CI on these PRs too.
- `hierarchical` is rebased onto `master` from time to time and force-pushed
  with `--force-with-lease`, as `egmdo` is. Open PRs are rebased onto it
  afterwards.
- `hierarchical` is merged into `master` when the feature is ready. PR 4 is
  the first point where Egor can use a design space.

## Terms (from the paper)
- At a given point, a variable is either *included* or *excluded*, depending
  on the values of other variables. The word "active" is avoided because it
  already refers to CoEGO's `activity_strategy`.
- Roles (Def. 3) are flags that can be combined:
  - *meta*: decrees other variables;
  - *decreed*: included only for some values of its meta variables;
  - *partially decreed*: always included, but the values it can take depend on
    other variables;
  - *neutral*: none of the above.

  For example, `P_input` (Fig. 6) is both meta and partially decreed, and
  `c_i` (Fig. 8) is partially decreed by `w_s` and decreed by `w_c`.
- Each variable has a type (`XType`: Float, Int, Ord or Enum) and a role, and
  the two are independent: `DesignSpace` holds the `xtypes` and the role
  graph.
- The role graph (Def. 1) contains:
  - decree arcs;
  - bound-limiting arcs (partial decrees);
  - intermediate AND/OR nodes (Fig. 7);
  - incompatibility edges between values;
  - order edges between variables.

## Overall approach
The optimizer keeps working in a fixed-size space that contains every
variable, using today's `xtypes` relaxation. The hierarchy enters at three
places:

1. **Correction**: `x -> (x_corrected, included)`, which extends the
   mixed-integer cast (`cast_to_discrete_values`,
   `crates/moe/src/mixint/space.rs`). It goes through the variables in
   topological order:
   - an excluded variable is set to a fixed default value;
   - an included variable is cast to the nearest value its parents allow:
     the nearest allowed value for Int and Ord, and for Enum, the allowed
     level with the largest relaxed one-hot component.

   Casting and correcting in a single pass avoids rounding twice. For example,
   a relaxed 6.4 with allowed values {4, 8, 12} goes to 8, whereas rounding
   first gives 6, halfway between 4 and 8. Users call the correction in
   folded space; Egor calls it in its unfolded space, where the relaxed values
   are still available. Egor already casts discrete values in a few central
   places, so the correction goes there (PR 4).
2. **Surrogate**, in two stages:
   - *Imputation*: the current mixint GP, trained on corrected points. The
     mixed-integer kernel has no value for "excluded":
     - an excluded Enum imputed with its first level looks identical to that
       level;
     - a Float imputed with its lower bound looks like an included one at
       that bound.

     The paper argues (end of §3.2) that imputation cannot represent
     incompatibilities, so this stage only serves as a baseline.
   - *Algebraic kernel* (Eqs. 6–8), computed through an input embedding.
     App. C shows that the algebraic distance equals the Euclidean distance
     between embedded points:
     - an included variable maps to `[(1-u²)/(1+u²), 2u/(1+u²)]`, where `u`
       is its value scaled to [0, 1] by its bounds;
     - an excluded variable maps to `[0, 0]`.

     With one θ per variable, a squared exponential (SE) kernel applied to
     the embedding is then a hierarchical kernel built on the distances of
     Eq. 6. The variable's type sets the distance between included values,
     and the embedding adds an "excluded" value at distance 1 from all of
     them.
3. **Infill**:
   - start points come from the hierarchical sampler, and the criterion is
     evaluated at corrected points;
   - then (PR 5), each local search stays within one configuration of the
     meta variables, reusing CoEGO's mechanism for optimizing only some of the
     components.

## PRs

### 1. `DesignSpace` model (new `crates/moe/src/hierarchy.rs`, no behaviour change)
- Variables are named, preferably, with `DesignSpace::named(&[(name, xtype)])`.
  Otherwise `DesignSpace::new(xtypes)` names the variables `x0`, `x1`, ...
  after their index, so every variable has a name. Names appear in error
  messages next to the index, e.g. `variable 3 (r_11)`, or alone for a
  default name, e.g. `variable x3`.
- `decreed_var(decreed, meta, values)` is SMT's `declare_decreed_var`, renamed
  for brevity: `decreed` is included when `meta` takes one of `values`.
  - It takes each variable as a name or an index (`Var`, from `&str` or
    `usize`). There is one method, not separate named and indexed versions.
  - `decreed_var_when(decreed, condition)` takes an AND/OR condition, whose
    leaves `ds.is_in(name, values)` builds by name.
  - Conditions store indices, so names are labels only.
- A condition type that combines value sets of discrete parents with AND/OR,
  for intermediate nodes. Thresholds on continuous parents come in PR 9.
- No graph crate. The role graph is stored as the domain model: `xtypes`, one
  condition per decreed variable (a small `In` / `And` / `Or` tree, whose
  inner nodes are the intermediate nodes), and the value constraints. A
  variable's parents are the variables named in its condition and in value
  constraints oriented towards it.
- Roles derived from the arcs, as flags. Check that the graph is acyclic and
  compute a topological order (Kahn's algorithm, which detects cycles too).
- `correct_get_included(x)` goes through the variables in topological order.
  For each variable, it decides from the already-corrected parents whether
  the variable is included. An excluded variable gets a fixed default (lower
  bound or first level); an included one is cast as `cast_to_discrete_values`
  does.
- Two entry points: folded space for users, and Egor's unfolded space, where
  the relaxed values are kept until each variable is cast.
- Serde support, names included, so that adding them later doesn't change
  the postcard format of saved surrogates (PR 7).
- Tests:
  - motors and propellers (Fig. 1);
  - an AND/OR condition, as in Fig. 7 but without the continuous threshold.

### 2. Value constraints and partially decreed discrete variables
- `forbid(var1, vals1, var2, vals2)` (SMT's `add_value_constraint`) forbids a
  combination of values when both variables are included, and records it as
  a `ValueConstraint`. The variable that
  comes later in the topological order of the decrees (variable index breaks
  ties) is partially decreed by the other, whichever argument it is, and
  correction changes it. Constraint arcs then all go forward in that order,
  so they cannot create a cycle. An example is DRAGON's motor count, whose
  allowed values depend on the core count (§4.2). Like `decreed_var`, it
  takes variables by name or by index.
- Roles: `Role::PARTIALLY_DECREED` for the restricted variable, `Role::META`
  for the one restricting it (Def. 3).
- Order relations and bounds between discrete variables are finite sets of
  forbidden pairs, so they are value constraints too, e.g. `l ∈ [m+1, 4]`
  when `l` and `m` are integers.
- Correction casts each variable, in topological order, to the nearest value
  allowed by the variables before it, with the tie-breaks of the
  mixed-integer cast; Int values are also clamped to their bounds. If a
  variable has no allowed value left, it backtracks with a depth-first
  search, trying the nearest allowed values first.
- Values that no condition or constraint mentions all have the same effect on
  the other variables: the search only tries the nearest one, and the count
  groups them, so large Int ranges stay cheap.
- Count configurations (`n_valid`, `n_declared`). A declaration that leaves
  no valid configuration fails and leaves the space unchanged.
- Tests:
  - the MLP of Table 1 with the constraints of Fig. 14 (no 3 layers with Adam,
    no 40 or 45 units with ASGD) gives `n_valid = 207` and
    `n_declared = 2250`, as in Table 6;
  - DRAGON's motor counts: 17 architectures (Table 3). Table 3 lists 4
    cores for architectures 15 to 17, but Table 4 gives cores in {2, 4, 6},
    and motors in multiples of 4, 8 or 12 give the 17.

### 3. Hierarchical sampling
- `HierarchicalSampling`, a decorator around an `egobox_doe::SamplingMethod`
  that implements `SamplingMethod<f64>`, like `MixintSampling`.
- Spread the points over the valid configurations as evenly as possible:
  each configuration gets the same number of points, give or take one, with
  the extra points (or, with fewer points than configurations, the
  configurations) drawn at random. This is one point per configuration then
  a subsample (§4.4).
- Enumerate only the discrete variables that shape the configuration: the
  ones a condition or value constraint mentions. Other variables, continuous
  ones and discrete ones such as the MLP's activation function, are drawn by
  the inner method as `MixintSampling` does, so an LHS keeps covering them
  evenly; then each point is corrected. The counts are multiplied by their
  number of values (MLP: 69 configurations × 3 activation functions = 207).
- Above `max_configurations` (10 000 by default), sample the whole space and
  correct the points.
- `fix(var, value)` restricts sampling to the configurations where a
  variable is included with that value, e.g. one configuration of the meta
  variables, which PR 5 needs. The correction search takes these pins too,
  so the fallback respects them.
- Log `n_valid` / `n_declared`.

### 4. Egor integration with correction only (imputation baseline)
- `min_within_design_space(&design_space)` next to `min_within_mixint_space`
  (`crates/ego/src/egor.rs`, `crates/ego/src/solver/egor_service.rs`). The
  design space goes into the configuration (crate-private
  `EgorConfig::design_space`, which also sets `xtypes`), and `egobox-ego`
  re-exports `DesignSpace`.
- The configuration's `design_space` is not serialized: hot start
  checkpoints are binary (postcard), so a new field would stop older
  checkpoints from loading (`tests/compat.rs`). It is restored from the
  running configuration when resuming (`executor.rs`).
- Correction goes through two configuration helpers, `projected` (internal
  space) and `to_user_space` (folded), where Egor casts discrete values today:
  - `projected` (`solver_computations.rs`), which is used for infill
    candidates and duplicate checks (`solver_impl.rs`), Thompson candidates
    and portfolio members (`point_selection.rs`), and TREGO points
    (`trego.rs`);
  - the `to_discrete_space` calls for evaluations and function constraints
    (`fcstr_input` in `solver_computations.rs`), ask-and-tell suggestions
    (`egor_service.rs`) and results (`egor.rs`).

  Their `config.discrete()` guard must also pass when a design space is set.
- Correction also applies to:
  - the initial DoE, drawn with the PR 3 sampler;
  - a DoE given by the user (`EgorConfig::doe`, with or without outputs) and
    data given to the ask-and-tell service; warm-start and hot-start data
    were corrected when first used;
  - the infill criterion, the constraint models and the viability model,
    evaluated at the corrected point (`correct_point` in the closures of
    `solver_infill_optim.rs`).

  Gradients along excluded variables are set to zero, as Enum one-hot
  columns already are for function constraints (`unfold_fcstr_gradient`).
- Thompson sampling global candidates come from the PR 3 sampler
  (`candidate_set`, `thompson.rs`), so that they cover the configurations.
- Multistart points (midpoints and LHS fill of `MiddlePickerMultiStarter`,
  TREGO's `LocalLhsMultiStarter`) are corrected rather than resampled: a
  midpoint between two configurations mixes them, and TREGO samples a local
  box that the PR 3 sampler doesn't cover. PR 5 samples starts within each
  configuration.
- Duplicate checks (`usable_data` in `crates/ego/src/utils/misc.rs`,
  `distinct_indices` in `crates/ego/src/utils/portfolio.rs`) compare
  `projected` points. Two points that differ only in excluded variables
  therefore count as the same point, with no further change.
- `OptimResult` has public fields and no `#[non_exhaustive]`, so adding a
  field would be a breaking change. Instead, users call
  `DesignSpace::correct_get_included(&x_opt)` to get the inclusion mask.
- `check()` rejects CoEGO (`activity_strategy`) when a design space is set,
  until the optional PR 11.
- Tests (`crates/ego/tests/hierarchical.rs`), each objective counting the
  invalid points it is given (none expected):
  - hierarchical Goldstein (Pelamatti), as defined by SMT's
    `HierarchicalGoldstein`. Its global minimum is 8.94; with seeds 0 to 5,
    the best DoE value is 28 to 31 and 25 iterations reach 9.2 to 19.7
    (this imputation baseline is the reference for PRs 5 and 7);
  - an MLP-like loss on the MLP design space with its value constraints,
    whose optimum (Adam, 2 layers of 45 units) is found;
  - a given DoE corrected, CoEGO rejected, ask-and-tell suggestions valid,
    and hot start resuming with the design space.

  No snapshot fixtures: assertions are on validity and progress.
  Zaefferer–Horn is left for PR 5's comparisons.

### 5. Infill within each configuration (reusing CoEGO's activity)
- CoEGO's infill loop already optimizes only some of the components and keeps
  the others fixed at the values of a reference point
  (`optimize_infill_criterion` in `solver_infill_optim.rs`):
  - full points are rebuilt with `coego::set_active_x`;
  - gradients are restricted with `coego::get_active_grad`;
  - bounds and start points come from the multistarter, for the active
    components only.

  This applies to the criterion, the constraint models and the function
  constraints alike. Here a group is one configuration of the meta variables:
  - its active components are the unfolded columns of the included variables
    that are not meta;
  - the meta values and the defaults of the excluded variables stay fixed.

  Fixed variables aren't optimizer variables, so no bounds of zero width are
  needed. The padded activity matrix (index `nx` as padding, `coego::strip`)
  already supports groups of different sizes.
- Differences from CoEGO:
  - Anchor: each group has its own anchor point (its configuration), whereas
    CoEGO uses `infill_data.xbest` for every group.
  - Results: CoEGO chains its groups, each one starting from the previous
    optimum, and returns the last one. Configurations are alternatives
    instead: each group is a separate local search, and the best criterion
    value wins.
  - Training: in CoEGO, the activity also restricts θ tuning
    (`ThetaTuning::Partial`, `adjust_theta_tuning` in `solver_impl.rs`). Here
    the groups only reach the infill optimizer, and all θ are trained.
  - Starts: each group has its own multistarter, so its start points are
    sampled within the configuration: the anchor first, then points of
    `HierarchicalSampling` with the included meta variables fixed (PR 3),
    `ConfigurationMultiStarter` in `multistart.rs`.
  - Bounds: the whole range of each active variable. Narrowing them by
    partial decrees (e.g. at most 35 units with ASGD) is deferred: the
    correction already maps values to allowed ones, and forbidden values can
    sit inside the range (DRAGON's motors), where narrowing doesn't help.
- As built: the body of the loop over the groups is `optimize_in_group`
  (`solver_infill_optim.rs`), used by the CoEGO chain
  (`optimize_infill_criterion`, unchanged behaviour) and by the best-of
  search (`optimize_infill_criterion_in_configurations`). The searches are
  `ConfigurationSearch { active, anchor, multistarter }`, built by
  `configuration_searches` (`solver/configurations.rs`) from
  `DesignSpace::meta_configurations` (`egobox-moe`). A configuration with no
  active column is evaluated at its anchor.
- Anchor: the best evaluated point of the configuration
  (`observed_best_index` on its rows, so with several objectives too), or a
  point sampled in it when it has none. Function constraint repair uses the
  winning group's anchor as feasible reference.
- There is one group per valid meta configuration, 5 for the MLP (ASGD with
  1 to 3 layers, Adam with 1 or 2). Above 10, each iteration searches the
  configurations of the 5 best evaluated points plus random ones, 10 in
  all. Above 1000 configurations, the infill criterion is optimized over the
  whole space as in PR 4. Without design space, no random number is drawn,
  so other runs are unchanged.
- TREGO's local step searches within the configuration of the current best
  point (`trego.rs`, a single group with TREGO's local multistarter).
- Results on hierarchical Goldstein (global minimum 8.94), seeds 0 to 5:

  | Iterations | PR 4 | PR 5 |
  |---|---|---|
  | 25 | 9.2 to 19.7, mean 13.96 | 8.94 to 19.75, mean 11.94 |
  | 50 | 8.94 to 16.6, mean 11.81, minimum reached by 2 seeds | 8.94 to 13.0, mean 9.82, minimum reached by 4 seeds |

  On the MLP-like problem, all seeds end at the optimum (loss 0.0000; 0.007
  with PR 4 on seed 0). The per-configuration reference and Zaefferer–Horn
  are still to compare with.

### 6. `egobox-gp`: tied thetas and normalization opt-out (independent, can start any time)
- Allow a fixed 0/1 grouping matrix to be used as `w_star` instead of
  `pls_rotation`. SE computes `Σ_j d_j² Σ_l (θ_l w_jl)²`
  (`crates/gp/src/correlation_models.rs`), so the matrix ties the θ of each
  group together.
- No new flag in the model: `kpls_dim()` inferred PLS from
  `w_star.ncols() < nx` (`crates/gp/src/algorithm.rs`), which a grouping
  would also satisfy, and the surrogate's `Display` would print `_PLS(h)`
  (`crates/moe/src/surrogates.rs`). It now also requires the saved training
  parameters to ask for PLS (`params.kpls_dim`), which keeps today's answer
  for every existing model and gives `None` with groups.
- Allow some columns to skip per-column scaling (`NormalizedData`,
  `crates/gp/src/utils.rs`). Scaling the two embedding columns of a variable
  separately breaks the distance equality of App. C; centering doesn't.
- The sparse GP recomputes `pls_rotation`
  (`crates/gp/src/sparse_algorithm.rs`), so it is not covered.
- As built: `GpParams::theta_groups(Some(groups))` (`groups[j]` the group of
  column `j`, numbered from 0 with no gap, exclusive with `kpls_dim`, one θ
  initial value per group) and `GpParams::unscaled_columns(&columns)`
  (`NormalizedData::new_with_unscaled`). Both are training options marked
  `#[serde(skip)]`, as `cancellation` is: their effects are saved in the
  model's `w_star` and normalization. Saved GP models and hot start
  checkpoints keep their binary format (`tests/compat.rs` passes), so this
  PR doesn't force PR 12's checkpoint break.
- Tests: an identity grouping gives the same GP as today; grouped θ give
  the model with equal fixed θ values; an unscaled column with θ `t` gives
  the scaled one with θ `t × std`; invalid options; save and load.

### 7. Hierarchical surrogate: the algebraic kernel
- A new surrogate type next to `MixintGpMixture`, holding a `GpMixture` and
  the `DesignSpace`, with its own `#[typetag::serde]` name. Adding a field to
  `MixintGpMixture` instead would prevent loading existing `.bin` models:
  postcard (`crates/moe/src/persistence.rs`) doesn't store field names, and
  `#[serde(default)]` only helps with JSON.
- Embedding of decreed variables, done where `cast_to_model_space` and
  `to_input_gradients` are today (`crates/moe/src/mixint/surrogate.rs`):
  - Float, Int and Ord: the circle point when included, `[0, 0]` when
    excluded, with `u` scaled by the bounds rather than by data statistics;
  - Enum: one-hot when included, all zeros when excluded. An included level
    is at distance 1 from the excluded value and at √2 from another level,
    which satisfies Eq. 6's condition δ ≥ max/2;
  - neutral and meta variables are handled as they are today.
- One θ per variable through the PR 6 grouping, as in HIER (Table 8). With a
  design space, all one-hot columns of an Enum share one θ; without one,
  Enum variables keep one θ per level.
- Gradients:
  - included variables get the derivative of the circle map;
  - excluded variables get zero;
  - meta variables keep their own gradient, since the inclusion mask is
    piecewise constant.
- Kernel form: SE on the embedding gives `exp(-½ Σ θ_i² d_i²)`, while Eq. 10
  writes `exp(-d)`. Check which form SMT computes (its default correlation is
  `squar_exp`) and test against that.
- Abs-exp and Matérn apply θ column by column. On the two embedding columns,
  the distance between an included and an excluded value then depends on the
  included value, which breaks Eq. 6. Only SE qualifies, until those kernels
  get a per-variable Euclidean norm (done after 1.2.0, see PR 16).
- Egor uses this surrogate when a design space is set and the GP options
  allow it: SE (any correlation model since PR 16), one cluster
  (`NbClusters::Fixed { nb: 1 }`), `GpType::FullGp` and no `kpls_dim` (KPLS
  over the variables since PR 13).
  - Otherwise it keeps PR 4's imputation surrogate (`MixintGpMixture` on
    corrected points). It logs the option that prevents the algebraic
    kernel, as `check()` already logs CoEGO with KPLS.
  - Every configuration that works since PR 4 keeps working. PR 13 lifts
    the `kpls_dim` case.
- Thompson sampling (`sample()`) goes through the same embedding. `gpx` can
  save, load and predict with it.
- Tests:
  - the kernel matches a direct implementation of Eqs. 6–8, with the
    factor 2 of App. C (Case 3) and SMT:
    `d = 2|u−u'| / √((1+u²)(1+u'²))`. Eq. 8 as printed omits it;
  - the correlation matrix stays positive definite when points have
    different included variables;
  - optionally, reference values from SMT;
  - a comparison with the PR 4 baseline on the PR 4 problems.
- As built:
  - **Surrogate.** `HierarchicalGpMixture`, with `HierarchicalGpMixtureParams`
    (`crates/moe/src/hierarchy/surrogate.rs`), takes points in folded or
    relaxed space. The embedding lives in `hierarchy/embedding.rs`:
    - variables with role `DECREED` and type Float, Int or Ord become
      circles;
    - Enum variables stay one-hot, set to zeros when excluded;
    - the others keep their column.
  - **θ.** One θ per variable: neutral and meta Enum variables also get a
    single θ. Circle and one-hot columns are not scaled. Initial θ given per
    column of the relaxed space, as Egor gives them, are reduced to the value
    of each variable's first column.
  - **Recombination.** Hard, since there is a single cluster. With smooth
    recombination, gradients go through the Gaussian mixture density. With
    fewer training points than embedding columns, that density underflows
    away from the training points and the gradients become NaN. This also
    happens on master for `GpMixture` with one cluster (see Out of scope).
  - **Kernel form.** SMT's `squar_exp` on the algebraic distance,
    `exp(−θ' d²)`, is egobox's SE `exp(−½ θ² d²)` with `θ' = θ²/2`. The test
    compares predictions with a kriging predictor written directly from
    Eqs. 6–8.
  - **Egor.**
    - `SurrogateBuilder::set_design_space` has a no-op default.
      `MixintGpMixtureParams::design_space` is `#[serde(skip)]`; with it,
      the builder's `train` gives a `HierarchicalGpMixture` when
      `algebraic_kernel_unsupported_option` returns `None`, otherwise a
      `MixintGpMixture`.
    - Egor's configured builder sets the design space, and `check()` warns
      when the options force the fallback.
    - The viability surrogate (absolute exponential) keeps imputation.
    - Only for design spaces with decreed variables
      (`DesignSpace::has_decreed`), added after PR 8. Without them every
      variable is always included, value constraints only restricting values,
      so the mixed-integer surrogate is kept, as with plain `xtypes`. The same
      applies to Python's `Gpx`.
  - **Persistence.** The new type has its own `typetag` name, and
    `load_models` tries it after the existing types. The new
    `GpMixtureValidParams` fields (`theta_groups`, `unscaled_columns`) are
    `#[serde(skip)]`, so the formats of existing models and checkpoints don't
    change. `gpx` loads the new model through `load_models`.
  - **Results** against the imputation surrogate, same build, imputation
    forced by a temporary switch.
    - Optimization, 20 seeds:
      - Goldstein, `n_doe` 22, 25 iterations: equal (mean 11.14 → 11.49,
        median 9.06 → 9.25, 10 → 9 seeds at the minimum);
      - Goldstein, 50 iterations: mean 10.15 → 9.30, 12 → 19 seeds at the
        minimum (8.94);
      - MLP, `n_doe` 30, 15 iterations: below 0.01 for 18 → 19 seeds, mean
        0.0075 → 0.0018;
      - same run time.
    - Prediction error on 500 held-out points (RMSE over the test standard
      deviation), 20 seeds, same training points for both:
      - Goldstein, 20/40/80 points: 0.77/0.59/0.42 → 0.78/0.57/0.41,
        better for 12 to 14 seeds of 20;
      - MLP: 0.77/0.41/0.10 → 0.77/0.19/0.08, better for 19 seeds of 20 at
        40 points;
      - motors, 10/20/40 points: 0.37/0.17/0.009 → 0.37/0.29/0.11, worse for
        every seed at 40 points.
    - One θ per level for the Enum variables that can't be excluded (tried,
      not kept): no better than one θ per variable on Goldstein and MLP.
    - Six seeds were too few: they showed no difference at 50 iterations on
      Goldstein.
  - **Tests.**
    - The kernel against a direct kriging implementation.
    - Interpolation over points of both configurations (positive definite
      correlation matrix), and invariance to the values of excluded
      variables.
    - Gradients against finite differences, and finite away from the
      training points.
    - Folded space, update, save and load (`load_models` included).
    - Unsupported options, and the builder's fallback.
    - In Egor, which surrogate is trained (`test_surrogate_kind`).

### 8. Python bindings and docs
- `egx.DesignSpace(xspecs, names=None)` with `decreed_var` and `forbid`,
  taking variables as `int | str`, and a
  `design_space` argument for `Egor` and `Gpx`. `names=None` gives the
  default names `x0`, `x1`, ...
- Regenerated `.pyi` stubs, updated skills in `python/skills/`, and an MLP
  notebook.
- As built (`Egor` and `Gpx` stay backward compatible):
  - **API.** The design space is given in place of `xspecs`, not as a
    separate argument, so there is a single source for the variable types:
    `Egor(ds)`, `Belfegor(ds)`, `Gpx.builder(ds)`, `egx.lhs(ds, n)`,
    `egx.sampling(ds, n)`. Existing signatures and behaviour without a design
    space don't change; the stubs only widen the `xspecs` type.
  - **`egx.DesignSpace`** (`python/src/design_space.rs`):
    - `decreed_var` and `forbid` return the design space, for chaining, and
      raise `ValueError`;
    - `names` and `nx` getters, `n_valid()` and `n_declared()`;
    - `correct(x)` returns the corrected points and the inclusion mask;
    - a readable `repr` lists the variables, their inclusion conditions and
      the value constraints.
  - **Egor.** `min_within_design_space` instead of `min_within_mixint_space`,
    with a design space; `Belfegor` builds through `Egor::build`.
  - **Gpx.**
    - With a design space, `fit` trains a `HierarchicalGpMixture` in folded
      space. It raises `ValueError` when the GP options don't allow the
      algebraic kernel: an explicit modelling API, unlike Egor's logged
      fallback.
    - `Gpx` wraps either model kind. `repr`, `save`, `load` and `update`
      work with both, and a mixed-integer model is unchanged.
  - **Sampling.** `HierarchicalSampling` around the selected method, folded
    output, seeded.
  - **Docs.**
    - Python README section, and a "Hierarchical design spaces" section in
      the `egobox` skill.
    - `notebooks/Egor_Hierarchical_Tutorial.ipynb` on the MLP problem,
      executed. Egor reaches the optimum. With 40 training points, the
      hierarchical Gpx error on 500 test points (RMSE over the test
      standard deviation) is 0.125, against 0.307 with imputation.
  - **Tests.** `python/tests/test_design_space.py`, 15 tests.

### 9. Continuous dependencies
Split in two PRs, decided when starting it. Each brings its own Python
methods, stubs, skill section and tests (PR 8 came first).

#### 9a. Order relations
- `DesignSpace::at_least(var, other, offset)`: `x[other] + offset <= x[var]`
  when both are included, e.g. `p_min <= p_input <= p_max` (Fig. 6) or the
  wing length `l >= m + 1` (Fig. 4). The name and argument order follow
  `decreed_var(decreed, meta, values)`: the adjusted variable first.
- As built:
  - **Types.** `var` is Float; `other` is Float, Int or Ord. Discrete
    counting and enumeration don't change. Bounds between discrete variables
    are declared with `forbid`.
  - **Order.** Relations are edges `other -> var` of the topological order,
    together with the decrees; a cycle is rejected. `var` comes after
    `other`, so it is only bounded from below by variables already
    corrected.
  - **Declaration check.** `ub(other) + offset <= ub(var)`. The allowed
    interval is then never empty, and the correction never backtracks over
    continuous values.
  - **Roles.** `var` is partially decreed. `other` doesn't become META (META
    stays the discrete variables shaping configurations), so Egor's
    configuration searches keep optimizing it.
  - **Correction and sampling.** The correction raises `var` to its lower
    bound; the sampling rescales it from its bounds into
    `[lower bound, ub]`, so a Latin hypercube keeps covering the interval.
  - **Infill.** Within a configuration search, where no meta column is
    optimized, each relation between included variables with an active
    column is a linear constraint `x[other] + offset - x[var] <= 0` with an
    exact gradient (`relation_constraints`, `solver/configurations.rs`). It
    has a scale of 1, padded after the other constraint scales. With
    L-BFGS-B, or when meta columns are optimized, the correction alone
    applies.
  - **Serialization.** `OrderRelation` is serialized in the design space
    (`#[serde(default)]` in JSON). Binary models with a design space saved
    since PR 7 (not released) can no longer be loaded.
  - **Python.** `DesignSpace.at_least(var, other, offset=0.0)`, and `repr`
    lines such as `p_input >= p_min + 0`.

#### 9b. Decree thresholds on continuous parents
- Interval conditions `Condition::InRange { var, lower, upper }` (half-open
  `[lower, upper)`, bounds optional), combined with And/Or, e.g. Fig. 7's
  "reserve too small". Python: `decreed_var_in_range(decreed, meta,
  lower=None, upper=None)`.
- Enumeration splits a continuous parent at its thresholds: a configuration
  includes an interval index for it. Sampling draws the parent within the
  configuration's interval.
- In PR 5's configuration searches, a continuous meta variable stays active,
  with bounds restricted to the interval of its configuration.
- As built:
  - **API.** `DesignSpace::decreed_var_in_range(decreed, meta, range)` with
    a half-open `range` (`a..b`, `a..`, `..b`, `..`), and
    `Condition::in_range` / `DesignSpace::in_range` to combine it with
    And/Or. Thresholds are finite and strictly within the bounds of a Float
    `meta`, with `lower < upper`. Discrete variables keep `is_in`.
  - **Intervals.** The thresholds of all the conditions on a Float split its
    bounds into intervals (`DesignSpace::intervals`), stored as its
    `mentioned` values. The variable is META. Enumeration and count go
    through the interval starts: `n_valid` and `n_declared` count one value
    per interval, and a configuration point holds the interval start.
  - **Correction.** The value is kept; when a value constraint further down
    leaves no value, the search backtracks to the nearest point of the other
    intervals (just below the end of an interval below).
  - **Sampling.** A continuous meta column is rescaled from its bounds into
    the interval of the point's configuration. `HierarchicalSampling::fix`
    on a continuous meta variable restricts it to the interval holding the
    value, where it is still sampled.
  - **Egor.** Configuration keys use interval indices. Continuous meta
    columns stay active, with bounds restricted to the configuration's
    interval (closed: just below an open end), in the configuration
    searches and in TREGO's local step. Order-relation constraints are only
    dropped when a discrete meta column is active.
  - **Restriction.** A variable cannot both decree others and be bounded by
    `at_least` (checked whichever comes first, and on loading): its
    intervals could be empty depending on another continuous value, which
    enumeration cannot know. Bounding another variable is fine.
  - **Serialization.** A new `Condition` variant: JSON and binary files
    without it still load.
  - **Python.** `DesignSpace.decreed_var_in_range(decreed, meta, lower=None,
    upper=None)`, and `repr` conditions such as `reserve < 200` or
    `0.2 <= x0 < 0.6`.

### 10. (optional) Interop and visualisation
- A pure-Python adapter from SMT's `DesignSpace` / adsg-core.
- DOT export of the role graph, with variable names as labels.
- As built:
  - **DOT.** `DesignSpace::to_dot()` (`hierarchy/dot.rs`), Python
    `DesignSpace.to_dot()`. Variables are boxes filled by role (white
    neutral, light blue meta, light yellow decreed, pale green both), with a
    double border when partially decreed. Decrees are arcs labelled with
    values or intervals, And/Or are intermediate `and`/`or` nodes (Fig. 7),
    value constraints dashed lines, order relations dotted arcs. Graphviz
    isn't a dependency.
  - **Import.** `egx.from_smt(ds)` (`python/egobox/smt_interop.py`), pure
    Python, reading the given object only (SMT isn't a dependency):
    - core `smt.design_space.DesignSpace`: `design_variables` and the
      private `_meta_vars`;
    - `smt_design_space_ext` (`ConfigSpaceDesignSpaceImpl`,
      `AdsgDesignSpaceImpl`): ConfigSpace `EqualsCondition`/`InCondition`
      (and their `AndConjunction`) as decrees, `ForbiddenAndConjunction` of
      two clauses as `forbid`, `ForbiddenLessThanRelation` (SMT's float
      `"<"` constraint) as `at_least`; other constructs raise;
    - an adsg-core graph, converted by `smt_design_space_ext` first, the
      variables named after its design variables.
  - **Encoding.** Categorical → ENUM (category index, as SMT); ordinal → ORD
    with its values when they are all numeric, indices otherwise, so points
    hold the value where SMT holds the index. Excluded variables go to their
    lower bound (SMT: middle of a FLOAT's bounds).
  - **Tests** with the real packages, skipped when they aren't installed
    (not dev dependencies, so skipped in CI); inclusion masks compared with
    SMT's `correct_get_acting`.

### 11. (optional) CoEGO within configurations
Worth doing only for hierarchical problems with enough continuous variables
per configuration for CoEGO to pay off.
- Two levels of groups in `optimize_infill_criterion`
  (`solver_infill_optim.rs`), building on PR 5's `(active, anchor, bounds)`
  groups: configurations are searched as alternatives (best of), and each
  one chains CoEGO groups, as CoEGO does today.
- CoEGO groups are drawn for each configuration among its active variables
  (included, not meta), with a group size relative to their number, so that
  no group consists mostly of fixed variables.
- Each chain starts from the best point within its configuration, not from
  the global `xbest`.
- θ tuning: `ThetaTuning::Partial` (`adjust_theta_tuning`,
  `solver_impl.rs`) indexes θ by unfolded column.
  - With PR 4's imputation surrogate it works as is.
  - With PR 7's surrogate (one θ per variable, two embedding columns per
    Float, Int or Ord variable), the activity is translated from columns to
    variables first.
- Cost is about (configurations searched) × (groups per configuration)
  local searches per iteration. PR 5's subset of configurations is then
  required, and the number of groups per configuration may have to shrink.
- Remove the `check()` rejection of `activity_strategy` with a design space
  (PR 4).
- Tests: compare with PR 5 alone on a high-dimensional hierarchical problem,
  e.g. a MOPTA-like problem with a few architecture choices added.

### 12. (optional, breaking) One design space in the configuration
Since PR 4, `ValidEgorConfig` holds both `xtypes` (always set, serialized in
hot start checkpoints) and `design_space` (optional, `#[serde(skip)]`,
restored from the running configuration when resuming). This PR keeps a
single field.
- `ValidEgorConfig` holds `design_space: DesignSpace`, always set, instead
  of `xtypes: Vec<XType>` plus `design_space: Option<DesignSpace>`:
  `DesignSpace::new(xtypes)` for continuous and mixed-integer problems.
  `xtypes` is read through `design_space.xtypes()`.
- `DesignSpace::has_hierarchy()` (some condition or value constraint).
  Without hierarchy, `projected` and `to_user_space` keep today's vectorized
  cast, so mixed-integer results don't change (no per-point search, no Int
  clamping); `discrete()` is `has_hierarchy() || discrete(xtypes)`.
- The design space is serialized in the configuration: drop
  `#[serde(skip)]` and its restoration on resume (`executor.rs`).
- Breaking: hot start checkpoints of earlier versions can no longer be
  resumed. Re-record the `tests/compat.rs` fixtures in a separate commit,
  reviewed on its own, and say so in the release notes. Best shipped with a
  version that breaks something else anyway.
- Public API unchanged: `EgorConfig::xtypes(..)` sets
  `DesignSpace::new(xtypes)`; `min_within`, `min_within_mixint_space` and
  `min_within_design_space` stay. `ValidEgorConfig` fields are
  crate-private, so semver-checks sees no change.
- Call sites to update (about 10 in `crates/ego/src`): the
  `egor_config.rs` helpers, `solver_impl.rs` (`as_continuous_limits`),
  `egor_solver.rs` (`MixintSampling`), `point_selection.rs` (`fd_steps`),
  `solver_computations.rs` (`unfold_fcstr_gradient`), `egor_service.rs`.
  The Python bindings go through the builders.
- No impact on the `egmdo` branch, which only uses the public builders
  (`min_within`) and doesn't touch `crates/ego`.
- Best after PR 7, whose surrogate can then take the design space from the
  configuration.
- Tests: the existing suites unchanged (mixed-integer snapshots identical),
  plus a hot start resume test on a hierarchical problem without the
  restoration code.
- PR 16 already breaks binary GP models and checkpoints after 1.2.0: shipping
  this PR in the same release avoids a second break.

### 13. (optional) KPLS with a design space: PLS over variables
The paper leaves KPLS with a hierarchy as future work. Plain KPLS gives
column `j` the weight `Σ_l (θ_l w_jl)²`. The embedding columns of one variable
then no longer share a length scale, and the distance between an included
and an excluded value depends on the included value, which breaks Eq. 6.

Since PR 16, a grouped GP applies its correlation model to the group
distances (n_groups columns) with `w_star` as weights (n_groups × h), and
saves its groups; the x-gradients, the likelihood gradient and `kpls_dim()`
(`Some(h)` when `h < n_groups`) already handle any such weights. What remains:
- `w_star = P_var` (variables × h): the `pls_rotation` of the embedded
  columns (`crates/gp/src/optimization.rs`), aggregated per variable as the
  root-sum-square of the variable's rows. Each variable keeps its Euclidean
  norm, so Eq. 6 holds with `h` θ instead of one per variable, for every
  correlation model.
- `egobox-gp`: lift the exclusivity of `theta_groups` and `kpls_dim`
  (`check_ref`, `crates/gp/src/parameters.rs`); `theta_dim` is then `h`.
- `egobox-moe`: `algebraic_kernel_unsupported_option` ignores `kpls_dim`
  (keeping its signature, as PR 16 did for the correlation), and
  `per_variable` (`hierarchy/surrogate.rs`) keeps tunings given per PLS
  component.
- Egor: the imputation fallback for `kpls_dim` goes away, the viability
  surrogate above 10 inputs included.
- Tests:
  - identical `w_star` rows within a variable;
  - Eq. 6 distances under the reduced kernel;
  - a comparison with PR 7, and with imputation plus KPLS, on a
    high-dimensional hierarchical problem (PR 11's MOPTA-like one).
- As built:
  - **`egobox-gp`.** `theta_groups` and `kpls_dim` combine, `kpls_dim` being
    at most the number of groups (`check_ref`). `fit` reduces the `pls_rotation`
    of the input columns to one row per group (`group_rotation`,
    `crates/gp/src/optimization.rs`): the root sum of squares of the rows of
    its columns. `theta_dim` is `h`, and `theta_tuning` is given per PLS
    component.
    PLS scales the circle and one-hot columns (`unscaled_columns`) of each
    variable together, to a unit total variance (`pls_column_scales`), and
    its weights are expressed in their centered units, which the correlation
    model sees: a variable's weight doesn't depend on how its embedding is
    oriented or scaled (fixed after #605, which standardized each column
    separately; Goldstein test RMSE 3 to 7% lower).
  - **`egobox-moe`.** `algebraic_kernel_unsupported_option` ignores
    `kpls_dim`, keeping its signature. `HierarchicalGpMixture` drops a
    `kpls_dim` not smaller than the number of variables (logged), nothing
    being reduced, and keeps the tunings as given with PLS (`per_variable`
    only applies without PLS).
  - **Egor and Python.** No fallback for `kpls_dim` any more, the viability
    surrogate above 10 inputs included. Python's `Gpx` passes `kpls_dim` to
    the hierarchical mixture, which it didn't need to before.
  - **Tests.**
    - The weights of the groups against `group_rotation` of the PLS
      rotation.
    - With SE (resp. abs-exp), the model equals the grouped model without
      PLS with `θ_g = ‖θ ⊙ w_g‖` (resp. `Σ_l θ_l |w_gl|`): each group's kernel
      only depends on its Euclidean distance, which is Eq. 6 under the
      reduced kernel.
    - x-gradients against finite differences; save and load; invalid options.
    - Hierarchical models with PLS: interpolation, invariance to excluded
      values, gradients, PLS dropped from 3 components on 3 variables.
    - Egor: `kpls_dim` gives the hierarchical surrogate.
  - **Not done:** the comparison on a high-dimensional hierarchical problem;
    no such problem is in the repository yet (PR 11).

### 14. (optional) Categorical correlation kernel for Enum variables
Today an Enum variable goes through the one-hot relaxation: the GP sees one
column per level, at cast points only. With one θ per level column, the
correlation between two levels is `exp(-a_c - a_c') = u_c u_c'`:
- one parameter per level;
- always positive;
- the same product form for every egobox kernel, which all factor by column.

A homoscedastic hypersphere kernel (RN-PLS paper §5) learns a correlation
matrix Θ instead (L × L, `L(L−1)/2` parameters), which says which pairs of
levels behave alike.
- Chordal form `exp(-θ_v² (1 − Θ_cc'))` (RN-PLS Thm 11, Prop 13):
  - it is SE on `d² = 2(1 − Θ_cc')`, the squared distance between rows `v_c`
    of the Cholesky factor of Θ, which are unit vectors;
  - it is positive definite for every admissible Θ, unlike the entrywise
    `exp(−Θ_cc')`;
  - one-hot with one θ is the case Θ = I.
- Matérn also qualifies (Thm 11), applied to the whole distance
  `|v_c − v_c'|`, not column by column. As in PR 7, SE comes first. Matérn
  and abs-exp need a per-variable Euclidean norm in `egobox-gp`, which PR 16
  added for θ groups.
- Parameters:
  - the Θ entries, in [−0.95, 0.95];
  - made positive definite by the certified repair `(Θ + ηI)/(1 + η)`
    (Thm 7), which keeps the unit diagonal;
  - η is the MDG envelope `min(η_Gersh, η_MDG)`, computed in O(L²) without
    eigensolvers. MDG doesn't shrink positive equicorrelations;
  - the likelihood gradient for L-BFGS-B comes from Thm 8. COBYLA works
    without it.
- `egobox-gp`: `R = R_quant ⊙ Π_v R_v` (`correlation_models.rs`, likelihood
  in `algorithm.rs`), with the Θ entries added to the optimized parameters.
- `egobox-moe` (`crates/moe/src/mixint/`): an option passes Enum columns to
  the GP as level indices; the default stays one-hot. Only the kernel
  changes: the infill still searches in the relaxed one-hot columns, and the
  cast picks the level whose index the kernel reads.
- With a design space, an excluded Enum is the zero vector:
  `d²(excluded, c) = 1` and `d²(excluded, excluded) = 0`. Chords between
  levels are at most 2, so Eq. 6's condition holds, as with PR 7's one-hot.
- The fitted Θ is saved in a new serialized type rather than as a new field,
  since postcard is positional (`tests/compat.rs`).
- Tests:
  - Θ = I gives one-hot SE with one θ per variable;
  - the Gram matrix stays positive definite with negative correlations;
  - MDG leaves positive equicorrelation unchanged (Thm 7d);
  - the gradient matches finite differences;
  - reference values from SMT or from the paper's verification suite.

### 15. (optional) RN-PLS reduction of the categorical correlations
PR 14 has `L(L−1)/2` parameters per Enum variable (190 for L = 20), and its
likelihood becomes multimodal for L ≥ 10. RN-PLS (row-normalized PLS)
reduces them to `ℓ(ℓ−1)/2`.
- A latent `Θ̂` (ℓ × ℓ) reconstructs Θ by
  `Θ_jj' = Σ_{t<t'} (G*[ψ(j,j'), ψ(t,t')])² Θ̂_tt'` (Def. 3).
  - With unit row norms this is a convex combination (Lemma 2), so Θ stays
    in [−1, 1].
  - Positive definiteness isn't preserved (Prop 4, Thm 5), so PR 14's repair
    follows.
- `G*`:
  - from a joint PLS (Eq. 15) on the continuous columns and the cross-level
    indicators `ζ_c` (Def. 2: one column per pair of levels, 1 when the
    level belongs to the pair), with `ℓ(ℓ−1)/2` components;
  - the categorical rows of the rotation are row-normalized (Eq. 21), and
    pairs never observed get `1/√(ℓ(ℓ−1)/2)`.
- Warm start `Θ̂₀ = R_W(Θ_prior)` (Def. 4, Eq. 22), from the Θ of the
  previous Egor iteration.
- ℓ is an option, default 4 (the paper recommends 4 to 6), applied to Enum
  variables with more than ℓ levels. PLS needs `d + L_obs − 1 ≥ ℓ(ℓ−1)/2`
  (Eq. 16); otherwise ℓ is reduced, with a log.
- With a design space:
  - rows where the variable is excluded get `ζ = 0`;
  - the continuous columns are PR 7's embedding;
  - the same joint PLS gives PR 13's `P_var`, so PRs 13 and 15 share one
    fit.
- Tests:
  - ℓ = 2 gives compound symmetry (one correlation for every pair);
  - unit row norms and a row-stochastic `W`;
  - repair at the −1/(L−1) equicorrelation boundary (Prop 4);
  - the gradient matches finite differences;
  - accuracy against PR 14's full Θ for L ≥ 10.

### 16. Algebraic kernel with any correlation model (after 1.2.0)
PR 7 required SE, the only egobox kernel combining the two embedding columns
of a variable Euclidean-wise.
- `egobox-gp`: with `theta_groups`, the differences of each group are reduced
  to their Euclidean norm before the correlation model is applied
  (`group_distances`, `crates/gp/src/utils.rs`), with `w_star` as weights of
  the groups (identity without PLS). Each variable then contributes
  `k(θ_v · d_alg)`, positive definite for SE, abs-exp (Matérn 1/2) and
  Matérn 3/2 and 5/2, which are valid on Euclidean distances in any
  dimension. SE results are unchanged.
- x-gradients reuse each kernel's `jac` on the group distances, seen as
  differences from the origin, then the chain rule `∂r/∂d_j = ∂r/∂D_g ·
  d_j / D_g` (`group_jacobian`, 0 where `D_g = 0`). The likelihood gradient
  works on the group distances unchanged. `predict_kth_derivatives` goes
  through the gradients with groups.
- The groups are saved with the model (`GpValidParams::theta_groups` is no
  longer `#[serde(skip)]`): with PLS weights (PR 13), `w_star` can't hold the
  grouping. Binary models and checkpoints of 1.2.0 no longer load (compat
  fixtures re-recorded in a separate commit); JSON models still do,
  hierarchical ones of 1.2.0 included: without groups, their 0/1 `w_star` is
  applied column by column, which with SE gives the same predictions.
- `algebraic_kernel_unsupported_option` keeps its signature (public in
  `egobox-moe` 0.39.0) and ignores the correlation.
- Side effect: Egor's viability surrogate (absolute exponential) gets the
  algebraic kernel up to 10 inputs, KPLS keeping imputation above (until
  PR 13).
- Tests: rotation invariance of a group for every kernel, x- and
  likelihood-gradients against finite differences with groups (and with
  PLS-like weights, for PR 13), the kriging reference of PR 7 for the 4
  kernels, compat fixtures of hierarchical models.

Dependencies:
- 1 → 2 → 3 → 4 → 5;
- 6 can start any time; 7 needs 4 and 6;
- 8 comes after 4 for `Egor` and after 7 for `Gpx`;
- 9 (9a, then 9b) comes after 5, and 10 comes last;
- 11 needs 5, and 7 for the θ mapping;
- 12 needs 4, best after 7;
- 13 needs 6 and 7;
- 14 needs 6, and 7 for excluded Enum values;
- 15 needs 14, and shares its PLS fit with 13;
- 16 needs 6 and 7; 13 builds on it.

## Out of scope
- The arc kernel, SMT's other hierarchical kernel (`ARC_KERNEL`).
  - An included value sits at angle `π·u` on the unit circle (a half
    circle), so the distance between included values is
    `2·sin(π|u−u'|/2)`. SMT learns no extra parameter for it; Hutter and
    Osborne's original learns an arc fraction ρ.
  - In egobox it would be PR 7's two-column embedding with
    `[cos πu, sin πu]`, so a variant of PR 7 rather than a new kernel.
  - The paper presents the Alg-Kernel as its generalization (App. C).
- The algebraic kernel with more than one cluster or with sparse GPs: Egor
  keeps the imputation surrogate then (PR 7). CoEGO's groups are covered by
  the optional PR 11.
- Heteroscedastic categorical covariances (RN-PLS Corollary 12) and additive
  or ANOVA mixed kernels, which the RN-PLS paper leaves as future work.
- Smooth recombination gradients of a single-cluster `GpMixture` (found in
  PR 7, also on master).
  - With fewer training points than input columns, the gradients are NaN away
    from the training points; predictions are fine.
  - Egor's default recombination is smooth, so its infill gradients can be
    NaN on problems whose DoE is smaller than the dimension.
  - A fix for master: with one cluster, predict as the hard recombination
    does.

## Verification
- Rust:
  - `cargo test -p egobox-moe` for PRs 1–3 and 7;
  - `cargo test -p egobox-gp` for PRs 6 and 13–15;
  - `cargo test -p egobox-ego` for PRs 4, 5, 7 and 9.
- Exact checks against the paper: the MLP counts (Table 6), kernel values
  (Eqs. 6–8) and the number of θ (Table 8). For PRs 14 and 15, against the
  RN-PLS paper: MDG on positive equicorrelation (Thm 7d) and compound
  symmetry at ℓ = 2.
- Per-configuration reference, buildable before PR 1 with today's Egor: for
  each valid meta configuration, the included variables form a fixed-size
  mixed-integer problem, solved with `min_within_mixint_space`. It gives:
  - reference optima for the test problems (best over configurations, with a
    large budget);
  - a baseline at equal total budget, split across configurations, for
    PRs 4, 5 and 7. Hierarchical Egor should win when configurations are
    many or the budget is tight, since one model shares information between
    configurations through the variables they have in common.

  Enumerate meta configurations only (5 for the MLP), not every discrete
  configuration (207): the remaining discrete variables stay in each
  sub-problem.
- Python (PR 8), run from `python/`:
  - `maturin develop --release`
  - `cargo run --bin stub_gen`
  - `python -m pytest tests/`
  - `python -m mypy.stubtest egobox.egobox --allowlist stubtest_allowlist.txt`
