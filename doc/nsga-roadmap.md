# NSGA-II in Egor: PR roadmap (predicted Pareto front, STREGO global phase, qPOTS)

## Context
Egor has no evolutionary multi-objective solver. This limits it in three ways:

- **Predicted Pareto front.** `ParetoResult` (`crates/ego/src/moo/result.rs`)
  only holds evaluated points. A dense front predicted by the surrogates,
  between evaluations, needs a multi-objective solver on the GP means. Python
  users get one today through pymoo (`python/examples/belfegor_pymoo.py`).
- **STREGO's global phase.** Diouane et al. 2026, "STREGO: A Scalable
  Implementation of a Trust-Region Framework for Noisy Bayesian Optimization"
  (arXiv 2610.14338, reference implementation github.com/Mayousk/STREGO),
  called the STREGO paper below, has two phases:
  - the local phase, already in egobox: `TregoStrategy::local_gp` and
    `local_mean` (`crates/ego/src/solver/iteration_strategy.rs`), and the
    noisy decrease test (#504, #506);
  - the global phase, still missing. It selects a batch by solving a
    bi-objective problem: minimize the posterior mean, maximize the
    integrated variance reduction (IVR).
- **Large batches and many objectives.** `MooStrategy::QEhvi` takes at most 4
  points per batch and 8 objectives, and ParEGO makes progress on one part of
  the front per iteration. Renganathan & Carlson, "qPOTS: Efficient batch
  multiobjective Bayesian optimization via Pareto optimal Thompson sampling"
  (arXiv 2310.15788, github.com/csdlpsu/qpots), called the qPOTS paper below,
  makes batches of any size, at the same cost as sequential acquisitions.

This roadmap adds NSGA-II (Deb et al. 2002) as an internal solver of
egobox-ego, then builds these three features on it. Egor's behaviour doesn't
change until PR 3, and afterwards only through new opt-in options.

## Branch and PR workflow
- Unlike the hierarchical roadmap, the PRs target `master` directly. Each one
  either has no visible effect or adds an opt-in feature, so no reference
  branch is needed.
- PRs are squash-merged, each with a `CHANGELOG.md` entry.
- Snapshot fixtures of new tests are recorded by CI, never regenerated
  locally.
- No compat fixture change is expected:
  - new options default to the current behaviour;
  - new variants of serialized enums (`MooStrategy`, criteria) are added last,
    so existing checkpoints keep their layout.

## Overall approach
- NSGA-II lives in a new `crates/ego/src/moo/nsga2.rs`, `pub(crate)`. It isn't
  a public general-purpose optimizer (see Out of scope).
- Objectives and constraints are evaluated in batch on the whole population,
  `Fn(&ArrayView2<f64>) -> Array2<f64>`. In Egor they are surrogate
  predictions, which are cheap per point and cheaper still per batch. No
  gradients are needed.
- Constraints use Deb's constrained domination:
  - a feasible point dominates an infeasible one;
  - between two infeasible points, the one with the smaller violation wins;
  - feasibility uses the same tolerances as `pareto_front_indices`
    (`cstr_tol`).
- Search space:
  - NSGA-II works in the continuous relaxed space (`xlimits`), as the infill
    optimizers do;
  - before evaluation, children are cast to discrete values
    (`cast_to_discrete_values`, `crates/moe/src/mixint/space.rs`) and, with a
    design space, corrected (`DesignSpace::correct_get_included`,
    `crates/moe/src/hierarchy.rs`);
  - the initial population comes from LHS, or from `HierarchicalSampling` with
    a design space, plus optional seed points (e.g. the evaluated Pareto set).
- Randomness comes from a seeded `Xoshiro256Plus` taken from the Egor state's
  rng, so runs are reproducible.
- Defaults, from the STREGO paper's NSMA settings:
  - population 100;
  - SBX crossover with probability 0.9 and η_c = 20;
  - polynomial mutation with η_m = 20 and probability 1/d.

  The number of generations depends on the use: 20 for STREGO, more for the
  predicted front.

## PRs

### 1. Fronts and crowding (`crates/ego/src/moo/pareto.rs`, no behaviour change)
- `non_dominated_fronts`: Deb's fast non-dominated sort into successive fronts,
  O(M·N²).
  - It generalizes `non_dominated_indices`, which only extracts the first
    front.
  - Constrained domination reuses the feasibility rule of
    `pareto_front_indices`.
- `crowding_distances` of one front: infinite at the extremes of each
  objective, otherwise the sum of the normalized gaps between neighbours.
- Unit tests:
  - the first front equals `non_dominated_indices`;
  - fronts on a small known example;
  - with constraints, feasible points are ranked before infeasible ones;
  - crowding distances against hand-computed values.

### 2. NSGA-II core (`crates/ego/src/moo/nsga2.rs`)
- `Nsga2` settings (population, generations, SBX and mutation parameters) and
  `fn minimize(objectives, constraints, xlimits, xtypes, design_space, seeds,
  rng) -> (x, y)`, which returns the final first front.
- Operators:
  - binary tournament on (rank, crowding distance);
  - SBX on pairs, with children clipped to the bounds;
  - polynomial mutation;
  - integer and enum columns go through the relaxed space and are cast before
    evaluation, as in the infill optimization.
- Environmental selection: merge parents and children, fill the next
  population front by front, and cut the last front by crowding distance.
- Duplicates (common after the discrete cast) are removed before selection.
- Tests on analytic functions:
  - ZDT1, ZDT2, ZDT3 and DTLZ2 with 2 and 3 objectives: the hypervolume
    (`moo/hypervolume.rs`) of the final front is within a tolerance of the
    true front's;
  - a constrained problem (BNH or OSY): every returned point is feasible;
  - a mixed-integer problem: returned points have valid discrete values;
  - the same seed gives the same front.

### 3. Predicted Pareto front (first user-visible PR)
- Rust: `ParetoResult::predicted_front(&self, settings) -> Result<PredictedFront>`
  (`moo/result.rs`).
  - It runs NSGA-II on the means of the objective surrogates kept in `state`.
  - The constraint surrogates are applied through their means and `cstr_tol`.
  - Function constraints (`CstrFn`) aren't available from the result, so they
    are not applied; the documentation says so.
  - The evaluated Pareto set seeds the population.
  - With a design space, points are corrected as in PR 2.
- `PredictedFront` holds `x`, the predicted `y`, and the predicted standard
  deviation of each objective, so users can see how reliable each part of the
  front is.
- Python: `BelfegorOptim.predicted_front(pop_size, n_gen)`, stubs and
  docstrings.
- The surrogates are predicted in parallel (rayon, one task per surrogate);
  NSGA-II itself stays sequential, for reproducibility.
- Not available after ParEGO, which keeps a single surrogate of the scalarized
  objective: `predicted_front` fails with an explicit error.
- Update `python/examples/belfegor_pymoo.py`: `--predicted` adds the predicted
  front to the plot and its metrics, computed with the true objective values of
  its points.
- Tests:
  - on ZDT1 after a short Belfegor run, the predicted front dominates or
    matches the evaluated one where the surrogate is accurate;
  - with constraints, predicted points satisfy the constraint means.

### 4. Integrated variance reduction (IVR) criterion (`crates/ego/src/criteria/ivr.rs`)
- STREGO paper Eq. (21): IVR(x) = ∫ [σ²_D(z) − σ²_{D∪{x}}(z)] dπ(z). It
  depends only on the design locations, not on the observed values.
- Closed form, per reference point z, with τ² the noise variance:
  cov_D(z, x)² / (σ²_D(x) + τ²).
- Inputs:
  - covariances from `predict_covariance` on the stacked points
    [Z; population], taking its blocks;
  - τ² from `noise_variance` (`crates/moe/src/surrogates.rs`).
- Reference set: as in the paper, 64 Sobol' points (`egobox_doe::Sobol`),
  drawn once per run so all candidates are compared on the same basis. With a
  design space, `HierarchicalSampling` points.
- Single-cluster surrogates only, like `MooStrategy::QEhvi`:
  `predict_covariance` isn't available with several clusters.
- No gradient: it's only used in NSGA-II.
- Tests:
  - the closed form equals σ²_D(z) − σ²_{D∪{x}}(z) computed by refitting the
    GP with x added and fixed thetas. The refit must keep the same kernel and
    variance scale: theta applies to inputs normalized by the standard
    deviation of the training points, so it is scaled with the change of that
    deviation, and the process variance re-estimated by the refit is factored
    out (variances compared relative to it);
  - with and without noise;
  - an isolated boundary point doesn't get a higher IVR than an interior point
    near the same data (the paper's argument against the predictive variance).

### 5. STREGO global phase
- Exposed through the TREGO configuration, not as an infill criterion (the
  Rust `InfillStrategy` enum is not `non_exhaustive`, `TregoStrategy` is):
  `TregoStrategy::mean_ivr(MeanIvrGlobal)`, a new `IterationStrategy::global_batch()`
  hook, and `TregoStrategy::strego()` with the paper's settings.
  - Global steps are special-cased in `select_candidates`
    (`crates/ego/src/solver/point_selection.rs`) as Thompson sampling is; local
    steps go through `trego::local_iteration` and evaluate one point (qEI
    batch of 1), as in the paper.
  - Surrogates are trained once per iteration, with no virtual points.
  - The IVR reference points are drawn from the configuration seed, the same
    at each global step, without a new state field (no checkpoint change).
  - `batch_size()` stays the qEI batch: it only spaces the hyperparameter
    re-optimizations, the global and local steps adding 3 and 1 points.
- Steps:
  1. NSGA-II (population 100, 20 generations, NSMA refinement) on
     (μ(x), −IVR(x)), with the constraint surrogate means through
     constrained domination.
  2. k-means in the input space with k = batch size and 10 initializations
     (`linfa-clustering`, already a dependency of egobox-ego).
  3. For each cluster, keep the Pareto-set point nearest its centroid (the
     centroid itself need not be in the set).
  4. Fewer Pareto points than the batch size: take them all.
  5. No feasible evaluated point yet: (predicted violation, −IVR) without
     constraints instead, since constrained domination reduces the Pareto set
     to the point of smallest predicted violation while no point is predicted
     feasible (an extension, the paper being unconstrained).
- The paper's batch size G = 3 tends to give one low-mean point, one high-IVR
  point and one compromise. Its Appendix C finds G = 1 better at d = 4 and
  G > 1 better from d = 20.
- STREGO preset, `TregoStrategy::strego()` or an `EgorConfig` helper:
  - the `MeanIvr` global criterion with a batch of 3, plus `local_gp` and
    `local_mean`;
  - the paper's settings (Appendix B, Table 1): decrease constant κ = 1,
    which is egobox's `alpha = κ/2 = 0.5`; expansion γ = 2; contractions 0.5
    (certain failure), 0.7 (uncertain), 0.7 (empty); at least 10 local
    points;
- Config checks: single objective, single-cluster surrogates, no CoEGO.
- Differences from the STREGO paper, to document:
  - NSGA-II instead of NSMA, without its gradient refinement every 5
    generations (added afterwards, see "NSMA refinement" below);
  - check the remaining details of the local and global phases against the
    reference implementation.
- NSMA refinement (after PR 5): on Ackley in 100 variables (paper protocol,
  10 + 200 evaluations, 20 seeds), the global phase without it lost to EGO and
  to TREGO on every seed, NSGA-II's 20 generations leaving the front far from
  converged (mutation changes about one variable per child in 100
  dimensions). NSMA as in the `nsma` package of the reference implementation:
  - every 5 generations, FMOPG steps (at most 5) from the first-front points
    of crowding distance above the 0.9 quantile, for each subset of the
    objectives for which they are neither stationary nor dominated;
  - search direction `min_d max_j ∇f_j·d`, `‖d‖∞ ≤ 1`, in the box, solved
    exactly through its one-variable dual (an LP in `nsma`);
  - Armijo-type line search on the front (α from 1, halved down to 1e-7,
    β = 1e-4), tolerance on θ from −0.1, contracted by 10^−0.5;
  - variables in the unit hypercube and objectives divided by their range
    over the population, so that the tolerances do not depend on the units;
  - gradients of the posterior mean and of the IVR (closed form, from the
    new posterior covariance gradients of the GP);
  - not done with discrete variables, or while no point is feasible.
- Differences that remain: the reference implementation starts NSMA from a
  fresh Sobol' pool of max(250, 8d) points, egobox from the evaluated points
  (with egobox's GP, far points have a flat posterior and the pool does not
  help); its GP has a dimension-scaled lengthscale prior.
- Python: `TregoConfig.strego()` and the `TregoConfig` options
  `mean_ivr_batch`, `local_gp`, `local_gp_min_points`, `local_mean`,
  `beta_uncertain`, `beta_empty` (the local phase options were Rust only).
- Validation:
  - the analytic 10D/20D benches in the `bench-theta-bounds` SLURM harness,
    against TREGO, TREGO + STREGO local phase, and Thompson sampling with
    trust regions;
  - Ackley and Rotated Rastrigin with additive noise, compared with the
    paper's figures (e.g. Ackley d = 50 without noise: about 17.3 with IVR,
    19.6 with the variance);
  - IVR against the plain predictive variance as the second objective, the
    paper's Section 5.4 experiment.

### 6. Discrete qPOTS (depends only on PR 1)
- A new `MooStrategy::Pots`, the qPOTS paper with a finite candidate set
  instead of continuous sample paths:
  1. One joint posterior sample per objective on the Thompson sampling
     candidate set (`candidate_set`, `JointSampler`,
     `crates/ego/src/solver/thompson.rs`).
  2. Constraint surrogates are sampled as well (`sample_constraints`), and
     sampled-infeasible candidates are dropped (paper Eq. 8).
  3. The non-dominated candidates form the sampled Pareto set X*.
  4. q points are picked by sequential maximin (paper Eq. 6): each pick is the
     point of X* farthest from the evaluated points and the points already
     picked.
  When X* has fewer points than the batch, the picks go on with the next
  sampled fronts (constrained domination,
  `pareto::non_dominated_fronts`). Candidates duplicating an evaluated or
  picked point are never picked.
- Candidate set: the Thompson sampling LHS points (100 per variable, at most
  1000) and 20 % of gaussian perturbations, around each point of the evaluated
  Pareto set in turn rather than the compromise point only. Clipped to the
  bounds, they reach fronts lying on the bounds of some variables (ZDT), which
  global candidates hardly do: on ZDT1 with 5 variables and 40 evaluations,
  the hypervolume ratio goes from 0.49 to 0.88. Candidates are prepared as for
  Thompson sampling (`sampling_candidates`, shared with it).
- Surrogates are trained once per iteration, with no virtual points. Batches
  can be of any size.
- Hierarchical design spaces work through the candidate set, which already
  uses `HierarchicalSampling`.
- Config checks as for Thompson sampling: single-cluster surrogates.
- Validation: ZDT1-3 and DTLZ2, batches of 1, 4 and 8, against EHVI and qEHVI
  on hypervolume per evaluation.

### 7. Continuous qPOTS
- 7a. `egobox-gp`: posterior sample functions that can be evaluated anywhere.
  - Random Fourier features of the prior plus the pathwise (Matheron) update
    with the training data.
  - Spectral densities of the squared exponential, Matérn 3/2 and 5/2, and
    absolute exponential kernels. KPLS models go through `w_star`.
  - Not supported with the hierarchical algebraic kernel or several clusters:
    qPOTS then falls back to the candidate set of PR 6.
  - This also enables mono-objective Thompson sampling over the continuous
    space, instead of on a candidate set.
- 7b. qPOTS with NSGA-II on the sample functions (as the paper does, with
  pymoo and a population of 100·d), then the PR 6 maximin pick. An option of
  `MooStrategy::Pots`.
  - Check how the reference implementation keeps a sample consistent across
    NSGA-II generations.
  - The paper's Nyström approximation, with the non-dominated data points as
    the active set, is the alternative if RFF accuracy is an issue.
- Validation: as PR 6, plus 10D ZDT3 and DTLZ3 as in the paper.

### 8. (optional) NSGA-III for 4 or more objectives
- Deb & Jain 2014. Selection within the last front by reference directions
  instead of crowding:
  - reference points from `simplex_lattice` (`crates/ego/src/moo/parego.rs`),
    with two layers when many objectives make one lattice too large;
  - normalization by the ideal point and the extreme points (achievement
    scalarizing function). It needs the hyperplane intercepts, with a fallback
    to the nadir when they are degenerate. This is the most error-prone part;
  - association of each point to its nearest reference line;
  - niching.
- Used by PRs 3 and 7 when there are 4 or more objectives.
- Validation: DTLZ2 with 4 to 6 objectives, IGD against pymoo's NSGA-III.

### 9. (optional) TSEMO selection rule
- Bradford et al. 2018: pick the batch from the sampled Pareto set by
  hypervolume improvement over the current front (`moo/hypervolume.rs`),
  instead of maximin distance. An option of `MooStrategy::Pots`.

### Dependencies
- 1 → 2 → 3
- 2 + 4 → 5
- 1 → 6
- 2 + 7a → 7b
- 2 → 8
- 6 → 9

PRs 4 and 7a don't depend on the others and can start at any time. PR 6
gives qPOTS before NSGA-II exists.

## Out of scope
- qNEHVI (noisy qEHVI), MORBO, and information-theoretic methods (PESMO,
  MESMO, JES): separate plans.
- NSGA-II as a public general-purpose optimizer: pymoo covers Python users,
  and the Rust crates `moors` and `heuropt` cover Rust users.
- Continuous qPOTS with the hierarchical algebraic kernel or several clusters:
  discrete qPOTS (PR 6) covers these.

## Verification
- Rust:
  - `cargo test -p egobox-ego` for PRs 1 to 6, 7b, 8 and 9;
  - `cargo test -p egobox-gp` for PR 7a;
  - `cargo clippy --workspace --all-targets` (in the conda base env, for the
    Python crate).
- Analytic fronts: hypervolume and IGD on ZDT1-3 and DTLZ2/3.
- Benches:
  - PR 5: the `bench-theta-bounds` SLURM harness (analytic 10D/20D);
  - PRs 6 and 7: ZDT and DTLZ batches.
- Python, from `python/` in the conda base env:
  - `maturin develop --release`
  - `cargo run --bin stub_gen`
  - `python -m pytest tests/`
  - `python -m mypy.stubtest egobox.egobox --allowlist stubtest_allowlist.txt`
- Snapshot fixtures of new tests are taken from CI.
