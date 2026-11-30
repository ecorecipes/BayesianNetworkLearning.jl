# BayesianNetworkLearning.jl

Structure learning, parameter estimation, missing-data Expectation–Maximisation,
continuous Linear-Gaussian, Conditional Linear Gaussian (CLG) hybrid, nonparametric
Gaussian copula, and Imprecise Dirichlet Model (IDM) Credal Bayesian networks in
Julia 1.13 for the `ecorecipes` ecosystem.

## Place in the ecosystem

`BayesianNetworkLearning.jl` is the standalone statistical learning core of the
`ecorecipes` Bayesian-network stack:

- Hard dependencies: `Distributions`, `EcologicalInterfaces` (via `[sources]` GitHub URL),
  `Graphs`, `SpecialFunctions`, `StatsBase`, `Tables`, and Julia standard libraries
  (`LinearAlgebra`, `Logging`, `Random`, `Statistics`).
- Weak-dependency extensions (`ext/`):
  - `BayesianNetworks` → `BayesianNetworkLearningBayesianNetworksExt`
    (`to_bayes_model`, `from_bayes_model`).
  - `FiniteKernels` → `BayesianNetworkLearningFiniteKernelsExt`
    (`cpt_to_finite_kernel`, `bn_to_finite_kernels`, including exact rational counts).
  - `DecisionAnalysis` → `BayesianNetworkLearningDecisionAnalysisExt`
    (`to_credal_set`, `credal_marginal_set`).
  - `ResilienceCore` → `BayesianNetworkLearningResilienceCoreExt`
    (`derivation_events`, `derivation_ledger`, `coarsening_bound`,
    `discretization_coarsening_bound`).

## Invariants that must not be broken

- **ADR 0009 strictly enforced**: zero `Catlab`, `GATlab`, or `ACSets` in `Project.toml`,
  `docs/`, or `vignettes/`. Never define or export `:compose`, `:otimes`, `:id`, `:mcopy`,
  `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, `:regrets`, or generic
  `:ConvergenceError` (enforced by `test/test_docstrings.jl`).
- **Keep every `[sources]` entry a GitHub URL** (except `{path = ".."}` in `docs/` and
  `vignettes/` for the package itself).
- **Zero precompilation method overwrites**: public extension stubs dispatch via
  `Base.get_extension(BayesianNetworkLearning, ...)` and throw
  `MissingBNLearningExtensionError` when unloaded.
- **Immutability**: `DiscreteDataset`, `ContinuousDataset`, `HybridDataset`, `BNGraph`,
  `CPDAG`, `DiscreteCPT`, `DiscreteBNFit`, `GaussianBNFit`, `CLGBNFit`, `CopulaBNFit`,
  `CredalBNFit`, and all result structs are immutable and copy caller arrays on
  construction.
- **Exact algebraic laws** (`test/test_algebraic_laws.jl`):
  - `d_separated` implies exact conditional independence in **FinStoch** and **Gauss**.
  - Markov equivalence (`cpdag(G1) == cpdag(G2)`) implies exact score equivalence (`< 1e-11`)
    for `:loglik`, `:aic`, `:bic`, `:bdeu`, `:loglik_g`, `:aic_g`, `:bic_g`, and `:bge`.
  - Dirichlet conjugate updating (`update_bn_bayes`) is an exact commutative monoid action.
  - IDM intervals widen monotonically with `s`, contain MLE, satisfy `sum(lo) <= 1 <= sum(hi)`,
    and converge to MLE as `s -> 0`.
  - EM observed-data log-likelihood is non-decreasing (`ell(t+1) >= ell(t) - 1e-10`).
- **No `Core.Box` closures**: no method in `BayesianNetworkLearning` may box a captured
  variable (enforced by `test/test_docstrings.jl`).
- **Deterministic randomness**: all stochastic routines (`sample_bn`, `sample_gaussian_bn`,
  `sample_clg_bn`, `sample_copula_bn`, `bootstrap_structure`, `learn_hc` restarts,
  `fit_bn_em` init, `credal_marginal_bounds` fallback, `parameter_draws`) accept seeded
  `Random.Xoshiro`.
- **Typed exceptions (ADR 0013)**: domain errors raise concrete subtypes of
  `BNLearningError` (`StructureLearningError`, `ParameterLearningError`,
  `MissingBNLearningExtensionError`); invalid arguments raise `ArgumentError`.

## Cross-language validation

- `validation/bnlearn_reference.R` (R `bnlearn` 5.2.1) and
  `validation/scipy_bnlearning_reference.py` (Python `numpy` 2.0.2 / `scipy` 1.13.1)
  generate provenance-stamped JSON fixtures under `test/fixtures/validation/`.
- `test/test_validation.jl` reads only those JSON fixtures, so `Pkg.test()` requires
  neither R nor Python. Never copy GPL R source code into the package; compare numerical
  outputs only (see `validation/README.md`).

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl [--check]
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

`JuliaFormatter` v2 (`style = "yas"`); `snake_case` functions, `CamelCase` types, leading
underscore for internals; British spelling in prose and American in identifiers; no emojis.
Every exported name owned by `BayesianNetworkLearning` has a docstring
(`test/test_docstrings.jl`) and appears in `docs/src/api/*.md` (strict Documenter build).
