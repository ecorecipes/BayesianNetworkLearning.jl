# BayesianNetworkLearning.jl

[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://ecorecipes.github.io/BayesianNetworkLearning.jl/dev/)

Structure learning, parameter estimation, missing-data Expectation–Maximisation,
continuous Linear-Gaussian, Conditional Linear Gaussian (CLG) hybrid, nonparametric
Gaussian copula, and Imprecise Dirichlet Model (IDM) Credal Bayesian networks in
Julia 1.13 for the `ecorecipes` ecosystem.

Use `BayesianNetworkLearning.jl` to learn causal or probabilistic network structure
and parameters directly from ecological monitoring datasets — whether discrete,
continuous, mixed, incomplete, or too small to justify a single sharp prior — and
hand fitted networks downstream to `BayesianNetworks.jl`, `DecisionAnalysis.jl`, or
`ResilienceCore.jl`.

## Installation

`BayesianNetworkLearning.jl` requires Julia 1.13 or later. Install via [EcorecipesRegistry](https://github.com/ecorecipes/EcorecipesRegistry):

```julia
using Pkg
Pkg.Registry.add(url="https://github.com/ecorecipes/EcorecipesRegistry.git")
Pkg.add("BayesianNetworkLearning")
```

## Quick Start

```julia
using BayesianNetworkLearning, Random

rng = Xoshiro(1)
rain = rand(rng, [:dry, :wet], 400)
runoff = [r === :dry ? (rand(rng) < 0.85 ? :low : :high) : (rand(rng) < 0.15 ? :low : :high) for r in rain]
algae = [u === :low ? (rand(rng) < 0.9 ? :clear : :bloom) : (rand(rng) < 0.1 ? :clear : :bloom) for u in runoff]

ds = DiscreteDataset((; Rain=rain, Runoff=runoff, Algae=algae))
learned = learn_hc(ds; score=:bic)
fit = fit_bn_bayes(learned, ds; iss=1.0)
bn_marginal(fit, :Algae; evidence=Dict(:Rain => :wet))
```

## Core Capabilities

- **Data representations & discretisation**: immutable `DiscreteDataset` (preserving
  `missing` entries for EM), `ContinuousDataset`, and `HybridDataset`, plus
  `discretize_data` (`:equal_width`, `:equal_frequency`, Fayyad–Irani `:mdl`, and
  Hartemink `:hartemink`).
- **DAG & Markov equivalence primitives**: immutable `BNGraph` and `CPDAG` with
  `markov_blanket`, `moral_graph`, exact ancestral `d_separated`, `v_structures`,
  Chickering (1995) `cpdag`, Dor–Tarsi (1992) `cpdag_to_dag`, `markov_equivalent`,
  Tsamardinos et al. (2006) `structural_hamming_distance`, and `dag_f1_score`.
- **Decomposable network scoring**: `local_score` and `bn_score` across discrete
  (`:loglik`, `:aic`, `:bic`, `:bdeu`, `:k2`), continuous Linear-Gaussian (`:loglik_g`,
  `:aic_g`, `:bic_g`, Kuipers–Moffa–Heckerman `:bge`), and hybrid CLG (`:loglik_cg`,
  `:aic_cg`, `:bic_cg`) criteria, matching `bnlearn::score` conventions to machine
  precision.
- **Structure learning & stability**: `ci_test` (`:g2` / `:mi`, `:x2`, `:fisher_z`),
  score-based `learn_hc`, `learn_tabu`, and Chickering (2002) `learn_ges` over CPDAGs,
  constraint-based Colombo & Maathuis (2014) `learn_pc` with Meek rules R1–R4, and
  Scutari & Nagarajan (2013) `bootstrap_structure` / `averaged_network`.
- **Parameter estimation & missing data**: `fit_bn_mle`, Dirichlet-conjugate
  `fit_bn_bayes` and sequential `update_bn_bayes`, exact Variable-Elimination `fit_bn_em`
  for incomplete observations and latent discrete variables, `bn_loglikelihood`,
  `bn_marginal`, `bn_joint_distribution`, `predict_node`, and `sample_bn`.
- **Continuous, hybrid CLG & copula BNs**: `fit_gaussian_bn` and exact induced joint MVN
  `gaussian_bn_joint`, Lauritzen & Wermuth (1989) `fit_clg_bn`, and rank-based
  nonparametric Gaussian copula `fit_copula_bn` / `copula_correlation` / `sample_copula_bn`.
- **Credal Bayesian networks (IDM)**: Walley (1996) / Zaffalon (2002) `fit_credal_bn`,
  exact de Campos–Huete–Moral `credal_extreme_points` (float and exact rational), and
  strong-extension `credal_marginal_bounds`.
- **Weak-dependency extensions**:
  - `BayesianNetworks`: `to_bayes_model`, `from_bayes_model`.
  - `FiniteKernels`: `cpt_to_finite_kernel`, `bn_to_finite_kernels` (including exact
    `Rational{Int}` kernels).
  - `DecisionAnalysis`: `to_credal_set`, `credal_marginal_set`.
  - `ResilienceCore`: `derivation_events`, `derivation_ledger`, `coarsening_bound` /
    `discretization_coarsening_bound`.

## Vignettes & Documentation

Browse the [online documentation](https://ecorecipes.github.io/BayesianNetworkLearning.jl/dev/) or read the three ecological case-study vignettes:

1. [Discrete structure learning, equivalence classes, and estuarine water-quality Bayesian networks](https://github.com/ecorecipes/BayesianNetworkLearning.jl/blob/main/vignettes/01_ecology_asia_and_river_water_quality_bn/01_ecology_asia_and_river_water_quality_bn.md) — `learn_hc`, `learn_ges`, `learn_pc`, bootstrap stability, and equivalence classes
2. [Hybrid Conditional Linear Gaussian networks, nonparametric Gaussian copula BNs, missing-data EM, and discretisation coarsening bounds](https://github.com/ecorecipes/BayesianNetworkLearning.jl/blob/main/vignettes/02_ecology_clg_copula_and_missing_data_em/02_ecology_clg_copula_and_missing_data_em.md) — continuous/hybrid fitting and incomplete monitoring data
3. [Imprecise Dirichlet Credal Bayesian networks for small-sample conservation decisions](https://github.com/ecorecipes/BayesianNetworkLearning.jl/blob/main/vignettes/03_ecology_credal_bn_conservation_decisions/03_ecology_credal_bn_conservation_decisions.md) — IDM credal sets and decision-making under prior ambiguity

## Development & Testing

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl
julia +1.13 --project=docs docs/make.jl --no-deploy
```

Cross-language validation against R (`bnlearn` 5.2.1) and Python (`numpy` 2.0.2,
`scipy` 1.13.1) is documented in [validation/README.md](validation/README.md).
