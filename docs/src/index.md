# BayesianNetworkLearning.jl

Structure learning, parameter estimation, missing-data Expectation–Maximisation,
continuous Linear-Gaussian, Conditional Linear Gaussian (CLG) hybrid, nonparametric
Gaussian copula, and Imprecise Dirichlet Model (IDM) Credal Bayesian networks in
Julia 1.13 for the `ecorecipes` ecosystem.

## Architecture and Design

- **Datasets & discretisation**: immutable [`DiscreteDataset`](@ref) (preserving explicit
  `missing` entries for EM), [`ContinuousDataset`](@ref), and [`HybridDataset`](@ref),
  plus [`discretize_data`](@ref) supporting `:equal_width`, `:equal_frequency`,
  Fayyad & Irani (1993) supervised entropy–MDL (`:mdl`), and Hartemink (2001)
  mutual-information-preserving bin merging (`:hartemink`).
- **DAG & Markov equivalence primitives**: immutable [`BNGraph`](@ref) and
  [`CPDAG`](@ref) with [`markov_blanket`](@ref), [`moral_graph`](@ref), exact ancestral
  [`d_separated`](@ref), [`v_structures`](@ref), Chickering (1995) [`cpdag`](@ref),
  Dor & Tarsi (1992) [`cpdag_to_dag`](@ref), [`markov_equivalent`](@ref),
  [`structural_hamming_distance`](@ref), and [`dag_f1_score`](@ref).
- **Decomposable scoring & structure learning**:
  - [`bn_score`](@ref) and [`local_score`](@ref) for discrete (`:bic`, `:aic`, `:bdeu`,
    `:k2`, `:loglik`), Linear-Gaussian (`:bic_g`, `:aic_g`, `:loglik_g`, Kuipers–Moffa–Heckerman
    `:bge`), and hybrid CLG (`:bic_cg`, `:aic_cg`, `:loglik_cg`) networks.
  - Score-based [`learn_hc`](@ref), [`learn_tabu`](@ref), and Chickering (2002)
    [`learn_ges`](@ref); constraint-based Colombo & Maathuis (2014) [`learn_pc`](@ref)
    with [`ci_test`](@ref) (`:g2` / `:mi`, `:x2`, `:fisher_z`); and Scutari & Nagarajan
    (2013) [`bootstrap_structure`](@ref) / [`averaged_network`](@ref).
- **Parameter estimation, missing data, continuous/hybrid & credal BNs**:
  - [`fit_bn_mle`](@ref), Dirichlet-conjugate [`fit_bn_bayes`](@ref) /
    [`update_bn_bayes`](@ref), and exact Variable-Elimination [`fit_bn_em`](@ref) for
    missing observations and latent discrete nodes.
  - [`fit_gaussian_bn`](@ref) with exact induced joint MVN [`gaussian_bn_joint`](@ref),
    Lauritzen & Wermuth (1989) [`fit_clg_bn`](@ref), and nonparametric Gaussian copula
    [`fit_copula_bn`](@ref).
  - Walley (1996) / Zaffalon (2002) Imprecise Dirichlet Model [`fit_credal_bn`](@ref),
    exact de Campos–Huete–Moral [`credal_extreme_points`](@ref), and strong-extension
    [`credal_marginal_bounds`](@ref).
- **Ecosystem weak-dependency extensions** (zero-overwrite `Base.get_extension` dispatch):
  - `BayesianNetworks`: [`to_bayes_model`](@ref) and [`from_bayes_model`](@ref).
  - `FiniteKernels`: [`cpt_to_finite_kernel`](@ref) and [`bn_to_finite_kernels`](@ref)
    (including exact rational counts).
  - `DecisionAnalysis`: [`to_credal_set`](@ref) and [`credal_marginal_set`](@ref).
  - `ResilienceCore`: `derivation_events`, `derivation_ledger`, and
    [`discretization_coarsening_bound`](@ref) (`coarsening_bound`).

See the [Categorical Blueprint](categorical.md) for the algebraic laws linking learned
networks to the Markov categories **FinStoch** and **Gauss**, Dirichlet monoid actions,
and lax-monoidal credal bounds.

## Quick Start

```jldoctest
julia> using BayesianNetworkLearning, Random

julia> dag = BNGraph([:Rain, :Runoff, :Algae], [:Rain => :Runoff, :Runoff => :Algae]);

julia> d_separated(dag, :Rain, :Algae, [:Runoff])
true

julia> rng = Xoshiro(1);

julia> rain = rand(rng, [:dry, :wet], 400);

julia> runoff = [r === :dry ? (rand(rng) < 0.85 ? :low : :high) : (rand(rng) < 0.15 ? :low : :high) for r in rain];

julia> algae = [u === :low ? (rand(rng) < 0.9 ? :clear : :bloom) : (rand(rng) < 0.1 ? :clear : :bloom) for u in runoff];

julia> ds = DiscreteDataset((; Rain=rain, Runoff=runoff, Algae=algae));

julia> res = learn_hc(ds; score=:bic);

julia> structural_hamming_distance(res, dag)
0

julia> fit = fit_bn_bayes(res, ds; iss=1.0);

julia> round(bn_marginal(fit, :Algae; evidence=Dict(:Rain => :wet))[1]; digits=3) > 0.7
true
```
