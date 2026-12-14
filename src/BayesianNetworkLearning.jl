"""
    BayesianNetworkLearning

Structure learning, parameter estimation, missing-data Expectation–Maximisation,
continuous Linear-Gaussian, Conditional Linear Gaussian (CLG) hybrid, Gaussian copula,
and Imprecise Dirichlet Model (IDM) Credal Bayesian networks in Julia 1.13 for the
`ecorecipes` ecosystem.

Provides:
- **Tabular datasets & discretisation**: [`DiscreteDataset`](@ref),
  [`ContinuousDataset`](@ref), [`HybridDataset`](@ref), [`DiscretizationResult`](@ref),
  and [`discretize_data`](@ref) (`:equal_width`, `:equal_frequency`, Fayyad–Irani `:mdl`,
  and Hartemink `:hartemink`).
- **DAG & Markov equivalence primitives**: [`BNGraph`](@ref), [`CPDAG`](@ref),
  [`markov_blanket`](@ref), [`moral_graph`](@ref), [`d_separated`](@ref),
  [`v_structures`](@ref), Chickering (1995) [`cpdag`](@ref), Dor–Tarsi (1992)
  [`cpdag_to_dag`](@ref), [`markov_equivalent`](@ref),
  [`structural_hamming_distance`](@ref), and [`dag_f1_score`](@ref).
- **Decomposable network scoring**: [`local_score`](@ref) and [`bn_score`](@ref)
  (`:bic`, `:aic`, `:bdeu`, `:k2`, `:loglik`, `:bic_g`, `:aic_g`, `:loglik_g`, `:bge`,
  `:bic_cg`, `:aic_cg`, `:loglik_cg`).
- **Structure learning & stability**: [`ci_test`](@ref) (`:g2`, `:mi`, `:x2`, `:fisher_z`),
  [`learn_hc`](@ref), [`learn_tabu`](@ref), Chickering (2002) [`learn_ges`](@ref),
  Colombo & Maathuis (2014) [`learn_pc`](@ref), and Scutari & Nagarajan (2013)
  [`bootstrap_structure`](@ref) / [`averaged_network`](@ref).
- **Parameter learning & missing data**: [`DiscreteCPT`](@ref), [`DiscreteBNFit`](@ref),
  [`fit_bn_mle`](@ref), [`fit_bn_bayes`](@ref), [`update_bn_bayes`](@ref),
  [`fit_bn_em`](@ref), [`bn_loglikelihood`](@ref), [`bn_marginal`](@ref),
  [`bn_joint_distribution`](@ref), [`predict_node`](@ref), and [`sample_bn`](@ref).
- **Continuous, hybrid CLG & copula BNs**: [`GaussianBNFit`](@ref),
  [`fit_gaussian_bn`](@ref), [`gaussian_bn_joint`](@ref), [`CLGBNFit`](@ref),
  [`fit_clg_bn`](@ref), [`CopulaBNFit`](@ref), [`fit_copula_bn`](@ref), and
  [`copula_correlation`](@ref).
- **Credal Bayesian networks (IDM)**: [`CredalCPT`](@ref), [`CredalBNFit`](@ref),
  [`fit_credal_bn`](@ref), [`credal_extreme_points`](@ref), and
  [`credal_marginal_bounds`](@ref).
- **Ecosystem adapters & weak-dependency extensions**: [`BNInterventionAction`](@ref) and
  [`BNDecisionModel`](@ref) (`EcologicalInterfaces`), plus optional extensions for
  `BayesianNetworks` ([`to_bayes_model`](@ref), [`from_bayes_model`](@ref)),
  `FiniteKernels` ([`cpt_to_finite_kernel`](@ref), [`bn_to_finite_kernels`](@ref)),
  `DecisionAnalysis` ([`to_credal_set`](@ref), [`credal_marginal_set`](@ref)), and
  `ResilienceCore` (`derivation_events`, `derivation_ledger`, `coarsening_bound`,
  [`discretization_coarsening_bound`](@ref)).
"""
module BayesianNetworkLearning

using Distributions: Chisq, Dirichlet, Normal, ccdf, cdf, quantile
using EcologicalInterfaces: EcologicalInterfaces, AbstractEcologicalAction, NoIntervention,
    apply_action, draw_weights, no_intervention, outcome,
    parameter_draws, simulate, with_parameters
using Graphs: Graphs
import Graphs: has_edge
using LinearAlgebra: Diagonal, I, Symmetric, cholesky, dot, eigen, issuccess, norm, qr
using Logging: @warn
using Random: AbstractRNG, Xoshiro
using SpecialFunctions: loggamma
using Statistics: cor, mean, std
using StatsBase: tiedrank
using Tables: Tables

# Exceptions
export BNLearningError, StructureLearningError, ParameterLearningError,
    MissingBNLearningExtensionError

# Data representations & discretisation
export DiscreteDataset, ContinuousDataset, HybridDataset, DiscretizationResult
export n_observations, n_variables, variable_names, variable_states, variable_values,
    is_complete, complete_cases, mask_missing, repeat_observations, discretize_data

# DAG & equivalence-class primitives
export BNGraph, CPDAG
export is_acyclic, n_nodes, node_names, has_edge, edges_list, n_edges,
    directed_edges, undirected_edges, parents, children, ancestors, descendants,
    topological_order, markov_blanket, moral_graph, d_separated, v_structures,
    cpdag, cpdag_to_dag, markov_equivalent, structural_hamming_distance, dag_f1_score

# Decomposable network scoring
export local_score, bn_score

# Conditional independence & structure learning
export CITestResult, StructureLearningResult, ArcStrengthResult
export ci_test, learn_hc, learn_tabu, learn_ges, learn_pc,
    bootstrap_structure, averaged_network

# Discrete parameter learning, EM & inference
export DiscreteCPT, DiscreteBNFit
export node_cpt, cpt_probabilities, cpt_states, cpt_parents
export fit_bn_mle, fit_bn_bayes, update_bn_bayes, fit_bn_em,
    bn_loglikelihood, bn_marginal, bn_joint_distribution, predict_node, sample_bn

# Continuous Linear-Gaussian, Hybrid CLG & Gaussian Copula BNs
export GaussianNodeFit, GaussianBNFit, CLGNodeFit, CLGBNFit, CopulaBNFit
export node_fit, clg_regimes
export fit_gaussian_bn, gaussian_bn_joint, gaussian_loglikelihood, sample_gaussian_bn,
    fit_clg_bn, clg_loglikelihood, sample_clg_bn,
    fit_copula_bn, copula_correlation, sample_copula_bn

# Credal Bayesian networks & Imprecise Dirichlet Model
export CredalCPT, CredalBNFit, CredalMarginalResult
export fit_credal_bn, credal_extreme_points, credal_marginal_bounds

# Ecosystem adapters & weak-dependency extension stubs
export BNInterventionAction, BNDecisionModel
export to_bayes_model, from_bayes_model,
    cpt_to_finite_kernel, bn_to_finite_kernels,
    to_credal_set, credal_marginal_set,
    discretization_coarsening_bound

include("errors.jl")
include("data.jl")
include("dag.jl")
include("scoring.jl")
include("structure.jl")
include("parameters.jl")
include("continuous_hybrid.jl")
include("credal.jl")
include("interfaces.jl")

end # module BayesianNetworkLearning
