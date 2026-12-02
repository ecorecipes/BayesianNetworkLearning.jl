using Test
using BayesianNetworkLearning
using EcologicalInterfaces
using Graphs
using LinearAlgebra
using Random
using Statistics
using Tables

@testset "BayesianNetworkLearning" begin
    # Must run BEFORE loading weak-dependency packages so MissingBNLearningExtensionError
    # stubs are genuinely exercised.
    include("test_extension_stubs.jl")

    using BayesianNetworks: BayesianNetworks
    using DecisionAnalysis: DecisionAnalysis
    using FiniteKernels: FiniteKernels
    using JSON: JSON
    using ResilienceCore: ResilienceCore

    include("test_data_and_dag.jl")
    include("test_scoring_and_structure.jl")
    include("test_parameters_and_em.jl")
    include("test_continuous_hybrid_copula.jl")
    include("test_credal.jl")
    include("test_extensions.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
