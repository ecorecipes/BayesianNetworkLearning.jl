using JET
using BayesianNetworkLearning
using Test

@testset "JET static analysis" begin
    JET.test_package(BayesianNetworkLearning; target_modules = (BayesianNetworkLearning,), toplevel_logger = nothing)
end
