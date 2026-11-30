module BayesianNetworkLearningDecisionAnalysisExt

using BayesianNetworkLearning: BayesianNetworkLearning, CredalBNFit, CredalMarginalResult,
                               credal_extreme_points, credal_marginal_bounds
using DecisionAnalysis: DecisionAnalysis, CredalSet

function _to_credal_set(cbn::CredalBNFit, node::Symbol, parent_config=();
                        exact::Bool=false)
    haskey(cbn.cpts, node) ||
        throw(ArgumentError("unknown node :$node in CredalBNFit (available: $(cbn.dag.names))"))
    pts = credal_extreme_points(cbn, node, parent_config; exact)
    return CredalSet(cbn.cpts[node].states, pts)
end

function _to_credal_set(res::CredalMarginalResult; use_interval_hull::Bool=false)
    pts = use_interval_hull ? credal_extreme_points(res.lower, res.upper) : res.vertices
    return CredalSet(res.states, pts)
end

function _credal_marginal_set(cbn::CredalBNFit, query::Symbol;
                              evidence::AbstractDict=Dict{Symbol,Symbol}(),
                              use_interval_hull::Bool=false,
                              kwargs...)
    res = credal_marginal_bounds(cbn, query; evidence, kwargs...)
    return _to_credal_set(res; use_interval_hull)
end

end # module BayesianNetworkLearningDecisionAnalysisExt
