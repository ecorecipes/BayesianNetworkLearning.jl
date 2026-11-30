module BayesianNetworkLearningBayesianNetworksExt

using BayesianNetworkLearning: BayesianNetworkLearning, BNGraph, DiscreteBNFit, DiscreteCPT,
                               ParameterLearningError
using BayesianNetworks: BayesianNetworks, BayesModel, bayesnet, bind_cpt, has_semantics,
                        kernel, parents, states, syntax, variable_name, variable_names
using BayesianNetworks: cpt as fk_cpt

function _to_bayes_model(fit::DiscreteBNFit;
                         extras::AbstractDict=Dict{Symbol,Any}())
    vars = Pair{Symbol,Vector{Symbol}}[nm => copy(fit.cpts[nm].states)
                                       for nm in fit.dag.names]
    mechs = Pair{Symbol,Vector{Symbol}}[nm => copy(fit.cpts[nm].parents)
                                        for nm in fit.dag.names]
    bn = bayesnet(vars...; mechanisms=mechs, closed=true)
    meta = Dict{Symbol,Any}(:source => :BayesianNetworkLearning,
                            :method => fit.method,
                            :iss => fit.iss,
                            :n_obs => fit.n_obs,
                            :loglik => fit.loglik)
    for (k, v) in pairs(extras)
        meta[Symbol(k)] = v
    end
    m = BayesModel(bn; extras=meta)
    for nm in fit.dag.names
        m = bind_cpt(m, nm => fit.cpts[nm].probs)
    end
    return m
end

function _from_bayes_model(m::BayesModel)
    has_semantics(m) ||
        throw(ParameterLearningError("BayesModel has missing kernels; bind all CPTs before calling from_bayes_model"))
    syn = syntax(m)
    nms = variable_names(syn)
    edges = Pair{Symbol,Symbol}[]
    for nm in nms
        for pid in parents(syn, nm)
            push!(edges, variable_name(syn, pid) => nm)
        end
    end
    dag = BNGraph(nms, edges)
    cpts = Dict{Symbol,DiscreteCPT}()
    for nm in nms
        k = kernel(m, nm)
        tbl = Array{Float64}(fk_cpt(k))
        pa_names = Symbol[variable_name(syn, pid) for pid in parents(syn, nm)]
        st = collect(Symbol, states(syn, nm))
        pstates = Vector{Vector{Symbol}}([collect(Symbol, states(syn, p))
                                          for p in pa_names])
        cpts[nm] = DiscreteCPT(nm, pa_names, st, pstates, tbl, zeros(Float64, size(tbl)),
                               nothing, zeros(Float64, size(tbl)))
    end
    return DiscreteBNFit(dag, cpts, :imported, 0.0, 0, NaN, Float64[], Float64[], true,
                         Dict{Symbol,Any}(:imported_from => :BayesianNetworks))
end

end # module BayesianNetworkLearningBayesianNetworksExt
