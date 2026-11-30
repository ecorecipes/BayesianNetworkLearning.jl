# Ecosystem adapters (EcologicalInterfaces verbs, typed BN management interventions),
# zero-overwrite weak-dependency extension stubs (Base.get_extension), Tables.jl
# interfaces, and plain-text Base.show formatting.

# ==============================================================================
# 1. EcologicalInterfaces Adapters (BNInterventionAction & BNDecisionModel)
# ==============================================================================

"""
    BNInterventionAction(name, interventions; cost = 0.0)

An `EcologicalInterfaces.AbstractEcologicalAction` representing a hard Pearl `do`-intervention
on a discrete Bayesian network, clamping each variable in `interventions::Dict{Symbol,Symbol}`
to a fixed management state (mutilating its incoming edges) at cost `cost >= 0`.
"""
struct BNInterventionAction <: AbstractEcologicalAction
    name::Symbol
    interventions::Dict{Symbol,Symbol}
    cost::Float64

    function BNInterventionAction(name::Union{Symbol,AbstractString},
                                  interventions::AbstractDict;
                                  cost::Real=0.0)
        cf = Float64(cost)
        (isfinite(cf) && cf >= 0.0) ||
            throw(ArgumentError("cost must be finite and nonnegative, got $cost"))
        iv = Dict{Symbol,Symbol}(Symbol(k) => _normalize_symbol(v)
                                 for (k, v) in pairs(interventions))
        return new(Symbol(name), iv, cf)
    end
end

"""
    BNDecisionModel(fit::DiscreteBNFit, target::Symbol;
                    evidence = Dict{Symbol,Symbol}(),
                    action = no_intervention,
                    parameters = NamedTuple())

Immutable decision-ready ecological management problem wrapping a learned
[`DiscreteBNFit`](@ref), implementing all six `EcologicalInterfaces` adapter verbs
(`with_parameters`, `apply_action`, `simulate`, `outcome`, `parameter_draws`,
`draw_weights`) without depending on `DecisionAnalysis.jl`.

Applying a [`BNInterventionAction`](@ref) executes a hard Pearl `do`-intervention on the
intervened nodes (replacing their CPTs with point masses and severing incoming arcs) and
computes the exact post-intervention marginal distribution of `target`.
"""
struct BNDecisionModel{A,P<:NamedTuple}
    fit::DiscreteBNFit
    target::Symbol
    evidence::Dict{Symbol,Symbol}
    action::A
    parameters::P

    function BNDecisionModel(fit::DiscreteBNFit, target::Symbol;
                             evidence::AbstractDict=Dict{Symbol,Symbol}(),
                             action::A=no_intervention,
                             parameters::P=NamedTuple()) where {A,P<:NamedTuple}
        haskey(fit.cpts, target) ||
            throw(ArgumentError("unknown target node :$target (available: $(fit.dag.names))"))
        ev = Dict{Symbol,Symbol}(Symbol(k) => _normalize_symbol(v)
                                 for (k, v) in pairs(evidence))
        return new{A,P}(fit, target, ev, action, parameters)
    end
end

function _intervene_bn_fit(fit::DiscreteBNFit, interventions::Dict{Symbol,Symbol})
    isempty(interventions) && return fit
    dag = fit.dag
    n = length(dag.names)
    new_adj = copy(dag.adj)
    new_cpts = Dict{Symbol,DiscreteCPT}()
    for nm in dag.names
        if haskey(interventions, nm)
            vi = _node_idx(dag, nm)
            for u in 1:n
                new_adj[u, vi] = false
            end
            old = fit.cpts[nm]
            st_target = interventions[nm]
            si = findfirst(==(st_target), old.states)
            si === nothing &&
                throw(ArgumentError("unknown intervention state :$st_target for :$nm (states: $(old.states))"))
            pr = zeros(Float64, length(old.states))
            pr[si] = 1.0
            new_cpts[nm] = DiscreteCPT(nm, Symbol[], old.states, Vector{Symbol}[],
                                       pr, zeros(Float64, length(old.states)), nothing,
                                       zeros(Float64, length(old.states)))
        else
            new_cpts[nm] = fit.cpts[nm]
        end
    end
    new_dag = BNGraph(dag.names, new_adj)
    return DiscreteBNFit(new_dag, new_cpts, fit.method, fit.iss, fit.n_obs, fit.loglik,
                         fit.em_history, fit.em_objective_history, fit.converged,
                         copy(fit.structure_metadata))
end

function EcologicalInterfaces.with_parameters(prob::BNDecisionModel, θ::NamedTuple)
    # Support overriding CPTs via `θ.cpts::Dict{Symbol,Array{Float64}}` or `θ.fit::DiscreteBNFit`
    new_fit = if haskey(θ, :fit) && θ.fit isa DiscreteBNFit
        θ.fit
    elseif haskey(θ, :cpts) && θ.cpts isa AbstractDict
        updated = copy(prob.fit.cpts)
        for (nm, pr) in pairs(θ.cpts)
            old = updated[Symbol(nm)]
            updated[Symbol(nm)] = DiscreteCPT(old.node, old.parents, old.states,
                                              old.parent_states, Array{Float64}(pr),
                                              old.counts, old.exact_counts, old.alpha)
        end
        DiscreteBNFit(prob.fit.dag, updated, prob.fit.method, prob.fit.iss, prob.fit.n_obs,
                      prob.fit.loglik, prob.fit.em_history, prob.fit.em_objective_history,
                      prob.fit.converged, copy(prob.fit.structure_metadata))
    else
        prob.fit
    end
    return BNDecisionModel(new_fit, prob.target; evidence=prob.evidence,
                           action=prob.action, parameters=merge(prob.parameters, θ))
end

function EcologicalInterfaces.apply_action(prob::BNDecisionModel, ::NoIntervention)
    return prob
end

function EcologicalInterfaces.apply_action(prob::BNDecisionModel,
                                           action::AbstractEcologicalAction)
    return BNDecisionModel(prob.fit, prob.target; evidence=prob.evidence,
                           action=action, parameters=prob.parameters)
end

function EcologicalInterfaces.simulate(prob::BNDecisionModel; rng::AbstractRNG=Xoshiro(1))
    _ = rng # exact variable elimination evaluation
    a = prob.action
    cost = 0.0
    eff_fit = if a isa NoIntervention
        prob.fit
    elseif a isa BNInterventionAction
        cost = a.cost
        _intervene_bn_fit(prob.fit, a.interventions)
    else
        throw(ArgumentError("unsupported action type $(typeof(a)) for BNDecisionModel"))
    end
    # Exclude intervened nodes from passive evidence to avoid conflicting hard constraints
    ev_use = Dict{Symbol,Symbol}()
    iv_keys = a isa BNInterventionAction ? keys(a.interventions) : ()
    for (k, v) in prob.evidence
        (k in iv_keys) || (ev_use[k] = v)
    end
    marg = bn_marginal(eff_fit, prob.target; evidence=ev_use)
    states = eff_fit.cpts[prob.target].states
    return (; target=prob.target, states, probs=marg, cost)
end

function EcologicalInterfaces.outcome(::BNDecisionModel, sol::NamedTuple)
    ks = Tuple(vcat([Symbol("p_", s) for s in sol.states], [:cost]))
    vs = Tuple(vcat(sol.probs, [sol.cost]))
    return NamedTuple{ks}(vs)
end

function EcologicalInterfaces.draw_weights(::DiscreteBNFit; n_draws::Integer=200)
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    return fill(1.0 / nd, nd)
end

function EcologicalInterfaces.parameter_draws(fit::DiscreteBNFit;
                                              n_draws::Integer=200,
                                              rng::AbstractRNG=Xoshiro(1))
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    draws = Vector{Dict{Symbol,Array{Float64}}}(undef, nd)
    for d in 1:nd
        cpt_draw = Dict{Symbol,Array{Float64}}()
        for nm in fit.dag.names
            c = fit.cpts[nm]
            dims = size(c.probs)
            r = dims[end]
            q = div(length(c.probs), r)
            pr = similar(c.probs)
            for cfg in 1:q
                conc = Float64[max(1e-6,
                                   c.counts[cfg + (k - 1) * q] +
                                   c.alpha[cfg + (k - 1) * q]) for k in 1:r]
                sample_p = rand(rng, Dirichlet(conc))
                for k in 1:r
                    pr[cfg + (k - 1) * q] = sample_p[k]
                end
            end
            cpt_draw[nm] = pr
        end
        draws[d] = cpt_draw
    end
    return (; cpts=draws)
end

# ==============================================================================
# 2. Zero-Overwrite Weak-Dependency Extension Stubs (`Base.get_extension`)
# ==============================================================================

"""
    to_bayes_model(fit::DiscreteBNFit; extras = Dict{Symbol,Any}())

Convert a learned [`DiscreteBNFit`](@ref) directly into a `BayesianNetworks.BayesModel`
with all mechanisms and `FiniteKernel` CPTs bound and provenance recorded in `extras`.

Requires `using BayesianNetworks` (extension `BayesianNetworkLearningBayesianNetworksExt`).
"""
function to_bayes_model(args...; kwargs...)
    ext = Base.get_extension(BayesianNetworkLearning,
                             :BayesianNetworkLearningBayesianNetworksExt)
    ext === nothing &&
        throw(MissingBNLearningExtensionError(:to_bayes_model, :BayesianNetworks))
    return ext._to_bayes_model(args...; kwargs...)
end

"""
    from_bayes_model(model) -> DiscreteBNFit

Extract the DAG structure and bound conditional probability tables from a
`BayesianNetworks.BayesModel` into a [`DiscreteBNFit`](@ref).

Requires `using BayesianNetworks` (extension `BayesianNetworkLearningBayesianNetworksExt`).
"""
function from_bayes_model(args...; kwargs...)
    ext = Base.get_extension(BayesianNetworkLearning,
                             :BayesianNetworkLearningBayesianNetworksExt)
    ext === nothing &&
        throw(MissingBNLearningExtensionError(:from_bayes_model, :BayesianNetworks))
    return ext._from_bayes_model(args...; kwargs...)
end

"""
    cpt_to_finite_kernel(cpt::DiscreteCPT; exact = false)

Convert a learned [`DiscreteCPT`](@ref) into a `FiniteKernels.FiniteKernel` stochastic
transition kernel. When `exact = true` and exact integer counts are present, constructs an
exact `FiniteKernel{Rational{Int}}` from empirical/Dirichlet counts.

Requires `using FiniteKernels` (extension `BayesianNetworkLearningFiniteKernelsExt`).
"""
function cpt_to_finite_kernel(args...; kwargs...)
    ext = Base.get_extension(BayesianNetworkLearning,
                             :BayesianNetworkLearningFiniteKernelsExt)
    ext === nothing &&
        throw(MissingBNLearningExtensionError(:cpt_to_finite_kernel, :FiniteKernels))
    return ext._cpt_to_finite_kernel(args...; kwargs...)
end

"""
    bn_to_finite_kernels(fit::DiscreteBNFit; exact = false) -> Dict{Symbol,FiniteKernel}

Lift every conditional probability table of a learned [`DiscreteBNFit`](@ref) into a
dictionary mapping each variable name to its `FiniteKernels.FiniteKernel`.

Requires `using FiniteKernels` (extension `BayesianNetworkLearningFiniteKernelsExt`).
"""
function bn_to_finite_kernels(args...; kwargs...)
    ext = Base.get_extension(BayesianNetworkLearning,
                             :BayesianNetworkLearningFiniteKernelsExt)
    ext === nothing &&
        throw(MissingBNLearningExtensionError(:bn_to_finite_kernels, :FiniteKernels))
    return ext._bn_to_finite_kernels(args...; kwargs...)
end

"""
    to_credal_set(cbn::CredalBNFit, node::Symbol, parent_config = (); exact = false)
    to_credal_set(res::CredalMarginalResult; use_interval_hull = false)

Lift an Imprecise Dirichlet Model conditional probability interval slice (or a propagated
[`CredalMarginalResult`](@ref)) directly into a `DecisionAnalysis.CredalSet` via exact
extreme-point vertex enumeration.

Requires `using DecisionAnalysis` (extension `BayesianNetworkLearningDecisionAnalysisExt`).
"""
function to_credal_set(args...; kwargs...)
    ext = Base.get_extension(BayesianNetworkLearning,
                             :BayesianNetworkLearningDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingBNLearningExtensionError(:to_credal_set, :DecisionAnalysis))
    return ext._to_credal_set(args...; kwargs...)
end

"""
    credal_marginal_set(cbn::CredalBNFit, query::Symbol;
                        evidence = Dict{Symbol,Symbol}(), kwargs...)

Propagate credal CPT intervals in `cbn` to obtain the marginal or conditional credal set
over `query` given `evidence`, returned directly as a `DecisionAnalysis.CredalSet`.

Requires `using DecisionAnalysis` (extension `BayesianNetworkLearningDecisionAnalysisExt`).
"""
function credal_marginal_set(args...; kwargs...)
    ext = Base.get_extension(BayesianNetworkLearning,
                             :BayesianNetworkLearningDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingBNLearningExtensionError(:credal_marginal_set, :DecisionAnalysis))
    return ext._credal_marginal_set(args...; kwargs...)
end

"""
    discretization_coarsening_bound(fine_fit, discrete_fit::DiscreteBNFit,
                                    disc::DiscretizationResult;
                                    metric = :tv, n_mc = 20_000, rng = Xoshiro(1),
                                    fine_model = :continuous_bn,
                                    coarse_model = :discrete_bn, note = "")

Construct a `ResilienceCore.CoarseningBound` quantifying the KL divergence, Pinsker upper
bound, and total-variation / L1 discrepancy between a continuous ([`GaussianBNFit`](@ref),
[`CopulaBNFit`](@ref)) or hybrid ([`CLGBNFit`](@ref)) Bayesian network pushed forward
through `disc.breaks` and its discretised [`DiscreteBNFit`](@ref) approximation.

Requires `using ResilienceCore` (extension `BayesianNetworkLearningResilienceCoreExt`).
"""
function discretization_coarsening_bound(args...; kwargs...)
    ext = Base.get_extension(BayesianNetworkLearning,
                             :BayesianNetworkLearningResilienceCoreExt)
    ext === nothing &&
        throw(MissingBNLearningExtensionError(:discretization_coarsening_bound,
                                              :ResilienceCore))
    return ext._discretization_coarsening_bound(args...; kwargs...)
end

# ==============================================================================
# 3. Tables.jl Interfaces
# ==============================================================================

Tables.istable(::Type{DiscreteDataset}) = true
Tables.columnaccess(::Type{DiscreteDataset}) = true
function Tables.columns(d::DiscreteDataset)
    syms = Tuple(d.names)
    cols = Tuple(begin
                     st = d.states[j]
                     col_codes = view(d.codes, :, j)
                     if d.has_missing
                         Union{Missing,Symbol}[c == 0 ? missing : st[c] for c in col_codes]
                     else
                         Symbol[st[c] for c in col_codes]
                     end
                 end
                 for j in eachindex(d.names))
    return NamedTuple{syms}(cols)
end

Tables.istable(::Type{ContinuousDataset}) = true
Tables.columnaccess(::Type{ContinuousDataset}) = true
function Tables.columns(d::ContinuousDataset)
    syms = Tuple(d.names)
    cols = Tuple(collect(d.data[:, j]) for j in eachindex(d.names))
    return NamedTuple{syms}(cols)
end

Tables.istable(::Type{HybridDataset}) = true
Tables.columnaccess(::Type{HybridDataset}) = true
function Tables.columns(d::HybridDataset)
    syms = Tuple(d.names)
    cols = Tuple(begin
                     nm = d.names[j]
                     if d.is_discrete[j]
                         st = d.discrete_states[nm]
                         cd = d.discrete_codes[nm]
                         if d.has_missing
                             Union{Missing,Symbol}[c == 0 ? missing : st[c] for c in cd]
                         else
                             Symbol[st[c] for c in cd]
                         end
                     else
                         copy(d.continuous_values[nm])
                     end
                 end
                 for j in eachindex(d.names))
    return NamedTuple{syms}(cols)
end

Tables.istable(::Type{ArcStrengthResult}) = true
Tables.rowaccess(::Type{ArcStrengthResult}) = true
Tables.rows(res::ArcStrengthResult) = copy(res.arcs)

# ==============================================================================
# 4. Plain-Text Base.show Formatting (no emojis, <= 80 columns)
# ==============================================================================

function _fmt_num(x::Real; digits::Int=4)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function Base.show(io::IO, ::MIME"text/plain", d::DiscreteDataset)
    miss_str = d.has_missing ? ", has_missing=true" : ""
    println(io, "DiscreteDataset (", n_observations(d), " obs x ", n_variables(d),
            " vars", miss_str, ")")
    for (j, nm) in enumerate(d.names)
        j > 8 && (println(io, "  ... (", n_variables(d) - 8, " more)"); break)
        print(io, "  :", nm, " (", length(d.states[j]), " states: ", d.states[j], ")")
        j < min(8, n_variables(d)) && println(io)
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", d::ContinuousDataset)
    print(io, "ContinuousDataset (", n_observations(d), " obs x ", n_variables(d),
          " vars: ", d.names, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", d::HybridDataset)
    nd = count(d.is_discrete)
    nc = length(d.is_discrete) - nd
    print(io, "HybridDataset (", d.n_obs, " obs x ", length(d.names), " vars: ",
          nd, " discrete, ", nc, " continuous)")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", g::BNGraph)
    print(io, "BNGraph (", n_nodes(g), " nodes, ", n_edges(g), " directed edges)")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", c::CPDAG)
    print(io, "CPDAG (", n_nodes(c), " nodes, ", length(directed_edges(c)),
          " directed, ", length(undirected_edges(c)), " undirected edges)")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", res::StructureLearningResult)
    sc_str = isnan(res.score) ? "n/a" : _fmt_num(res.score; digits=3)
    print(io, "StructureLearningResult (alg=:", res.algorithm, ", score=:", res.score_type,
          " (", sc_str, "), ", n_nodes(res.dag), " nodes, ", n_edges(res.dag),
          " edges, evals=", res.n_evals, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", res::CITestResult)
    print(io, "CITestResult (:", res.x, " _|_ :", res.y,
          isempty(res.z) ? "" : string(" | ", res.z), ", test=:", res.test, ", stat=",
          _fmt_num(res.statistic; digits=4), ", p=", _fmt_num(res.p_value; digits=4),
          ", indep=", res.independent, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::DiscreteBNFit)
    print(io, "DiscreteBNFit (method=:", fit.method, ", ", n_nodes(fit.dag), " nodes, ",
          n_edges(fit.dag), " edges, n_obs=", fit.n_obs, ", logLik=",
          _fmt_num(fit.loglik; digits=3), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::GaussianBNFit)
    print(io, "GaussianBNFit (", n_nodes(fit.dag), " nodes, ", n_edges(fit.dag),
          " edges, n_obs=", fit.n_obs, ", logLik=", _fmt_num(fit.loglik; digits=3),
          ", BIC=", _fmt_num(fit.bic; digits=3), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::CLGBNFit)
    nd = count(fit.is_discrete)
    nc = length(fit.is_discrete) - nd
    print(io, "CLGBNFit (", nd, " discrete, ", nc, " continuous nodes; ", n_edges(fit.dag),
          " edges, n_obs=", fit.n_obs, ", logLik=", _fmt_num(fit.loglik; digits=3), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::CopulaBNFit)
    print(io, "CopulaBNFit (method=:", fit.score_method, ", ", n_nodes(fit.dag),
          " nodes, ", n_edges(fit.dag), " edges, n_obs=", fit.n_obs, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::CredalBNFit)
    print(io, "CredalBNFit (IDM s=", _fmt_num(fit.s; digits=3), ", ", n_nodes(fit.dag),
          " nodes, ", n_edges(fit.dag), " edges, n_obs=", fit.n_obs, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", res::CredalMarginalResult)
    println(io, "CredalMarginalResult (:", res.node, ", s=", _fmt_num(res.s; digits=3),
            ", exact=", res.exact, ", vertices=", length(res.vertices), ")")
    for (i, st) in enumerate(res.states)
        print(io, "  :", st, " in [", _fmt_num(res.lower[i]; digits=4), ", ",
              _fmt_num(res.upper[i]; digits=4), "]")
        i < length(res.states) && println(io)
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", res::ArcStrengthResult)
    print(io, "ArcStrengthResult (method=:", res.method, ", n_boot=", res.n_boot,
          ", ", length(res.names), " nodes, ", length(res.arcs), " candidate arcs)")
    return nothing
end
