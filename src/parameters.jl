# Discrete Bayesian network parameter learning (MLE, Dirichlet-conjugate Bayes with
# sequential conjugate updating, and exact Variable-Elimination EM for incomplete/latent data),
# exact marginal/conditional inference, prediction, and topological forward sampling.

# ==============================================================================
# 1. Core Discrete CPT & Fit Types
# ==============================================================================

"""
    DiscreteCPT(node, parents, states, parent_states, probs, counts, exact_counts, alpha)
    DiscreteCPT(node, states, probs; parents = Symbol[], parent_states = Vector{Symbol}[],
                counts = nothing, exact_counts = nothing, alpha = nothing)
    DiscreteCPT(; node, states, probs, parents = Symbol[], parent_states = Vector{Symbol}[],
                counts = nothing, exact_counts = nothing, alpha = nothing)

Immutable conditional probability table for discrete variable `node` given ordered
`parents`.

Axis convention (matching `FiniteKernels.cpt` and `BayesianNetworks.bind_cpt`):
`size(probs) == (length.(parent_states)..., length(states))`, normalised to sum to 1 over
the **last** axis (a 1D probability vector for a root node).

When constructing a specified (ground-truth or elicited) CPT, prefer the keyword or
3-argument form, which defaults `counts` and `alpha` to zero arrays matching `size(probs)`
and `exact_counts` to `nothing`.
"""
struct DiscreteCPT
    node::Symbol
    parents::Vector{Symbol}
    states::Vector{Symbol}
    parent_states::Vector{Vector{Symbol}}
    probs::Array{Float64}
    counts::Array{Float64}
    exact_counts::Union{Nothing, Array{Int}}
    alpha::Array{Float64}

    function DiscreteCPT(
            node::Symbol,
            parents::AbstractVector{Symbol},
            states::AbstractVector{Symbol},
            parent_states::AbstractVector{<:AbstractVector{Symbol}},
            probs::AbstractArray{<:Real},
            counts::AbstractArray{<:Real},
            exact_counts::Union{Nothing, AbstractArray{<:Integer}},
            alpha::AbstractArray{<:Real}
        )
        expected = (Tuple(length(ps) for ps in parent_states)..., length(states))
        size(probs) == expected ||
            throw(ParameterLearningError("CPT probs size $(size(probs)) != expected $expected for :$node"))
        size(counts) == expected ||
            throw(ParameterLearningError("CPT counts size $(size(counts)) != expected $expected for :$node"))
        size(alpha) == expected ||
            throw(ParameterLearningError("CPT alpha size $(size(alpha)) != expected $expected for :$node"))
        ec = if exact_counts === nothing
            nothing
        else
            size(exact_counts) == expected ||
                throw(ParameterLearningError("CPT exact_counts size $(size(exact_counts)) != expected $expected"))
            Array{Int}(exact_counts)
        end
        return new(
            node, collect(Symbol, parents), collect(Symbol, states),
            Vector{Vector{Symbol}}([collect(Symbol, ps) for ps in parent_states]),
            Array{Float64}(probs), Array{Float64}(counts), ec,
            Array{Float64}(alpha)
        )
    end
end

function DiscreteCPT(;
        node::Symbol,
        states::AbstractVector{Symbol},
        probs::AbstractArray{<:Real},
        parents::AbstractVector{Symbol} = Symbol[],
        parent_states::AbstractVector{<:AbstractVector{Symbol}} = Vector{Symbol}[],
        counts::Union{Nothing, AbstractArray{<:Real}} = nothing,
        exact_counts::Union{Nothing, AbstractArray{<:Integer}} = nothing,
        alpha::Union{Nothing, AbstractArray{<:Real}} = nothing,
    )
    c = counts === nothing ? zeros(Float64, size(probs)) : counts
    a = alpha === nothing ? zeros(Float64, size(probs)) : alpha
    return DiscreteCPT(node, parents, states, parent_states, probs, c, exact_counts, a)
end

function DiscreteCPT(
        node::Symbol,
        states::AbstractVector{Symbol},
        probs::AbstractArray{<:Real};
        parents::AbstractVector{Symbol} = Symbol[],
        parent_states::AbstractVector{<:AbstractVector{Symbol}} = Vector{Symbol}[],
        counts::Union{Nothing, AbstractArray{<:Real}} = nothing,
        exact_counts::Union{Nothing, AbstractArray{<:Integer}} = nothing,
        alpha::Union{Nothing, AbstractArray{<:Real}} = nothing,
    )
    return DiscreteCPT(;
        node, states, probs, parents, parent_states, counts, exact_counts, alpha
    )
end

"""
    DiscreteBNFit(dag, cpts; method = :specified, iss = 0.0, n_obs = 0, loglik = 0.0,
                  em_history = Float64[], em_objective_history = Float64[],
                  converged = true, structure_metadata = Dict{Symbol, Any}())
    DiscreteBNFit(; dag, cpts, ...)
    DiscreteBNFit(dag, cpts, method, iss, n_obs, loglik, em_history,
                  em_objective_history, converged, structure_metadata)

Immutable fitted discrete Bayesian network combining a [`BNGraph`](@ref) with learned
or specified [`DiscreteCPT`](@ref)s for every node.
"""
struct DiscreteBNFit
    dag::BNGraph
    cpts::Dict{Symbol, DiscreteCPT}
    method::Symbol
    iss::Float64
    n_obs::Int
    loglik::Float64
    em_history::Vector{Float64}
    em_objective_history::Vector{Float64}
    converged::Bool
    structure_metadata::Dict{Symbol, Any}
end

function DiscreteBNFit(
        dag::BNGraph,
        cpts::AbstractDict{Symbol, DiscreteCPT};
        method::Symbol = :specified,
        iss::Real = 0.0,
        n_obs::Integer = 0,
        loglik::Real = 0.0,
        em_history::AbstractVector{<:Real} = Float64[],
        em_objective_history::AbstractVector{<:Real} = Float64[],
        converged::Bool = true,
        structure_metadata::AbstractDict = Dict{Symbol, Any}(),
    )
    cpt_dict = Dict{Symbol, DiscreteCPT}()
    for nm in dag.names
        haskey(cpts, nm) ||
            throw(ParameterLearningError("missing DiscreteCPT for node :$nm"))
        cpt_dict[nm] = cpts[nm]
    end
    smeta = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in pairs(structure_metadata))
    return DiscreteBNFit(
        dag, cpt_dict, method, Float64(iss), Int(n_obs), Float64(loglik),
        Float64[Float64(x) for x in em_history],
        Float64[Float64(x) for x in em_objective_history],
        converged, smeta,
    )
end

function DiscreteBNFit(;
        dag::BNGraph,
        cpts::AbstractDict{Symbol, DiscreteCPT},
        method::Symbol = :specified,
        iss::Real = 0.0,
        n_obs::Integer = 0,
        loglik::Real = 0.0,
        em_history::AbstractVector{<:Real} = Float64[],
        em_objective_history::AbstractVector{<:Real} = Float64[],
        converged::Bool = true,
        structure_metadata::AbstractDict = Dict{Symbol, Any}(),
    )
    return DiscreteBNFit(
        dag, cpts;
        method, iss, n_obs, loglik, em_history, em_objective_history, converged,
        structure_metadata,
    )
end

"""
    node_cpt(fit::DiscreteBNFit, node::Symbol) -> DiscreteCPT
    node_cpt(fit::CLGBNFit, node::Symbol) -> DiscreteCPT
    node_cpt(fit::CredalBNFit, node::Symbol) -> CredalCPT

Return the conditional probability table for `node` from a fitted Bayesian network,
throwing an `ArgumentError` if `node` has no discrete CPT in `fit`.
"""
function node_cpt(fit::DiscreteBNFit, node::Symbol)
    haskey(fit.cpts, node) ||
        throw(ArgumentError("no CPT for node :$node (available: $(fit.dag.names))"))
    return fit.cpts[node]
end

"""
    cpt_probabilities(cpt::DiscreteCPT) -> Array{Float64}

Return a copy of the conditional probability array stored in `cpt`.
"""
cpt_probabilities(cpt::DiscreteCPT) = copy(cpt.probs)

"""
    cpt_states(cpt::DiscreteCPT) -> Vector{Symbol}

Return a copy of the ordered state labels of `cpt`.
"""
cpt_states(cpt::DiscreteCPT) = copy(cpt.states)

"""
    cpt_parents(cpt::DiscreteCPT) -> Vector{Symbol}

Return a copy of the ordered parent variable names of `cpt`.
"""
cpt_parents(cpt::DiscreteCPT) = copy(cpt.parents)

# ==============================================================================
# 2. Exact Factor Algebra & Variable Elimination Engine
# ==============================================================================

struct _Factor
    vars::Vector{Int}
    dims::Vector{Int}
    vals::Vector{Float64} # column-major over vars
end

function _cpt_to_factor(
        probs::Array{Float64}, parent_idxs::Vector{Int}, node_idx::Int,
        all_dims::Vector{Int}, evidence::Dict{Int, Int}
    )
    # CPT axes are (parent_idxs..., node_idx)
    orig_vars = vcat(parent_idxs, [node_idx])
    orig_dims = Int[all_dims[v] for v in orig_vars]
    kept_pos = Int[]
    kept_vars = Int[]
    kept_dims = Int[]
    fixed_idx = Int[]
    for (pos, v) in enumerate(orig_vars)
        ev = get(evidence, v, 0)
        if ev == 0
            push!(kept_pos, pos)
            push!(kept_vars, v)
            push!(kept_dims, orig_dims[pos])
            push!(fixed_idx, 0)
        else
            push!(fixed_idx, ev)
        end
    end

    if isempty(kept_vars)
        # All variables in this family are observed -> scalar factor
        lin = 1
        stride = 1
        @inbounds for pos in eachindex(orig_vars)
            lin += (fixed_idx[pos] - 1) * stride
            stride *= orig_dims[pos]
        end
        return _Factor(Int[], Int[], Float64[probs[lin]])
    end

    # Build strides of original array
    orig_strides = Vector{Int}(undef, length(orig_vars))
    s = 1
    for pos in eachindex(orig_vars)
        orig_strides[pos] = s
        s *= orig_dims[pos]
    end
    base_lin = 1
    for pos in eachindex(orig_vars)
        if fixed_idx[pos] > 0
            base_lin += (fixed_idx[pos] - 1) * orig_strides[pos]
        end
    end

    n_kept = length(kept_vars)
    tot = prod(kept_dims)
    out = Vector{Float64}(undef, tot)
    kept_strides_in_orig = Int[orig_strides[pos] for pos in kept_pos]

    # Iterate over all assignments to kept_vars
    coords = ones(Int, n_kept)
    @inbounds for idx in 1:tot
        lin = base_lin
        for k in 1:n_kept
            lin += (coords[k] - 1) * kept_strides_in_orig[k]
        end
        out[idx] = probs[lin]
        # Increment mixed-radix counter
        for k in 1:n_kept
            coords[k] += 1
            if coords[k] <= kept_dims[k]
                break
            else
                coords[k] = 1
            end
        end
    end
    return _Factor(kept_vars, kept_dims, out)
end

function _multiply_factors(f1::_Factor, f2::_Factor)
    if isempty(f1.vars)
        c = f1.vals[1]
        return _Factor(copy(f2.vars), copy(f2.dims), f2.vals .* c)
    end
    if isempty(f2.vars)
        c = f2.vals[1]
        return _Factor(copy(f1.vars), copy(f1.dims), f1.vals .* c)
    end
    # Union of variable scopes
    out_vars = copy(f1.vars)
    out_dims = copy(f1.dims)
    vpos = Dict{Int, Int}(v => i for (i, v) in enumerate(out_vars))
    for (i, v) in enumerate(f2.vars)
        if !haskey(vpos, v)
            push!(out_vars, v)
            push!(out_dims, f2.dims[i])
            vpos[v] = length(out_vars)
        end
    end

    m = length(out_vars)
    s1 = zeros(Int, m)
    st = 1
    for (i, v) in enumerate(f1.vars)
        s1[vpos[v]] = st
        st *= f1.dims[i]
    end
    s2 = zeros(Int, m)
    st = 1
    for (i, v) in enumerate(f2.vars)
        s2[vpos[v]] = st
        st *= f2.dims[i]
    end

    tot = prod(out_dims)
    out = Vector{Float64}(undef, tot)
    coords = ones(Int, m)
    @inbounds for idx in 1:tot
        i1 = 1
        i2 = 1
        for k in 1:m
            c = coords[k] - 1
            i1 += c * s1[k]
            i2 += c * s2[k]
        end
        out[idx] = f1.vals[i1] * f2.vals[i2]
        for k in 1:m
            coords[k] += 1
            if coords[k] <= out_dims[k]
                break
            else
                coords[k] = 1
            end
        end
    end
    return _Factor(out_vars, out_dims, out)
end

function _sum_out(f::_Factor, var::Int)
    pos = findfirst(==(var), f.vars)
    pos === nothing && return f
    m = length(f.vars)
    if m == 1
        return _Factor(Int[], Int[], Float64[sum(f.vals)])
    end
    out_vars = Int[f.vars[i] for i in 1:m if i != pos]
    out_dims = Int[f.dims[i] for i in 1:m if i != pos]
    # Stride algebra around axis `pos`
    inner = 1
    for i in 1:(pos - 1)
        inner *= f.dims[i]
    end
    d_elim = f.dims[pos]
    outer = 1
    for i in (pos + 1):m
        outer *= f.dims[i]
    end
    out = zeros(Float64, inner * outer)
    @inbounds for o in 0:(outer - 1)
        base_out = o * inner
        base_in = o * inner * d_elim
        for e in 0:(d_elim - 1)
            src_off = base_in + e * inner
            for k in 1:inner
                out[base_out + k] += f.vals[src_off + k]
            end
        end
    end
    return _Factor(out_vars, out_dims, out)
end

function _reorder_factor(f::_Factor, target_vars::Vector{Int})
    f.vars == target_vars && return f
    m = length(target_vars)
    length(f.vars) == m ||
        throw(ParameterLearningError("factor scope mismatch during reordering"))
    perm = Int[findfirst(==(v), f.vars) for v in target_vars]
    arr = reshape(f.vals, Tuple(f.dims))
    permuted = permutedims(arr, Tuple(perm))
    return _Factor(copy(target_vars), Int[f.dims[p] for p in perm], vec(permuted))
end

# Exact variable elimination returning unnormalised joint factor over `query_vars`
# given `evidence::Dict{Int,Int}` across all CPT tables.
function _ve_query(
        probs_list::Vector{Array{Float64}},
        parent_lists::Vector{Vector{Int}},
        all_dims::Vector{Int},
        query_vars::Vector{Int},
        evidence::Dict{Int, Int}
    )
    n = length(probs_list)
    # Build initial sliced factors for all nodes (pruning barren nodes not needed for
    # probability of evidence: keep ancestors of query_vars ∪ keys(evidence))
    q_and_e = copy(query_vars)
    for k in keys(evidence)
        push!(q_and_e, k)
    end
    unique!(q_and_e)

    # Build temporary adjacency from parent_lists to identify ancestors
    adj = falses(n, n)
    @inbounds for v in 1:n
        for p in parent_lists[v]
            adj[p, v] = true
        end
    end
    active_nodes = isempty(q_and_e) ? collect(1:n) : _ancestor_indices(adj, q_and_e)

    factors = _Factor[
        _cpt_to_factor(probs_list[v], parent_lists[v], v, all_dims, evidence)
            for v in active_nodes
    ]

    # Collect variables to eliminate (those in active factors not in query_vars)
    qset = Set{Int}(query_vars)
    elim_set = Set{Int}()
    for f in factors
        for v in f.vars
            (v in qset) || push!(elim_set, v)
        end
    end
    to_elim = collect(elim_set)

    # Greedy min-degree / min-weight elimination order
    while !isempty(to_elim)
        best_v = to_elim[1]
        best_cost = typemax(Int)
        for v in to_elim
            # Scope size of multiplying all factors containing v
            nb_vars = Set{Int}()
            for f in factors
                if v in f.vars
                    for u in f.vars
                        push!(nb_vars, u)
                    end
                end
            end
            cost = 1
            for u in nb_vars
                cost = min(10^9, cost * all_dims[u])
            end
            if cost < best_cost
                best_cost = cost
                best_v = v
            end
        end
        filter!(!=(best_v), to_elim)

        involved = _Factor[]
        rest = _Factor[]
        for f in factors
            if best_v in f.vars
                push!(involved, f)
            else
                push!(rest, f)
            end
        end
        if !isempty(involved)
            prod_f = involved[1]
            for k in 2:length(involved)
                prod_f = _multiply_factors(prod_f, involved[k])
            end
            push!(rest, _sum_out(prod_f, best_v))
        end
        factors = rest
    end

    # Multiply remaining factors over query_vars
    if isempty(factors)
        return _Factor(Int[], Int[], Float64[1.0])
    end
    res = factors[1]
    for k in 2:length(factors)
        res = _multiply_factors(res, factors[k])
    end
    # Ensure every requested unobserved query variable appears in res (in case disconnected)
    unobs_query = Int[v for v in query_vars if !haskey(evidence, v)]
    for v in unobs_query
        if !(v in res.vars)
            res = _multiply_factors(
                res,
                _Factor([v], [all_dims[v]], ones(Float64, all_dims[v]))
            )
        end
    end
    return isempty(unobs_query) ? res : _reorder_factor(res, unobs_query)
end

# ==============================================================================
# 3. Complete-Data Parameter Learning: MLE & Dirichlet-Conjugate Bayes
# ==============================================================================

function _count_family(node_idx::Int, parent_idxs::Vector{Int}, data::DiscreteDataset)
    r = length(data.states[node_idx])
    p_dims = Int[length(data.states[p]) for p in parent_idxs]
    dims = (p_dims..., r)
    counts = zeros(Int, dims)
    n = size(data.codes, 1)
    np = length(parent_idxs)

    # Precompute strides for parent_idxs + node
    strides = Vector{Int}(undef, np + 1)
    st = 1
    for k in 1:np
        strides[k] = st
        st *= p_dims[k]
    end
    strides[np + 1] = st

    @inbounds for i in 1:n
        ok = true
        lin = 1
        for k in 1:np
            c = data.codes[i, parent_idxs[k]]
            if c == 0
                ok = false
                break
            end
            lin += (c - 1) * strides[k]
        end
        ok || continue
        cn = data.codes[i, node_idx]
        cn == 0 && continue
        lin += (cn - 1) * strides[np + 1]
        counts[lin] += 1
    end
    return counts
end

function _normalize_cpt_counts(counts::Array{Float64}, alpha::Array{Float64})
    dims = size(counts)
    r = dims[end]
    q = div(length(counts), r)
    probs = similar(counts)
    @inbounds for cfg in 1:q
        s = 0.0
        for k in 1:r
            idx = cfg + (k - 1) * q
            v = counts[idx] + alpha[idx]
            probs[idx] = v
            s += v
        end
        if s > 0.0
            inv_s = 1.0 / s
            for k in 1:r
                probs[cfg + (k - 1) * q] *= inv_s
            end
        else
            unif = 1.0 / Float64(r)
            for k in 1:r
                probs[cfg + (k - 1) * q] = unif
            end
        end
    end
    return probs
end

function _extract_dag_and_meta(g::BNGraph)
    return g, Dict{Symbol, Any}()
end
function _extract_dag_and_meta(res::StructureLearningResult)
    meta = copy(res.metadata)
    meta[:algorithm] = res.algorithm
    meta[:score_type] = res.score_type
    meta[:score] = res.score
    meta[:n_evals] = res.n_evals
    return res.dag, meta
end

"""
    fit_bn_mle(dag, data::DiscreteDataset; pseudocount = 0.0) -> DiscreteBNFit

Estimate discrete Bayesian network conditional probability tables by Maximum Likelihood
(or uniform Laplace smoothing when `pseudocount > 0`).

Zero-observation parent configurations fall back to a uniform distribution over child
states so every fitted [`DiscreteCPT`](@ref) is a valid stochastic kernel. Accepts either
a [`BNGraph`](@ref) or a [`StructureLearningResult`](@ref).
"""
function fit_bn_mle(
        dag_or_res::Union{BNGraph, StructureLearningResult},
        data::DiscreteDataset; pseudocount::Real = 0.0
    )
    data.has_missing &&
        throw(ParameterLearningError("fit_bn_mle requires complete data; use complete_cases(data) or fit_bn_em"))
    pc = Float64(pseudocount)
    (isfinite(pc) && pc >= 0.0) ||
        throw(ArgumentError("pseudocount must be finite and >= 0, got $pseudocount"))
    dag, smeta = _extract_dag_and_meta(dag_or_res)
    cpts = Dict{Symbol, DiscreteCPT}()
    for nm in dag.names
        ni = _var_index(data, nm)
        pa_names = parents(dag, nm)
        pa_idxs = Int[_var_index(data, p) for p in pa_names]
        ec = _count_family(ni, pa_idxs, data)
        cf = Float64.(ec)
        al = fill(pc, size(ec))
        pr = _normalize_cpt_counts(cf, al)
        pstates = Vector{Vector{Symbol}}([copy(data.states[p]) for p in pa_idxs])
        cpts[nm] = DiscreteCPT(nm, pa_names, data.states[ni], pstates, pr, cf, ec, al)
    end
    fit = DiscreteBNFit(
        dag, cpts, :mle, 0.0, n_observations(data), 0.0, Float64[],
        Float64[], true, smeta
    )
    ll = bn_loglikelihood(fit, data)
    return DiscreteBNFit(
        dag, cpts, :mle, 0.0, n_observations(data), ll, Float64[],
        Float64[], true, smeta
    )
end

"""
    fit_bn_bayes(dag, data::DiscreteDataset; iss = 1.0) -> DiscreteBNFit

Estimate discrete Bayesian network CPTs via Dirichlet-conjugate Bayesian posterior mean
with BDeu uniform equivalent sample size `iss > 0`, matching
`bnlearn::bn.fit(..., method="bayes", iss=iss)`:

```math
\\hat{\\theta}_{ijk} = \\frac{N_{ijk} + \\alpha_{ijk}}{N_{ij} + \\alpha_{ij}}, \\qquad
\\alpha_{ijk} = \\frac{\\mathrm{iss}}{r_i q_i}.
```

Accepts either a [`BNGraph`](@ref) or a [`StructureLearningResult`](@ref).
"""
function fit_bn_bayes(
        dag_or_res::Union{BNGraph, StructureLearningResult},
        data::DiscreteDataset; iss::Real = 1.0
    )
    data.has_missing &&
        throw(ParameterLearningError("fit_bn_bayes requires complete data; use complete_cases(data) or fit_bn_em"))
    iss_f = Float64(iss)
    (isfinite(iss_f) && iss_f > 0.0) ||
        throw(ArgumentError("equivalent sample size `iss` must be finite and > 0, got $iss"))
    dag, smeta = _extract_dag_and_meta(dag_or_res)
    cpts = Dict{Symbol, DiscreteCPT}()
    for nm in dag.names
        ni = _var_index(data, nm)
        pa_names = parents(dag, nm)
        pa_idxs = Int[_var_index(data, p) for p in pa_names]
        ec = _count_family(ni, pa_idxs, data)
        cf = Float64.(ec)
        alpha_val = iss_f / Float64(length(ec))
        al = fill(alpha_val, size(ec))
        pr = _normalize_cpt_counts(cf, al)
        pstates = Vector{Vector{Symbol}}([copy(data.states[p]) for p in pa_idxs])
        cpts[nm] = DiscreteCPT(nm, pa_names, data.states[ni], pstates, pr, cf, ec, al)
    end
    fit = DiscreteBNFit(
        dag, cpts, :bayes, iss_f, n_observations(data), 0.0, Float64[],
        Float64[], true, smeta
    )
    ll = bn_loglikelihood(fit, data)
    return DiscreteBNFit(
        dag, cpts, :bayes, iss_f, n_observations(data), ll, Float64[],
        Float64[], true, smeta
    )
end

function _state_code_map(
        data_states::Vector{Symbol}, fit_states::Vector{Symbol}, nm::Symbol
    )
    cmap = Vector{Int}(undef, length(data_states))
    for (i, st) in enumerate(data_states)
        j = findfirst(==(st), fit_states)
        j === nothing && throw(
            ParameterLearningError(
                "unknown state :$st for :$nm (fitted states: $fit_states)"
            )
        )
        cmap[i] = j
    end
    return cmap
end

"""
    update_bn_bayes(prior_fit::DiscreteBNFit, new_data::DiscreteDataset) -> DiscreteBNFit

Perform exact sequential Dirichlet-conjugate updating of a Bayesian [`DiscreteBNFit`](@ref)
with additional complete observations `new_data`.

Because Dirichlet sufficient statistics accumulate additively, updating sequentially on
`D1` then `D2` yields the exact same posterior CPTs as calling [`fit_bn_bayes`](@ref) once
on the concatenated dataset `vcat(D1, D2)`.
"""
function update_bn_bayes(prior_fit::DiscreteBNFit, new_data::DiscreteDataset)
    new_data.has_missing &&
        throw(ParameterLearningError("update_bn_bayes requires complete new_data"))
    dag = prior_fit.dag
    new_cpts = Dict{Symbol, DiscreteCPT}()
    for nm in dag.names
        old = prior_fit.cpts[nm]
        ni = _var_index(new_data, nm)
        new_data.states[ni] == old.states ||
            throw(ParameterLearningError("state mismatch for :$nm during sequential Bayes update"))
        pa_idxs = Int[_var_index(new_data, p) for p in old.parents]
        for (k, pnm) in enumerate(old.parents)
            new_data.states[pa_idxs[k]] == old.parent_states[k] ||
                throw(
                    ParameterLearningError(
                        "parent state mismatch for :$pnm (parent of :$nm) during sequential Bayes update"
                    )
                )
        end
        ec_new = _count_family(ni, pa_idxs, new_data)
        counts_tot = old.counts .+ Float64.(ec_new)
        ec_tot = old.exact_counts === nothing ? nothing : (old.exact_counts .+ ec_new)
        pr = _normalize_cpt_counts(counts_tot, old.alpha)
        new_cpts[nm] = DiscreteCPT(
            nm, old.parents, old.states, old.parent_states, pr,
            counts_tot, ec_tot, old.alpha
        )
    end
    n_tot = prior_fit.n_obs + n_observations(new_data)
    tmp = DiscreteBNFit(
        dag, new_cpts, :bayes, prior_fit.iss, n_tot, 0.0, Float64[],
        Float64[], true, copy(prior_fit.structure_metadata)
    )
    ll = bn_loglikelihood(tmp, new_data)
    return DiscreteBNFit(
        dag, new_cpts, :bayes, prior_fit.iss, n_tot,
        prior_fit.loglik + ll, Float64[], Float64[], true,
        copy(prior_fit.structure_metadata)
    )
end

# ==============================================================================
# 4. Expectation-Maximisation (`fit_bn_em`) for Incomplete & Latent Data
# ==============================================================================

function _init_em_probs(
        dag::BNGraph, data::DiscreteDataset, init::Symbol,
        rng::AbstractRNG
    )
    n = length(dag.names)
    probs_list = Vector{Array{Float64}}(undef, n)
    parent_lists = Vector{Vector{Int}}(undef, n)
    all_dims = Int[length(data.states[_var_index(data, nm)]) for nm in dag.names]
    col_map = Int[_var_index(data, nm) for nm in dag.names]

    # Identify completely unobserved (latent) variables
    is_latent = falses(n)
    for v in 1:n
        col = col_map[v]
        if all(==(0), view(data.codes, :, col))
            is_latent[v] = true
        end
    end

    for v in 1:n
        pa = _parent_indices(dag.adj, v)
        parent_lists[v] = pa
        dims = (Tuple(all_dims[p] for p in pa)..., all_dims[v])
        q = div(prod(dims), all_dims[v])
        r = all_dims[v]

        if init === :uniform && !is_latent[v] && !any(p -> is_latent[p], pa)
            probs_list[v] = fill(1.0 / r, dims)
        elseif init === :random ||
                (init === :auto && (is_latent[v] || any(p -> is_latent[p], pa)))
            raw = rand(rng, Float64, dims) .+ 0.2
            probs_list[v] = _normalize_cpt_counts(raw, zeros(Float64, dims))
        elseif init === :uniform
            # Slight symmetry breaking only if latent is involved? If caller explicitly asks
            # :uniform, keep exact uniform unless symmetry-breaking is requested via :auto/:random
            probs_list[v] = fill(1.0 / r, dims)
        elseif init === :auto
            # Initialise from pairwise complete observations + pseudocount 1.0
            ec = _count_family(col_map[v], Int[col_map[p] for p in pa], data)
            probs_list[v] = _normalize_cpt_counts(Float64.(ec), ones(Float64, dims))
        else
            throw(ArgumentError("unknown EM init :$init; expected :auto, :uniform, or :random"))
        end
    end
    return probs_list, parent_lists, all_dims, col_map
end

function _map_prior_term(
        probs_list::Vector{Array{Float64}},
        alpha_list::Vector{Array{Float64}}
    )
    pen = 0.0
    for v in eachindex(probs_list)
        pr = probs_list[v]
        al = alpha_list[v]
        @inbounds for idx in eachindex(pr)
            a = al[idx]
            if a > 0.0
                p = pr[idx]
                pen += p > 0.0 ? a * log(p) : -Inf
            end
        end
    end
    return pen
end

"""
    fit_bn_em(dag, data::DiscreteDataset; iss = 0.0, max_iter = 200, tol = 1e-8,
              init = :auto, rng = Xoshiro(1)) -> DiscreteBNFit

Fit discrete Bayesian network CPTs from incomplete observations (rows with `missing`
entries) and/or completely unobserved latent discrete variables via **Expectation–Maximisation**
(EM):

- **E-step**: exact variable elimination over each unique incomplete observation pattern
  computes exact observed-data log-likelihood ``\\ell(\\theta^{(t)})`` and exact expected
  family sufficient statistics ``\\mathbb{E}[N_{ijk} \\mid D_{\\mathrm{obs}}, \\theta^{(t)}]``.
- **M-step**: updates CPTs by MLE (`iss == 0.0`, guaranteeing monotonic observed-data
  log-likelihood ``\\ell(\\theta^{(t+1)}) \\ge \\ell(\\theta^{(t)})``) or Dirichlet-smoothed
  MAP (`iss > 0.0`, guaranteeing monotonic penalised log-posterior).

`init` may be `:auto` (smoothed complete-family counts with seeded symmetry breaking for
latent variables), `:uniform`, or `:random`.
"""
function fit_bn_em(
        dag_or_res::Union{BNGraph, StructureLearningResult},
        data::DiscreteDataset;
        iss::Real = 0.0, max_iter::Int = 200, tol::Real = 1.0e-8,
        init::Symbol = :auto, rng::AbstractRNG = Xoshiro(1)
    )
    iss_f = Float64(iss)
    (isfinite(iss_f) && iss_f >= 0.0) ||
        throw(ArgumentError("iss must be finite and >= 0, got $iss"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    tol_f = Float64(tol)
    (isfinite(tol_f) && tol_f > 0.0) ||
        throw(ArgumentError("tol must be finite and > 0, got $tol"))

    dag, smeta = _extract_dag_and_meta(dag_or_res)
    n_nodes_g = length(dag.names)
    n_obs = n_observations(data)
    probs_list, parent_lists, all_dims, col_map = _init_em_probs(dag, data, init, rng)

    # Prebuild prior arrays alpha_list
    alpha_list = Vector{Array{Float64}}(undef, n_nodes_g)
    for v in 1:n_nodes_g
        dims = size(probs_list[v])
        al_val = iss_f > 0.0 ? (iss_f / Float64(length(probs_list[v]))) : 0.0
        alpha_list[v] = fill(al_val, dims)
    end

    # Group rows into complete rows (fast direct tally) and unique incomplete patterns
    complete_counts = [zeros(Float64, size(probs_list[v])) for v in 1:n_nodes_g]
    complete_rows = Int[]
    pattern_weights = Dict{Vector{Int}, Int}()
    row_buf = Vector{Int}(undef, n_nodes_g)

    @inbounds for i in 1:n_obs
        has_m = false
        for v in 1:n_nodes_g
            c = data.codes[i, col_map[v]]
            row_buf[v] = c
            c == 0 && (has_m = true)
        end
        if !has_m
            push!(complete_rows, i)
        else
            key = copy(row_buf)
            pattern_weights[key] = get(pattern_weights, key, 0) + 1
        end
    end

    # Pre-accumulate exact counts from complete rows once
    strides_list = Vector{Vector{Int}}(undef, n_nodes_g)
    for v in 1:n_nodes_g
        pa = parent_lists[v]
        np = length(pa)
        st_vec = Vector{Int}(undef, np + 1)
        s = 1
        for k in 1:np
            st_vec[k] = s
            s *= all_dims[pa[k]]
        end
        st_vec[np + 1] = s
        strides_list[v] = st_vec
    end

    @inbounds for i in complete_rows
        for v in 1:n_nodes_g
            pa = parent_lists[v]
            st_vec = strides_list[v]
            lin = 1
            for k in eachindex(pa)
                lin += (data.codes[i, col_map[pa[k]]] - 1) * st_vec[k]
            end
            lin += (data.codes[i, col_map[v]] - 1) * st_vec[end]
            complete_counts[v][lin] += 1.0
        end
    end

    patterns = collect(keys(pattern_weights))
    p_weights = Int[pattern_weights[p] for p in patterns]

    # Run EM iterations
    ll_hist = Float64[]
    obj_hist = Float64[]
    converged = false
    exp_counts = [zeros(Float64, size(probs_list[v])) for v in 1:n_nodes_g]
    prev_obj = -Inf

    for _iter in 1:max_iter
        # Reset expected counts to complete-row counts
        for v in 1:n_nodes_g
            copyto!(exp_counts[v], complete_counts[v])
        end

        # Observed log-likelihood from complete rows
        ll = 0.0
        @inbounds for v in 1:n_nodes_g
            cc = complete_counts[v]
            pr = probs_list[v]
            for idx in eachindex(cc)
                c = cc[idx]
                if c > 0.0
                    p = pr[idx]
                    ll += p > 0.0 ? c * log(p) : -1.0e100
                end
            end
        end

        # E-step over each unique incomplete pattern
        for (p_idx, pat) in enumerate(patterns)
            w = Float64(p_weights[p_idx])
            ev = Dict{Int, Int}()
            for v in 1:n_nodes_g
                pat[v] > 0 && (ev[v] = pat[v])
            end
            # Probability of evidence P(E) via exact VE with empty query
            ev_fac = _ve_query(probs_list, parent_lists, all_dims, Int[], ev)
            p_ev = ev_fac.vals[1]
            if p_ev <= 0.0
                throw(ParameterLearningError("zero probability of observed evidence during EM E-step"))
            end
            ll += w * log(p_ev)

            # Update expected sufficient statistics for each node's family (Pa_v, v)
            for v in 1:n_nodes_g
                pa = parent_lists[v]
                fam = vcat(pa, [v])
                unobs_fam = Int[u for u in fam if pat[u] == 0]
                if isempty(unobs_fam)
                    # Entire family observed in this pattern -> deterministic count w
                    st_vec = strides_list[v]
                    lin = 1
                    @inbounds for k in eachindex(pa)
                        lin += (pat[pa[k]] - 1) * st_vec[k]
                    end
                    lin += (pat[v] - 1) * st_vec[end]
                    exp_counts[v][lin] += w
                else
                    # Exact posterior P(unobs_fam | E) via VE
                    fam_fac = _ve_query(probs_list, parent_lists, all_dims, unobs_fam, ev)
                    inv_pe = 1.0 / sum(fam_fac.vals)
                    # Map each assignment of unobs_fam into full family CPT linear index
                    st_vec = strides_list[v]
                    base_lin = 1
                    unobs_strides = Int[]
                    for (pos, u) in enumerate(fam)
                        if pat[u] > 0
                            base_lin += (pat[u] - 1) * st_vec[pos]
                        else
                            push!(unobs_strides, st_vec[pos])
                        end
                    end
                    nu = length(unobs_fam)
                    u_dims = fam_fac.dims
                    coords = ones(Int, nu)
                    @inbounds for f_idx in eachindex(fam_fac.vals)
                        lin = base_lin
                        for k in 1:nu
                            lin += (coords[k] - 1) * unobs_strides[k]
                        end
                        exp_counts[v][lin] += w * fam_fac.vals[f_idx] * inv_pe
                        for k in 1:nu
                            coords[k] += 1
                            if coords[k] <= u_dims[k]
                                break
                            else
                                coords[k] = 1
                            end
                        end
                    end
                end
            end
        end

        obj = iss_f > 0.0 ? (ll + _map_prior_term(probs_list, alpha_list)) : ll
        push!(ll_hist, ll)
        push!(obj_hist, obj)

        if isfinite(prev_obj) && abs(obj - prev_obj) <= tol_f * (1.0 + abs(prev_obj))
            converged = true
            break
        end
        prev_obj = obj

        # M-step
        for v in 1:n_nodes_g
            probs_list[v] = _normalize_cpt_counts(exp_counts[v], alpha_list[v])
        end
    end

    # Build final DiscreteCPTs and compute final log-likelihood at converged parameters
    cpts = Dict{Symbol, DiscreteCPT}()
    for v in 1:n_nodes_g
        nm = dag.names[v]
        pa = parent_lists[v]
        pa_names = Symbol[dag.names[p] for p in pa]
        pstates = Vector{Vector{Symbol}}([copy(data.states[col_map[p]]) for p in pa])
        cpts[nm] = DiscreteCPT(
            nm, pa_names, data.states[col_map[v]], pstates,
            probs_list[v], exp_counts[v], nothing, alpha_list[v]
        )
    end

    tmp_fit = DiscreteBNFit(
        dag, cpts, :em, iss_f, n_obs, ll_hist[end], ll_hist, obj_hist,
        converged, smeta
    )
    final_ll = bn_loglikelihood(tmp_fit, data)
    return DiscreteBNFit(
        dag, cpts, :em, iss_f, n_obs, final_ll, ll_hist, obj_hist,
        converged, smeta
    )
end

# ==============================================================================
# 5. Exact Inference, Log-Likelihood, Prediction & Forward Sampling
# ==============================================================================

function _fit_ve_arrays(fit::DiscreteBNFit)
    dag = fit.dag
    n = length(dag.names)
    probs_list = Vector{Array{Float64}}(undef, n)
    parent_lists = Vector{Vector{Int}}(undef, n)
    all_dims = Vector{Int}(undef, n)
    for v in 1:n
        nm = dag.names[v]
        c = fit.cpts[nm]
        probs_list[v] = c.probs
        parent_lists[v] = Int[_node_idx(dag, p) for p in c.parents]
        all_dims[v] = length(c.states)
    end
    return probs_list, parent_lists, all_dims
end

"""
    bn_loglikelihood(fit::DiscreteBNFit, data::DiscreteDataset) -> Float64

Compute the exact log-likelihood ``\\sum_{m=1}^{N} \\ln P(x^{(m)}_{\\mathrm{obs}} \\mid \\theta)``
of `data` under `fit`, automatically handling incomplete rows via exact variable
elimination marginalisation over missing variables.
"""
function bn_loglikelihood(fit::DiscreteBNFit, data::DiscreteDataset)
    dag = fit.dag
    n_nodes_g = length(dag.names)
    n_obs = n_observations(data)
    probs_list, parent_lists, all_dims = _fit_ve_arrays(fit)
    col_map = Int[_var_index(data, nm) for nm in dag.names]
    code_maps = Vector{Vector{Int}}(undef, n_nodes_g)
    for v in 1:n_nodes_g
        nm = dag.names[v]
        code_maps[v] = _state_code_map(data.states[col_map[v]], fit.cpts[nm].states, nm)
    end
    strides_list = Vector{Vector{Int}}(undef, n_nodes_g)
    for v in 1:n_nodes_g
        pa = parent_lists[v]
        st_vec = Vector{Int}(undef, length(pa) + 1)
        s = 1
        for k in eachindex(pa)
            st_vec[k] = s
            s *= all_dims[pa[k]]
        end
        st_vec[end] = s
        strides_list[v] = st_vec
    end

    ll = 0.0
    pattern_cache = Dict{Vector{Int}, Float64}()
    row_buf = Vector{Int}(undef, n_nodes_g)

    for i in 1:n_obs
        has_m = false
        for v in 1:n_nodes_g
            c = data.codes[i, col_map[v]]
            if c == 0
                row_buf[v] = 0
                has_m = true
            else
                cmap = code_maps[v]
                (1 <= c <= length(cmap)) || throw(
                    ParameterLearningError(
                        "out-of-range state code $c for :$(dag.names[v])"
                    )
                )
                row_buf[v] = cmap[c]
            end
        end
        if !has_m
            @inbounds for v in 1:n_nodes_g
                pa = parent_lists[v]
                st_vec = strides_list[v]
                lin = 1
                for k in eachindex(pa)
                    lin += (row_buf[pa[k]] - 1) * st_vec[k]
                end
                lin += (row_buf[v] - 1) * st_vec[end]
                p = probs_list[v][lin]
                p <= 0.0 && return -Inf
                ll += log(p)
            end
        else
            cached = get(pattern_cache, row_buf, NaN)
            if isnan(cached)
                ev = Dict{Int, Int}()
                for v in 1:n_nodes_g
                    row_buf[v] > 0 && (ev[v] = row_buf[v])
                end
                p_ev = _ve_query(probs_list, parent_lists, all_dims, Int[], ev).vals[1]
                lp = p_ev <= 0.0 ? -Inf : log(p_ev)
                pattern_cache[copy(row_buf)] = lp
                cached = lp
            end
            isinf(cached) && return -Inf
            ll += cached
        end
    end
    return ll
end

"""
    bn_marginal(fit::DiscreteBNFit, query::Symbol;
                evidence = Dict{Symbol,Symbol}()) -> Vector{Float64}

Compute the exact marginal or conditional posterior distribution
``P(\\text{query} \\mid \\text{evidence})`` over the states of `query` using exact variable
elimination.
"""
function bn_marginal(
        fit::DiscreteBNFit, query::Symbol;
        evidence::AbstractDict = Dict{Symbol, Symbol}()
    )
    dag = fit.dag
    q_idx = _node_idx(dag, query)
    probs_list, parent_lists, all_dims = _fit_ve_arrays(fit)
    ev = Dict{Int, Int}()
    for (k, v) in pairs(evidence)
        ni = _node_idx(dag, Symbol(k))
        st_list = fit.cpts[dag.names[ni]].states
        si = findfirst(==(_normalize_symbol(v)), st_list)
        si === nothing &&
            throw(ArgumentError("unknown evidence state :$v for :$k (states: $st_list)"))
        ev[ni] = si
    end
    if haskey(ev, q_idx)
        out = zeros(Float64, all_dims[q_idx])
        out[ev[q_idx]] = 1.0
        return out
    end
    fac = _ve_query(probs_list, parent_lists, all_dims, [q_idx], ev)
    s = sum(fac.vals)
    s > 0.0 || throw(ParameterLearningError("impossible evidence (P(evidence) = 0)"))
    return fac.vals ./ s
end

"""
    bn_joint_distribution(fit::DiscreteBNFit) -> Array{Float64}

Compute the exact joint probability tensor of `fit` with axis order matching
`fit.dag.names` (`size == Tuple(length(fit.cpts[nm].states) for nm in fit.dag.names)`).
"""
function bn_joint_distribution(fit::DiscreteBNFit)
    dag = fit.dag
    n = length(dag.names)
    probs_list, parent_lists, all_dims = _fit_ve_arrays(fit)
    dims = Tuple(all_dims)
    joint = ones(Float64, dims)
    tot = length(joint)
    # Precompute strides for each node's family CPT
    fam_strides = Vector{Vector{Int}}(undef, n)
    for v in 1:n
        pa = parent_lists[v]
        sv = Vector{Int}(undef, length(pa) + 1)
        s = 1
        for k in eachindex(pa)
            sv[k] = s
            s *= all_dims[pa[k]]
        end
        sv[end] = s
        fam_strides[v] = sv
    end

    coords = ones(Int, n)
    @inbounds for idx in 1:tot
        p_val = 1.0
        for v in 1:n
            pa = parent_lists[v]
            sv = fam_strides[v]
            lin = 1
            for k in eachindex(pa)
                lin += (coords[pa[k]] - 1) * sv[k]
            end
            lin += (coords[v] - 1) * sv[end]
            p_val *= probs_list[v][lin]
        end
        joint[idx] = p_val
        for k in 1:n
            coords[k] += 1
            if coords[k] <= all_dims[k]
                break
            else
                coords[k] = 1
            end
        end
    end
    return joint
end

"""
    predict_node(fit::DiscreteBNFit, target::Symbol, data::DiscreteDataset;
                 return_probs = false)

Predict the most probable (MAP) state of `target` for every row in `data`, conditioning
via exact variable elimination on all other observed variables in each row.

When `return_probs = true`, returns `(; predicted, probs, states)` where `probs` is an
`n_obs × n_states` posterior probability matrix.
"""
function predict_node(
        fit::DiscreteBNFit, target::Symbol, data::DiscreteDataset;
        return_probs::Bool = false
    )
    dag = fit.dag
    t_idx = _node_idx(dag, target)
    t_states = fit.cpts[target].states
    r = length(t_states)
    n_obs = n_observations(data)
    probs_list, parent_lists, all_dims = _fit_ve_arrays(fit)
    # Columns present in data (excluding target), with validated state-code maps
    obs_pairs = Tuple{Int, Int}[]
    obs_code_maps = Vector{Vector{Int}}()
    for v in eachindex(dag.names)
        v == t_idx && continue
        nm = dag.names[v]
        if haskey(data.name_to_idx, nm)
            col_j = data.name_to_idx[nm]
            push!(obs_pairs, (v, col_j))
            push!(obs_code_maps, _state_code_map(data.states[col_j], fit.cpts[nm].states, nm))
        end
    end

    prob_mat = Matrix{Float64}(undef, n_obs, r)
    preds = Vector{Symbol}(undef, n_obs)
    cache = Dict{Vector{Int}, Vector{Float64}}()
    key_buf = Vector{Int}(undef, length(obs_pairs))

    for i in 1:n_obs
        for (k, (v_idx, col_j)) in enumerate(obs_pairs)
            c = data.codes[i, col_j]
            if c == 0
                key_buf[k] = 0
            else
                cmap = obs_code_maps[k]
                (1 <= c <= length(cmap)) || throw(
                    ParameterLearningError(
                        "out-of-range state code $c for :$(dag.names[v_idx])"
                    )
                )
                key_buf[k] = cmap[c]
            end
        end
        post = get(cache, key_buf, nothing)
        if post === nothing
            ev = Dict{Int, Int}()
            for (k, (v_idx, _)) in enumerate(obs_pairs)
                key_buf[k] > 0 && (ev[v_idx] = key_buf[k])
            end
            fac = _ve_query(probs_list, parent_lists, all_dims, [t_idx], ev)
            s = sum(fac.vals)
            post = s > 0.0 ? (fac.vals ./ s) : fill(1.0 / r, r)
            cache[copy(key_buf)] = post
        end
        for s_i in 1:r
            prob_mat[i, s_i] = post[s_i]
        end
        preds[i] = t_states[argmax(post)]
    end
    return return_probs ? (; predicted = preds, probs = prob_mat, states = copy(t_states)) : preds
end

function _sample_categorical(probs::AbstractVector{Float64}, rng::AbstractRNG)
    u = rand(rng)
    acc = 0.0
    @inbounds for k in eachindex(probs)
        acc += probs[k]
        u <= acc && return k
    end
    return length(probs)
end

"""
    sample_bn(fit::DiscreteBNFit, n::Integer; rng = Xoshiro(1)) -> DiscreteDataset

Generate `n` independent observations from `fit` by seeded topological forward sampling.
"""
function sample_bn(fit::DiscreteBNFit, n::Integer; rng::AbstractRNG = Xoshiro(1))
    n_int = Int(n)
    n_int >= 1 || throw(ArgumentError("sample size n must be >= 1, got $n"))
    dag = fit.dag
    p = length(dag.names)
    topo = _topological_order_indices(dag.adj)
    probs_list, parent_lists, all_dims = _fit_ve_arrays(fit)
    states = Vector{Vector{Symbol}}([copy(fit.cpts[nm].states) for nm in dag.names])

    strides_list = Vector{Vector{Int}}(undef, p)
    for v in 1:p
        pa = parent_lists[v]
        sv = Vector{Int}(undef, length(pa) + 1)
        s = 1
        for k in eachindex(pa)
            sv[k] = s
            s *= all_dims[pa[k]]
        end
        sv[end] = s
        strides_list[v] = sv
    end

    codes = Matrix{Int}(undef, n_int, p)
    @inbounds for i in 1:n_int
        for v in topo
            pa = parent_lists[v]
            sv = strides_list[v]
            r = all_dims[v]
            base = 1
            for k in eachindex(pa)
                base += (codes[i, pa[k]] - 1) * sv[k]
            end
            u = rand(rng)
            acc = 0.0
            chosen = r
            pr = probs_list[v]
            stride_v = sv[end]
            for s_i in 1:r
                acc += pr[base + (s_i - 1) * stride_v]
                if u <= acc
                    chosen = s_i
                    break
                end
            end
            codes[i, v] = chosen
        end
    end
    return DiscreteDataset(dag.names, states, codes)
end
