# Credal Bayesian Networks & Walley (1996) / Zaffalon (2002) Imprecise Dirichlet Model
# (IDM), exact probability-interval vertex enumeration (de Campos, Huete & Moral 1994),
# and strong-extension credal marginal/conditional probability bounds.

# ==============================================================================
# 1. Credal CPT & Credal BN Fit Types
# ==============================================================================

"""
    CredalCPT(node, parents, states, parent_states, lower, upper, counts, exact_counts, s)

Immutable Imprecise Dirichlet Model (Walley 1996; Zaffalon 2002) interval conditional
probability table for discrete variable `node` given ordered `parents`.

For each parent configuration ``\\pi`` with empirical counts ``(n_1, \\dots, n_r)`` summing
to ``N_\\pi`` and imprecision parameter ``s > 0``:

```math
\\underline{P}(x_k \\mid \\pi) = \\frac{n_k}{N_\\pi + s}, \\qquad
\\overline{P}(x_k \\mid \\pi) = \\frac{n_k + s}{N_\\pi + s}.
```

`lower` and `upper` share the `(parents..., child)` SPEC layout of [`DiscreteCPT`](@ref).
"""
struct CredalCPT
    node::Symbol
    parents::Vector{Symbol}
    states::Vector{Symbol}
    parent_states::Vector{Vector{Symbol}}
    lower::Array{Float64}
    upper::Array{Float64}
    counts::Array{Float64}
    exact_counts::Union{Nothing, Array{Int}}
    s::Float64
end

"""
    CredalBNFit(dag, cpts, s, n_obs, structure_metadata)

Immutable Credal Bayesian network fitted via the Imprecise Dirichlet Model with
imprecision parameter `s > 0`.
"""
struct CredalBNFit
    dag::BNGraph
    cpts::Dict{Symbol, CredalCPT}
    s::Float64
    n_obs::Int
    structure_metadata::Dict{Symbol, Any}
end

function node_cpt(fit::CredalBNFit, node::Symbol)
    haskey(fit.cpts, node) ||
        throw(ArgumentError("no credal CPT for node :$node (available: $(fit.dag.names))"))
    return fit.cpts[node]
end

"""
    CredalMarginalResult(node, states, lower, upper, vertices, evidence, s, exact,
                         n_evaluations)

Immutable result of [`credal_marginal_bounds`](@ref), carrying exact (or heuristic when
`exact == false`) strong-extension lower and upper probability bounds
``[\\underline{P}(X = x \\mid E),\\; \\overline{P}(X = x \\mid E)]`` along with the
extreme marginal distributions `vertices` attained across local CPT vertex combinations.
"""
struct CredalMarginalResult
    node::Symbol
    states::Vector{Symbol}
    lower::Vector{Float64}
    upper::Vector{Float64}
    vertices::Vector{Vector{Float64}}
    evidence::Dict{Symbol, Symbol}
    s::Float64
    exact::Bool
    n_evaluations::Int
end

# ==============================================================================
# 2. Fitting an IDM Credal Bayesian Network (`fit_credal_bn`)
# ==============================================================================

"""
    fit_credal_bn(dag, data::DiscreteDataset; s = 1.0) -> CredalBNFit

Fit a Credal Bayesian network to complete `data` using Walley's (1996) / Zaffalon's (2002)
**Imprecise Dirichlet Model (IDM)** with imprecision parameter `s > 0` (typically `s = 1.0`
or `s = 2.0`).

At every node and parent configuration ``\\pi`` with total count ``N_\\pi``:
- ``\\underline{P}(x_k \\mid \\pi) = n_{k,\\pi} / (N_\\pi + s)``,
- ``\\overline{P}(x_k \\mid \\pi) = (n_{k,\\pi} + s) / (N_\\pi + s)``.

When ``N_\\pi = 0`` (unseen parent configuration), the interval widens automatically to full
vacuous ignorance ``[0, 1]``. Accepts either a [`BNGraph`](@ref) or a
[`StructureLearningResult`](@ref).
"""
function fit_credal_bn(
        dag_or_res::Union{BNGraph, StructureLearningResult},
        data::DiscreteDataset; s::Real = 1.0
    )
    data.has_missing &&
        throw(ParameterLearningError("fit_credal_bn requires complete data; use complete_cases(data)"))
    s_f = Float64(s)
    (isfinite(s_f) && s_f > 0.0) ||
        throw(ArgumentError("IDM imprecision parameter `s` must be finite and > 0, got $s"))
    dag, smeta = _extract_dag_and_meta(dag_or_res)
    cpts = Dict{Symbol, CredalCPT}()

    for nm in dag.names
        ni = _var_index(data, nm)
        pa_names = parents(dag, nm)
        pa_idxs = Int[_var_index(data, p) for p in pa_names]
        ec = _count_family(ni, pa_idxs, data)
        cf = Float64.(ec)
        dims = size(ec)
        r = dims[end]
        q = div(length(ec), r)
        lo = similar(cf)
        hi = similar(cf)
        @inbounds for cfg in 1:q
            n_pi = 0.0
            for k in 1:r
                n_pi += cf[cfg + (k - 1) * q]
            end
            denom = n_pi + s_f
            for k in 1:r
                idx = cfg + (k - 1) * q
                lo[idx] = cf[idx] / denom
                hi[idx] = (cf[idx] + s_f) / denom
            end
        end
        pstates = Vector{Vector{Symbol}}([copy(data.states[p]) for p in pa_idxs])
        cpts[nm] = CredalCPT(nm, pa_names, data.states[ni], pstates, lo, hi, cf, ec, s_f)
    end
    return CredalBNFit(dag, cpts, s_f, n_observations(data), smeta)
end

# ==============================================================================
# 3. Exact Probability-Interval Extreme-Point Enumeration
# ==============================================================================

function _dedup_vertices(pts::Vector{Vector{Float64}}, tol::Float64)
    uniq = Vector{Vector{Float64}}()
    for p in pts
        dup = false
        for q in uniq
            if maximum(abs(p[i] - q[i]) for i in eachindex(p)) <= tol
                dup = true
                break
            end
        end
        dup || push!(uniq, p)
    end
    return uniq
end

"""
    credal_extreme_points(lower::AbstractVector{<:Real}, upper::AbstractVector{<:Real};
                          tol = 1e-12) -> Vector{Vector{Float64}}
    credal_extreme_points(cpt::CredalCPT, parent_config = (); exact = false)
    credal_extreme_points(cbn::CredalBNFit, node::Symbol, parent_config = (); exact = false)

Enumerate the exact extreme points (vertices) of the probability simplex polytope

```math
\\mathcal{K} = \\left\\{ p \\in \\Delta_r : \\ell_k \\le p_k \\le u_k \\; \\forall k \\right\\}
```

using the exact theorem of de Campos, Huete & Moral (1994) / Wallner (2007): every vertex
pins at least ``r - 1`` coordinates to their tightened reachable lower/upper bounds
``\\ell'_k, u'_k`` and determines the remaining coordinate by ``\\sum_k p_k = 1``.

For an Imprecise Dirichlet Model [`CredalCPT`](@ref) slice with `exact = true` (when
`s` is representable as an exact rational), returns exact `Vector{Vector{Rational{Int}}}`
vertices.
"""
function credal_extreme_points(
        lower::AbstractVector{<:Real},
        upper::AbstractVector{<:Real};
        tol::Real = 1.0e-12
    )
    r = length(lower)
    r >= 1 || throw(ArgumentError("probability interval vector must be non-empty"))
    length(upper) == r ||
        throw(ArgumentError("lower length $r != upper length $(length(upper))"))
    tol_f = Float64(tol)
    lo = Float64.(collect(lower))
    hi = Float64.(collect(upper))
    for k in 1:r
        (isfinite(lo[k]) && isfinite(hi[k])) ||
            throw(ParameterLearningError("probability bounds must be finite"))
        (lo[k] >= -tol_f && hi[k] <= 1.0 + tol_f && lo[k] <= hi[k] + tol_f) ||
            throw(ParameterLearningError("invalid probability interval [$(lo[k]), $(hi[k])] at index $k"))
        lo[k] = clamp(lo[k], 0.0, 1.0)
        hi[k] = clamp(hi[k], 0.0, 1.0)
    end
    sum(lo) <= 1.0 + tol_f ||
        throw(ParameterLearningError("infeasible probability intervals: sum(lower) = $(sum(lo)) > 1"))
    sum(hi) >= 1.0 - tol_f ||
        throw(ParameterLearningError("infeasible probability intervals: sum(upper) = $(sum(hi)) < 1"))

    if r == 1
        return Vector{Vector{Float64}}([Float64[1.0]])
    end

    # Tighten to reachable bounds (de Campos, Huete & Moral 1994)
    sum_lo = sum(lo)
    sum_hi = sum(hi)
    lo_r = Float64[max(lo[k], 1.0 - (sum_hi - hi[k])) for k in 1:r]
    hi_r = Float64[min(hi[k], 1.0 - (sum_lo - lo[k])) for k in 1:r]

    # Check degenerate point belief
    if all(k -> abs(hi_r[k] - lo_r[k]) <= tol_f, 1:r)
        p = lo_r ./ sum(lo_r)
        return Vector{Vector{Float64}}([p])
    end

    r <= 18 ||
        throw(ParameterLearningError("exact interval vertex enumeration supports up to 18 states, got $r"))

    # Enumerate all vertices with at most one free coordinate k and remaining r-1 pinned
    # at either lo_r[j] or hi_r[j]
    pts = Vector{Vector{Float64}}()
    n_masks = 1 << (r - 1)
    other = Vector{Int}(undef, r - 1)
    for k in 1:r
        idx_o = 0
        for j in 1:r
            j == k && continue
            idx_o += 1
            other[idx_o] = j
        end
        for mask in 0:(n_masks - 1)
            s_other = 0.0
            for b in 1:(r - 1)
                j = other[b]
                use_hi = ((mask >> (b - 1)) & 1) == 1
                s_other += use_hi ? hi_r[j] : lo_r[j]
            end
            pk = 1.0 - s_other
            if pk >= lo_r[k] - tol_f && pk <= hi_r[k] + tol_f
                v = Vector{Float64}(undef, r)
                for b in 1:(r - 1)
                    j = other[b]
                    use_hi = ((mask >> (b - 1)) & 1) == 1
                    v[j] = use_hi ? hi_r[j] : lo_r[j]
                end
                v[k] = clamp(pk, 0.0, 1.0)
                # Renormalise tiny floating rounding residual
                vs = sum(v)
                if vs > 0.0
                    v ./= vs
                    push!(pts, v)
                end
            end
        end
    end
    uniq = _dedup_vertices(pts, max(tol_f * 10.0, 1.0e-11))
    isempty(uniq) &&
        throw(ParameterLearningError("no feasible probability vertices found for intervals"))
    return uniq
end

function _resolve_parent_config_index(cpt::CredalCPT, parent_config)
    np = length(cpt.parents)
    if np == 0
        if parent_config === () || isempty(parent_config)
            return 1
        end
        throw(ArgumentError("node :$(cpt.node) has no parents; pass empty parent_config"))
    end

    # Accept Dict, NamedTuple, Tuple, or Vector of state Symbols/Ints
    vals = Vector{Int}(undef, np)
    if parent_config isa AbstractDict
        for (k, pnm) in enumerate(cpt.parents)
            haskey(parent_config, pnm) ||
                throw(ArgumentError("parent_config missing parent :$pnm for :$(cpt.node)"))
            v = parent_config[pnm]
            vals[k] = _resolve_parent_state_idx(cpt.parent_states[k], v, pnm)
        end
    elseif parent_config isa NamedTuple
        for (k, pnm) in enumerate(cpt.parents)
            haskey(parent_config, pnm) ||
                throw(ArgumentError("parent_config missing parent :$pnm for :$(cpt.node)"))
            vals[k] = _resolve_parent_state_idx(
                cpt.parent_states[k],
                getproperty(parent_config, pnm), pnm
            )
        end
    else
        length(parent_config) == np ||
            throw(ArgumentError("expected $np parent states for :$(cpt.node) (parents: $(cpt.parents)), got $(length(parent_config))"))
        for k in 1:np
            vals[k] = _resolve_parent_state_idx(
                cpt.parent_states[k], parent_config[k],
                cpt.parents[k]
            )
        end
    end

    cfg = 1
    stride = 1
    for k in 1:np
        cfg += (vals[k] - 1) * stride
        stride *= length(cpt.parent_states[k])
    end
    return cfg
end

function _resolve_parent_state_idx(st_list::Vector{Symbol}, v, pnm::Symbol)
    if v isa Integer
        idx = Int(v)
        (1 <= idx <= length(st_list)) ||
            throw(ArgumentError("state index $idx out of range 1:$(length(st_list)) for :$pnm"))
        return idx
    end
    sym = _normalize_symbol(v)
    idx = findfirst(==(sym), st_list)
    idx === nothing &&
        throw(ArgumentError("unknown state :$sym for parent :$pnm (states: $st_list)"))
    return idx
end

function credal_extreme_points(cpt::CredalCPT, parent_config = (); exact::Bool = false)
    cfg = _resolve_parent_config_index(cpt, parent_config)
    r = length(cpt.states)
    q = div(length(cpt.lower), r)
    if exact
        cpt.exact_counts === nothing &&
            throw(ParameterLearningError("exact rational vertices require integer counts"))
        s_rat = rationalize(Int, cpt.s; tol = 1.0e-12)
        cnts = Int[cpt.exact_counts[cfg + (k - 1) * q] for k in 1:r]
        n_pi = sum(cnts)
        denom = n_pi + s_rat
        # Exact IDM vertices: put all s mass on each state m = 1..r
        return Vector{Vector{Rational{Int}}}(
            [
                Rational{Int}[
                    (cnts[k] + (k == m ? s_rat : 0)) //
                        denom for k in 1:r
                ]
                    for m in 1:r
            ]
        )
    end
    lo = Float64[cpt.lower[cfg + (k - 1) * q] for k in 1:r]
    hi = Float64[cpt.upper[cfg + (k - 1) * q] for k in 1:r]
    return credal_extreme_points(lo, hi)
end

function credal_extreme_points(
        cbn::CredalBNFit, node::Symbol, parent_config = ();
        exact::Bool = false
    )
    haskey(cbn.cpts, node) ||
        throw(ArgumentError("unknown node :$node in CredalBNFit (available: $(cbn.dag.names))"))
    return credal_extreme_points(cbn.cpts[node], parent_config; exact)
end

# ==============================================================================
# 4. Exact Strong-Extension Credal Marginal / Conditional Bounds
# ==============================================================================

"""
    credal_marginal_bounds(cbn::CredalBNFit, query::Symbol;
                           evidence = Dict{Symbol,Symbol}(),
                           max_combinations = 100_000,
                           n_restarts = 32,
                           rng = Xoshiro(1)) -> CredalMarginalResult

Compute lower and upper marginal (or conditional) probability bounds
``[\\underline{P}(\\text{query} = x \\mid \\text{evidence}),\\;
\\overline{P}(\\text{query} = x \\mid \\text{evidence})]`` under the **strong extension**
of `cbn` (Cozman 2000; Fagiuoli & Zaffalon 1998).

Barren nodes (non-ancestors of `{query} ∪ keys(evidence)`) are pruned automatically. When
the Cartesian product of local extreme-point counts across all active `(node, parent_config)`
slices is at most `max_combinations`, every extreme combination is evaluated **exactly**
(`exact == true`). Otherwise, seeded multi-start coordinate search over local extreme
points finds tight inner bounds (`exact == false`).
"""
function credal_marginal_bounds(
        cbn::CredalBNFit, query::Symbol;
        evidence::AbstractDict = Dict{Symbol, Symbol}(),
        max_combinations::Int = 100_000,
        n_restarts::Int = 32,
        rng::AbstractRNG = Xoshiro(1)
    )
    dag = cbn.dag
    q_idx = _node_idx(dag, query)
    n = length(dag.names)

    ev_sym = Dict{Symbol, Symbol}()
    ev_int = Dict{Int, Int}()
    for (k, v) in pairs(evidence)
        ks = Symbol(k)
        ni = _node_idx(dag, ks)
        vs = _normalize_symbol(v)
        st_list = cbn.cpts[ks].states
        si = findfirst(==(vs), st_list)
        si === nothing &&
            throw(ArgumentError("unknown evidence state :$vs for :$ks (states: $st_list)"))
        ev_sym[ks] = vs
        ev_int[ni] = si
    end

    q_states = copy(cbn.cpts[query].states)
    r_q = length(q_states)

    # Shortcut if query is directly observed in evidence
    if haskey(ev_int, q_idx)
        p = zeros(Float64, r_q)
        p[ev_int[q_idx]] = 1.0
        return CredalMarginalResult(
            query, q_states, copy(p), copy(p),
            Vector{Vector{Float64}}([p]), ev_sym, cbn.s, true, 1
        )
    end

    # Prune barren nodes: keep only ancestors of {query} ∪ keys(evidence)
    target_set = Int[q_idx]
    for k in keys(ev_int)
        push!(target_set, k)
    end
    active_nodes = _ancestor_indices(dag.adj, unique!(target_set))
    active_map = Dict{Int, Int}(v => i for (i, v) in enumerate(active_nodes))
    na = length(active_nodes)

    sub_parent_lists = Vector{Vector{Int}}(undef, na)
    sub_dims = Vector{Int}(undef, na)
    for (i, v) in enumerate(active_nodes)
        nm = dag.names[v]
        c = cbn.cpts[nm]
        sub_dims[i] = length(c.states)
        sub_parent_lists[i] = Int[active_map[_node_idx(dag, p)] for p in c.parents]
    end
    sub_q = active_map[q_idx]
    sub_ev = Dict{Int, Int}(active_map[k] => v for (k, v) in ev_int)

    # Collect local extreme points for every (active node i, parent config cfg)
    # Each "slot" is (sub_node_i, cfg_idx, vertices_vec)
    slot_node = Int[]
    slot_cfg = Int[]
    slot_verts = Vector{Vector{Vector{Float64}}}()
    base_probs = Vector{Array{Float64}}(undef, na)
    q_counts = Vector{Int}(undef, na)

    for (i, v) in enumerate(active_nodes)
        c = cbn.cpts[dag.names[v]]
        dims = size(c.lower)
        r = dims[end]
        q = div(length(c.lower), r)
        q_counts[i] = q
        base_probs[i] = zeros(Float64, dims)
        for cfg in 1:q
            lo = Float64[c.lower[cfg + (k - 1) * q] for k in 1:r]
            hi = Float64[c.upper[cfg + (k - 1) * q] for k in 1:r]
            verts = credal_extreme_points(lo, hi)
            push!(slot_node, i)
            push!(slot_cfg, cfg)
            push!(slot_verts, verts)
            # Fill default first vertex
            v0 = verts[1]
            for k in 1:r
                base_probs[i][cfg + (k - 1) * q] = v0[k]
            end
        end
    end

    n_slots = length(slot_verts)
    slot_sizes = Int[length(slot_verts[s]) for s in 1:n_slots]

    # Check whether exact Cartesian enumeration is tractable (guarding overflow)
    total_combos = 1
    overflowed = false
    for sz in slot_sizes
        res_mul = Base.Checked.mul_with_overflow(total_combos, sz)
        if res_mul[2] || res_mul[1] > max_combinations
            overflowed = true
            break
        end
        total_combos = res_mul[1]
    end

    lo_bounds = fill(Inf, r_q)
    hi_bounds = fill(-Inf, r_q)
    attained_pts = Vector{Vector{Float64}}()
    n_evals = 0

    if !overflowed
        # Exact strong-extension enumeration over all local extreme-point combinations
        choice = ones(Int, n_slots)
        for _combo in 1:total_combos
            # Write current vertex combination into base_probs
            @inbounds for sl in 1:n_slots
                i = slot_node[sl]
                cfg = slot_cfg[sl]
                q = q_counts[i]
                pt = slot_verts[sl][choice[sl]]
                pr = base_probs[i]
                for k in eachindex(pt)
                    pr[cfg + (k - 1) * q] = pt[k]
                end
            end
            fac = _ve_query(base_probs, sub_parent_lists, sub_dims, [sub_q], sub_ev)
            s_ev = sum(fac.vals)
            n_evals += 1
            if s_ev > 1.0e-15
                post = fac.vals ./ s_ev
                for k in 1:r_q
                    post[k] < lo_bounds[k] && (lo_bounds[k] = post[k])
                    post[k] > hi_bounds[k] && (hi_bounds[k] = post[k])
                end
                push!(attained_pts, post)
            end

            # Increment mixed-radix choice counter
            for sl in 1:n_slots
                choice[sl] += 1
                if choice[sl] <= slot_sizes[sl]
                    break
                else
                    choice[sl] = 1
                end
            end
        end
        isempty(attained_pts) &&
            throw(ParameterLearningError("evidence has zero probability across all credal vertices"))
        # Keep unique extreme marginals (for small state spaces, deduplicate cleanly)
        verts_out = _dedup_vertices(attained_pts, 1.0e-10)
        return CredalMarginalResult(
            query, q_states, lo_bounds, hi_bounds, verts_out,
            ev_sym, cbn.s, true, n_evals
        )
    else
        # Multi-start coordinate descent/ascent over local extreme points
        choice = ones(Int, n_slots)
        for target_state in 1:r_q
            for sense in (-1, 1) # -1 = minimise, +1 = maximise
                for _r in 1:n_restarts
                    for sl in 1:n_slots
                        choice[sl] = rand(rng, 1:slot_sizes[sl])
                        i = slot_node[sl]
                        cfg = slot_cfg[sl]
                        q = q_counts[i]
                        pt = slot_verts[sl][choice[sl]]
                        for k in eachindex(pt)
                            base_probs[i][cfg + (k - 1) * q] = pt[k]
                        end
                    end
                    fac = _ve_query(base_probs, sub_parent_lists, sub_dims, [sub_q], sub_ev)
                    s_ev = sum(fac.vals)
                    n_evals += 1
                    s_ev > 1.0e-15 || continue
                    cur_post = fac.vals ./ s_ev
                    cur_val = sense * cur_post[target_state]

                    improved = true
                    while improved
                        improved = false
                        for sl in 1:n_slots
                            slot_sizes[sl] <= 1 && continue
                            orig_c = choice[sl]
                            best_c = orig_c
                            best_v = cur_val
                            best_post = cur_post
                            i = slot_node[sl]
                            cfg = slot_cfg[sl]
                            q = q_counts[i]
                            for c_cand in 1:slot_sizes[sl]
                                c_cand == orig_c && continue
                                pt = slot_verts[sl][c_cand]
                                for k in eachindex(pt)
                                    base_probs[i][cfg + (k - 1) * q] = pt[k]
                                end
                                f2 = _ve_query(
                                    base_probs, sub_parent_lists, sub_dims,
                                    [sub_q], sub_ev
                                )
                                s2 = sum(f2.vals)
                                n_evals += 1
                                s2 > 1.0e-15 || continue
                                p2 = f2.vals ./ s2
                                v2 = sense * p2[target_state]
                                if v2 > best_v + 1.0e-12
                                    best_v = v2
                                    best_c = c_cand
                                    best_post = p2
                                end
                            end
                            choice[sl] = best_c
                            pt_win = slot_verts[sl][best_c]
                            for k in eachindex(pt_win)
                                base_probs[i][cfg + (k - 1) * q] = pt_win[k]
                            end
                            if best_c != orig_c
                                cur_val = best_v
                                cur_post = best_post
                                improved = true
                            end
                        end
                    end
                    for k in 1:r_q
                        cur_post[k] < lo_bounds[k] && (lo_bounds[k] = cur_post[k])
                        cur_post[k] > hi_bounds[k] && (hi_bounds[k] = cur_post[k])
                    end
                    push!(attained_pts, cur_post)
                end
            end
        end
        isempty(attained_pts) &&
            throw(ParameterLearningError("evidence has zero probability across sampled credal vertices"))
        verts_out = _dedup_vertices(attained_pts, 1.0e-10)
        return CredalMarginalResult(
            query, q_states, lo_bounds, hi_bounds, verts_out,
            ev_sym, cbn.s, false, n_evals
        )
    end
end
