# Conditional independence testing (G^2 / MI, Pearson X^2, Fisher-z partial correlation)
# and Bayesian network structure learning:
# - Score-based: Hill-Climbing (`learn_hc`), Tabu Search (`learn_tabu`),
#   Greedy Equivalence Search (`learn_ges`, Chickering 2002)
# - Constraint-based: PC-stable (`learn_pc`, Colombo & Maathuis 2014 + Meek rules R1-R4)
# - Bootstrap structural stability (`bootstrap_structure`, `averaged_network`, Scutari & Nagarajan 2013)

# ==============================================================================
# 1. Conditional Independence Tests (`ci_test`)
# ==============================================================================

"""
    CITestResult(x, y, z, test, statistic, df, p_value, independent, alpha)

Immutable result of [`ci_test`](@ref) testing ``X \\perp Y \\mid Z`` at significance level
`alpha`. `independent == (p_value > alpha)`.
"""
struct CITestResult
    x::Symbol
    y::Symbol
    z::Vector{Symbol}
    test::Symbol
    statistic::Float64
    df::Float64
    p_value::Float64
    independent::Bool
    alpha::Float64
end

function _discrete_ci_test(
        data::DiscreteDataset, xi::Int, yi::Int, zi::Vector{Int},
        test::Symbol, alpha::Float64
    )
    data.has_missing &&
        throw(ParameterLearningError("ci_test requires complete data; use complete_cases(data)"))
    test in (:g2, :mi, :x2) ||
        throw(ArgumentError("unknown discrete CI test :$test; expected :g2, :mi, or :x2"))
    n = size(data.codes, 1)
    rx = length(data.states[xi])
    ry = length(data.states[yi])

    qz = 1
    z_strides = Vector{Int}(undef, length(zi))
    for (k, zidx) in enumerate(zi)
        z_strides[k] = qz
        qz *= length(data.states[zidx])
    end

    # Sparse per-conditioning-stratum rx × ry contingency table
    strata = Dict{Int, Matrix{Int}}()
    @inbounds for i in 1:n
        zcfg = 1
        for k in eachindex(zi)
            zcfg += (data.codes[i, zi[k]] - 1) * z_strides[k]
        end
        tab = get(strata, zcfg, nothing)
        if tab === nothing
            tab = zeros(Int, rx, ry)
            strata[zcfg] = tab
        end
        tab[data.codes[i, xi], data.codes[i, yi]] += 1
    end

    stat = 0.0
    for tab in values(strata)
        nz = sum(tab)
        nz == 0 && continue
        mx = vec(sum(tab; dims = 2))
        my = vec(sum(tab; dims = 1))
        if test === :g2 || test === :mi
            @inbounds for b in 1:ry, a in 1:rx
                c = tab[a, b]
                if c > 0
                    stat += 2.0 * c *
                        log(
                        (Float64(c) * Float64(nz)) /
                            (Float64(mx[a]) * Float64(my[b]))
                    )
                end
            end
        else # :x2
            @inbounds for b in 1:ry, a in 1:rx
                exp_ab = (Float64(mx[a]) * Float64(my[b])) / Float64(nz)
                if exp_ab > 0.0
                    d = Float64(tab[a, b]) - exp_ab
                    stat += (d * d) / exp_ab
                end
            end
        end
    end
    stat = max(0.0, stat)
    df = Float64((rx - 1) * (ry - 1) * qz)
    pval = df <= 0.0 ? 1.0 : ccdf(Chisq(df), stat)
    return CITestResult(
        data.names[xi], data.names[yi],
        Symbol[data.names[k] for k in zi],
        test, stat, df, pval, pval > alpha, alpha
    )
end

function _partial_correlation(data::ContinuousDataset, xi::Int, yi::Int, zi::Vector{Int})
    n = size(data.data, 1)
    x = view(data.data, :, xi)
    y = view(data.data, :, yi)
    if isempty(zi)
        return clamp(cor(x, y), -1.0 + 1.0e-15, 1.0 - 1.0e-15)
    end
    nz = length(zi)
    A = Matrix{Float64}(undef, n, nz + 1)
    @inbounds for i in 1:n
        A[i, 1] = 1.0
        for k in 1:nz
            A[i, k + 1] = data.data[i, zi[k]]
        end
    end
    F = qr(A)
    bx = F \ x
    by = F \ y
    rx = x .- A * bx
    ry = y .- A * by
    nx = norm(rx)
    ny = norm(ry)
    (nx <= 1.0e-15 || ny <= 1.0e-15) && return 0.0
    return clamp(dot(rx, ry) / (nx * ny), -1.0 + 1.0e-15, 1.0 - 1.0e-15)
end

function _gaussian_ci_test(
        data::ContinuousDataset, xi::Int, yi::Int, zi::Vector{Int},
        test::Symbol, alpha::Float64
    )
    data.has_missing &&
        throw(ParameterLearningError("ci_test requires complete data; use complete_cases(data)"))
    test === :fisher_z ||
        throw(ArgumentError("unknown Gaussian CI test :$test; expected :fisher_z"))
    n = size(data.data, 1)
    df_eff = n - length(zi) - 3
    if df_eff <= 0
        return CITestResult(
            data.names[xi], data.names[yi],
            Symbol[data.names[k] for k in zi],
            :fisher_z, 0.0, Float64(df_eff), 1.0, true, alpha
        )
    end
    r = _partial_correlation(data, xi, yi, zi)
    zstat = sqrt(Float64(df_eff)) * atanh(r)
    pval = 2.0 * ccdf(Normal(0.0, 1.0), abs(zstat))
    return CITestResult(
        data.names[xi], data.names[yi],
        Symbol[data.names[k] for k in zi],
        :fisher_z, zstat, Float64(df_eff), pval, pval > alpha, alpha
    )
end

"""
    ci_test(data, x, y, z = Symbol[]; test = :auto, alpha = 0.05) -> CITestResult

Test conditional independence ``X \\perp Y \\mid Z`` on `data` at significance level
`alpha`.

- For [`DiscreteDataset`](@ref): `:g2` / `:mi` (mutual-information likelihood-ratio
  ``G^2``, default, matching `bnlearn::ci.test(..., test="mi")`) or `:x2` (Pearson
  ``\\chi^2``).
- For [`ContinuousDataset`](@ref): `:fisher_z` (Fisher's ``z``-transformed partial
  correlation, default, matching `bnlearn::ci.test(..., test="zf")`).
"""
function ci_test(
        data::DiscreteDataset, x, y, z = Symbol[];
        test::Symbol = :auto, alpha::Real = 0.05
    )
    (0.0 < alpha < 1.0) || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    xi = _var_index(data, x)
    yi = _var_index(data, y)
    xi == yi && throw(ArgumentError("x and y must be distinct variables"))
    zi = Int[_var_index(data, zk) for zk in z]
    (xi in zi || yi in zi) &&
        throw(ArgumentError("conditioning set z cannot contain x or y"))
    t = test === :auto ? :g2 : test
    return _discrete_ci_test(data, xi, yi, zi, t, Float64(alpha))
end

function ci_test(
        data::ContinuousDataset, x, y, z = Symbol[];
        test::Symbol = :auto, alpha::Real = 0.05
    )
    (0.0 < alpha < 1.0) || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    xi = _var_index(data, x)
    yi = _var_index(data, y)
    xi == yi && throw(ArgumentError("x and y must be distinct variables"))
    zi = Int[_var_index(data, zk) for zk in z]
    (xi in zi || yi in zi) &&
        throw(ArgumentError("conditioning set z cannot contain x or y"))
    t = test === :auto ? :fisher_z : test
    return _gaussian_ci_test(data, xi, yi, zi, t, Float64(alpha))
end

# ==============================================================================
# 2. Structure Learning Result & Score Cache Helpers
# ==============================================================================

"""
    StructureLearningResult(dag, cpdag, score, score_type, algorithm, n_evals, n_steps,
                            sepsets, metadata)

Immutable result returned by [`learn_hc`](@ref), [`learn_tabu`](@ref),
[`learn_ges`](@ref), and [`learn_pc`](@ref).

Carries both the learned [`BNGraph`](@ref) (`dag`) and its Markov equivalence class
[`CPDAG`](@ref) (`cpdag`), plus the objective `score` (`NaN` for constraint-based PC),
evaluation/step counters, separating sets (for `learn_pc`), and full algorithmic
provenance in `metadata`.
"""
struct StructureLearningResult
    dag::BNGraph
    cpdag::CPDAG
    score::Float64
    score_type::Symbol
    algorithm::Symbol
    n_evals::Int
    n_steps::Int
    sepsets::Union{Nothing, Dict{Tuple{Int, Int}, Vector{Int}}}
    metadata::Dict{Symbol, Any}
end

# Forwarding convenience methods so StructureLearningResult works directly wherever BNGraph does
cpdag(res::StructureLearningResult) = res.cpdag
function structural_hamming_distance(
        a::StructureLearningResult, b::StructureLearningResult;
        kw...
    )
    return structural_hamming_distance(a.dag, b.dag; kw...)
end
function structural_hamming_distance(
        a::StructureLearningResult, b::Union{BNGraph, CPDAG};
        kw...
    )
    return structural_hamming_distance(a.dag, b; kw...)
end
function structural_hamming_distance(
        a::Union{BNGraph, CPDAG}, b::StructureLearningResult;
        kw...
    )
    return structural_hamming_distance(a, b.dag; kw...)
end
function dag_f1_score(a::StructureLearningResult, b::StructureLearningResult; kw...)
    return dag_f1_score(a.dag, b.dag; kw...)
end
dag_f1_score(a::StructureLearningResult, b::BNGraph; kw...) = dag_f1_score(a.dag, b; kw...)
dag_f1_score(a::BNGraph, b::StructureLearningResult; kw...) = dag_f1_score(a, b.dag; kw...)
bn_score(res::StructureLearningResult, data; kw...) = bn_score(res.dag, data; kw...)

# Mutable score cache strictly scoped inside search functions (never exposed publicly)
mutable struct _ScoreOracle{D}
    data::D
    score::Symbol
    iss::Float64
    iss_mu::Float64
    iss_w::Float64
    variance::Symbol
    bge_cache::Union{Nothing, _BGeCache}
    cache::Dict{Tuple{Int, Vector{Int}}, Float64}
    n_evals::Int
end

function _make_oracle(
        data::DiscreteDataset, score::Symbol, iss::Float64,
        iss_mu::Float64, iss_w::Float64, variance::Symbol
    )
    return _ScoreOracle(
        data, score, iss, iss_mu, iss_w, variance, nothing,
        Dict{Tuple{Int, Vector{Int}}, Float64}(), 0
    )
end

function _make_oracle(
        data::ContinuousDataset, score::Symbol, iss::Float64,
        iss_mu::Float64, iss_w::Float64, variance::Symbol
    )
    bc = score === :bge ? _build_bge_cache(data, iss_mu, iss_w) : nothing
    return _ScoreOracle(
        data, score, iss, iss_mu, iss_w, variance, bc,
        Dict{Tuple{Int, Vector{Int}}, Float64}(), 0
    )
end

function _make_oracle(
        data::HybridDataset, score::Symbol, iss::Float64,
        iss_mu::Float64, iss_w::Float64, variance::Symbol
    )
    return _ScoreOracle(
        data, score, iss, iss_mu, iss_w, variance, nothing,
        Dict{Tuple{Int, Vector{Int}}, Float64}(), 0
    )
end

function _eval_local!(oracle::_ScoreOracle{DiscreteDataset}, node::Int, pa::Vector{Int})
    sp = sort(pa)
    key = (node, sp)
    val = get(oracle.cache, key, NaN)
    isnan(val) || return val
    oracle.n_evals += 1
    v = _discrete_local_score(node, sp, oracle.data, oracle.score, oracle.iss)
    oracle.cache[key] = v
    return v
end

function _eval_local!(oracle::_ScoreOracle{ContinuousDataset}, node::Int, pa::Vector{Int})
    sp = sort(pa)
    key = (node, sp)
    val = get(oracle.cache, key, NaN)
    isnan(val) || return val
    oracle.n_evals += 1
    v = _gaussian_local_score(
        node, sp, oracle.data, oracle.score, oracle.iss_mu,
        oracle.iss_w, oracle.variance; bge_cache = oracle.bge_cache
    )
    oracle.cache[key] = v
    return v
end

function _eval_local!(oracle::_ScoreOracle{HybridDataset}, node::Int, pa::Vector{Int})
    sp = sort(pa)
    key = (node, sp)
    val = get(oracle.cache, key, NaN)
    isnan(val) || return val
    oracle.n_evals += 1
    v = _hybrid_local_score(node, sp, oracle.data, oracle.score, oracle.variance)
    oracle.cache[key] = v
    return v
end

function _parse_arc_constraints(data, arcs)
    p = n_variables(data)
    M = falses(p, p)
    for e in arcs
        u_raw, v_raw = e isa Pair ? (e.first, e.second) : (e[1], e[2])
        u = _var_index(data, u_raw)
        v = _var_index(data, v_raw)
        u == v && throw(ArgumentError("self-loop constraint on :$(data.names[u])"))
        M[u, v] = true
    end
    return M
end

function _can_reach(adj::BitMatrix, src::Int, dst::Int)
    n = size(adj, 1)
    visited = falses(n)
    stack = Int[src]
    visited[src] = true
    while !isempty(stack)
        cur = pop!(stack)
        cur == dst && return true
        @inbounds for nxt in 1:n
            if adj[cur, nxt] && !visited[nxt]
                visited[nxt] = true
                push!(stack, nxt)
            end
        end
    end
    return false
end

function _would_create_cycle_add(adj::BitMatrix, u::Int, v::Int)
    # Adding u -> v creates a cycle iff v can already reach u
    return _can_reach(adj, v, u)
end

function _would_create_cycle_rev(adj::BitMatrix, u::Int, v::Int)
    # Reversing u -> v to v -> u creates a cycle iff u can reach v via another path
    adj[u, v] = false
    cyc = _can_reach(adj, u, v)
    adj[u, v] = true
    return cyc
end

function _adj_hash(adj::BitMatrix)
    return hash(adj)
end

function _perturb_dag!(
        adj::BitMatrix, bl::BitMatrix, wl::BitMatrix, max_pa::Int,
        n_perturb::Int, rng::AbstractRNG
    )
    n = size(adj, 1)
    for _ in 1:n_perturb
        for _attempt in 1:25
            u = rand(rng, 1:n)
            v = rand(rng, 1:n)
            u == v && continue
            op = rand(rng, 1:3)
            if op == 1 && !adj[u, v] && !adj[v, u] && !bl[u, v]
                count(view(adj, :, v)) < max_pa || continue
                _would_create_cycle_add(adj, u, v) && continue
                adj[u, v] = true
                break
            elseif op == 2 && adj[u, v] && !wl[u, v]
                adj[u, v] = false
                break
            elseif op == 3 && adj[u, v] && !wl[u, v] && !bl[v, u]
                count(view(adj, :, u)) < max_pa || continue
                _would_create_cycle_rev(adj, u, v) && continue
                adj[u, v] = false
                adj[v, u] = true
                break
            end
        end
    end
    return adj
end

# ==============================================================================
# 3. Hill-Climbing (`learn_hc`) & Tabu Search (`learn_tabu`)
# ==============================================================================

# Deterministic tie-breaking tolerance so score-equivalent moves (e.g. u -> v vs v -> u
# under Gaussian BIC/BGe) that differ only by O(1e-13) BLAS/QR rounding break ties in
# canonical (u, v) order across ARM64 and x86_64 platforms.
const _SCORE_TIE_TOL = 1.0e-10

function _hc_tabu_core(
        data, score::Symbol, iss::Float64, iss_mu::Float64, iss_w::Float64,
        variance::Symbol, max_parents::Union{Nothing, Int},
        blacklist, whitelist, tabu_length::Int, max_tabu_steps::Int,
        restarts::Int, perturb::Int, start::Union{Nothing, BNGraph},
        max_iter::Int, rng::AbstractRNG, algorithm::Symbol
    )
    n = n_variables(data)
    bl = _parse_arc_constraints(data, blacklist)
    wl = _parse_arc_constraints(data, whitelist)
    # Validate whitelist consistency & acyclicity
    @inbounds for u in 1:n, v in 1:n
        (bl[u, v] && wl[u, v]) &&
            throw(StructureLearningError("arc :$(data.names[u]) => :$(data.names[v]) is both blacklisted and whitelisted"))
    end
    is_acyclic(wl) ||
        throw(StructureLearningError("whitelisted arcs contain a directed cycle"))
    # For HybridDataset, blacklist continuous -> discrete edges automatically
    if data isa HybridDataset
        @inbounds for u in 1:n, v in 1:n
            if !data.is_discrete[u] && data.is_discrete[v]
                wl[u, v] &&
                    throw(StructureLearningError("CLG network forbids whitelisted continuous -> discrete arc :$(data.names[u]) => :$(data.names[v])"))
                bl[u, v] = true
            end
        end
    end

    max_pa = max_parents === nothing ? (n - 1) : max_parents
    max_pa >= 0 || throw(ArgumentError("max_parents must be >= 0, got $max_pa"))

    oracle = _make_oracle(data, score, iss, iss_mu, iss_w, variance)

    base_adj = if start === nothing
        copy(wl)
    else
        aligned = _align_adj(start, data.names)
        a = copy(aligned)
        @inbounds for u in 1:n, v in 1:n
            wl[u, v] && (a[u, v] = true)
            bl[u, v] && (a[u, v] = false)
        end
        is_acyclic(a) ||
            throw(StructureLearningError("starting DAG combined with whitelist/blacklist is cyclic"))
        a
    end

    global_best_adj = copy(base_adj)
    global_best_score = -Inf
    total_steps = 0

    for r in 0:restarts
        adj = r == 0 ? copy(base_adj) : copy(global_best_adj)
        if r > 0
            _perturb_dag!(adj, bl, wl, max_pa, perturb, rng)
        end

        node_scores = Float64[_eval_local!(oracle, v, _parent_indices(adj, v)) for v in 1:n]
        cur_score = sum(node_scores)
        best_adj = copy(adj)
        best_score = cur_score

        tabu_queue = UInt[]
        tabu_set = Set{UInt}()
        if tabu_length > 0
            h0 = _adj_hash(adj)
            push!(tabu_queue, h0)
            push!(tabu_set, h0)
        end
        non_improving = 0

        for _step in 1:max_iter
            best_delta = tabu_length > 0 ? -Inf : _SCORE_TIE_TOL
            best_op = 0 # 1 = add, 2 = remove, 3 = reverse
            best_u = 0
            best_v = 0
            best_sv = 0.0
            best_su = 0.0

            @inbounds for u in 1:n, v in 1:n
                u == v && continue
                if !adj[u, v] && !adj[v, u]
                    # Candidate: Add u -> v
                    bl[u, v] && continue
                    pa_v = _parent_indices(adj, v)
                    length(pa_v) < max_pa || continue
                    _would_create_cycle_add(adj, u, v) && continue
                    if tabu_length > 0
                        adj[u, v] = true
                        is_tabu = _adj_hash(adj) in tabu_set
                        adj[u, v] = false
                        is_tabu && continue
                    end
                    push!(pa_v, u)
                    sv_new = _eval_local!(oracle, v, pa_v)
                    delta = sv_new - node_scores[v]
                    if (best_op == 0 && delta > best_delta) ||
                            (best_op != 0 && delta > best_delta + _SCORE_TIE_TOL)
                        best_delta = delta
                        best_op = 1
                        best_u = u
                        best_v = v
                        best_sv = sv_new
                    end
                elseif adj[u, v]
                    # Candidate: Delete u -> v
                    if !wl[u, v]
                        pa_v = _parent_indices(adj, v)
                        pa_v_new = Int[p for p in pa_v if p != u]
                        ok_del = true
                        if tabu_length > 0
                            adj[u, v] = false
                            ok_del = !(_adj_hash(adj) in tabu_set)
                            adj[u, v] = true
                        end
                        if ok_del
                            sv_new = _eval_local!(oracle, v, pa_v_new)
                            delta = sv_new - node_scores[v]
                            if (best_op == 0 && delta > best_delta) ||
                                    (best_op != 0 && delta > best_delta + _SCORE_TIE_TOL)
                                best_delta = delta
                                best_op = 2
                                best_u = u
                                best_v = v
                                best_sv = sv_new
                            end
                        end

                        # Candidate: Reverse u -> v to v -> u
                        if !bl[v, u]
                            pa_u = _parent_indices(adj, u)
                            if length(pa_u) < max_pa && !_would_create_cycle_rev(adj, u, v)
                                ok_rev = true
                                if tabu_length > 0
                                    adj[u, v] = false
                                    adj[v, u] = true
                                    ok_rev = !(_adj_hash(adj) in tabu_set)
                                    adj[v, u] = false
                                    adj[u, v] = true
                                end
                                if ok_rev
                                    sv_new = _eval_local!(oracle, v, pa_v_new)
                                    push!(pa_u, v)
                                    su_new = _eval_local!(oracle, u, pa_u)
                                    delta = (sv_new - node_scores[v]) +
                                        (su_new - node_scores[u])
                                    if (best_op == 0 && delta > best_delta) ||
                                            (best_op != 0 && delta > best_delta + _SCORE_TIE_TOL)
                                        best_delta = delta
                                        best_op = 3
                                        best_u = u
                                        best_v = v
                                        best_sv = sv_new
                                        best_su = su_new
                                    end
                                end
                            end
                        end
                    end
                end
            end

            best_op == 0 && break
            if tabu_length == 0 && best_delta <= _SCORE_TIE_TOL
                break
            end

            # Apply chosen move
            if best_op == 1
                adj[best_u, best_v] = true
                node_scores[best_v] = best_sv
            elseif best_op == 2
                adj[best_u, best_v] = false
                node_scores[best_v] = best_sv
            else
                adj[best_u, best_v] = false
                adj[best_v, best_u] = true
                node_scores[best_v] = best_sv
                node_scores[best_u] = best_su
            end
            cur_score = sum(node_scores)
            total_steps += 1

            if cur_score > best_score + _SCORE_TIE_TOL
                best_score = cur_score
                best_adj = copy(adj)
                non_improving = 0
            else
                non_improving += 1
            end

            if tabu_length > 0
                h = _adj_hash(adj)
                push!(tabu_queue, h)
                push!(tabu_set, h)
                while length(tabu_queue) > tabu_length
                    old_h = popfirst!(tabu_queue)
                    if !(old_h in tabu_queue)
                        delete!(tabu_set, old_h)
                    end
                end
                non_improving >= max_tabu_steps && break
            end
        end

        if best_score > global_best_score + _SCORE_TIE_TOL
            global_best_score = best_score
            global_best_adj = best_adj
        end
    end

    dag = BNGraph(data.names, global_best_adj)
    cp = cpdag(dag)
    meta = Dict{Symbol, Any}(
        :iss => iss, :iss_mu => iss_mu, :iss_w => iss_w,
        :variance => variance, :tabu_length => tabu_length,
        :restarts => restarts, :max_parents => max_pa
    )
    return StructureLearningResult(
        dag, cp, global_best_score, score, algorithm,
        oracle.n_evals, total_steps, nothing, meta
    )
end

"""
    learn_hc(data; score = :auto, iss = 1.0, iss_mu = 1.0, iss_w = nothing,
             variance = :unbiased, max_parents = nothing, blacklist = Pair{Symbol,Symbol}[],
             whitelist = Pair{Symbol,Symbol}[], tabu_length = 0, max_tabu_steps = 0,
             restarts = 0, perturb = 2, start = nothing, max_iter = 10_000,
             rng = Xoshiro(1)) -> StructureLearningResult

Learn a Bayesian network DAG via greedy Hill-Climbing with edge addition, edge removal,
and edge reversal operators, local score caching, optional random restarts, arc
blacklists/whitelists, and in-degree cap `max_parents`.

Accepts a [`DiscreteDataset`](@ref), [`ContinuousDataset`](@ref), or
[`HybridDataset`](@ref).
"""
function learn_hc(
        data::Union{DiscreteDataset, ContinuousDataset, HybridDataset};
        score::Symbol = :auto, iss::Real = 1.0, iss_mu::Real = 1.0, iss_w = nothing,
        variance::Symbol = :unbiased,
        max_parents::Union{Nothing, Int} = nothing,
        blacklist = Pair{Symbol, Symbol}[],
        whitelist = Pair{Symbol, Symbol}[],
        tabu_length::Int = 0, max_tabu_steps::Int = 0,
        restarts::Int = 0, perturb::Int = 2,
        start::Union{Nothing, BNGraph} = nothing,
        max_iter::Int = 10_000, rng::AbstractRNG = Xoshiro(1)
    )
    sc = score === :auto ? _default_score(data) : score
    aw = iss_w === nothing ? Float64(n_variables(data) + 2) : Float64(iss_w)
    return _hc_tabu_core(
        data, sc, Float64(iss), Float64(iss_mu), aw, variance,
        max_parents, blacklist, whitelist, tabu_length, max_tabu_steps,
        restarts, perturb, start, max_iter, rng, :hc
    )
end

"""
    learn_tabu(data; score = :auto, tabu_length = 10, max_tabu_steps = 10,
               kwargs...) -> StructureLearningResult

Learn a Bayesian network DAG via Tabu Search (extending greedy hill-climbing with a
fixed-length tabu list of visited DAG states to escape local optima). Accepts the same
keyword arguments as [`learn_hc`](@ref).
"""
function learn_tabu(
        data::Union{DiscreteDataset, ContinuousDataset, HybridDataset};
        score::Symbol = :auto, iss::Real = 1.0, iss_mu::Real = 1.0, iss_w = nothing,
        variance::Symbol = :unbiased,
        max_parents::Union{Nothing, Int} = nothing,
        blacklist = Pair{Symbol, Symbol}[],
        whitelist = Pair{Symbol, Symbol}[],
        tabu_length::Int = 10, max_tabu_steps::Int = 10,
        restarts::Int = 0, perturb::Int = 2,
        start::Union{Nothing, BNGraph} = nothing,
        max_iter::Int = 10_000, rng::AbstractRNG = Xoshiro(1)
    )
    tabu_length >= 1 || throw(ArgumentError("tabu_length must be >= 1, got $tabu_length"))
    max_tabu_steps >= 1 ||
        throw(ArgumentError("max_tabu_steps must be >= 1, got $max_tabu_steps"))
    sc = score === :auto ? _default_score(data) : score
    aw = iss_w === nothing ? Float64(n_variables(data) + 2) : Float64(iss_w)
    return _hc_tabu_core(
        data, sc, Float64(iss), Float64(iss_mu), aw, variance,
        max_parents, blacklist, whitelist, tabu_length, max_tabu_steps,
        restarts, perturb, start, max_iter, rng, :tabu
    )
end

# ==============================================================================
# 4. Greedy Equivalence Search (`learn_ges`, Chickering 2002)
# ==============================================================================

function _is_clique(cadj::BitMatrix, nodes::Vector{Int})
    m = length(nodes)
    @inbounds for i in 1:(m - 1)
        u = nodes[i]
        for j in (i + 1):m
            v = nodes[j]
            (cadj[u, v] || cadj[v, u]) || return false
        end
    end
    return true
end

function _all_semidirected_paths_blocked(
        cadj::BitMatrix, src::Int, dst::Int,
        blocked_nodes::Vector{Int}
    )
    n = size(cadj, 1)
    blocked = falses(n)
    for b in blocked_nodes
        blocked[b] = true
    end
    # Return true iff NO semi-directed path from src to dst avoids blocked_nodes
    visited = falses(n)
    visited[src] = true
    stack = Int[src]
    while !isempty(stack)
        cur = pop!(stack)
        @inbounds for nxt in 1:n
            # Semi-directed step cur -> nxt or cur - nxt means cadj[cur, nxt] == true
            if cadj[cur, nxt]
                nxt == dst && return false
                if !blocked[nxt] && !visited[nxt]
                    visited[nxt] = true
                    push!(stack, nxt)
                end
            end
        end
    end
    return true
end

function _subsets_up_to(items::Vector{Int}, max_k::Int)
    m = length(items)
    lim = min(m, max_k)
    out = Vector{Vector{Int}}([Int[]])
    for sz in 1:lim
        _collect_combos!(out, items, sz, 1, Int[])
    end
    return out
end

function _collect_combos!(
        out::Vector{Vector{Int}}, items::Vector{Int},
        sz::Int, start_idx::Int, cur::Vector{Int}
    )
    if length(cur) == sz
        push!(out, copy(cur))
        return nothing
    end
    m = length(items)
    need = sz - length(cur)
    for i in start_idx:(m - need + 1)
        push!(cur, items[i])
        _collect_combos!(out, items, sz, i + 1, cur)
        pop!(cur)
    end
    return nothing
end

function _cpdag_parents(cadj::BitMatrix, v::Int)
    n = size(cadj, 1)
    out = Int[]
    @inbounds for u in 1:n
        (cadj[u, v] && !cadj[v, u]) && push!(out, u)
    end
    return out
end

function _cpdag_undir_neighbors(cadj::BitMatrix, v::Int)
    n = size(cadj, 1)
    out = Int[]
    @inbounds for u in 1:n
        (cadj[u, v] && cadj[v, u]) && push!(out, u)
    end
    return out
end

function _cpdag_adjacent(cadj::BitMatrix, u::Int, v::Int)
    return cadj[u, v] || cadj[v, u]
end

"""
    learn_ges(data; score = :auto, iss = 1.0, iss_mu = 1.0, iss_w = nothing,
              variance = :unbiased, max_parents = nothing,
              blacklist = Pair{Symbol,Symbol}[], whitelist = Pair{Symbol,Symbol}[],
              max_iter = 5_000) -> StructureLearningResult

Learn a Bayesian network Markov equivalence class via Chickering's (2002) **Greedy
Equivalence Search (GES)** over [`CPDAG`](@ref) space:

1. **Forward phase (Insert)**: greedily applies the highest-scoring valid
   `Insert(X, Y, T)` operator (Chickering 2002, Theorem 15) until no positive-delta
   insertion exists.
2. **Backward phase (Delete)**: greedily applies the highest-scoring valid
   `Delete(X, Y, H)` operator (Chickering 2002, Theorem 17) until no positive-delta
   deletion exists.

Requires a score-equivalent scoring criterion (`:bic`, `:bdeu`, `:loglik`, `:bic_g`,
`:loglik_g`, `:bge`).
"""
function learn_ges(
        data::Union{DiscreteDataset, ContinuousDataset};
        score::Symbol = :auto, iss::Real = 1.0, iss_mu::Real = 1.0, iss_w = nothing,
        variance::Symbol = :unbiased,
        max_parents::Union{Nothing, Int} = nothing,
        blacklist = Pair{Symbol, Symbol}[],
        whitelist = Pair{Symbol, Symbol}[],
        max_iter::Int = 5_000
    )
    sc = score === :auto ? _default_score(data) : score
    sc in (:bic, :aic, :bdeu, :loglik, :bic_g, :aic_g, :loglik_g, :bge) ||
        throw(ArgumentError("GES requires a score-equivalent discrete or Gaussian score, got :$sc"))
    n = n_variables(data)
    bl = _parse_arc_constraints(data, blacklist)
    wl = _parse_arc_constraints(data, whitelist)
    @inbounds for u in 1:n, v in 1:n
        (bl[u, v] && wl[u, v]) &&
            throw(StructureLearningError("arc :$(data.names[u]) => :$(data.names[v]) is both blacklisted and whitelisted"))
    end
    is_acyclic(wl) ||
        throw(StructureLearningError("whitelisted arcs contain a directed cycle"))
    max_pa = max_parents === nothing ? (n - 1) : max_parents
    max_pa >= 0 || throw(ArgumentError("max_parents must be >= 0, got $max_pa"))

    aw = iss_w === nothing ? Float64(n + 2) : Float64(iss_w)
    oracle = _make_oracle(data, sc, Float64(iss), Float64(iss_mu), aw, variance)

    cur_dag = BNGraph(data.names, wl)
    cur_cp = cpdag(cur_dag)
    steps = 0

    # --- Phase 1: Forward Equivalence Search (Insert) ---
    for _iter in 1:max_iter
        cadj = cur_cp.adj
        best_delta = 1.0e-10
        best_x = 0
        best_y = 0
        best_T = Int[]

        for y in 1:n
            pa_y = _cpdag_parents(cadj, y)
            nb_y = _cpdag_undir_neighbors(cadj, y)
            for x in 1:n
                x == y && continue
                _cpdag_adjacent(cadj, x, y) && continue
                bl[x, y] && continue

                na_yx = Int[w for w in nb_y if _cpdag_adjacent(cadj, w, x)]
                cand_t = Int[w for w in nb_y if !_cpdag_adjacent(cadj, w, x)]
                rem_budget = max_pa - (length(pa_y) + length(na_yx) + 1)
                rem_budget < 0 && continue
                # Enumerate valid subsets T ⊆ N(y) \ Adj(x)
                t_lim = min(length(cand_t), rem_budget, 8)
                for T in _subsets_up_to(cand_t, t_lim)
                    na_union_T = vcat(na_yx, T)
                    _is_clique(cadj, na_union_T) || continue
                    _all_semidirected_paths_blocked(cadj, y, x, na_union_T) || continue

                    pa_base = vcat(pa_y, na_union_T)
                    pa_plus = vcat(pa_base, [x])
                    delta = _eval_local!(oracle, y, pa_plus) -
                        _eval_local!(oracle, y, pa_base)
                    if (best_x == 0 && delta > best_delta) ||
                            (best_x != 0 && delta > best_delta + _SCORE_TIE_TOL)
                        best_delta = delta
                        best_x = x
                        best_y = y
                        best_T = T
                    end
                end
            end
        end

        best_x == 0 && break
        # Apply Insert(best_x, best_y, best_T) on PDAG, extend to DAG, recompute CPDAG
        new_pdag = copy(cadj)
        new_pdag[best_x, best_y] = true
        new_pdag[best_y, best_x] = false
        for t in best_T
            new_pdag[t, best_y] = true
            new_pdag[best_y, t] = false
        end
        cur_dag = cpdag_to_dag(CPDAG(data.names, new_pdag))
        cur_cp = cpdag(cur_dag)
        steps += 1
    end

    # --- Phase 2: Backward Equivalence Search (Delete) ---
    for _iter in 1:max_iter
        cadj = cur_cp.adj
        best_delta = 1.0e-10
        best_x = 0
        best_y = 0
        best_H = Int[]

        for y in 1:n
            pa_y = _cpdag_parents(cadj, y)
            nb_y = _cpdag_undir_neighbors(cadj, y)
            for x in 1:n
                x == y && continue
                # Consider directed x -> y or undirected x - y (meaning cadj[x, y] == true)
                cadj[x, y] || continue
                (wl[x, y] || (cadj[y, x] && wl[y, x])) && continue

                na_yx = Int[w for w in nb_y if w != x && _cpdag_adjacent(cadj, w, x)]
                h_lim = min(length(na_yx), 8)
                for H in _subsets_up_to(na_yx, h_lim)
                    h_set = Set{Int}(H)
                    na_minus_H = Int[w for w in na_yx if !(w in h_set)]
                    _is_clique(cadj, na_minus_H) || continue

                    # Parent set without x and with x
                    pa_wo_x = Int[p for p in pa_y if p != x]
                    append!(pa_wo_x, na_minus_H)
                    pa_with_x = vcat(pa_wo_x, [x])
                    delta = _eval_local!(oracle, y, pa_wo_x) -
                        _eval_local!(oracle, y, pa_with_x)
                    if (best_x == 0 && delta > best_delta) ||
                            (best_x != 0 && delta > best_delta + _SCORE_TIE_TOL)
                        best_delta = delta
                        best_x = x
                        best_y = y
                        best_H = H
                    end
                end
            end
        end

        best_x == 0 && break
        # Apply Delete(best_x, best_y, best_H)
        new_pdag = copy(cadj)
        new_pdag[best_x, best_y] = false
        new_pdag[best_y, best_x] = false
        for h in best_H
            new_pdag[best_y, h] = true
            new_pdag[h, best_y] = false
            if new_pdag[best_x, h] && new_pdag[h, best_x]
                new_pdag[best_x, h] = true
                new_pdag[h, best_x] = false
            end
        end
        cur_dag = cpdag_to_dag(CPDAG(data.names, new_pdag))
        cur_cp = cpdag(cur_dag)
        steps += 1
    end

    final_score = 0.0
    for v in 1:n
        final_score += _eval_local!(oracle, v, _parent_indices(cur_dag.adj, v))
    end
    meta = Dict{Symbol, Any}(
        :iss => iss, :iss_mu => iss_mu, :iss_w => iss_w,
        :variance => variance, :max_parents => max_pa
    )
    return StructureLearningResult(
        cur_dag, cur_cp, final_score, sc, :ges,
        oracle.n_evals, steps, nothing, meta
    )
end

# ==============================================================================
# 5. Constraint-Based PC-Stable (`learn_pc`, Colombo & Maathuis 2014)
# ==============================================================================

function _apply_meek_rules!(pdag::BitMatrix)
    n = size(pdag, 1)
    changed = true
    while changed
        changed = false
        @inbounds for a in 1:n, b in 1:n
            a == b && continue
            # Look for undirected edge a - b
            (pdag[a, b] && pdag[b, a]) || continue

            # Meek R1: exists c -> a such that c not adjacent to b => orient a -> b
            orient_ab = false
            for c in 1:n
                (c == a || c == b) && continue
                if pdag[c, a] && !pdag[a, c] && !pdag[c, b] && !pdag[b, c]
                    orient_ab = true
                    break
                end
            end

            # Meek R2: exists c such that a -> c -> b => orient a -> b
            if !orient_ab
                for c in 1:n
                    (c == a || c == b) && continue
                    if pdag[a, c] && !pdag[c, a] && pdag[c, b] && !pdag[b, c]
                        orient_ab = true
                        break
                    end
                end
            end

            # Meek R3: exist non-adjacent c, d with a - c, a - d, c -> b, d -> b => orient a -> b
            if !orient_ab
                for c in 1:n
                    (c == a || c == b) && continue
                    (pdag[a, c] && pdag[c, a] && pdag[c, b] && !pdag[b, c]) || continue
                    for d in (c + 1):n
                        (d == a || d == b) && continue
                        (pdag[a, d] && pdag[d, a] && pdag[d, b] && !pdag[b, d]) || continue
                        if !pdag[c, d] && !pdag[d, c]
                            orient_ab = true
                            break
                        end
                    end
                    orient_ab && break
                end
            end

            # Meek R4: exist c, d with a - c, c -> d -> b, a adjacent to d, c not adj to b => orient a -> b
            if !orient_ab
                for c in 1:n
                    (c == a || c == b) && continue
                    (pdag[a, c] && pdag[c, a] && !pdag[c, b] && !pdag[b, c]) || continue
                    for d in 1:n
                        (d == a || d == b || d == c) && continue
                        if pdag[c, d] && !pdag[d, c] && pdag[d, b] && !pdag[b, d] &&
                                (pdag[a, d] || pdag[d, a])
                            orient_ab = true
                            break
                        end
                    end
                    orient_ab && break
                end
            end

            if orient_ab
                pdag[b, a] = false
                changed = true
            end
        end
    end
    return pdag
end

function _fallback_dag_from_pdag(names::Vector{Symbol}, pdag::BitMatrix)
    n = length(names)
    dag_adj = falses(n, n)
    # First keep strictly directed edges that don't introduce a cycle
    for u in 1:n, v in 1:n
        if pdag[u, v] && !pdag[v, u]
            if !_would_create_cycle_add(dag_adj, u, v)
                dag_adj[u, v] = true
            end
        end
    end
    # Orient remaining undirected edges acyclically
    for u in 1:n, v in (u + 1):n
        if pdag[u, v] && pdag[v, u]
            if !_would_create_cycle_add(dag_adj, u, v)
                dag_adj[u, v] = true
            elseif !_would_create_cycle_add(dag_adj, v, u)
                dag_adj[v, u] = true
            end
        end
    end
    return BNGraph(names, dag_adj)
end

"""
    learn_pc(data; test = :auto, alpha = 0.05, max_cond_size = nothing,
             blacklist = Pair{Symbol,Symbol}[],
             whitelist = Pair{Symbol,Symbol}[]) -> StructureLearningResult

Learn a Bayesian network [`CPDAG`](@ref) and consistent [`BNGraph`](@ref) extension using
the order-independent **PC-stable** algorithm (Colombo & Maathuis 2014):

1. Skeleton discovery freezing adjacency lists at the start of each conditioning-set size
   ``\\ell = 0, 1, \\dots`` using [`ci_test`](@ref) (`:g2` / `:x2` for discrete data,
   `:fisher_z` for Gaussian data).
2. Unshielded collider (v-structure) orientation from recorded separating sets.
3. Meek orientation rules R1–R4 to closure, followed by Dor–Tarsi (1992) DAG extension.
"""
function learn_pc(
        data::Union{DiscreteDataset, ContinuousDataset};
        test::Symbol = :auto, alpha::Real = 0.05,
        max_cond_size::Union{Nothing, Int} = nothing,
        blacklist = Pair{Symbol, Symbol}[],
        whitelist = Pair{Symbol, Symbol}[]
    )
    (0.0 < alpha < 1.0) || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    n = n_variables(data)
    bl = _parse_arc_constraints(data, blacklist)
    wl = _parse_arc_constraints(data, whitelist)
    t_sym = test === :auto ? (data isa DiscreteDataset ? :g2 : :fisher_z) : test
    a_f = Float64(alpha)

    # Start from complete undirected graph minus mutually blacklisted pairs
    skel = trues(n, n)
    @inbounds for i in 1:n
        skel[i, i] = false
        for j in (i + 1):n
            if bl[i, j] && bl[j, i]
                skel[i, j] = false
                skel[j, i] = false
            end
        end
    end

    sepsets = Dict{Tuple{Int, Int}, Vector{Int}}()
    n_tests = 0
    max_l = max_cond_size === nothing ? (n - 2) : min(max_cond_size, n - 2)

    # Phase 1: PC-stable skeleton discovery
    ell = 0
    while ell <= max_l
        # Freeze adjacency sets at the start of level ell (Colombo & Maathuis 2014)
        frozen_adj = [Int[j for j in 1:n if skel[i, j]] for i in 1:n]
        any_eligible = false
        for i in 1:n
            length(frozen_adj[i]) - 1 >= ell && (any_eligible = true; break)
        end
        any_eligible || break

        for i in 1:n
            nbs_i = frozen_adj[i]
            length(nbs_i) - 1 >= ell || continue
            for j in nbs_i
                skel[i, j] || continue
                (wl[i, j] || wl[j, i]) && continue
                cand = Int[k for k in nbs_i if k != j]
                length(cand) >= ell || continue
                combos = _subsets_of_exact_size(cand, ell)
                removed = false
                for S in combos
                    n_tests += 1
                    res = data isa DiscreteDataset ?
                        _discrete_ci_test(data, i, j, S, t_sym, a_f) :
                        _gaussian_ci_test(data, i, j, S, t_sym, a_f)
                    if res.independent
                        skel[i, j] = false
                        skel[j, i] = false
                        pair_key = i < j ? (i, j) : (j, i)
                        sepsets[pair_key] = S
                        removed = true
                        break
                    end
                end
                removed && continue
            end
        end
        ell += 1
    end

    # Phase 2: Orient whitelisted directed arcs & unshielded v-structures
    pdag = copy(skel)
    @inbounds for u in 1:n, v in 1:n
        if wl[u, v] && !wl[v, u]
            pdag[u, v] = true
            pdag[v, u] = false
        elseif bl[u, v] && !bl[v, u] && pdag[u, v] && pdag[v, u]
            pdag[u, v] = false
        end
    end

    @inbounds for k in 1:n
        nbs = Int[u for u in 1:n if skel[u, k]]
        m = length(nbs)
        for a_idx in 1:(m - 1)
            i = nbs[a_idx]
            for b_idx in (a_idx + 1):m
                j = nbs[b_idx]
                skel[i, j] && continue # shielded triple
                pair_key = i < j ? (i, j) : (j, i)
                ss = get(sepsets, pair_key, Int[])
                if !(k in ss)
                    # Orient i -> k <- j if not conflicting with reversed directed edge
                    if pdag[i, k] && pdag[k, i]
                        pdag[k, i] = false
                    end
                    if pdag[j, k] && pdag[k, j]
                        pdag[k, j] = false
                    end
                end
            end
        end
    end

    # Phase 3: Apply Meek orientation rules R1-R4
    _apply_meek_rules!(pdag)
    cp = CPDAG(data.names, pdag)

    extendable = true
    dag = try
        cpdag_to_dag(cp)
    catch
        extendable = false
        _fallback_dag_from_pdag(data.names, pdag)
    end

    meta = Dict{Symbol, Any}(
        :test => t_sym, :alpha => a_f,
        :max_cond_size => max_l, :extendable => extendable
    )
    return StructureLearningResult(
        dag, cp, NaN, t_sym, :pc_stable, n_tests, ell,
        sepsets, meta
    )
end

function _subsets_of_exact_size(items::Vector{Int}, sz::Int)
    sz == 0 && return Vector{Vector{Int}}([Int[]])
    out = Vector{Vector{Int}}()
    _collect_combos!(out, items, sz, 1, Int[])
    return out
end

# ==============================================================================
# 6. Bootstrap Structural Stability (Scutari & Nagarajan 2013)
# ==============================================================================

"""
    ArcStrengthResult(names, strength, direction, n_boot, method, arcs)

Immutable result of [`bootstrap_structure`](@ref) recording empirical bootstrap edge
presence probabilities `strength[u, v]` (symmetric: frequency of `u -> v` or `v -> u`
across `n_boot` replicates) and conditional orientation probabilities `direction[u, v]`
(frequency of `u -> v` given that an edge exists between `u` and `v`; Scutari & Nagarajan
2013).

Implements `Tables.jl` row access over `arcs`.
"""
struct ArcStrengthResult
    names::Vector{Symbol}
    strength::Matrix{Float64}
    direction::Matrix{Float64}
    n_boot::Int
    method::Symbol
    arcs::Vector{
        NamedTuple{
            (:from, :to, :strength, :direction),
            Tuple{Symbol, Symbol, Float64, Float64},
        },
    }
end

function _run_bootstrap_learner(
        data::Union{DiscreteDataset, ContinuousDataset},
        method::Symbol, rng::AbstractRNG; kwargs...
    )
    if method === :hc
        return learn_hc(data; rng = rng, kwargs...)
    elseif method === :tabu
        return learn_tabu(data; rng = rng, kwargs...)
    elseif method === :ges
        return learn_ges(data; kwargs...)
    else
        return learn_pc(data; kwargs...)
    end
end

function _run_bootstrap_learner(
        data::HybridDataset, method::Symbol, rng::AbstractRNG;
        kwargs...
    )
    if method === :hc
        return learn_hc(data; rng = rng, kwargs...)
    elseif method === :tabu
        return learn_tabu(data; rng = rng, kwargs...)
    else
        throw(ArgumentError("bootstrap method :$method is not supported for HybridDataset; use :hc or :tabu"))
    end
end

"""
    bootstrap_structure(data; n_boot = 100, method = :hc, rng = Xoshiro(1),
                        kwargs...) -> ArcStrengthResult

Estimate empirical arc presence (`strength`) and orientation (`direction`) probabilities
via nonparametric row bootstrapping (Friedman, Goldszmidt & Wyner 1999; Scutari &
Nagarajan 2013).

`method` may be `:hc`, `:tabu`, `:ges`, or `:pc`; remaining `kwargs...` are forwarded to
the corresponding learner.
"""
function bootstrap_structure(
        data::Union{DiscreteDataset, ContinuousDataset, HybridDataset};
        n_boot::Int = 100, method::Symbol = :hc,
        rng::AbstractRNG = Xoshiro(1), kwargs...
    )
    n_boot >= 1 || throw(ArgumentError("n_boot must be >= 1, got $n_boot"))
    method in (:hc, :tabu, :ges, :pc) ||
        throw(ArgumentError("unknown bootstrap method :$method; expected :hc, :tabu, :ges, or :pc"))
    if data isa HybridDataset && (method === :ges || method === :pc)
        throw(ArgumentError("bootstrap method :$method is not supported for HybridDataset; use :hc or :tabu"))
    end
    n = n_observations(data)
    p = n_variables(data)
    dir_counts = zeros(Int, p, p)
    idx_buf = Vector{Int}(undef, n)

    for _b in 1:n_boot
        @inbounds for i in 1:n
            idx_buf[i] = rand(rng, 1:n)
        end
        boot_data = _subset_rows(data, idx_buf)
        res = _run_bootstrap_learner(boot_data, method, rng; kwargs...)
        @inbounds for u in 1:p, v in 1:p
            res.dag.adj[u, v] && (dir_counts[u, v] += 1)
        end
    end

    strength = zeros(Float64, p, p)
    direction = zeros(Float64, p, p)
    arcs = NamedTuple{
        (:from, :to, :strength, :direction),
        Tuple{Symbol, Symbol, Float64, Float64},
    }[]
    @inbounds for u in 1:p, v in 1:p
        u == v && continue
        tot = dir_counts[u, v] + dir_counts[v, u]
        str = tot / Float64(n_boot)
        dir = tot == 0 ? 0.0 : dir_counts[u, v] / Float64(tot)
        strength[u, v] = str
        direction[u, v] = dir
        if tot > 0
            push!(
                arcs,
                (;
                    from = data.names[u], to = data.names[v], strength = str,
                    direction = dir,
                )
            )
        end
    end
    sort!(arcs; by = r -> (-r.strength, -r.direction, String(r.from), String(r.to)))
    return ArcStrengthResult(copy(data.names), strength, direction, n_boot, method, arcs)
end

function _auto_strength_threshold(res::ArcStrengthResult)
    # Scutari & Nagarajan (2013) L1-CDF empirical significance threshold over unique pairs
    p = length(res.names)
    vals = Float64[]
    @inbounds for u in 1:p, v in (u + 1):p
        push!(vals, res.strength[u, v])
    end
    isempty(vals) && return 0.5
    sort!(vals)
    m = length(vals)
    uniq = unique(vals)
    best_t = 0.5
    best_l1 = Inf
    for t in uniq
        # CDF of step function jumping at t vs empirical CDF
        frac_below = count(<(t), vals) / Float64(m)
        l1 = 0.0
        for (k, v) in enumerate(vals)
            ecdf_k = k / Float64(m)
            step_k = v < t ? 0.0 : 1.0
            l1 += abs(ecdf_k - step_k)
        end
        # Penalise degenerate thresholds at 0 or 1 lightly
        score_l1 = l1 / Float64(m) + 1.0e-9 * abs(t - 0.5)
        if score_l1 < best_l1 && frac_below < 1.0
            best_l1 = score_l1
            best_t = t
        end
    end
    return clamp(best_t, 0.5, 1.0)
end

"""
    averaged_network(res::ArcStrengthResult; threshold = nothing) -> BNGraph

Construct a consensus [`BNGraph`](@ref) from bootstrap [`ArcStrengthResult`](@ref) by
retaining arcs with `strength >= threshold` and `direction >= 0.5` (added in descending
order of strength and direction while maintaining acyclicity).

When `threshold === nothing`, uses an automatic empirical CDF threshold in `[0.5, 1.0]`
following Scutari & Nagarajan (2013).
"""
function averaged_network(res::ArcStrengthResult; threshold::Union{Nothing, Real} = nothing)
    tau = threshold === nothing ? _auto_strength_threshold(res) : Float64(threshold)
    (isfinite(tau) && 0.0 <= tau <= 1.0) ||
        throw(ArgumentError("threshold must lie in [0, 1], got $threshold"))
    n = length(res.names)
    n2i = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(res.names))
    adj = falses(n, n)
    seen_pair = falses(n, n)
    for row in res.arcs
        row.strength >= tau || continue
        row.direction >= 0.5 || continue
        u = n2i[row.from]
        v = n2i[row.to]
        seen_pair[u, v] && continue
        if !_would_create_cycle_add(adj, u, v)
            adj[u, v] = true
            seen_pair[u, v] = true
            seen_pair[v, u] = true
        end
    end
    return BNGraph(res.names, adj)
end
