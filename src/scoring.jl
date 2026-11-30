# Decomposable Bayesian network scoring functions:
# - Discrete: :loglik, :aic, :bic, :bdeu (Heckerman-Geiger-Chickering 1995), :k2 (Cooper-Herskovits 1992)
# - Continuous Gaussian: :loglik_g, :aic_g, :bic_g, :bge (Kuipers-Moffa-Heckerman 2014)
# - Hybrid CLG: :loglik_cg, :aic_cg, :bic_cg

const _DISCRETE_SCORES = (:loglik, :aic, :bic, :bdeu, :k2)
const _GAUSSIAN_SCORES = (:loglik_g, :aic_g, :bic_g, :bge)
const _HYBRID_SCORES = (:loglik_cg, :aic_cg, :bic_cg)

# ==============================================================================
# 1. Discrete Local Scoring
# ==============================================================================

function _discrete_local_score(node_idx::Int, parent_idxs::Vector{Int},
                               data::DiscreteDataset, score::Symbol, iss::Float64)
    data.has_missing &&
        throw(ParameterLearningError("closed-form discrete scoring requires complete data; use complete_cases(data) or fit_bn_em"))
    score in _DISCRETE_SCORES ||
        throw(ArgumentError("unknown discrete score :$score; expected one of $_DISCRETE_SCORES"))
    if score === :bdeu
        (isfinite(iss) && iss > 0.0) ||
            throw(ArgumentError("BDeu equivalent sample size `iss` must be finite and > 0, got $iss"))
    end

    n = size(data.codes, 1)
    r = length(data.states[node_idx])
    np = length(parent_idxs)

    # Compute parent configuration cardinality q and strides
    q = 1
    strides = Vector{Int}(undef, np)
    for k in 1:np
        strides[k] = q
        rk = length(data.states[parent_idxs[k]])
        q_next = Base.Checked.mul_with_overflow(q, rk)
        q = q_next[2] ? typemax(Int) : q_next[1]
    end

    # Accumulate N_{j, k} counts using dense matrix for moderate q or sparse Dict for huge q
    use_dense = q <= 65536
    if use_dense
        counts = zeros(Int, q, r)
        row_totals = zeros(Int, q)
        @inbounds for i in 1:n
            cfg = 1
            for k in 1:np
                cfg += (data.codes[i, parent_idxs[k]] - 1) * strides[k]
            end
            st = data.codes[i, node_idx]
            counts[cfg, st] += 1
            row_totals[cfg] += 1
        end
        return _score_from_dense_counts(counts, row_totals, q, r, n, score, iss)
    else
        # Sparse tuple-keyed contingency table when q is huge
        sp_counts = Dict{Vector{Int},Vector{Int}}()
        key_buf = Vector{Int}(undef, np)
        @inbounds for i in 1:n
            for k in 1:np
                key_buf[k] = data.codes[i, parent_idxs[k]]
            end
            vec = get(sp_counts, key_buf, nothing)
            if vec === nothing
                vec = zeros(Int, r)
                sp_counts[copy(key_buf)] = vec
            end
            vec[data.codes[i, node_idx]] += 1
        end
        return _score_from_sparse_counts(sp_counts, q, r, n, score, iss)
    end
end

function _score_from_dense_counts(counts::Matrix{Int}, row_totals::Vector{Int},
                                  q::Int, r::Int, n::Int, score::Symbol, iss::Float64)
    if score === :loglik || score === :aic || score === :bic
        ll = 0.0
        @inbounds for j in 1:q
            nij = row_totals[j]
            nij == 0 && continue
            log_nij = log(Float64(nij))
            for k in 1:r
                nijk = counts[j, k]
                if nijk > 0
                    ll += nijk * (log(Float64(nijk)) - log_nij)
                end
            end
        end
        score === :loglik && return ll
        n_params = Float64(q) * Float64(r - 1)
        score === :aic && return ll - n_params
        return ll - 0.5 * n_params * log(Float64(n))
    elseif score === :bdeu
        alpha_ij = iss / Float64(q)
        alpha_ijk = iss / (Float64(q) * Float64(r))
        lg_aij = loggamma(alpha_ij)
        lg_aijk = loggamma(alpha_ijk)
        s = 0.0
        @inbounds for j in 1:q
            nij = row_totals[j]
            nij == 0 && continue
            s += lg_aij - loggamma(alpha_ij + nij)
            for k in 1:r
                nijk = counts[j, k]
                if nijk > 0
                    s += loggamma(alpha_ijk + nijk) - lg_aijk
                end
            end
        end
        return s
    else # :k2
        lg_r = loggamma(Float64(r))
        s = 0.0
        @inbounds for j in 1:q
            nij = row_totals[j]
            nij == 0 && continue
            s += lg_r - loggamma(Float64(r + nij))
            for k in 1:r
                nijk = counts[j, k]
                if nijk > 0
                    s += loggamma(Float64(1 + nijk))
                end
            end
        end
        return s
    end
end

function _score_from_sparse_counts(sp_counts::Dict{Vector{Int},Vector{Int}},
                                   q::Int, r::Int, n::Int, score::Symbol, iss::Float64)
    if score === :loglik || score === :aic || score === :bic
        ll = 0.0
        for vec in values(sp_counts)
            nij = sum(vec)
            nij == 0 && continue
            log_nij = log(Float64(nij))
            for nijk in vec
                if nijk > 0
                    ll += nijk * (log(Float64(nijk)) - log_nij)
                end
            end
        end
        score === :loglik && return ll
        n_params = Float64(q) * Float64(r - 1)
        score === :aic && return ll - n_params
        return ll - 0.5 * n_params * log(Float64(n))
    elseif score === :bdeu
        alpha_ij = iss / Float64(q)
        alpha_ijk = iss / (Float64(q) * Float64(r))
        lg_aij = loggamma(alpha_ij)
        lg_aijk = loggamma(alpha_ijk)
        s = 0.0
        for vec in values(sp_counts)
            nij = sum(vec)
            nij == 0 && continue
            s += lg_aij - loggamma(alpha_ij + nij)
            for nijk in vec
                if nijk > 0
                    s += loggamma(alpha_ijk + nijk) - lg_aijk
                end
            end
        end
        return s
    else # :k2
        lg_r = loggamma(Float64(r))
        s = 0.0
        for vec in values(sp_counts)
            nij = sum(vec)
            nij == 0 && continue
            s += lg_r - loggamma(Float64(r + nij))
            for nijk in vec
                if nijk > 0
                    s += loggamma(Float64(1 + nijk))
                end
            end
        end
        return s
    end
end

# ==============================================================================
# 2. Continuous Gaussian Local Scoring (:loglik_g, :aic_g, :bic_g, :bge)
# ==============================================================================

# Precomputed scatter matrix for fast repeated BGe local evaluations
struct _BGeCache
    n_obs::Int
    n_vars::Int
    iss_mu::Float64
    iss_w::Float64
    t_val::Float64
    R::Matrix{Float64}
end

function _build_bge_cache(data::ContinuousDataset, iss_mu::Float64, iss_w::Float64)
    N, n = size(data.data)
    (isfinite(iss_mu) && iss_mu > 0.0) ||
        throw(ArgumentError("BGe iss_mu must be finite and > 0, got $iss_mu"))
    (isfinite(iss_w) && iss_w > n + 1) ||
        throw(ArgumentError("BGe iss_w must be > n_vars + 1 ($(n + 1)), got $iss_w"))
    t_val = iss_mu * (iss_w - n - 1.0) / (iss_mu + 1.0)
    mu = vec(mean(data.data; dims=1))
    Xc = data.data .- mu'
    R = Xc' * Xc
    @inbounds for i in 1:n
        R[i, i] += t_val
    end
    return _BGeCache(N, n, iss_mu, iss_w, t_val, R)
end

function _logdet_spd(M::AbstractMatrix{Float64})
    isempty(M) && return 0.0
    if size(M, 1) == 1
        return log(M[1, 1])
    end
    F = cholesky(Symmetric(M); check=false)
    if issuccess(F)
        s = 0.0
        @inbounds for i in axes(F.U, 1)
            s += log(F.U[i, i])
        end
        return 2.0 * s
    end
    ev = eigen(Symmetric(M))
    all(>(0.0), ev.values) ||
        throw(ParameterLearningError("scatter matrix is not positive definite"))
    return sum(log, ev.values)
end

function _bge_local_score(node_idx::Int, parent_idxs::Vector{Int}, cache::_BGeCache)
    N = cache.n_obs
    n = cache.n_vars
    l = length(parent_idxs)
    a_mu = cache.iss_mu
    a_w = cache.iss_w
    log_t = log(cache.t_val)

    W = vcat(parent_idxs, [node_idx])
    logdet_T_W = (l + 1) * log_t
    logdet_T_Y = l * log_t
    logdet_R_W = _logdet_spd(view(cache.R, W, W))
    logdet_R_Y = l == 0 ? 0.0 : _logdet_spd(view(cache.R, parent_idxs, parent_idxs))

    # Exact Kuipers, Moffa & Heckerman (2014) Annals of Statistics Eq. (17)/(23)
    return 0.5 * log(a_mu / (N + a_mu)) - 0.5 * N * log(pi) +
           loggamma(0.5 * (N + a_w - n + l + 1.0)) -
           loggamma(0.5 * (a_w - n + l + 1.0)) +
           0.5 * (a_w - n + l + 1.0) * logdet_T_W -
           0.5 * (a_w - n + l) * logdet_T_Y -
           0.5 * (N + a_w - n + l + 1.0) * logdet_R_W +
           0.5 * (N + a_w - n + l) * logdet_R_Y
end

function _ols_rss(y::AbstractVector{Float64}, X_parents::AbstractMatrix{Float64})
    n = length(y)
    l = size(X_parents, 2)
    if l == 0
        mu = mean(y)
        rss = 0.0
        @inbounds for i in 1:n
            d = y[i] - mu
            rss += d * d
        end
        return rss, mu, Float64[]
    end
    A = Matrix{Float64}(undef, n, l + 1)
    @inbounds for i in 1:n
        A[i, 1] = 1.0
        for j in 1:l
            A[i, j + 1] = X_parents[i, j]
        end
    end
    F = qr(A)
    beta = F \ y
    rss = 0.0
    @inbounds for i in 1:n
        pred = beta[1]
        for j in 1:l
            pred += beta[j + 1] * X_parents[i, j]
        end
        r = y[i] - pred
        rss += r * r
    end
    return rss, beta[1], beta[2:(l + 1)]
end

function _gaussian_local_score(node_idx::Int, parent_idxs::Vector{Int},
                               data::ContinuousDataset, score::Symbol,
                               iss_mu::Float64, iss_w::Float64, variance::Symbol;
                               bge_cache::Union{Nothing,_BGeCache}=nothing)
    data.has_missing &&
        throw(ParameterLearningError("closed-form Gaussian scoring requires complete data; use complete_cases(data)"))
    score in _GAUSSIAN_SCORES ||
        throw(ArgumentError("unknown Gaussian score :$score; expected one of $_GAUSSIAN_SCORES"))
    if score === :bge
        cache = bge_cache === nothing ? _build_bge_cache(data, iss_mu, iss_w) : bge_cache
        return _bge_local_score(node_idx, parent_idxs, cache)
    end
    variance in (:unbiased, :mle) ||
        throw(ArgumentError("variance must be :unbiased or :mle, got :$variance"))

    n = size(data.data, 1)
    l = length(parent_idxs)
    dof = variance === :unbiased ? (n - l - 1) : n
    dof <= 0 && return -Inf

    y = view(data.data, :, node_idx)
    Xp = l == 0 ? zeros(Float64, n, 0) : data.data[:, parent_idxs]
    rss, _, _ = _ols_rss(y, Xp)
    s2 = rss / Float64(dof)
    s2 <= 0.0 && return -Inf
    ll = -0.5 * n * (log(2.0 * pi) + log(s2)) - 0.5 * (rss / s2)
    score === :loglik_g && return ll
    n_params = Float64(l + 2) # intercept + l slopes + residual variance
    score === :aic_g && return ll - n_params
    return ll - 0.5 * n_params * log(Float64(n))
end

# ==============================================================================
# 3. Hybrid CLG Local Scoring (:loglik_cg, :aic_cg, :bic_cg)
# ==============================================================================

function _hybrid_local_score(node_idx::Int, parent_idxs::Vector{Int},
                             data::HybridDataset, score::Symbol, variance::Symbol)
    data.has_missing &&
        throw(ParameterLearningError("closed-form CLG scoring requires complete data; use complete_cases(data)"))
    score in _HYBRID_SCORES ||
        throw(ArgumentError("unknown hybrid score :$score; expected one of $_HYBRID_SCORES"))
    n = data.n_obs
    nm = data.names[node_idx]

    if data.is_discrete[node_idx]
        # In a Conditional Linear Gaussian BN, discrete nodes may only have discrete parents
        for p in parent_idxs
            data.is_discrete[p] || return -Inf
        end
        # Build tiny temporary DiscreteDataset slice on (parent_idxs..., node_idx)
        sub_idxs = vcat(parent_idxs, [node_idx])
        sub_names = Symbol[data.names[j] for j in sub_idxs]
        sub_states = Vector{Vector{Symbol}}([data.discrete_states[data.names[j]]
                                             for j in sub_idxs])
        sub_codes = Matrix{Int}(undef, n, length(sub_idxs))
        for (col_k, j) in enumerate(sub_idxs)
            sub_codes[:, col_k] = data.discrete_codes[data.names[j]]
        end
        sub_ds = DiscreteDataset(sub_names, sub_states, sub_codes)
        d_score = score === :loglik_cg ? :loglik : (score === :aic_cg ? :aic : :bic)
        return _discrete_local_score(length(sub_idxs), collect(1:length(parent_idxs)),
                                     sub_ds, d_score, 1.0)
    else
        d_parents = Int[p for p in parent_idxs if data.is_discrete[p]]
        c_parents = Int[p for p in parent_idxs if !data.is_discrete[p]]
        y_all = data.continuous_values[nm]
        lc = length(c_parents)

        # Discrete parent configurations
        qd = 1
        d_strides = Vector{Int}(undef, length(d_parents))
        for (k, p) in enumerate(d_parents)
            d_strides[k] = qd
            qd *= length(data.discrete_states[data.names[p]])
        end

        buckets = [Int[] for _ in 1:qd]
        for i in 1:n
            cfg = 1
            for (k, p) in enumerate(d_parents)
                cfg += (data.discrete_codes[data.names[p]][i] - 1) * d_strides[k]
            end
            push!(buckets[cfg], i)
        end

        ll = 0.0
        for cfg in 1:qd
            rows = buckets[cfg]
            nc = length(rows)
            nc == 0 && continue
            dof = variance === :unbiased ? (nc - lc - 1) : nc
            dof <= 0 && return -Inf
            yc = y_all[rows]
            Xc = Matrix{Float64}(undef, nc, lc)
            for (j, cp) in enumerate(c_parents)
                vals = data.continuous_values[data.names[cp]]
                @inbounds for (r_i, row_idx) in enumerate(rows)
                    Xc[r_i, j] = vals[row_idx]
                end
            end
            rss, _, _ = _ols_rss(yc, Xc)
            s2 = rss / Float64(dof)
            s2 <= 0.0 && return -Inf
            ll += -0.5 * nc * (log(2.0 * pi) + log(s2)) - 0.5 * (rss / s2)
        end
        score === :loglik_cg && return ll
        # Each discrete configuration carries (lc + 2) continuous parameters:
        # intercept + lc slopes + variance (matching bnlearn bic-cg / aic-cg).
        n_params = Float64(qd) * Float64(lc + 2)
        score === :aic_cg && return ll - n_params
        return ll - 0.5 * n_params * log(Float64(n))
    end
end

# ==============================================================================
# 4. Public Scoring API (`local_score`, `bn_score`)
# ==============================================================================

function _default_score(data::DiscreteDataset)
    return :bic
end
function _default_score(data::ContinuousDataset)
    return :bic_g
end
function _default_score(data::HybridDataset)
    return :bic_cg
end

"""
    local_score(node, parent_nodes, data; score = :auto, iss = 1.0,
                iss_mu = 1.0, iss_w = nothing, variance = :unbiased) -> Float64

Compute the decomposable local score contribution of `node` given its `parent_nodes` on
`data`.

Supported scores:
- [`DiscreteDataset`](@ref): `:loglik`, `:aic`, `:bic` (default), `:bdeu`
  (Heckerman–Geiger–Chickering 1995, with equivalent sample size `iss > 0`), and `:k2`
  (Cooper–Herskovits 1992).
- [`ContinuousDataset`](@ref): `:loglik_g`, `:aic_g`, `:bic_g` (default, matching
  `bnlearn::score(..., type="bic-g")`), and `:bge` (Kuipers–Moffa–Heckerman 2014,
  with `iss_mu = 1.0` and `iss_w = n_variables(data) + 2`).
- [`HybridDataset`](@ref): `:loglik_cg`, `:aic_cg`, and `:bic_cg` (default).
"""
function local_score(node, parent_nodes, data::DiscreteDataset;
                     score::Symbol=:auto, iss::Real=1.0,
                     iss_mu::Real=1.0, iss_w=nothing, variance::Symbol=:unbiased)
    _ = (iss_mu, iss_w, variance)
    sc = score === :auto ? _default_score(data) : score
    n_idx = _var_index(data, node)
    p_idxs = Int[_var_index(data, p) for p in parent_nodes]
    allunique(p_idxs) || throw(ArgumentError("duplicate parents for node $node"))
    (n_idx in p_idxs) && throw(ArgumentError("node $node cannot be its own parent"))
    return _discrete_local_score(n_idx, p_idxs, data, sc, Float64(iss))
end

function local_score(node, parent_nodes, data::ContinuousDataset;
                     score::Symbol=:auto, iss::Real=1.0,
                     iss_mu::Real=1.0, iss_w=nothing, variance::Symbol=:unbiased)
    _ = iss
    sc = score === :auto ? _default_score(data) : score
    n_idx = _var_index(data, node)
    p_idxs = Int[_var_index(data, p) for p in parent_nodes]
    allunique(p_idxs) || throw(ArgumentError("duplicate parents for node $node"))
    (n_idx in p_idxs) && throw(ArgumentError("node $node cannot be its own parent"))
    aw = iss_w === nothing ? Float64(n_variables(data) + 2) : Float64(iss_w)
    return _gaussian_local_score(n_idx, p_idxs, data, sc, Float64(iss_mu), aw, variance)
end

function local_score(node, parent_nodes, data::HybridDataset;
                     score::Symbol=:auto, iss::Real=1.0,
                     iss_mu::Real=1.0, iss_w=nothing, variance::Symbol=:unbiased)
    _ = (iss, iss_mu, iss_w)
    sc = score === :auto ? _default_score(data) : score
    n_idx = _var_index(data, node)
    p_idxs = Int[_var_index(data, p) for p in parent_nodes]
    allunique(p_idxs) || throw(ArgumentError("duplicate parents for node $node"))
    (n_idx in p_idxs) && throw(ArgumentError("node $node cannot be its own parent"))
    return _hybrid_local_score(n_idx, p_idxs, data, sc, variance)
end

"""
    bn_score(dag::BNGraph, data; score = :auto, iss = 1.0,
             iss_mu = 1.0, iss_w = nothing, variance = :unbiased) -> Float64

Compute the decomposable network score ``\\sum_{i=1}^{p} s(X_i, \\mathrm{Pa}_G(X_i); D)``
for `dag` on `data`.

All scores (`:bic`, `:aic`, `:bdeu`, `:k2`, `:loglik`, `:bic_g`, `:aic_g`, `:loglik_g`,
`:bge`, `:bic_cg`, `:aic_cg`, `:loglik_cg`) use natural logarithms and match
`bnlearn::score` conventions. `:bdeu`, `:bic`, `:loglik`, `:bic_g`, `:loglik_g`, and `:bge`
are strictly **score-equivalent** across Markov equivalence classes (`cpdag(G1) == cpdag(G2)`).
"""
function bn_score(dag::BNGraph, data::DiscreteDataset;
                  score::Symbol=:auto, iss::Real=1.0,
                  iss_mu::Real=1.0, iss_w=nothing, variance::Symbol=:unbiased)
    _ = (iss_mu, iss_w, variance)
    sc = score === :auto ? _default_score(data) : score
    total = 0.0
    for nm in dag.names
        pa = parents(dag, nm)
        total += _discrete_local_score(_var_index(data, nm),
                                       Int[_var_index(data, p) for p in pa],
                                       data, sc, Float64(iss))
    end
    return total
end

function bn_score(dag::BNGraph, data::ContinuousDataset;
                  score::Symbol=:auto, iss::Real=1.0,
                  iss_mu::Real=1.0, iss_w=nothing, variance::Symbol=:unbiased)
    _ = iss
    sc = score === :auto ? _default_score(data) : score
    aw = iss_w === nothing ? Float64(n_variables(data) + 2) : Float64(iss_w)
    cache = sc === :bge ? _build_bge_cache(data, Float64(iss_mu), aw) : nothing
    total = 0.0
    for nm in dag.names
        pa = parents(dag, nm)
        total += _gaussian_local_score(_var_index(data, nm),
                                       Int[_var_index(data, p) for p in pa],
                                       data, sc, Float64(iss_mu), aw, variance;
                                       bge_cache=cache)
    end
    return total
end

function bn_score(dag::BNGraph, data::HybridDataset;
                  score::Symbol=:auto, iss::Real=1.0,
                  iss_mu::Real=1.0, iss_w=nothing, variance::Symbol=:unbiased)
    _ = (iss, iss_mu, iss_w)
    sc = score === :auto ? _default_score(data) : score
    total = 0.0
    for nm in dag.names
        pa = parents(dag, nm)
        total += _hybrid_local_score(_var_index(data, nm),
                                     Int[_var_index(data, p) for p in pa],
                                     data, sc, variance)
    end
    return total
end
