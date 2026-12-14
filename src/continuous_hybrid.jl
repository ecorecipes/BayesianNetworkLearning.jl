# Continuous Linear-Gaussian BNs, Conditional Linear Gaussian (CLG) Hybrid BNs
# (Lauritzen & Wermuth 1989), and Nonparametric Gaussian Copula BNs.

# ==============================================================================
# 1. Linear-Gaussian Bayesian Networks
# ==============================================================================

"""
    GaussianNodeFit(node, parents, intercept, coefficients, sd, mle_sd, n_obs)

Immutable conditional linear-Gaussian regression fit for node `node` given `parents`:

```math
X_i \\mid \\mathrm{Pa}_i \\sim \\mathcal{N}\\!\\left(\\beta_{0i} + \\beta_i^\\top X_{\\mathrm{Pa}_i},\\; \\sigma_i^2\\right).
```

`sd` is the unbiased OLS residual standard deviation ``\\sqrt{\\mathrm{RSS}/(N - |\\mathrm{Pa}_i| - 1)}``
(matching `bnlearn::bn.fit`), while `mle_sd` is ``\\sqrt{\\mathrm{RSS}/N}``.
"""
struct GaussianNodeFit
    node::Symbol
    parents::Vector{Symbol}
    intercept::Float64
    coefficients::Vector{Float64}
    sd::Float64
    mle_sd::Float64
    n_obs::Int
end

"""
    GaussianBNFit(dag, nodes, n_obs, loglik, bic, structure_metadata)

Immutable fitted Linear-Gaussian Bayesian network over continuous variables.
"""
struct GaussianBNFit
    dag::BNGraph
    nodes::Dict{Symbol, GaussianNodeFit}
    n_obs::Int
    loglik::Float64
    bic::Float64
    structure_metadata::Dict{Symbol, Any}
end

"""
    fit_gaussian_bn(dag, data::ContinuousDataset) -> GaussianBNFit

Fit a Linear-Gaussian Bayesian network to `data` via exact QR-based OLS conditional
regressions at every node, matching `bnlearn::bn.fit` on continuous Gaussian networks.
Accepts either a [`BNGraph`](@ref) or a [`StructureLearningResult`](@ref).
"""
function fit_gaussian_bn(
        dag_or_res::Union{BNGraph, StructureLearningResult},
        data::ContinuousDataset
    )
    data.has_missing &&
        throw(ParameterLearningError("fit_gaussian_bn requires complete data; use complete_cases(data)"))
    dag, smeta = _extract_dag_and_meta(dag_or_res)
    n = n_observations(data)
    node_fits = Dict{Symbol, GaussianNodeFit}()
    ll_tot = 0.0
    n_params_tot = 0

    for nm in dag.names
        ni = _var_index(data, nm)
        pa_names = parents(dag, nm)
        pa_idxs = Int[_var_index(data, p) for p in pa_names]
        l = length(pa_idxs)
        n > l + 1 ||
            throw(ParameterLearningError("node :$nm has $l parents requiring > $(l + 1) observations, got $n"))
        y = view(data.data, :, ni)
        Xp = l == 0 ? zeros(Float64, n, 0) : data.data[:, pa_idxs]
        rss, beta0, coefs = _ols_rss(y, Xp)
        sd_unb = sqrt(max(0.0, rss) / Float64(n - l - 1))
        sd_mle = sqrt(max(0.0, rss) / Float64(n))
        node_fits[nm] = GaussianNodeFit(nm, pa_names, beta0, coefs, sd_unb, sd_mle, n)
        if sd_unb > 0.0
            ll_tot += -0.5 * n * (log(2.0 * pi) + 2.0 * log(sd_unb)) -
                0.5 * (rss / (sd_unb * sd_unb))
        else
            ll_tot = -Inf
        end
        n_params_tot += l + 2
    end
    bic_val = ll_tot - 0.5 * Float64(n_params_tot) * log(Float64(n))
    return GaussianBNFit(dag, node_fits, n, ll_tot, bic_val, smeta)
end

"""
    gaussian_bn_joint(fit::GaussianBNFit; variance = :unbiased) -> NamedTuple

Compute the exact induced joint Multivariate Normal distribution `(; mean, cov, names)`
of a fitted [`GaussianBNFit`](@ref) via the exact structural-equation transform:

```math
\\mu = (I - B)^{-1} \\beta_0, \\qquad
\\Sigma = (I - B)^{-1} D (I - B)^{-\\top},
```

where ``B_{i, p} = \\beta_{i, p}`` and ``D = \\mathrm{diag}(\\sigma_i^2)``.
"""
function gaussian_bn_joint(fit::GaussianBNFit; variance::Symbol = :unbiased)
    variance in (:unbiased, :mle) ||
        throw(ArgumentError("variance must be :unbiased or :mle, got :$variance"))
    dag = fit.dag
    p = length(dag.names)
    beta0 = zeros(Float64, p)
    B = zeros(Float64, p, p)
    d = zeros(Float64, p)
    for (i, nm) in enumerate(dag.names)
        nf = fit.nodes[nm]
        beta0[i] = nf.intercept
        s = variance === :unbiased ? nf.sd : nf.mle_sd
        d[i] = s * s
        for (k, pnm) in enumerate(nf.parents)
            j = _node_idx(dag, pnm)
            B[i, j] = nf.coefficients[k]
        end
    end
    ImB = Matrix{Float64}(I, p, p) - B
    inv_ImB = ImB \ Matrix{Float64}(I, p, p)
    mu = inv_ImB * beta0
    Sigma = inv_ImB * Diagonal(d) * inv_ImB'
    # Symmetrise exact floating-point noise
    Sigma = 0.5 .* (Sigma .+ Sigma')
    return (; mean = mu, cov = Sigma, names = copy(dag.names))
end

"""
    gaussian_loglikelihood(fit::GaussianBNFit, data::ContinuousDataset;
                           variance = :unbiased) -> Float64

Evaluate the exact log-likelihood of `data` under `fit`.
"""
function gaussian_loglikelihood(
        fit::GaussianBNFit, data::ContinuousDataset;
        variance::Symbol = :unbiased
    )
    data.has_missing &&
        throw(ParameterLearningError("gaussian_loglikelihood requires complete data"))
    variance in (:unbiased, :mle) ||
        throw(ArgumentError("variance must be :unbiased or :mle, got :$variance"))
    n = n_observations(data)
    ll = 0.0
    for nm in fit.dag.names
        nf = fit.nodes[nm]
        sd = variance === :unbiased ? nf.sd : nf.mle_sd
        sd > 0.0 || return -Inf
        ni = _var_index(data, nm)
        pa_idxs = Int[_var_index(data, p) for p in nf.parents]
        rss = 0.0
        @inbounds for i in 1:n
            pred = nf.intercept
            for (k, pj) in enumerate(pa_idxs)
                pred += nf.coefficients[k] * data.data[i, pj]
            end
            r = data.data[i, ni] - pred
            rss += r * r
        end
        ll += -0.5 * n * (log(2.0 * pi) + 2.0 * log(sd)) - 0.5 * rss / (sd * sd)
    end
    return ll
end

"""
    sample_gaussian_bn(fit::GaussianBNFit, n::Integer;
                       variance = :unbiased, rng = Xoshiro(1)) -> ContinuousDataset

Generate `n` independent samples from a [`GaussianBNFit`](@ref) via seeded topological
forward sampling.
"""
function sample_gaussian_bn(
        fit::GaussianBNFit, n::Integer;
        variance::Symbol = :unbiased, rng::AbstractRNG = Xoshiro(1)
    )
    n_int = Int(n)
    n_int >= 1 || throw(ArgumentError("sample size n must be >= 1, got $n"))
    variance in (:unbiased, :mle) ||
        throw(ArgumentError("variance must be :unbiased or :mle, got :$variance"))
    dag = fit.dag
    p = length(dag.names)
    topo = _topological_order_indices(dag.adj)
    parent_lists = [
        Int[_node_idx(dag, pn) for pn in fit.nodes[dag.names[v]].parents]
            for v in 1:p
    ]
    intercepts = Float64[fit.nodes[dag.names[v]].intercept for v in 1:p]
    coefs = [fit.nodes[dag.names[v]].coefficients for v in 1:p]
    sds = Float64[
        variance === :unbiased ? fit.nodes[dag.names[v]].sd :
            fit.nodes[dag.names[v]].mle_sd for v in 1:p
    ]

    M = Matrix{Float64}(undef, n_int, p)
    @inbounds for i in 1:n_int
        for v in topo
            pred = intercepts[v]
            pa = parent_lists[v]
            cv = coefs[v]
            for k in eachindex(pa)
                pred += cv[k] * M[i, pa[k]]
            end
            M[i, v] = pred + sds[v] * randn(rng)
        end
    end
    return ContinuousDataset(dag.names, M)
end

# ==============================================================================
# 2. Conditional Linear Gaussian (CLG) Hybrid Bayesian Networks
# ==============================================================================

"""
    CLGNodeFit(node, discrete_parents, continuous_parents, discrete_parent_states,
               intercepts, coefficients, sds, counts)

Immutable Conditional Linear Gaussian (Lauritzen & Wermuth 1989) regression table for a
continuous node `node` having discrete parents `discrete_parents` and continuous parents
`continuous_parents`.

For each discrete parent configuration `cfg`, `intercepts[cfg]`, `coefficients[cfg..., :]`,
and `sds[cfg]` store the OLS conditional linear-Gaussian parameters fitted on the subset
of observations in configuration `cfg` (matching `bnlearn::bn.fit` on CLG networks).
"""
struct CLGNodeFit
    node::Symbol
    discrete_parents::Vector{Symbol}
    continuous_parents::Vector{Symbol}
    discrete_parent_states::Vector{Vector{Symbol}}
    intercepts::Array{Float64}
    coefficients::Array{Float64} # size: (n_d1, ..., n_dk, length(continuous_parents))
    sds::Array{Float64}
    counts::Array{Int}
end

"""
    CLGBNFit(dag, is_discrete, discrete_cpts, clg_nodes, n_obs, loglik, bic,
             structure_metadata)

Immutable fitted Conditional Linear Gaussian (CLG) hybrid Bayesian network over mixed
discrete and continuous variables.
"""
struct CLGBNFit
    dag::BNGraph
    is_discrete::Vector{Bool}
    discrete_cpts::Dict{Symbol, DiscreteCPT}
    clg_nodes::Dict{Symbol, CLGNodeFit}
    n_obs::Int
    loglik::Float64
    bic::Float64
    structure_metadata::Dict{Symbol, Any}
end

function node_cpt(fit::CLGBNFit, node::Symbol)
    haskey(fit.discrete_cpts, node) ||
        throw(ArgumentError("no discrete CPT for node :$node (available: $(collect(keys(fit.discrete_cpts))))"))
    return fit.discrete_cpts[node]
end

"""
    node_fit(fit::CLGBNFit, node::Symbol) -> CLGNodeFit
    node_fit(fit::GaussianBNFit, node::Symbol) -> GaussianNodeFit

Return the conditional regression fit for continuous `node` from a [`CLGBNFit`](@ref) or
[`GaussianBNFit`](@ref).
"""
function node_fit(fit::CLGBNFit, node::Symbol)
    haskey(fit.clg_nodes, node) ||
        throw(ArgumentError("no CLG node fit for :$node (available: $(collect(keys(fit.clg_nodes))))"))
    return fit.clg_nodes[node]
end

function node_fit(fit::GaussianBNFit, node::Symbol)
    haskey(fit.nodes, node) ||
        throw(ArgumentError("no Gaussian node fit for :$node (available: $(fit.dag.names))"))
    return fit.nodes[node]
end

"""
    clg_regimes(nf::CLGNodeFit) -> Vector{NamedTuple}

Enumerate every discrete-parent configuration (regime) of a [`CLGNodeFit`](@ref) as a
vector of named tuples `(; config, count, intercept, coefficients, sd)` where `config` is
a `Vector{Pair{Symbol, Symbol}}` mapping each discrete parent to its state label.
"""
function clg_regimes(nf::CLGNodeFit)
    RegimeT = NamedTuple{
        (:config, :count, :intercept, :coefficients, :sd),
        Tuple{Vector{Pair{Symbol, Symbol}}, Int, Float64, Vector{Float64}, Float64},
    }
    rows = RegimeT[]
    lc = length(nf.continuous_parents)
    for ci in CartesianIndices(nf.intercepts)
        cfg = Pair{Symbol, Symbol}[]
        for k in eachindex(nf.discrete_parents)
            push!(cfg, nf.discrete_parents[k] => nf.discrete_parent_states[k][ci[k]])
        end
        coefs = Float64[nf.coefficients[ci, j] for j in 1:lc]
        push!(
            rows,
            (
                config = cfg,
                count = nf.counts[ci],
                intercept = nf.intercepts[ci],
                coefficients = coefs,
                sd = nf.sds[ci],
            ),
        )
    end
    return rows
end

"""
    fit_clg_bn(dag, data::HybridDataset; iss = 0.0) -> CLGBNFit

Fit a Conditional Linear Gaussian (CLG) hybrid Bayesian network (Lauritzen & Wermuth
1989) to `data`, matching `bnlearn::bn.fit` on hybrid discrete–continuous networks.

Discrete nodes may only have discrete parents (throws [`ParameterLearningError`](@ref)
otherwise) and are fitted by MLE (`iss == 0.0`) or Dirichlet Bayes (`iss > 0.0`).
Continuous nodes are fitted by per-discrete-parent-configuration QR OLS regression over
their continuous parents.
"""
function fit_clg_bn(
        dag_or_res::Union{BNGraph, StructureLearningResult},
        data::HybridDataset; iss::Real = 0.0
    )
    data.has_missing &&
        throw(ParameterLearningError("fit_clg_bn requires complete data; use complete_cases(data)"))
    iss_f = Float64(iss)
    (isfinite(iss_f) && iss_f >= 0.0) ||
        throw(ArgumentError("iss must be finite and >= 0, got $iss"))
    dag, smeta = _extract_dag_and_meta(dag_or_res)
    n = data.n_obs
    is_disc_dag = Bool[data.is_discrete[_var_index(data, nm)] for nm in dag.names]
    disc_cpts = Dict{Symbol, DiscreteCPT}()
    clg_nodes = Dict{Symbol, CLGNodeFit}()
    ll_tot = 0.0
    n_params_tot = 0

    for (v_idx, nm) in enumerate(dag.names)
        pa_names = parents(dag, nm)
        if is_disc_dag[v_idx]
            for pnm in pa_names
                data.is_discrete[_var_index(data, pnm)] ||
                    throw(ParameterLearningError("CLG network forbids continuous parent :$pnm entering discrete child :$nm"))
            end
            # Build local DiscreteDataset on (pa_names..., nm)
            sub_names = vcat(pa_names, [nm])
            sub_states = Vector{Vector{Symbol}}([data.discrete_states[s] for s in sub_names])
            sub_codes = Matrix{Int}(undef, n, length(sub_names))
            for (k, s) in enumerate(sub_names)
                sub_codes[:, k] = data.discrete_codes[s]
            end
            sub_ds = DiscreteDataset(sub_names, sub_states, sub_codes)
            ec = _count_family(length(sub_names), collect(1:length(pa_names)), sub_ds)
            cf = Float64.(ec)
            al = iss_f > 0.0 ? fill(iss_f / Float64(length(ec)), size(ec)) :
                zeros(Float64, size(ec))
            pr = _normalize_cpt_counts(cf, al)
            pstates = Vector{Vector{Symbol}}(
                [
                    copy(data.discrete_states[p])
                        for p in pa_names
                ]
            )
            disc_cpts[nm] = DiscreteCPT(
                nm, pa_names, data.discrete_states[nm], pstates,
                pr, cf, ec, al
            )
            # Log-likelihood contribution
            @inbounds for idx in eachindex(cf)
                c = cf[idx]
                if c > 0.0
                    ll_tot += c * log(pr[idx])
                end
            end
            r_node = length(data.discrete_states[nm])
            q_pa = div(length(ec), r_node)
            n_params_tot += q_pa * (r_node - 1)
        else
            d_parents = Symbol[p for p in pa_names if data.is_discrete[_var_index(data, p)]]
            c_parents = Symbol[
                p
                    for p in pa_names if !data.is_discrete[_var_index(data, p)]
            ]
            d_pstates = Vector{Vector{Symbol}}(
                [
                    copy(data.discrete_states[p])
                        for p in d_parents
                ]
            )
            d_dims = Tuple(length(ps) for ps in d_pstates)
            qd = isempty(d_dims) ? 1 : prod(d_dims)
            lc = length(c_parents)

            d_strides = Vector{Int}(undef, length(d_parents))
            st = 1
            for k in eachindex(d_parents)
                d_strides[k] = st
                st *= length(d_pstates[k])
            end

            buckets = [Int[] for _ in 1:qd]
            @inbounds for i in 1:n
                cfg = 1
                for (k, dp) in enumerate(d_parents)
                    cfg += (data.discrete_codes[dp][i] - 1) * d_strides[k]
                end
                push!(buckets[cfg], i)
            end

            intercepts_arr = fill(NaN, isempty(d_dims) ? (1,) : d_dims)
            sds_arr = fill(NaN, isempty(d_dims) ? (1,) : d_dims)
            counts_arr = zeros(Int, isempty(d_dims) ? (1,) : d_dims)
            coefs_arr = fill(NaN, (isempty(d_dims) ? (1,) : d_dims)..., lc)

            y_all = data.continuous_values[nm]
            for cfg in 1:qd
                rows = buckets[cfg]
                nc = length(rows)
                counts_arr[cfg] = nc
                nc == 0 && continue
                yc = y_all[rows]
                if nc > lc + 1
                    Xc = Matrix{Float64}(undef, nc, lc)
                    for (j, cp) in enumerate(c_parents)
                        vals = data.continuous_values[cp]
                        @inbounds for (ri, ridx) in enumerate(rows)
                            Xc[ri, j] = vals[ridx]
                        end
                    end
                    rss, b0, bvec = _ols_rss(yc, Xc)
                    sd_c = sqrt(max(0.0, rss) / Float64(nc - lc - 1))
                    intercepts_arr[cfg] = b0
                    sds_arr[cfg] = sd_c
                    for j in 1:lc
                        coefs_arr[cfg + (j - 1) * qd] = bvec[j]
                    end
                    if sd_c > 0.0
                        ll_tot += -0.5 * nc * (log(2.0 * pi) + 2.0 * log(sd_c)) -
                            0.5 * (rss / (sd_c * sd_c))
                    end
                else
                    # Insufficient observations in this discrete stratum for full OLS
                    intercepts_arr[cfg] = mean(yc)
                    sds_arr[cfg] = nc > 1 ? std(yc) : NaN
                    for j in 1:lc
                        coefs_arr[cfg + (j - 1) * qd] = 0.0
                    end
                end
            end
            clg_nodes[nm] = CLGNodeFit(
                nm, d_parents, c_parents, d_pstates,
                intercepts_arr, coefs_arr, sds_arr, counts_arr
            )
            n_params_tot += qd * (lc + 2)
        end
    end
    bic_val = ll_tot - 0.5 * Float64(n_params_tot) * log(Float64(n))
    return CLGBNFit(dag, is_disc_dag, disc_cpts, clg_nodes, n, ll_tot, bic_val, smeta)
end

"""
    clg_loglikelihood(fit::CLGBNFit, data::HybridDataset) -> Float64

Evaluate the exact joint log-likelihood of a complete [`HybridDataset`](@ref) under `fit`.
"""
function clg_loglikelihood(fit::CLGBNFit, data::HybridDataset)
    data.has_missing &&
        throw(ParameterLearningError("clg_loglikelihood requires complete data"))
    n = data.n_obs
    ll = 0.0
    for (v_idx, nm) in enumerate(fit.dag.names)
        if fit.is_discrete[v_idx]
            cpt = fit.discrete_cpts[nm]
            np = length(cpt.parents)
            st_vec = Vector{Int}(undef, np + 1)
            s = 1
            for k in 1:np
                st_vec[k] = s
                s *= length(cpt.parent_states[k])
            end
            st_vec[end] = s
            y_codes = data.discrete_codes[nm]
            p_codes = [data.discrete_codes[p] for p in cpt.parents]
            @inbounds for i in 1:n
                lin = 1
                for k in 1:np
                    lin += (p_codes[k][i] - 1) * st_vec[k]
                end
                lin += (y_codes[i] - 1) * st_vec[end]
                pr = cpt.probs[lin]
                pr <= 0.0 && return -Inf
                ll += log(pr)
            end
        else
            cn = fit.clg_nodes[nm]
            nd = length(cn.discrete_parents)
            lc = length(cn.continuous_parents)
            d_strides = Vector{Int}(undef, nd)
            qd = 1
            for k in 1:nd
                d_strides[k] = qd
                qd *= length(cn.discrete_parent_states[k])
            end
            dp_codes = [data.discrete_codes[p] for p in cn.discrete_parents]
            cp_vals = [data.continuous_values[p] for p in cn.continuous_parents]
            y_vals = data.continuous_values[nm]
            @inbounds for i in 1:n
                cfg = 1
                for k in 1:nd
                    cfg += (dp_codes[k][i] - 1) * d_strides[k]
                end
                sd_c = cn.sds[cfg]
                (isnan(sd_c) || sd_c <= 0.0) && return -Inf
                pred = cn.intercepts[cfg]
                for j in 1:lc
                    pred += cn.coefficients[cfg + (j - 1) * qd] * cp_vals[j][i]
                end
                r = y_vals[i] - pred
                ll += -0.5 * (log(2.0 * pi) + 2.0 * log(sd_c) + (r * r) / (sd_c * sd_c))
            end
        end
    end
    return ll
end

"""
    sample_clg_bn(fit::CLGBNFit, n::Integer; rng = Xoshiro(1)) -> HybridDataset

Generate `n` independent hybrid discrete–continuous observations from a [`CLGBNFit`](@ref)
by seeded topological forward sampling.
"""
function sample_clg_bn(fit::CLGBNFit, n::Integer; rng::AbstractRNG = Xoshiro(1))
    n_int = Int(n)
    n_int >= 1 || throw(ArgumentError("sample size n must be >= 1, got $n"))
    dag = fit.dag
    topo = _topological_order_indices(dag.adj)
    d_states = Dict{Symbol, Vector{Symbol}}()
    d_codes = Dict{Symbol, Vector{Int}}()
    c_vals = Dict{Symbol, Vector{Float64}}()

    for (v_idx, nm) in enumerate(dag.names)
        if fit.is_discrete[v_idx]
            d_states[nm] = copy(fit.discrete_cpts[nm].states)
            d_codes[nm] = Vector{Int}(undef, n_int)
        else
            c_vals[nm] = Vector{Float64}(undef, n_int)
        end
    end

    for v in topo
        nm = dag.names[v]
        if fit.is_discrete[v]
            cpt = fit.discrete_cpts[nm]
            np = length(cpt.parents)
            r = length(cpt.states)
            sv = Vector{Int}(undef, np + 1)
            s = 1
            for k in 1:np
                sv[k] = s
                s *= length(cpt.parent_states[k])
            end
            sv[end] = s
            p_codes = [d_codes[p] for p in cpt.parents]
            out = d_codes[nm]
            @inbounds for i in 1:n_int
                base = 1
                for k in 1:np
                    base += (p_codes[k][i] - 1) * sv[k]
                end
                u = rand(rng)
                acc = 0.0
                chosen = r
                for s_i in 1:r
                    acc += cpt.probs[base + (s_i - 1) * sv[end]]
                    if u <= acc
                        chosen = s_i
                        break
                    end
                end
                out[i] = chosen
            end
        else
            cn = fit.clg_nodes[nm]
            nd = length(cn.discrete_parents)
            lc = length(cn.continuous_parents)
            d_strides = Vector{Int}(undef, nd)
            qd = 1
            for k in 1:nd
                d_strides[k] = qd
                qd *= length(cn.discrete_parent_states[k])
            end
            dp_codes = [d_codes[p] for p in cn.discrete_parents]
            cp_vals = [c_vals[p] for p in cn.continuous_parents]
            out = c_vals[nm]
            # Fallback mean/sd if a stratum was empty during training
            valid_ints = filter(isfinite, vec(cn.intercepts))
            valid_sds = filter(x -> isfinite(x) && x > 0.0, vec(cn.sds))
            fb_int = isempty(valid_ints) ? 0.0 : mean(valid_ints)
            fb_sd = isempty(valid_sds) ? 1.0 : mean(valid_sds)
            @inbounds for i in 1:n_int
                cfg = 1
                for k in 1:nd
                    cfg += (dp_codes[k][i] - 1) * d_strides[k]
                end
                b0 = isfinite(cn.intercepts[cfg]) ? cn.intercepts[cfg] : fb_int
                sd_c = (isfinite(cn.sds[cfg]) && cn.sds[cfg] >= 0.0) ? cn.sds[cfg] : fb_sd
                pred = b0
                for j in 1:lc
                    bj = cn.coefficients[cfg + (j - 1) * qd]
                    isfinite(bj) && (pred += bj * cp_vals[j][i])
                end
                out[i] = pred + sd_c * randn(rng)
            end
        end
    end
    return HybridDataset(dag.names, fit.is_discrete, d_states, d_codes, c_vals, n_int)
end

# ==============================================================================
# 3. Nonparametric Gaussian Copula Bayesian Networks
# ==============================================================================

"""
    CopulaBNFit(dag, gaussian_bn, sorted_marginals, score_method, n_obs,
                structure_metadata)

Immutable semiparametric Gaussian Copula Bayesian network (Elidan 2010; Hanea, Kurowicka
& Cooke 2006) pairing empirical marginal quantile functions (`sorted_marginals`) with a
latent normal-scores [`GaussianBNFit`](@ref).
"""
struct CopulaBNFit
    dag::BNGraph
    gaussian_bn::GaussianBNFit
    sorted_marginals::Vector{Vector{Float64}}
    score_method::Symbol
    n_obs::Int
    structure_metadata::Dict{Symbol, Any}
end

function _normal_scores_matrix(data::ContinuousDataset, score_method::Symbol)
    score_method in (:van_der_waerden, :blom, :ecdf) ||
        throw(ArgumentError("score_method must be :van_der_waerden, :blom, or :ecdf, got :$score_method"))
    n, p = size(data.data)
    Z = Matrix{Float64}(undef, n, p)
    sorted_margs = Vector{Vector{Float64}}(undef, p)
    std_norm = Normal(0.0, 1.0)

    for j in 1:p
        col = data.data[:, j]
        sorted_margs[j] = sort(col)
        ranks = tiedrank(col)
        @inbounds for i in 1:n
            u = if score_method === :van_der_waerden
                ranks[i] / (n + 1.0)
            elseif score_method === :blom
                (ranks[i] - 0.375) / (n + 0.25)
            else # :ecdf (Hazen plotting position)
                (ranks[i] - 0.5) / n
            end
            Z[i, j] = quantile(std_norm, clamp(u, 1.0e-12, 1.0 - 1.0e-12))
        end
    end
    return Z, sorted_margs
end

"""
    fit_copula_bn(data::ContinuousDataset; dag = nothing,
                  score_method = :van_der_waerden, learn_method = :hc,
                  score = :bic_g, kwargs...) -> CopulaBNFit
    fit_copula_bn(dag, data::ContinuousDataset;
                  score_method = :van_der_waerden) -> CopulaBNFit

Fit a nonparametric Gaussian Copula Bayesian network to potentially skewed or heavy-tailed
continuous `data`:

1. Transform each marginal to latent normal scores ``Z_j = \\Phi^{-1}(u_j)`` via average
   mid-ranks (`:van_der_waerden` ``r/(N+1)``, `:blom` ``(r - 3/8)/(N + 1/4)``, or `:ecdf`
   ``(r - 1/2)/N``).
2. If `dag === nothing`, learn the copula DAG structure on ``Z`` using `learn_method`
   (`:hc`, `:tabu`, `:ges`, or `:pc`).
3. Fit the latent [`GaussianBNFit`](@ref) on ``Z`` while retaining empirical sorted
   marginals for exact inverse-ECDF quantile sampling ([`sample_copula_bn`](@ref)).
"""
function fit_copula_bn(
        dag_or_res::Union{BNGraph, StructureLearningResult},
        data::ContinuousDataset;
        score_method::Symbol = :van_der_waerden
    )
    data.has_missing &&
        throw(ParameterLearningError("fit_copula_bn requires complete data; use complete_cases(data)"))
    dag, smeta = _extract_dag_and_meta(dag_or_res)
    Z, sorted_margs = _normal_scores_matrix(data, score_method)
    z_ds = ContinuousDataset(data.names, Z)
    gbn = fit_gaussian_bn(dag, z_ds)
    # Reorder sorted_margs to match dag.names
    aligned_margs = Vector{Vector{Float64}}(
        [
            sorted_margs[_var_index(data, nm)]
                for nm in dag.names
        ]
    )
    meta = copy(smeta)
    meta[:score_method] = score_method
    return CopulaBNFit(dag, gbn, aligned_margs, score_method, n_observations(data), meta)
end

function fit_copula_bn(
        data::ContinuousDataset;
        dag::Union{Nothing, BNGraph, StructureLearningResult} = nothing,
        score_method::Symbol = :van_der_waerden,
        learn_method::Symbol = :hc,
        score::Symbol = :bic_g,
        kwargs...
    )
    data.has_missing &&
        throw(ParameterLearningError("fit_copula_bn requires complete data; use complete_cases(data)"))
    dag !== nothing && return fit_copula_bn(dag, data; score_method)
    Z, sorted_margs = _normal_scores_matrix(data, score_method)
    z_ds = ContinuousDataset(data.names, Z)
    res = if learn_method === :hc
        learn_hc(z_ds; score, kwargs...)
    elseif learn_method === :tabu
        learn_tabu(z_ds; score, kwargs...)
    elseif learn_method === :ges
        learn_ges(z_ds; score, kwargs...)
    elseif learn_method === :pc
        learn_pc(z_ds; kwargs...)
    else
        throw(ArgumentError("unknown learn_method :$learn_method; expected :hc, :tabu, :ges, or :pc"))
    end
    gbn = fit_gaussian_bn(res, z_ds)
    meta = copy(gbn.structure_metadata)
    meta[:score_method] = score_method
    return CopulaBNFit(res.dag, gbn, sorted_margs, score_method, n_observations(data), meta)
end

"""
    copula_correlation(fit::CopulaBNFit) -> Matrix{Float64}

Return the implied Gaussian copula correlation matrix ``R`` extracted from the exact
induced joint covariance of `fit.gaussian_bn`.
"""
function copula_correlation(fit::CopulaBNFit)
    jt = gaussian_bn_joint(fit.gaussian_bn; variance = :unbiased)
    Sigma = jt.cov
    p = size(Sigma, 1)
    sds = Float64[sqrt(max(1.0e-15, Sigma[i, i])) for i in 1:p]
    R = Matrix{Float64}(undef, p, p)
    @inbounds for j in 1:p, i in 1:p
        R[i, j] = i == j ? 1.0 : clamp(Sigma[i, j] / (sds[i] * sds[j]), -1.0, 1.0)
    end
    return R
end

function _empirical_inv_cdf(sorted_x::Vector{Float64}, u::Float64)
    n = length(sorted_x)
    n == 1 && return sorted_x[1]
    pos = clamp(u, 0.0, 1.0) * (n - 1) + 1.0
    lo = floor(Int, pos)
    hi = ceil(Int, pos)
    lo == hi && return sorted_x[lo]
    w = pos - lo
    return (1.0 - w) * sorted_x[lo] + w * sorted_x[hi]
end

"""
    sample_copula_bn(fit::CopulaBNFit, n::Integer; rng = Xoshiro(1)) -> ContinuousDataset

Generate `n` independent continuous observations from a [`CopulaBNFit`](@ref) by sampling
latent normal scores from `fit.gaussian_bn`, standardising to unit marginal variance,
applying ``\\Phi``, and inverting each empirical marginal CDF via linear interpolation.
"""
function sample_copula_bn(fit::CopulaBNFit, n::Integer; rng::AbstractRNG = Xoshiro(1))
    z_samp = sample_gaussian_bn(fit.gaussian_bn, n; variance = :unbiased, rng = rng)
    jt = gaussian_bn_joint(fit.gaussian_bn; variance = :unbiased)
    n_int, p = size(z_samp.data)
    out = Matrix{Float64}(undef, n_int, p)
    std_norm = Normal(0.0, 1.0)
    @inbounds for j in 1:p
        mu_j = jt.mean[j]
        sd_j = sqrt(max(1.0e-15, jt.cov[j, j]))
        sm = fit.sorted_marginals[j]
        for i in 1:n_int
            z_std = (z_samp.data[i, j] - mu_j) / sd_j
            u = cdf(std_norm, z_std)
            out[i, j] = _empirical_inv_cdf(sm, u)
        end
    end
    return ContinuousDataset(fit.dag.names, out)
end
