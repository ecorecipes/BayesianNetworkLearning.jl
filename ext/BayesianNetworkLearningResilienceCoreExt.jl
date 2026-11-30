module BayesianNetworkLearningResilienceCoreExt

using BayesianNetworkLearning: BayesianNetworkLearning, CLGBNFit, CopulaBNFit, CredalBNFit,
                               DiscreteBNFit, DiscretizationResult, GaussianBNFit,
                               StructureLearningResult, bn_joint_distribution, bn_marginal,
                               discretize_data, n_edges, n_nodes, n_observations,
                               sample_clg_bn, sample_copula_bn, sample_gaussian_bn
using Random: AbstractRNG, Xoshiro
using ResilienceCore: ResilienceCore, CoarseningBound, DerivationEvent, ModelLedger

# ==============================================================================
# 1. Derivation Events & ModelLedger Provenance Bridges
# ==============================================================================

function ResilienceCore.derivation_events(res::StructureLearningResult;
                                          name::Symbol=:bn_structure,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:algorithm => res.algorithm,
                               :score_type => res.score_type,
                               :score => res.score,
                               :n_nodes => n_nodes(res.dag),
                               :n_edges => n_edges(res.dag),
                               :n_evals => res.n_evals,
                               :n_steps => res.n_steps,
                               :metadata => copy(res.metadata))
    summary = isempty(note) ?
              "BN structure learning via :$(res.algorithm) (score=:$(res.score_type), " *
              "$(n_nodes(res.dag)) nodes, $(n_edges(res.dag)) edges)" : String(note)
    ev = DerivationEvent(:derive, name; inputs=copy(res.dag.names), witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(res::StructureLearningResult;
                                          name::Symbol=:bn_structure,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(res; name, note)
    meta = Dict{Symbol,Any}(:source => :structure_learning_result,
                            :algorithm => res.algorithm,
                            :score_type => res.score_type)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(disc::DiscretizationResult;
                                          name::Symbol=:discretized_data,
                                          note::AbstractString="")
    bin_counts = Dict{Symbol,Int}(nm => length(br) - 1 for (nm, br) in disc.breaks)
    witness = Dict{Symbol,Any}(:method => disc.method,
                               :n_obs => n_observations(disc.dataset),
                               :bin_counts => bin_counts,
                               :breaks => Dict{Symbol,Vector{Float64}}(k => copy(v)
                                                                       for (k, v) in disc.breaks))
    summary = isempty(note) ?
              "data discretisation via :$(disc.method) ($(length(disc.breaks)) continuous vars)" :
              String(note)
    ev = DerivationEvent(:coarsen, name; inputs=copy(disc.dataset.names), witness=witness,
                         verification=:checked_runtime, error_bound=nothing, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(disc::DiscretizationResult;
                                          name::Symbol=:discretized_data,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(disc; name, note)
    meta = Dict{Symbol,Any}(:source => :discretization_result, :method => disc.method)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(fit::DiscreteBNFit;
                                          name::Symbol=:discrete_bn,
                                          note::AbstractString="")
    evs = DerivationEvent[]
    if haskey(fit.structure_metadata, :algorithm)
        sw = copy(fit.structure_metadata)
        sw[:n_nodes] = n_nodes(fit.dag)
        sw[:n_edges] = n_edges(fit.dag)
        push!(evs,
              DerivationEvent(:derive, Symbol(name, "_structure");
                              inputs=copy(fit.dag.names), witness=sw,
                              verification=:checked_runtime, error_bound=0.0,
                              note="upstream BN structure via :$(fit.structure_metadata[:algorithm])"))
    end
    witness = Dict{Symbol,Any}(:method => fit.method,
                               :iss => fit.iss,
                               :n_obs => fit.n_obs,
                               :loglik => fit.loglik,
                               :converged => fit.converged,
                               :n_nodes => n_nodes(fit.dag),
                               :n_edges => n_edges(fit.dag),
                               :n_em_iters => length(fit.em_history))
    tier = fit.converged ? :checked_runtime : :heuristic
    summary = isempty(note) ?
              "discrete BN parameter fit (method=:$(fit.method), iss=$(fit.iss), " *
              "n=$(fit.n_obs), logLik=$(round(fit.loglik; digits=3)))" : String(note)
    push!(evs,
          DerivationEvent(:parameterize, name; inputs=copy(fit.dag.names), witness=witness,
                          verification=tier, error_bound=0.0, note=summary))
    return evs
end

function ResilienceCore.derivation_ledger(fit::DiscreteBNFit;
                                          name::Symbol=:discrete_bn,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(fit; name, note)
    meta = Dict{Symbol,Any}(:source => :discrete_bn_fit,
                            :method => fit.method,
                            :iss => fit.iss,
                            :n_obs => fit.n_obs)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(fit::GaussianBNFit;
                                          name::Symbol=:gaussian_bn,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:n_nodes => n_nodes(fit.dag),
                               :n_edges => n_edges(fit.dag),
                               :n_obs => fit.n_obs,
                               :loglik => fit.loglik,
                               :bic => fit.bic,
                               :structure_metadata => copy(fit.structure_metadata))
    summary = isempty(note) ?
              "Linear-Gaussian BN ($(n_nodes(fit.dag)) nodes, $(n_edges(fit.dag)) edges, " *
              "n=$(fit.n_obs), BIC=$(round(fit.bic; digits=2)))" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(fit.dag.names), witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(fit::GaussianBNFit;
                                          name::Symbol=:gaussian_bn,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(fit; name, note)
    return ModelLedger(name, evs, Dict{Symbol,Any}(:source => :gaussian_bn_fit))
end

function ResilienceCore.derivation_events(fit::CLGBNFit;
                                          name::Symbol=:clg_bn,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:n_nodes => n_nodes(fit.dag),
                               :n_discrete => count(fit.is_discrete),
                               :n_continuous => count(!, fit.is_discrete),
                               :n_edges => n_edges(fit.dag),
                               :n_obs => fit.n_obs,
                               :loglik => fit.loglik,
                               :bic => fit.bic)
    summary = isempty(note) ?
              "CLG Hybrid BN ($(n_nodes(fit.dag)) nodes, $(n_edges(fit.dag)) edges, " *
              "n=$(fit.n_obs), BIC=$(round(fit.bic; digits=2)))" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(fit.dag.names), witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(fit::CLGBNFit;
                                          name::Symbol=:clg_bn,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(fit; name, note)
    return ModelLedger(name, evs, Dict{Symbol,Any}(:source => :clg_bn_fit))
end

function ResilienceCore.derivation_events(fit::CopulaBNFit;
                                          name::Symbol=:copula_bn,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:score_method => fit.score_method,
                               :n_nodes => n_nodes(fit.dag),
                               :n_edges => n_edges(fit.dag),
                               :n_obs => fit.n_obs,
                               :latent_bic => fit.gaussian_bn.bic)
    summary = isempty(note) ?
              "Gaussian Copula BN (scores=:$(fit.score_method), $(n_nodes(fit.dag)) nodes, " *
              "$(n_edges(fit.dag)) edges)" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(fit.dag.names), witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(fit::CopulaBNFit;
                                          name::Symbol=:copula_bn,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(fit; name, note)
    return ModelLedger(name, evs, Dict{Symbol,Any}(:source => :copula_bn_fit))
end

function ResilienceCore.derivation_events(fit::CredalBNFit;
                                          name::Symbol=:credal_bn,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:idm_s => fit.s,
                               :n_nodes => n_nodes(fit.dag),
                               :n_edges => n_edges(fit.dag),
                               :n_obs => fit.n_obs)
    summary = isempty(note) ?
              "IDM Credal BN (s=$(fit.s), $(n_nodes(fit.dag)) nodes, $(n_edges(fit.dag)) edges)" :
              String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(fit.dag.names), witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(fit::CredalBNFit;
                                          name::Symbol=:credal_bn,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(fit; name, note)
    return ModelLedger(name, evs, Dict{Symbol,Any}(:source => :credal_bn_fit))
end

# ==============================================================================
# 2. Discretisation CoarseningBound Certificates (Continuous/CLG -> Discrete BN)
# ==============================================================================

function _sample_fine_model(fit::GaussianBNFit, n_mc::Int, rng::AbstractRNG)
    return sample_gaussian_bn(fit, n_mc; rng=rng)
end
function _sample_fine_model(fit::CLGBNFit, n_mc::Int, rng::AbstractRNG)
    return sample_clg_bn(fit, n_mc; rng=rng)
end
function _sample_fine_model(fit::CopulaBNFit, n_mc::Int, rng::AbstractRNG)
    return sample_copula_bn(fit, n_mc; rng=rng)
end

function _compute_discretization_coarsening(fine_fit::Union{GaussianBNFit,CLGBNFit,
                                                            CopulaBNFit},
                                            discrete_fit::DiscreteBNFit,
                                            disc::DiscretizationResult;
                                            metric::Symbol=:tv,
                                            n_mc::Int=20_000,
                                            rng::AbstractRNG=Xoshiro(1),
                                            fine_model::Symbol=:continuous_bn,
                                            coarse_model::Symbol=:discrete_bn,
                                            note::AbstractString="")
    metric in (:tv, :l1) ||
        throw(ArgumentError("discretisation coarsening_bound supports metric=:tv or :l1, got :$metric"))
    n_mc >= 100 || throw(ArgumentError("n_mc must be >= 100, got $n_mc"))
    # Push fine model forward through exact discretisation cutpoints
    fine_samples = _sample_fine_model(fine_fit, n_mc, rng)
    fine_disc = discretize_data(fine_samples; breaks=disc.breaks).dataset

    nms = discrete_fit.dag.names
    dims = Int[length(discrete_fit.cpts[nm].states) for nm in nms]
    col_map = Int[fine_disc.name_to_idx[nm] for nm in nms]

    # Per-variable marginal TV & KL divergences
    marginal_tv = Dict{Symbol,Float64}()
    marginal_kl = Dict{Symbol,Float64}()
    for (j, nm) in enumerate(nms)
        r = dims[j]
        q_m = bn_marginal(discrete_fit, nm)
        p_m = zeros(Float64, r)
        col_j = col_map[j]
        @inbounds for i in 1:n_mc
            p_m[fine_disc.codes[i, col_j]] += 1.0
        end
        p_m ./= Float64(n_mc)
        tv_j = 0.5 * sum(abs(p_m[k] - q_m[k]) for k in 1:r)
        kl_j = 0.0
        for k in 1:r
            if p_m[k] > 0.0
                kl_j += p_m[k] * log(p_m[k] / max(q_m[k], 1e-12))
            end
        end
        marginal_tv[nm] = tv_j
        marginal_kl[nm] = max(0.0, kl_j)
    end

    # Joint distribution TV & KL when joint state space is tractable
    tot_states = 1
    joint_ok = true
    for d in dims
        res_m = Base.Checked.mul_with_overflow(tot_states, d)
        if res_m[2] || res_m[1] > 100_000
            joint_ok = false
            break
        end
        tot_states = res_m[1]
    end

    tv_dist = 0.0
    kl_div = 0.0
    eval_mode = :joint
    if joint_ok
        Q = vec(bn_joint_distribution(discrete_fit))
        P = zeros(Float64, tot_states)
        strides = Vector{Int}(undef, length(dims))
        s = 1
        for j in eachindex(dims)
            strides[j] = s
            s *= dims[j]
        end
        @inbounds for i in 1:n_mc
            lin = 1
            for j in eachindex(dims)
                lin += (fine_disc.codes[i, col_map[j]] - 1) * strides[j]
            end
            P[lin] += 1.0
        end
        P ./= Float64(n_mc)
        l1_sum = 0.0
        kl_sum = 0.0
        @inbounds for idx in 1:tot_states
            p = P[idx]
            q = Q[idx]
            l1_sum += abs(p - q)
            if p > 0.0
                kl_sum += p * log(p / max(q, 1e-12))
            end
        end
        tv_dist = 0.5 * l1_sum
        kl_div = max(0.0, kl_sum)
    else
        eval_mode = :marginal_max
        tv_dist = maximum(values(marginal_tv))
        kl_div = maximum(values(marginal_kl))
    end

    l1_dist = 2.0 * tv_dist
    pinsker = sqrt(0.5 * kl_div)
    eb = metric === :tv ? tv_dist : l1_dist

    witness = Dict{Symbol,Any}(:evaluation_mode => eval_mode,
                               :n_mc => n_mc,
                               :discretization_method => disc.method,
                               :tv_distance => tv_dist,
                               :l1_distance => l1_dist,
                               :kl_divergence => kl_div,
                               :pinsker_bound => pinsker,
                               :marginal_tv => marginal_tv,
                               :marginal_kl => marginal_kl,
                               :bin_counts => Dict{Symbol,Int}(k => length(v) - 1
                                                               for (k, v) in disc.breaks))
    summary = isempty(note) ?
              "discretisation coarsening bound ($(typeof(fine_fit)) -> DiscreteBNFit via " *
              ":$(disc.method), TV=$(round(tv_dist; digits=4)), KL=$(round(kl_div; digits=4)), " *
              "Pinsker=$(round(pinsker; digits=4)))" : String(note)
    return CoarseningBound(fine_model, coarse_model, eb, metric, :discretization,
                           witness, summary)
end

function ResilienceCore.coarsening_bound(fine_fit::GaussianBNFit,
                                         discrete_fit::DiscreteBNFit,
                                         disc::DiscretizationResult; kwargs...)
    return _compute_discretization_coarsening(fine_fit, discrete_fit, disc; kwargs...)
end

function ResilienceCore.coarsening_bound(fine_fit::CLGBNFit,
                                         discrete_fit::DiscreteBNFit,
                                         disc::DiscretizationResult; kwargs...)
    return _compute_discretization_coarsening(fine_fit, discrete_fit, disc; kwargs...)
end

function ResilienceCore.coarsening_bound(fine_fit::CopulaBNFit,
                                         discrete_fit::DiscreteBNFit,
                                         disc::DiscretizationResult; kwargs...)
    return _compute_discretization_coarsening(fine_fit, discrete_fit, disc; kwargs...)
end

function _discretization_coarsening_bound(fine_fit, discrete_fit::DiscreteBNFit,
                                          disc::DiscretizationResult; kwargs...)
    return ResilienceCore.coarsening_bound(fine_fit, discrete_fit, disc; kwargs...)
end

end # module BayesianNetworkLearningResilienceCoreExt
