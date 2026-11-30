module BayesianNetworkLearningFiniteKernelsExt

using BayesianNetworkLearning: BayesianNetworkLearning, DiscreteBNFit, DiscreteCPT,
                               ParameterLearningError
using FiniteKernels: FiniteKernels, FiniteAxis, FiniteKernel, cpt

function _exact_rational_table(dcpt::DiscreteCPT)
    dcpt.exact_counts === nothing &&
        throw(ParameterLearningError("exact rational FiniteKernel lifting requires integer counts for :$(dcpt.node)"))
    dims = size(dcpt.exact_counts)
    r = dims[end]
    q = div(length(dcpt.exact_counts), r)
    out = Array{Rational{Int}}(undef, dims)
    has_alpha = any(>(0.0), dcpt.alpha)
    a_rat = has_alpha ? rationalize(Int, dcpt.alpha[1]; tol=1e-12) : (0 // 1)
    @inbounds for cfg in 1:q
        n_pi = 0 // 1
        for k in 1:r
            n_pi += dcpt.exact_counts[cfg + (k - 1) * q] + a_rat
        end
        if iszero(n_pi)
            for k in 1:r
                out[cfg + (k - 1) * q] = 1 // r
            end
        else
            for k in 1:r
                out[cfg + (k - 1) * q] = (dcpt.exact_counts[cfg + (k - 1) * q] + a_rat) //
                                         n_pi
            end
        end
    end
    return out
end

function _cpt_to_finite_kernel(dcpt::DiscreteCPT; exact::Bool=false)
    p_axes = FiniteAxis[FiniteAxis(p, ps)
                        for (p, ps) in zip(dcpt.parents, dcpt.parent_states)]
    c_axis = FiniteAxis(dcpt.node, dcpt.states)
    tbl = exact ? _exact_rational_table(dcpt) : dcpt.probs
    return cpt(p_axes, c_axis, tbl; name=dcpt.node)
end

function _bn_to_finite_kernels(fit::DiscreteBNFit; exact::Bool=false)
    out = Dict{Symbol,FiniteKernel}()
    for nm in fit.dag.names
        out[nm] = _cpt_to_finite_kernel(fit.cpts[nm]; exact)
    end
    return out
end

end # module BayesianNetworkLearningFiniteKernelsExt
