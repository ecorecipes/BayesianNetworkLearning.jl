# Discrete, continuous, and hybrid tabular datasets plus supervised and unsupervised
# discretisation (`:equal_width`, `:equal_frequency`, `:mdl` Fayyad-Irani 1993, and
# `:hartemink` Hartemink 2001 mutual-information-preserving bin merging).

# ==============================================================================
# 1. Dataset Types
# ==============================================================================

function _normalize_symbol(x)
    x isa Symbol && return x
    x isa AbstractString && return Symbol(x)
    x isa Bool && return x ? :true : :false
    return Symbol(string(x))
end

function _infer_sorted_states(col)
    seen = Set{Symbol}()
    vals = Symbol[]
    for v in col
        (ismissing(v) || v === nothing) && continue
        s = _normalize_symbol(v)
        if !(s in seen)
            push!(seen, s)
            push!(vals, s)
        end
    end
    sort!(vals; by = String)
    return vals
end

"""
    DiscreteDataset(table; states = Dict{Symbol,Vector{Symbol}}())
    DiscreteDataset(names, states, codes)

Immutable container for discrete (categorical) multivariate observations supporting
explicit `missing` entries (encoded internally as `0` in `codes`, with observed state
indices `1:length(states[j])`).

Accepts any `Tables.jl`-compatible table (such as a `NamedTuple` of column vectors or a
vector of `NamedTuple` rows) or an explicit `Matrix` with column `names`. Caller arrays
are copied on construction.
"""
struct DiscreteDataset
    names::Vector{Symbol}
    states::Vector{Vector{Symbol}}
    codes::Matrix{Int}
    has_missing::Bool
    name_to_idx::Dict{Symbol, Int}

    function DiscreteDataset(
            names::AbstractVector{Symbol},
            states::AbstractVector{<:AbstractVector{Symbol}},
            codes::AbstractMatrix{<:Integer}
        )
        p = length(names)
        p > 0 || throw(ArgumentError("DiscreteDataset requires at least one variable"))
        allunique(names) ||
            throw(ArgumentError("variable names must be distinct, got $names"))
        length(states) == p ||
            throw(ArgumentError("expected $p state lists, got $(length(states))"))
        size(codes, 2) == p ||
            throw(ArgumentError("codes has $(size(codes, 2)) columns for $p variables"))
        n = size(codes, 1)
        n > 0 || throw(ArgumentError("DiscreteDataset requires at least one observation"))
        st_copy = Vector{Vector{Symbol}}(undef, p)
        for j in 1:p
            sj = collect(Symbol, states[j])
            isempty(sj) &&
                throw(ArgumentError("variable :$(names[j]) must have at least one state"))
            allunique(sj) ||
                throw(ArgumentError("states for :$(names[j]) must be distinct, got $sj"))
            st_copy[j] = sj
        end
        code_mat = Matrix{Int}(undef, n, p)
        has_miss = false
        @inbounds for j in 1:p
            rj = length(st_copy[j])
            for i in 1:n
                c = Int(codes[i, j])
                (0 <= c <= rj) ||
                    throw(ArgumentError("code $c for :$(names[j]) at row $i out of range 0:$rj"))
                c == 0 && (has_miss = true)
                code_mat[i, j] = c
            end
        end
        n2i = Dict{Symbol, Int}(nm => j for (j, nm) in enumerate(names))
        return new(collect(Symbol, names), st_copy, code_mat, has_miss, n2i)
    end
end

function DiscreteDataset(table; states::AbstractDict = Dict{Symbol, Vector{Symbol}}())
    Tables.istable(table) ||
        throw(ArgumentError("expected a Tables.jl table, got $(typeof(table))"))
    cols = Tables.columntable(table)
    nms = Symbol[Symbol(k) for k in keys(cols)]
    isempty(nms) && throw(ArgumentError("table has no columns"))
    p = length(nms)
    n = length(cols[1])
    n > 0 || throw(ArgumentError("table has zero rows"))
    for j in 2:p
        length(cols[j]) == n ||
            throw(ArgumentError("column :$(nms[j]) has length $(length(cols[j])) != $n"))
    end
    st_dict = Dict{Symbol, Vector{Symbol}}()
    for (k, v) in pairs(states)
        st_dict[Symbol(k)] = Symbol[_normalize_symbol(s) for s in v]
    end
    st_list = Vector{Vector{Symbol}}(undef, p)
    codes = Matrix{Int}(undef, n, p)
    for j in 1:p
        nm = nms[j]
        col = cols[j]
        st_j = if haskey(st_dict, nm)
            st_dict[nm]
        else
            inferred = _infer_sorted_states(col)
            isempty(inferred) &&
                throw(ArgumentError("column :$nm is entirely missing; supply explicit states"))
            inferred
        end
        st_list[j] = st_j
        smap = Dict{Symbol, Int}(s => idx for (idx, s) in enumerate(st_j))
        for i in 1:n
            v = col[i]
            if ismissing(v) || v === nothing
                codes[i, j] = 0
            else
                sym = _normalize_symbol(v)
                idx = get(smap, sym, 0)
                idx == 0 &&
                    throw(ArgumentError("value :$sym in column :$nm row $i not in states $st_j"))
                codes[i, j] = idx
            end
        end
    end
    return DiscreteDataset(nms, st_list, codes)
end

function DiscreteDataset(
        mat::AbstractMatrix, names::AbstractVector;
        states::AbstractDict = Dict{Symbol, Vector{Symbol}}()
    )
    p = size(mat, 2)
    length(names) == p ||
        throw(ArgumentError("expected $p column names, got $(length(names))"))
    syms = Tuple(Symbol(nm) for nm in names)
    cols = Tuple(collect(mat[:, j]) for j in 1:p)
    return DiscreteDataset(NamedTuple{syms}(cols); states)
end

function Base.:(==)(a::DiscreteDataset, b::DiscreteDataset)
    return a.names == b.names && a.states == b.states && a.codes == b.codes
end

function Base.hash(d::DiscreteDataset, h::UInt)
    return hash(d.codes, hash(d.states, hash(d.names, hash(:DiscreteDataset, h))))
end

"""
    ContinuousDataset(table; allow_missing = false)
    ContinuousDataset(mat::AbstractMatrix{<:Real}, names; allow_missing = false)

Immutable container for continuous multivariate observations stored as an `n_obs × n_vars`
`Matrix{Float64}`. Missing entries (when `allow_missing = true`) are stored as `NaN`.
"""
struct ContinuousDataset
    names::Vector{Symbol}
    data::Matrix{Float64}
    has_missing::Bool
    name_to_idx::Dict{Symbol, Int}

    function ContinuousDataset(
            names::AbstractVector{Symbol},
            data::AbstractMatrix{<:Real};
            allow_missing::Bool = false
        )
        p = length(names)
        p > 0 || throw(ArgumentError("ContinuousDataset requires at least one variable"))
        allunique(names) ||
            throw(ArgumentError("variable names must be distinct, got $names"))
        size(data, 2) == p ||
            throw(ArgumentError("data has $(size(data, 2)) columns for $p variables"))
        n = size(data, 1)
        n > 0 || throw(ArgumentError("ContinuousDataset requires at least one observation"))
        M = Matrix{Float64}(undef, n, p)
        has_miss = false
        @inbounds for j in 1:p, i in 1:n
            v = Float64(data[i, j])
            if isnan(v)
                allow_missing ||
                    throw(ArgumentError("non-finite value NaN in column :$(names[j]) row $i"))
                has_miss = true
                M[i, j] = NaN
            elseif !isfinite(v)
                throw(ArgumentError("non-finite value $v in column :$(names[j]) row $i"))
            else
                M[i, j] = v
            end
        end
        n2i = Dict{Symbol, Int}(nm => j for (j, nm) in enumerate(names))
        return new(collect(Symbol, names), M, has_miss, n2i)
    end
end

function ContinuousDataset(mat::AbstractMatrix{<:Real}; allow_missing::Bool = false)
    nms = Symbol[Symbol("X", j) for j in 1:size(mat, 2)]
    return ContinuousDataset(nms, mat; allow_missing)
end

function ContinuousDataset(
        mat::AbstractMatrix{<:Real}, names::AbstractVector;
        allow_missing::Bool = false
    )
    return ContinuousDataset(Symbol[Symbol(nm) for nm in names], mat; allow_missing)
end

function ContinuousDataset(table; allow_missing::Bool = false)
    Tables.istable(table) ||
        throw(ArgumentError("expected a Tables.jl table, got $(typeof(table))"))
    cols = Tables.columntable(table)
    nms = Symbol[Symbol(k) for k in keys(cols)]
    isempty(nms) && throw(ArgumentError("table has no columns"))
    p = length(nms)
    n = length(cols[1])
    n > 0 || throw(ArgumentError("table has zero rows"))
    M = Matrix{Float64}(undef, n, p)
    for j in 1:p
        col = cols[j]
        length(col) == n ||
            throw(ArgumentError("column :$(nms[j]) has length $(length(col)) != $n"))
        for i in 1:n
            v = col[i]
            if ismissing(v) || v === nothing
                allow_missing ||
                    throw(ArgumentError("missing value in column :$(nms[j]) row $i; pass allow_missing=true"))
                M[i, j] = NaN
            else
                M[i, j] = Float64(v)
            end
        end
    end
    return ContinuousDataset(nms, M; allow_missing)
end

function Base.:(==)(a::ContinuousDataset, b::ContinuousDataset)
    return a.names == b.names && isequal(a.data, b.data)
end

function Base.hash(d::ContinuousDataset, h::UInt)
    return hash(d.data, hash(d.names, hash(:ContinuousDataset, h)))
end

function _is_discrete_column(col)
    for v in col
        (ismissing(v) || v === nothing) && continue
        (v isa Symbol || v isa AbstractString || v isa Bool) && return true
        v isa Real && return false
        return true
    end
    return true
end

"""
    HybridDataset(table; discrete_cols = nothing, states = Dict{Symbol,Vector{Symbol}}(),
                  allow_missing = false)

Immutable container holding mixed discrete (categorical) and continuous (`Float64`)
variables for Conditional Linear Gaussian (CLG) Bayesian networks and hybrid
discretisation.

Columns containing `Symbol`, `AbstractString`, or `Bool` values are classified as discrete
automatically unless overridden via `discrete_cols`.
"""
struct HybridDataset
    names::Vector{Symbol}
    is_discrete::Vector{Bool}
    discrete_states::Dict{Symbol, Vector{Symbol}}
    discrete_codes::Dict{Symbol, Vector{Int}}
    continuous_values::Dict{Symbol, Vector{Float64}}
    n_obs::Int
    has_missing::Bool
    name_to_idx::Dict{Symbol, Int}

    function HybridDataset(
            names::AbstractVector{Symbol},
            is_discrete::AbstractVector{Bool},
            discrete_states::AbstractDict{Symbol, Vector{Symbol}},
            discrete_codes::AbstractDict{Symbol, Vector{Int}},
            continuous_values::AbstractDict{Symbol, Vector{Float64}},
            n_obs::Int
        )
        p = length(names)
        p > 0 || throw(ArgumentError("HybridDataset requires at least one variable"))
        allunique(names) ||
            throw(ArgumentError("variable names must be distinct, got $names"))
        length(is_discrete) == p ||
            throw(ArgumentError("is_discrete length $(length(is_discrete)) != $p"))
        n_obs > 0 || throw(ArgumentError("HybridDataset requires at least one observation"))
        ds = Dict{Symbol, Vector{Symbol}}()
        dc = Dict{Symbol, Vector{Int}}()
        cv = Dict{Symbol, Vector{Float64}}()
        has_miss = false
        for j in 1:p
            nm = names[j]
            if is_discrete[j]
                haskey(discrete_states, nm) && haskey(discrete_codes, nm) ||
                    throw(ArgumentError("missing discrete data for variable :$nm"))
                st = copy(discrete_states[nm])
                cd = copy(discrete_codes[nm])
                length(cd) == n_obs ||
                    throw(ArgumentError("column :$nm length $(length(cd)) != $n_obs"))
                any(==(0), cd) && (has_miss = true)
                ds[nm] = st
                dc[nm] = cd
            else
                haskey(continuous_values, nm) ||
                    throw(ArgumentError("missing continuous data for variable :$nm"))
                vals = copy(continuous_values[nm])
                length(vals) == n_obs ||
                    throw(ArgumentError("column :$nm length $(length(vals)) != $n_obs"))
                any(isnan, vals) && (has_miss = true)
                cv[nm] = vals
            end
        end
        n2i = Dict{Symbol, Int}(nm => j for (j, nm) in enumerate(names))
        return new(
            collect(Symbol, names), collect(Bool, is_discrete), ds, dc, cv, n_obs,
            has_miss, n2i
        )
    end
end

function HybridDataset(
        table;
        discrete_cols::Union{Nothing, AbstractVector} = nothing,
        states::AbstractDict = Dict{Symbol, Vector{Symbol}}(),
        allow_missing::Bool = false
    )
    Tables.istable(table) ||
        throw(ArgumentError("expected a Tables.jl table, got $(typeof(table))"))
    cols = Tables.columntable(table)
    nms = Symbol[Symbol(k) for k in keys(cols)]
    isempty(nms) && throw(ArgumentError("table has no columns"))
    p = length(nms)
    n = length(cols[1])
    n > 0 || throw(ArgumentError("table has zero rows"))
    disc_set = discrete_cols === nothing ? nothing : Set{Symbol}(Symbol.(discrete_cols))
    st_dict = Dict{Symbol, Vector{Symbol}}(
        Symbol(k) =>
            Symbol[_normalize_symbol(s) for s in v]
            for (k, v) in pairs(states)
    )
    is_disc = Vector{Bool}(undef, p)
    ds = Dict{Symbol, Vector{Symbol}}()
    dc = Dict{Symbol, Vector{Int}}()
    cv = Dict{Symbol, Vector{Float64}}()
    for j in 1:p
        nm = nms[j]
        col = cols[j]
        length(col) == n ||
            throw(ArgumentError("column :$nm has length $(length(col)) != $n"))
        flag = disc_set === nothing ? _is_discrete_column(col) : (nm in disc_set)
        is_disc[j] = flag
        if flag
            st_j = haskey(st_dict, nm) ? st_dict[nm] : _infer_sorted_states(col)
            isempty(st_j) &&
                throw(ArgumentError("discrete column :$nm has no observed states; pass explicit states"))
            smap = Dict{Symbol, Int}(s => idx for (idx, s) in enumerate(st_j))
            cd = Vector{Int}(undef, n)
            for i in 1:n
                v = col[i]
                if ismissing(v) || v === nothing
                    allow_missing ||
                        throw(ArgumentError("missing value in discrete column :$nm row $i"))
                    cd[i] = 0
                else
                    sym = _normalize_symbol(v)
                    idx = get(smap, sym, 0)
                    idx == 0 &&
                        throw(ArgumentError("value :$sym in column :$nm not in states $st_j"))
                    cd[i] = idx
                end
            end
            ds[nm] = st_j
            dc[nm] = cd
        else
            vals = Vector{Float64}(undef, n)
            for i in 1:n
                v = col[i]
                if ismissing(v) || v === nothing
                    allow_missing ||
                        throw(ArgumentError("missing value in continuous column :$nm row $i"))
                    vals[i] = NaN
                else
                    fv = Float64(v)
                    if isnan(fv)
                        allow_missing ||
                            throw(ArgumentError("NaN in continuous column :$nm row $i"))
                    elseif !isfinite(fv)
                        throw(ArgumentError("non-finite value $fv in column :$nm row $i"))
                    end
                    vals[i] = fv
                end
            end
            cv[nm] = vals
        end
    end
    return HybridDataset(nms, is_disc, ds, dc, cv, n)
end

function Base.:(==)(a::HybridDataset, b::HybridDataset)
    a.names == b.names || return false
    a.is_discrete == b.is_discrete || return false
    a.discrete_states == b.discrete_states || return false
    a.discrete_codes == b.discrete_codes || return false
    for (k, v) in a.continuous_values
        haskey(b.continuous_values, k) || return false
        isequal(v, b.continuous_values[k]) || return false
    end
    return true
end

# ==============================================================================
# 2. Dataset Accessors & Subsetting
# ==============================================================================

"""
    n_observations(data) -> Int

Return the number of observation rows in a [`DiscreteDataset`](@ref),
[`ContinuousDataset`](@ref), or [`HybridDataset`](@ref).
"""
n_observations(d::DiscreteDataset) = size(d.codes, 1)
n_observations(d::ContinuousDataset) = size(d.data, 1)
n_observations(d::HybridDataset) = d.n_obs

"""
    n_variables(data) -> Int

Return the number of variables (columns) in `data`.
"""
n_variables(d::Union{DiscreteDataset, ContinuousDataset, HybridDataset}) = length(d.names)

"""
    variable_names(data) -> Vector{Symbol}

Return a copy of the ordered variable names of `data`.
"""
variable_names(d::Union{DiscreteDataset, ContinuousDataset, HybridDataset}) = copy(d.names)

function _var_index(d::Union{DiscreteDataset, ContinuousDataset, HybridDataset}, v::Integer)
    idx = Int(v)
    (1 <= idx <= length(d.names)) ||
        throw(ArgumentError("variable index $idx out of bounds 1:$(length(d.names))"))
    return idx
end

function _var_index(d::Union{DiscreteDataset, ContinuousDataset, HybridDataset}, v::Symbol)
    idx = get(d.name_to_idx, v, 0)
    idx == 0 && throw(ArgumentError("unknown variable :$v (available: $(d.names))"))
    return idx
end

"""
    variable_states(data::DiscreteDataset, v) -> Vector{Symbol}
    variable_states(data::HybridDataset, v) -> Vector{Symbol}

Return the ordered state labels of discrete variable `v` (name or column index).
"""
function variable_states(d::DiscreteDataset, v)
    return copy(d.states[_var_index(d, v)])
end

function variable_states(d::HybridDataset, v)
    idx = _var_index(d, v)
    d.is_discrete[idx] ||
        throw(ArgumentError("variable :$(d.names[idx]) is continuous and has no discrete states"))
    return copy(d.discrete_states[d.names[idx]])
end

"""
    variable_values(data::ContinuousDataset, v) -> Vector{Float64}
    variable_values(data::DiscreteDataset, v) -> Vector{Union{Missing, Symbol}}
    variable_values(data::HybridDataset, v)

Return a copy of the column vector for variable `v` (by `Symbol` name or column index).
For discrete variables, missing entries (`0` codes) are decoded as `missing`.
"""
function variable_values(d::ContinuousDataset, v)
    idx = _var_index(d, v)
    return copy(d.data[:, idx])
end

function variable_values(d::DiscreteDataset, v)
    idx = _var_index(d, v)
    st = d.states[idx]
    n = size(d.codes, 1)
    out = Vector{Union{Missing, Symbol}}(undef, n)
    @inbounds for i in 1:n
        c = d.codes[i, idx]
        out[i] = c == 0 ? missing : st[c]
    end
    return out
end

function variable_values(d::HybridDataset, v)
    idx = _var_index(d, v)
    nm = d.names[idx]
    if d.is_discrete[idx]
        st = d.discrete_states[nm]
        cd = d.discrete_codes[nm]
        out = Vector{Union{Missing, Symbol}}(undef, d.n_obs)
        @inbounds for i in 1:d.n_obs
            c = cd[i]
            out[i] = c == 0 ? missing : st[c]
        end
        return out
    else
        return copy(d.continuous_values[nm])
    end
end

"""
    mask_missing(data::DiscreteDataset, frac::Real;
                 rng::AbstractRNG = Xoshiro(1), ensure_observed::Bool = true) -> DiscreteDataset

Return a copy of `data` in which each entry is masked independently as `missing` with
probability `frac` (`0 <= frac < 1`, MCAR). When `ensure_observed = true`, any row where
all entries would be masked retains its first originally observed variable.
"""
function mask_missing(
        d::DiscreteDataset, frac::Real;
        rng::AbstractRNG = Xoshiro(1), ensure_observed::Bool = true
    )
    f = Float64(frac)
    (isfinite(f) && 0.0 <= f < 1.0) ||
        throw(ArgumentError("missingness fraction must satisfy 0 <= frac < 1, got $frac"))
    codes = copy(d.codes)
    n, p = size(codes)
    for i in 1:n
        for j in 1:p
            rand(rng) < f && (codes[i, j] = 0)
        end
        if ensure_observed && all(==(0), view(codes, i, :))
            for j in 1:p
                if d.codes[i, j] != 0
                    codes[i, j] = d.codes[i, j]
                    break
                end
            end
        end
    end
    return DiscreteDataset(d.names, d.states, codes)
end

"""
    repeat_observations(data::DiscreteDataset, m::Integer) -> DiscreteDataset
    repeat_observations(data::ContinuousDataset, m::Integer) -> ContinuousDataset

Replicate all rows of `data` vertically `m >= 1` times while preserving variable names and
state orderings.
"""
function repeat_observations(d::DiscreteDataset, m::Integer)
    mi = Int(m)
    mi >= 1 || throw(ArgumentError("repeat count m must be >= 1, got $m"))
    return DiscreteDataset(d.names, d.states, repeat(d.codes, mi, 1))
end

function repeat_observations(d::ContinuousDataset, m::Integer)
    mi = Int(m)
    mi >= 1 || throw(ArgumentError("repeat count m must be >= 1, got $m"))
    return ContinuousDataset(d.names, repeat(d.data, mi, 1); allow_missing = d.has_missing)
end

"""
    is_complete(data) -> Bool

Return `true` if `data` contains no missing entries (`0` in discrete codes or `NaN` in
continuous values).
"""
is_complete(d::Union{DiscreteDataset, ContinuousDataset, HybridDataset}) = !d.has_missing

"""
    complete_cases(data::DiscreteDataset) -> DiscreteDataset
    complete_cases(data::ContinuousDataset) -> ContinuousDataset
    complete_cases(data::HybridDataset) -> HybridDataset

Return a new dataset containing only rows with no missing entries.
"""
function complete_cases(d::DiscreteDataset)
    !d.has_missing && return d
    keep = Int[]
    n, p = size(d.codes)
    @inbounds for i in 1:n
        ok = true
        for j in 1:p
            if d.codes[i, j] == 0
                ok = false
                break
            end
        end
        ok && push!(keep, i)
    end
    isempty(keep) && throw(ArgumentError("dataset has no complete cases"))
    return DiscreteDataset(d.names, d.states, d.codes[keep, :])
end

function complete_cases(d::ContinuousDataset)
    !d.has_missing && return d
    keep = Int[]
    n, p = size(d.data)
    @inbounds for i in 1:n
        ok = true
        for j in 1:p
            if isnan(d.data[i, j])
                ok = false
                break
            end
        end
        ok && push!(keep, i)
    end
    isempty(keep) && throw(ArgumentError("dataset has no complete cases"))
    return ContinuousDataset(d.names, d.data[keep, :]; allow_missing = false)
end

function complete_cases(d::HybridDataset)
    !d.has_missing && return d
    keep = Int[]
    for i in 1:d.n_obs
        ok = true
        for (j, nm) in enumerate(d.names)
            if d.is_discrete[j]
                d.discrete_codes[nm][i] == 0 && (ok = false; break)
            else
                isnan(d.continuous_values[nm][i]) && (ok = false; break)
            end
        end
        ok && push!(keep, i)
    end
    isempty(keep) && throw(ArgumentError("dataset has no complete cases"))
    dc = Dict{Symbol, Vector{Int}}(k => v[keep] for (k, v) in d.discrete_codes)
    cv = Dict{Symbol, Vector{Float64}}(k => v[keep] for (k, v) in d.continuous_values)
    return HybridDataset(d.names, d.is_discrete, d.discrete_states, dc, cv, length(keep))
end

function _subset_rows(d::DiscreteDataset, rows::AbstractVector{<:Integer})
    return DiscreteDataset(d.names, d.states, d.codes[rows, :])
end

function _subset_rows(d::ContinuousDataset, rows::AbstractVector{<:Integer})
    return ContinuousDataset(d.names, d.data[rows, :]; allow_missing = d.has_missing)
end

function _subset_rows(d::HybridDataset, rows::AbstractVector{<:Integer})
    dc = Dict{Symbol, Vector{Int}}(k => v[rows] for (k, v) in d.discrete_codes)
    cv = Dict{Symbol, Vector{Float64}}(k => v[rows] for (k, v) in d.continuous_values)
    return HybridDataset(d.names, d.is_discrete, d.discrete_states, dc, cv, length(rows))
end

# ==============================================================================
# 3. Discretisation Algorithms (:equal_width, :equal_frequency, :mdl, :hartemink)
# ==============================================================================

"""
    DiscretizationResult(dataset, breaks, method)

Immutable result of [`discretize_data`](@ref), pairing the resulting
[`DiscreteDataset`](@ref) with the exact cutpoint vectors (`breaks::Dict{Symbol,Vector{Float64}}`,
bounded by `-Inf` and `+Inf`) and discretisation `method`.
"""
struct DiscretizationResult
    dataset::DiscreteDataset
    breaks::Dict{Symbol, Vector{Float64}}
    method::Symbol
end

function _apply_breaks_to_column(x::AbstractVector{Float64}, brks::Vector{Float64})
    n = length(x)
    nb = length(brks) - 1
    codes = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        v = x[i]
        if isnan(v)
            codes[i] = 0
        else
            # Bin b covers (brks[b], brks[b+1]] except b=1 covers [-Inf, brks[2]]
            b = nb
            for k in 1:nb
                if v <= brks[k + 1]
                    b = k
                    break
                end
            end
            codes[i] = b
        end
    end
    return codes
end

function _equal_width_breaks(x::AbstractVector{Float64}, n_bins::Int)
    vals = filter(isfinite, x)
    isempty(vals) && throw(ArgumentError("cannot discretise column with no finite values"))
    lo, hi = extrema(vals)
    if lo == hi || n_bins <= 1
        return Float64[-Inf, Inf]
    end
    step = (hi - lo) / n_bins
    interior = Float64[lo + k * step for k in 1:(n_bins - 1)]
    return vcat(-Inf, interior, Inf)
end

function _equal_frequency_breaks(x::AbstractVector{Float64}, n_bins::Int)
    vals = sort!(filter(isfinite, collect(Float64, x)))
    isempty(vals) && throw(ArgumentError("cannot discretise column with no finite values"))
    if n_bins <= 1 || vals[1] == vals[end]
        return Float64[-Inf, Inf]
    end
    qs = Float64[quantile(vals, k / n_bins) for k in 1:(n_bins - 1)]
    interior = Float64[]
    for q in qs
        if (isempty(interior) || q > interior[end]) && q > vals[1] && q < vals[end]
            push!(interior, q)
        end
    end
    return vcat(-Inf, interior, Inf)
end

# Fayyad & Irani (1993) supervised entropy-MDL discretisation (exact base-2 log)
function _entropy_bits(counts::Vector{Int}, total::Int)
    total == 0 && return 0.0
    h = 0.0
    inv_n = 1.0 / total
    @inbounds for c in counts
        if c > 0
            p = c * inv_n
            h -= p * log2(p)
        end
    end
    return h
end

function _mdl_recurse!(
        cuts::Vector{Float64}, xs::Vector{Float64}, ys::Vector{Int},
        n_classes::Int, lo::Int, hi::Int
    )
    n = hi - lo + 1
    n < 2 && return nothing
    xs[lo] == xs[hi] && return nothing

    # Class counts across [lo, hi]
    tot_counts = zeros(Int, n_classes)
    @inbounds for idx in lo:hi
        tot_counts[ys[idx]] += 1
    end
    k_all = count(>(0), tot_counts)
    k_all <= 1 && return nothing
    h_all = _entropy_bits(tot_counts, n)

    left_counts = zeros(Int, n_classes)
    right_counts = copy(tot_counts)
    best_gain = -Inf
    best_pos = 0
    best_cut = NaN
    best_h_left = 0.0
    best_h_right = 0.0
    best_k_left = 0
    best_k_right = 0

    @inbounds for i in lo:(hi - 1)
        c = ys[i]
        left_counts[c] += 1
        right_counts[c] -= 1
        if xs[i] < xs[i + 1]
            n_left = i - lo + 1
            n_right = hi - i
            h_left = _entropy_bits(left_counts, n_left)
            h_right = _entropy_bits(right_counts, n_right)
            gain = h_all - (n_left / n) * h_left - (n_right / n) * h_right
            if gain > best_gain
                best_gain = gain
                best_pos = i
                best_cut = 0.5 * (xs[i] + xs[i + 1])
                best_h_left = h_left
                best_h_right = h_right
                best_k_left = count(>(0), left_counts)
                best_k_right = count(>(0), right_counts)
            end
        end
    end

    best_pos == 0 && return nothing
    # Fayyad & Irani (1993) MDLP stopping criterion:
    # Gain(A, T; S) > log2(N - 1) / N + Delta(A, T; S) / N
    delta = log2(3.0^k_all - 2.0) -
        (k_all * h_all - best_k_left * best_h_left - best_k_right * best_h_right)
    threshold = (log2(n - 1) + delta) / n
    if best_gain > threshold
        push!(cuts, best_cut)
        _mdl_recurse!(cuts, xs, ys, n_classes, lo, best_pos)
        _mdl_recurse!(cuts, xs, ys, n_classes, best_pos + 1, hi)
    end
    return nothing
end

function _mdl_breaks(x::AbstractVector{Float64}, target_codes::Vector{Int}, n_classes::Int)
    valid = Int[i for i in eachindex(x) if isfinite(x[i]) && target_codes[i] > 0]
    isempty(valid) &&
        throw(ArgumentError("no valid paired observations for :mdl discretisation"))
    ord = sortperm(x[valid])
    xs = Float64[x[valid[i]] for i in ord]
    ys = Int[target_codes[valid[i]] for i in ord]
    cuts = Float64[]
    _mdl_recurse!(cuts, xs, ys, n_classes, 1, length(xs))
    sort!(cuts)
    return vcat(-Inf, cuts, Inf)
end

# Pairwise empirical mutual information (in nats) between two integer-coded columns
function _pairwise_mi(c1::Vector{Int}, r1::Int, c2::Vector{Int}, r2::Int)
    counts = zeros(Int, r1, r2)
    m1 = zeros(Int, r1)
    m2 = zeros(Int, r2)
    n_tot = 0
    @inbounds for i in eachindex(c1)
        a = c1[i]
        b = c2[i]
        if a > 0 && b > 0
            counts[a, b] += 1
            m1[a] += 1
            m2[b] += 1
            n_tot += 1
        end
    end
    n_tot == 0 && return 0.0
    mi = 0.0
    @inbounds for b in 1:r2, a in 1:r1
        cab = counts[a, b]
        if cab > 0
            mi += (cab / n_tot) * log((cab * n_tot) / (m1[a] * m2[b]))
        end
    end
    return max(0.0, mi)
end

function _merge_adjacent_bins(codes::Vector{Int}, merge_bin::Int)
    out = Vector{Int}(undef, length(codes))
    @inbounds for i in eachindex(codes)
        c = codes[i]
        if c == 0
            out[i] = 0
        elseif c <= merge_bin
            out[i] = c
        else
            out[i] = c - 1
        end
    end
    return out
end

function _hartemink_breaks(cols::Vector{Vector{Float64}}, n_bins::Int, init_bins::Int)
    p = length(cols)
    p >= 2 || return [_equal_frequency_breaks(cols[1], n_bins)]
    ib = max(init_bins, n_bins)
    brks = [_equal_frequency_breaks(cols[j], ib) for j in 1:p]
    codes = [_apply_breaks_to_column(cols[j], brks[j]) for j in 1:p]
    nbins_cur = Int[length(brks[j]) - 1 for j in 1:p]

    # Iteratively collapse one adjacent bin pair in the variable/boundary with minimum
    # mutual-information loss across all other variables (Hartemink 2001).
    while any(>(n_bins), nbins_cur)
        best_j = 0
        best_b = 0
        best_loss = Inf
        for j in 1:p
            rj = nbins_cur[j]
            rj <= n_bins && continue
            base_mi = 0.0
            for k in 1:p
                k == j && continue
                base_mi += _pairwise_mi(codes[j], rj, codes[k], nbins_cur[k])
            end
            for b in 1:(rj - 1)
                merged = _merge_adjacent_bins(codes[j], b)
                new_mi = 0.0
                for k in 1:p
                    k == j && continue
                    new_mi += _pairwise_mi(merged, rj - 1, codes[k], nbins_cur[k])
                end
                loss = base_mi - new_mi
                if loss < best_loss
                    best_loss = loss
                    best_j = j
                    best_b = b
                end
            end
        end
        best_j == 0 && break
        deleteat!(brks[best_j], best_b + 1)
        codes[best_j] = _merge_adjacent_bins(codes[best_j], best_b)
        nbins_cur[best_j] -= 1
    end
    return brks
end

function _bin_labels(n_bins::Int, prefix::Symbol)
    return Symbol[Symbol(prefix, k) for k in 1:n_bins]
end

"""
    discretize_data(data; method = :equal_frequency, n_bins = 3, target = nothing,
                    init_bins = max(3 * n_bins, 12), breaks = nothing,
                    state_prefix = :bin) -> DiscretizationResult

Discretise a [`ContinuousDataset`](@ref) or the continuous columns of a
[`HybridDataset`](@ref) into a [`DiscreteDataset`](@ref), returning a
[`DiscretizationResult`](@ref) that records all cutpoint intervals.

Supported methods:
- `:equal_width`: uniform bin widths across each variable's empirical range.
- `:equal_frequency`: empirical quantile cutpoints with tie deduplication.
- `:mdl`: Fayyad & Irani (1993) supervised entropy–MDL recursive binary splitting using
  exact base-2 information gain and minimum description length stopping criterion
  (requires `target`, either a discrete column name in a `HybridDataset` or an external
  vector of class labels).
- `:hartemink`: Hartemink (2001) information-preserving iterative bin merging starting from
  `init_bins` quantile bins and greedily collapsing adjacent bins that minimise total
  pairwise mutual-information loss until every variable reaches `n_bins` states.

When `breaks::AbstractDict` is supplied, the provided cutpoints are applied directly
without refitting (useful for out-of-sample discretisation and coarsening-bound evaluation).
"""
function discretize_data(
        data::ContinuousDataset;
        method::Symbol = :equal_frequency,
        n_bins::Int = 3,
        target = nothing,
        init_bins::Int = max(3 * n_bins, 12),
        breaks::Union{Nothing, AbstractDict} = nothing,
        state_prefix::Symbol = :bin
    )
    n_bins >= 2 || throw(ArgumentError("n_bins must be >= 2, got $n_bins"))
    p = n_variables(data)
    n = n_observations(data)
    brk_dict = Dict{Symbol, Vector{Float64}}()

    if breaks !== nothing
        for nm in data.names
            haskey(breaks, nm) ||
                throw(ArgumentError("breaks dictionary missing cutpoints for :$nm"))
            bv = Float64.(collect(breaks[nm]))
            (length(bv) >= 2 && issorted(bv)) ||
                throw(ArgumentError("breaks for :$nm must be sorted with at least 2 entries"))
            brk_dict[nm] = bv
        end
    elseif method === :equal_width
        for j in 1:p
            brk_dict[data.names[j]] = _equal_width_breaks(view(data.data, :, j), n_bins)
        end
    elseif method === :equal_frequency
        for j in 1:p
            brk_dict[data.names[j]] = _equal_frequency_breaks(view(data.data, :, j), n_bins)
        end
    elseif method === :mdl
        target === nothing &&
            throw(ArgumentError("method = :mdl requires a discrete `target` label vector"))
        length(target) == n ||
            throw(ArgumentError("target length $(length(target)) != $n observations"))
        t_states = _infer_sorted_states(target)
        t_map = Dict{Symbol, Int}(s => i for (i, s) in enumerate(t_states))
        t_codes = Int[
            (ismissing(v) || v === nothing) ? 0 : t_map[_normalize_symbol(v)]
                for v in target
        ]
        n_cls = length(t_states)
        for j in 1:p
            brk_dict[data.names[j]] = _mdl_breaks(view(data.data, :, j), t_codes, n_cls)
        end
    elseif method === :hartemink
        cols = Vector{Vector{Float64}}([collect(data.data[:, j]) for j in 1:p])
        brks = _hartemink_breaks(cols, n_bins, init_bins)
        for j in 1:p
            brk_dict[data.names[j]] = brks[j]
        end
    else
        throw(ArgumentError("unknown discretisation method :$method; expected :equal_width, :equal_frequency, :mdl, or :hartemink"))
    end

    codes = Matrix{Int}(undef, n, p)
    states = Vector{Vector{Symbol}}(undef, p)
    for j in 1:p
        nm = data.names[j]
        bv = brk_dict[nm]
        codes[:, j] = _apply_breaks_to_column(view(data.data, :, j), bv)
        states[j] = _bin_labels(length(bv) - 1, state_prefix)
    end
    ds = DiscreteDataset(data.names, states, codes)
    return DiscretizationResult(ds, brk_dict, breaks === nothing ? method : :fixed_breaks)
end

function discretize_data(
        data::HybridDataset;
        method::Symbol = :equal_frequency,
        n_bins::Int = 3,
        target = nothing,
        init_bins::Int = max(3 * n_bins, 12),
        breaks::Union{Nothing, AbstractDict} = nothing,
        state_prefix::Symbol = :bin
    )
    n_bins >= 2 || throw(ArgumentError("n_bins must be >= 2, got $n_bins"))
    p = n_variables(data)
    n = n_observations(data)
    cont_idx = Int[j for j in 1:p if !data.is_discrete[j]]
    brk_dict = Dict{Symbol, Vector{Float64}}()

    if !isempty(cont_idx)
        cont_names = Symbol[data.names[j] for j in cont_idx]
        cont_mat = Matrix{Float64}(undef, n, length(cont_idx))
        for (k, j) in enumerate(cont_idx)
            cont_mat[:, k] = data.continuous_values[data.names[j]]
        end
        c_ds = ContinuousDataset(cont_names, cont_mat; allow_missing = data.has_missing)
        tgt_vec = if target isa Symbol
            t_idx = _var_index(data, target)
            data.is_discrete[t_idx] ||
                throw(ArgumentError("target :$target must be a discrete column in HybridDataset"))
            st = data.discrete_states[target]
            cd = data.discrete_codes[target]
            Union{Missing, Symbol}[c == 0 ? missing : st[c] for c in cd]
        else
            target
        end
        sub_breaks = breaks === nothing ? nothing :
            Dict{Symbol, Vector{Float64}}(
                nm => Float64.(collect(breaks[nm]))
                for nm in cont_names
                if haskey(breaks, nm)
            )
        c_res = discretize_data(
            c_ds; method, n_bins, target = tgt_vec, init_bins,
            breaks = sub_breaks, state_prefix
        )
        merge!(brk_dict, c_res.breaks)
    end

    codes = Matrix{Int}(undef, n, p)
    states = Vector{Vector{Symbol}}(undef, p)
    for j in 1:p
        nm = data.names[j]
        if data.is_discrete[j]
            codes[:, j] = data.discrete_codes[nm]
            states[j] = copy(data.discrete_states[nm])
        else
            bv = brk_dict[nm]
            codes[:, j] = _apply_breaks_to_column(data.continuous_values[nm], bv)
            states[j] = _bin_labels(length(bv) - 1, state_prefix)
        end
    end
    ds = DiscreteDataset(data.names, states, codes)
    return DiscretizationResult(ds, brk_dict, breaks === nothing ? method : :fixed_breaks)
end
