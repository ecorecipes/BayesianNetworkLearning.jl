# Typed exception hierarchy: domain errors raise concrete subtypes of
# `BNLearningError`; invalid arguments raise `ArgumentError`; never call bare `error(...)`.

"""
    BNLearningError <: Exception

Abstract root exception type for domain errors raised by `BayesianNetworkLearning.jl`.
"""
abstract type BNLearningError <: Exception end

"""
    StructureLearningError(message::AbstractString)

Raised when a directed acyclic graph, CPDAG, constraint-based search, or score-based
structure learning operation violates structural or algorithmic invariants (for example
cyclic edges, non-extendable PDAGs, or incompatible blacklists/whitelists).
"""
struct StructureLearningError <: BNLearningError
    message::String
    StructureLearningError(message::AbstractString) = new(String(message))
end

function Base.showerror(io::IO, e::StructureLearningError)
    print(io, "StructureLearningError: ", e.message)
    return nothing
end

"""
    ParameterLearningError(message::AbstractString)

Raised when parameter estimation, EM inference, Gaussian/CLG regression, copula fitting,
or credal interval construction encounters invalid model or data conditions (for example a
continuous parent entering a discrete child in a CLG network, rank-deficient conditioning,
or unreachable probability intervals).
"""
struct ParameterLearningError <: BNLearningError
    message::String
    ParameterLearningError(message::AbstractString) = new(String(message))
end

function Base.showerror(io::IO, e::ParameterLearningError)
    print(io, "ParameterLearningError: ", e.message)
    return nothing
end

"""
    MissingBNLearningExtensionError(fn::Symbol, pkg::Symbol)

Raised when a weak-dependency extension entry point (`fn`) is called before its optional
companion package (`pkg`) has been loaded via `using`.
"""
struct MissingBNLearningExtensionError <: BNLearningError
    fn::Symbol
    pkg::Symbol
end

function Base.showerror(io::IO, e::MissingBNLearningExtensionError)
    print(
        io, "MissingBNLearningExtensionError: `", e.fn, "` requires optional package `",
        e.pkg, "`; run `using ", e.pkg, "` first."
    )
    return nothing
end
