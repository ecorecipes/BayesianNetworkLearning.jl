using Documenter
using EcologicalInterfaces
using BayesianNetworkLearning

DocMeta.setdocmeta!(BayesianNetworkLearning, :DocTestSetup,
                    :(using BayesianNetworkLearning); recursive=true)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String,String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

reference = Any["Categorical Blueprint" => "categorical.md",
                "API Reference" => ["Datasets, discretisation and DAG primitives" => "api/data_and_dag.md",
                                    "Network scoring and structure learning" => "api/scoring_and_structure.md",
                                    "Parameter learning, continuous/hybrid and credal BNs" => "api/parameters_continuous_credal.md",
                                    "Ecosystem interfaces, extensions and exceptions" => "api/extensions.md"]]

pages = Any["Home" => "index.md"]
tutorials = tutorial_pages()
isempty(tutorials) || push!(pages, "Case Studies & Tutorials" => tutorials)
append!(pages, reference)

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String,Any}() :
                 Dict{String,Any}(ei_dir => (Remotes.GitHub("ecorecipes",
                                                            "EcologicalInterfaces.jl"),
                                             "main"))
    (; repo=Remotes.GitHub("ecorecipes", "BayesianNetworkLearning.jl"), remotes=ei_remotes)
else
    (; remotes=nothing)
end

# Strict build: no `warnonly`, so any missing docstring, broken `@ref`, or failing doctest
# fails the documentation build.
makedocs(;
         remote_kw...,
         modules=[BayesianNetworkLearning, EcologicalInterfaces],
         checkdocs_ignored_modules=[EcologicalInterfaces],
         sitename="BayesianNetworkLearning.jl",
         authors="Simon Frost",
         format=Documenter.HTML(;
                                prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/BayesianNetworkLearning.jl",
                                repolink="https://github.com/ecorecipes/BayesianNetworkLearning.jl",
                                edit_link="main"),
         pages=pages)

"--no-deploy" in ARGS || deploydocs(;
                                    repo="github.com/ecorecipes/BayesianNetworkLearning.jl.git",
                                    devbranch="main")
