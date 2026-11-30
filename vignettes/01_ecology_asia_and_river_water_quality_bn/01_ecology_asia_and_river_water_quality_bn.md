# Discrete structure learning, equivalence classes, and estuarine water-quality Bayesian networks (Lauritzen & Spiegelhalter 1988; Borsuk et al. 2004; Marcot et al. 2006)
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Lauritzen & Spiegelhalter (1988) Asia
  benchmark](#part-1-lauritzen--spiegelhalter-1988-asia-benchmark)
  - [Comparing scoring criteria and structure learners on
    Asia](#comparing-scoring-criteria-and-structure-learners-on-asia)
- [Part 2: Estuarine eutrophication network (Borsuk et al. 2004; Marcot
  et
  al. 2006)](#part-2-estuarine-eutrophication-network-borsuk-et-al-2004-marcot-et-al-2006)
  - [Bootstrap structural stability (Scutari & Nagarajan
    2013)](#bootstrap-structural-stability-scutari--nagarajan-2013)
- [Part 3: Live ecosystem export to `BayesianNetworks.jl`,
  `FiniteKernels.jl`, and
  `ResilienceCore.jl`](#part-3-live-ecosystem-export-to-bayesiannetworksjl-finitekernelsjl-and-resiliencecorejl)

## About this case study

Discrete Bayesian networks are widely used across ecology and
environmental risk assessment to link catchment pressures, water
quality, and biotic responses (**Borsuk, Stow & Reckhow 2004**, *“A
Bayesian network of eutrophication models for synthesis, prediction, and
uncertainty analysis”*, *Ecological Modelling* 173:219–239; **Marcot et
al. 2006**, *“Guidelines for developing and updating Bayesian belief
networks applied to ecological modeling and conservation”*, *Canadian
Journal of Forest Research* 36:3063–3074). When monitoring data are
available alongside expert causal hypotheses, **structure learning**
recovers candidate dependency graphs directly from observations, while
**bootstrap arc strength** (**Scutari & Nagarajan 2013**) quantifies
structural uncertainty.

This vignette demonstrates the end-to-end discrete workflow in
`BayesianNetworkLearning.jl`:

1.  Reproducing the classic **Lauritzen & Spiegelhalter (1988)** *Asia*
    8-node diagnostic benchmark (*JRSS-B* 50:157–224) to verify Markov
    equivalence, Chickering CPDAGs, score-equivalence across `:bic`,
    `:bdeu`, and `:k2`, and algorithm recovery across Hill-Climbing
    (`learn_hc`), Tabu search (`learn_tabu`), Greedy Equivalence Search
    (`learn_ges`), and constraint-based PC-stable (`learn_pc`).
2.  Learning a 7-node estuarine eutrophication Bayesian network inspired
    by **Borsuk et al. (2004)** and **Marcot et al. (2006)** from
    simulated watershed monitoring surveys, evaluating structural
    stability via `bootstrap_structure` and `averaged_network`.
3.  Exporting the learned discrete network live into
    **`BayesianNetworks.jl`** (`to_bayes_model` for passive observation
    and Pearl `do`-interventions), exact rational **`FiniteKernels.jl`**
    stochastic kernels (`bn_to_finite_kernels(...; exact=true)`), and
    **`ResilienceCore.jl`** provenance ledgers (`derivation_ledger`).

## Part 1: Lauritzen & Spiegelhalter (1988) Asia benchmark

We construct the exact published 8-node *Asia* network (`A`: Visit to
Asia, `S`: Smoking, `T`: Tuberculosis, `L`: Lung cancer, `B`:
Bronchitis, `E`: Either T or L, `X`: X-ray, `D`: Dyspnoea) with
Lauritzen & Spiegelhalter’s (1988) conditional probabilities and draw
$N = 2500$ synthetic records using a seeded `Xoshiro` generator.

``` julia
using BayesianNetworkLearning
using BayesianNetworks
using FiniteKernels
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))

asia_dag = BNGraph([:A, :S, :T, :L, :B, :E, :X, :D],
                   [:A => :T, :S => :L, :S => :B, :T => :E, :L => :E,
                    :E => :X, :B => :D, :E => :D])

yn = [:no, :yes]
asia_cpts = Dict(
    :A => DiscreteCPT(:A, Symbol[], yn, Vector{Symbol}[], [0.99, 0.01], zeros(2), nothing, zeros(2)),
    :S => DiscreteCPT(:S, Symbol[], yn, Vector{Symbol}[], [0.50, 0.50], zeros(2), nothing, zeros(2)),
    :T => DiscreteCPT(:T, [:A], yn, [yn], [0.99 0.01; 0.95 0.05], zeros(2, 2), nothing, zeros(2, 2)),
    :L => DiscreteCPT(:L, [:S], yn, [yn], [0.99 0.01; 0.90 0.10], zeros(2, 2), nothing, zeros(2, 2)),
    :B => DiscreteCPT(:B, [:S], yn, [yn], [0.70 0.30; 0.40 0.60], zeros(2, 2), nothing, zeros(2, 2)),
    :E => DiscreteCPT(:E, [:T, :L], yn, [yn, yn],
                      reshape([1.0, 0.0, 0.0, 0.0,
                               0.0, 1.0, 1.0, 1.0], 2, 2, 2),
                      zeros(2, 2, 2), nothing, zeros(2, 2, 2)),
    :X => DiscreteCPT(:X, [:E], yn, [yn], [0.95 0.05; 0.02 0.98], zeros(2, 2), nothing, zeros(2, 2)),
    :D => DiscreteCPT(:D, [:B, :E], yn, [yn, yn],
                      reshape([0.90, 0.20, 0.30, 0.10,
                               0.10, 0.80, 0.70, 0.90], 2, 2, 2),
                      zeros(2, 2, 2), nothing, zeros(2, 2, 2)),
)
asia_true_fit = DiscreteBNFit(asia_dag, asia_cpts, :mle, 0.0, 0, 0.0, Float64[],
                              Float64[], true, Dict{Symbol,Any}())

rng = Xoshiro(1988)
asia_ds = sample_bn(asia_true_fit, 2500; rng=rng)

asia_cp = cpdag(asia_dag)
println("True Asia v-structures: ", v_structures(asia_dag))
println("Compelled edges in CPDAG: ", directed_edges(asia_cp))
println("Reversible edges in CPDAG: ", undirected_edges(asia_cp))
println("Markov blanket of :E: ", markov_blanket(asia_dag, :E))
```

    True Asia v-structures: [(:T, :E, :L), (:B, :D, :E)]
    Compelled edges in CPDAG: [:T => :E, :L => :E, :B => :D, :E => :X, :E => :D]
    Reversible edges in CPDAG: [:A => :T, :S => :L, :S => :B]
    Markov blanket of :E: [:T, :L, :B, :X, :D]

Notice how Chickering’s (1995) `cpdag` algorithm immediately identifies
the two unshielded colliders (`T -> E <- L` and `B -> D <- E`) and
propagates orientation to `E -> X`, while leaving `A - T`, `S - L`, and
`S - B` reversible within the Markov equivalence class.

### Comparing scoring criteria and structure learners on Asia

We evaluate six combinations of scoring criteria (`:bic`, `:bdeu` with
`iss = 1` and `iss = 10`, `:k2`) and structure-learning algorithms
(`learn_hc`, `learn_tabu`, `learn_ges`, `learn_pc`), measuring CPDAG
Structural Hamming Distance (SHD; Tsamardinos et al. 2006) and
undirected skeleton F1 against the ground-truth Asia DAG.

``` julia
learners = [
    ("HC (BIC)",         learn_hc(asia_ds; score=:bic)),
    ("HC (BDeu, iss=1)", learn_hc(asia_ds; score=:bdeu, iss=1.0)),
    ("HC (BDeu, iss=10)",learn_hc(asia_ds; score=:bdeu, iss=10.0)),
    ("HC (K2)",          learn_hc(asia_ds; score=:k2)),
    ("Tabu (BIC)",       learn_tabu(asia_ds; score=:bic, tabu_length=12)),
    ("GES (BIC)",        learn_ges(asia_ds; score=:bic)),
    ("PC-stable (G2)",   learn_pc(asia_ds; test=:g2, alpha=0.01)),
]

rows_asia = map(learners) do (lbl, res)
    shd_cp = structural_hamming_distance(res, asia_dag; cpdag=true)
    f1s = dag_f1_score(res, asia_dag; skeleton=true)
    bic_val = bn_score(res, asia_ds; score=:bic)
    bde_val = bn_score(res, asia_ds; score=:bdeu, iss=1.0)
    [lbl, n_edges(res.dag), shd_cp, f1s.f1, bic_val, bde_val, res.n_evals]
end
md_table(["Method", "Edges", "CPDAG SHD", "Skel F1", "BIC", "BDeu(1)", "Evals"],
         rows_asia; digits=2)
```

| Method            | Edges | CPDAG SHD | Skel F1 |      BIC |  BDeu(1) | Evals |
|:------------------|------:|----------:|--------:|---------:|---------:|------:|
| HC (BIC)          |     9 |         8 |    0.71 | -5593.73 | -5580.77 |   119 |
| HC (BDeu, iss=1)  |     9 |         4 |    0.94 | -5585.95 | -5570.12 |   110 |
| HC (BDeu, iss=10) |    12 |         4 |     0.8 | -5625.89 | -5575.04 |   132 |
| HC (K2)           |     9 |         4 |    0.94 | -5591.17 | -5577.12 |   110 |
| Tabu (BIC)        |     9 |         8 |    0.71 | -5593.73 | -5580.77 |   133 |
| GES (BIC)         |     7 |         1 |    0.93 | -5582.59 |  -5571.2 |   126 |
| PC-stable (G2)    |     5 |         6 |    0.77 | -6062.07 | -6052.14 |   123 |

Notice how **Greedy Equivalence Search (`learn_ges`)** achieves both the
highest BIC score (`-5582.59`) and the lowest CPDAG SHD (`1`, missing
only the very rare `A -> T` link where `P(A = yes) = 0.01`), escaping
the local optimum where single-start greedy Hill-Climbing and Tabu stall
at `SHD = 8`. Under BDeu (`iss = 1`) and K2, Hill-Climbing reaches the
highest undirected skeleton F1 (`0.94`), while `PC-stable` remains
conservative on weak marginals at `alpha = 0.01`.

## Part 2: Estuarine eutrophication network (Borsuk et al. 2004; Marcot et al. 2006)

We now construct a 7-node discrete ecological monitoring network
modelled after **Borsuk, Stow & Reckhow (2004)**’s Neuse River estuary
eutrophication Bayesian network:

- `Rainfall` (`dry`, `wet`) and `LandUse` (`forest`, `agri`) drive
  `NutrientLoad` (`low`, `moderate`, `high`) — forming a causal collider
  `Rainfall -> NutrientLoad <- LandUse`.
- `Temperature` (`cool`, `warm`) and `NutrientLoad` drive `AlgalBloom`
  (`absent`, `bloom`).
- `AlgalBloom` and `Temperature` jointly drive bottom-water `Hypoxia`
  (`oxic`, `hypoxic`).
- `Hypoxia` governs `FishHealth` (`healthy`, `stressed`).

``` julia
eco_dag = BNGraph(
    [:Rainfall, :LandUse, :Temperature, :NutrientLoad, :AlgalBloom, :Hypoxia, :FishHealth],
    [:Rainfall => :NutrientLoad,
     :LandUse => :NutrientLoad,
     :NutrientLoad => :AlgalBloom,
     :Temperature => :AlgalBloom,
     :AlgalBloom => :Hypoxia,
     :Temperature => :Hypoxia,
     :Hypoxia => :FishHealth],
)

eco_cpts = Dict(
    :Rainfall => DiscreteCPT(:Rainfall, Symbol[], [:dry, :wet], Vector{Symbol}[],
                             [0.55, 0.45], zeros(2), nothing, zeros(2)),
    :LandUse => DiscreteCPT(:LandUse, Symbol[], [:forest, :agri], Vector{Symbol}[],
                            [0.45, 0.55], zeros(2), nothing, zeros(2)),
    :Temperature => DiscreteCPT(:Temperature, Symbol[], [:cool, :warm], Vector{Symbol}[],
                                [0.50, 0.50], zeros(2), nothing, zeros(2)),
    # Parents: (Rainfall, LandUse) -> NutrientLoad (low, moderate, high)
    :NutrientLoad => DiscreteCPT(
        :NutrientLoad, [:Rainfall, :LandUse], [:low, :moderate, :high],
        [[:dry, :wet], [:forest, :agri]],
        reshape([0.78, 0.40, 0.25, 0.06,
                 0.18, 0.42, 0.45, 0.24,
                 0.04, 0.18, 0.30, 0.70], 2, 2, 3),
        zeros(2, 2, 3), nothing, zeros(2, 2, 3)),
    # Parents: (Temperature, NutrientLoad) -> AlgalBloom (absent, bloom)
    :AlgalBloom => DiscreteCPT(
        :AlgalBloom, [:Temperature, :NutrientLoad], [:absent, :bloom],
        [[:cool, :warm], [:low, :moderate, :high]],
        reshape([0.94, 0.82, 0.70, 0.42, 0.35, 0.10,
                 0.06, 0.18, 0.30, 0.58, 0.65, 0.90], 2, 3, 2),
        zeros(2, 3, 2), nothing, zeros(2, 3, 2)),
    # Parents: (Temperature, AlgalBloom) -> Hypoxia (oxic, hypoxic)
    :Hypoxia => DiscreteCPT(
        :Hypoxia, [:Temperature, :AlgalBloom], [:oxic, :hypoxic],
        [[:cool, :warm], [:absent, :bloom]],
        reshape([0.95, 0.80, 0.45, 0.12,
                 0.05, 0.20, 0.55, 0.88], 2, 2, 2),
        zeros(2, 2, 2), nothing, zeros(2, 2, 2)),
    # Parent: Hypoxia -> FishHealth (healthy, stressed)
    :FishHealth => DiscreteCPT(
        :FishHealth, [:Hypoxia], [:healthy, :stressed], [[:oxic, :hypoxic]],
        [0.90 0.10; 0.18 0.82], zeros(2, 2), nothing, zeros(2, 2)),
)
eco_truth = DiscreteBNFit(eco_dag, eco_cpts, :mle, 0.0, 0, 0.0, Float64[], Float64[],
                          true, Dict{Symbol,Any}())

eco_ds = sample_bn(eco_truth, 1200; rng=Xoshiro(2004))

# Domain-informed temporal blacklist: downstream ecological states cannot cause climate/land-use
bl_eco = [:FishHealth => :Rainfall, :FishHealth => :LandUse, :FishHealth => :Temperature,
          :Hypoxia => :Rainfall, :Hypoxia => :LandUse, :Hypoxia => :Temperature,
          :AlgalBloom => :Rainfall, :AlgalBloom => :LandUse, :AlgalBloom => :Temperature,
          :NutrientLoad => :Rainfall, :NutrientLoad => :LandUse]

eco_hc = learn_hc(eco_ds; score=:bic, blacklist=bl_eco)
eco_tabu = learn_tabu(eco_ds; score=:bic, blacklist=bl_eco, tabu_length=12)
eco_ges = learn_ges(eco_ds; score=:bic, blacklist=bl_eco)
eco_pc = learn_pc(eco_ds; test=:g2, alpha=0.01, blacklist=bl_eco)

eco_rows = [
    ("HC (BIC)",       eco_hc),
    ("Tabu (BIC)",     eco_tabu),
    ("GES (BIC)",      eco_ges),
    ("PC-stable (G2)", eco_pc),
]
tbl_eco = map(eco_rows) do (lbl, res)
    shd_c = structural_hamming_distance(res, eco_dag; cpdag=true)
    shd_d = structural_hamming_distance(res, eco_dag; cpdag=false)
    f1d = dag_f1_score(res, eco_dag; skeleton=false)
    f1s = dag_f1_score(res, eco_dag; skeleton=true)
    [lbl, n_edges(res.dag), shd_c, shd_d, f1s.f1, f1d.f1]
end
md_table(["Algorithm", "Edges", "CPDAG SHD", "DAG SHD", "Skel F1", "Dir F1"],
         tbl_eco; digits=3)
```

| Algorithm      | Edges | CPDAG SHD | DAG SHD | Skel F1 | Dir F1 |
|:---------------|------:|----------:|--------:|--------:|-------:|
| HC (BIC)       |     7 |         3 |       3 |   0.857 |  0.714 |
| Tabu (BIC)     |     7 |         3 |       3 |   0.857 |  0.714 |
| GES (BIC)      |     7 |         0 |       0 |     1.0 |    1.0 |
| PC-stable (G2) |     6 |         1 |       1 |   0.923 |  0.923 |

### Bootstrap structural stability (Scutari & Nagarajan 2013)

Nonparametric row bootstrapping across $B = 60$ replicates quantifies
both arc presence probability (`strength`) and conditional arc
orientation confidence (`direction`), guarding against overfitting weak
associations in ecological survey datasets.

``` julia
boot_eco = bootstrap_structure(eco_ds; n_boot=60, method=:ges, score=:bic,
                               blacklist=bl_eco, rng=Xoshiro(2013))
consensus_dag = averaged_network(boot_eco; threshold=0.65)
println("Consensus DAG SHD vs truth: ",
        structural_hamming_distance(consensus_dag, eco_dag; cpdag=true))

# Top candidate arcs (one row per undirected pair, keeping the dominant direction)
seen = Set{Tuple{Symbol,Symbol}}()
top_arcs = []
for row in boot_eco.arcs
    key = row.from < row.to ? (row.from, row.to) : (row.to, row.from)
    key in seen && continue
    push!(seen, key)
    push!(top_arcs, row)
    length(top_arcs) == 10 && break
end

arc_labels = [string(r.from, " -> ", r.to) for r in top_arcs]
M_boot = hcat([r.strength for r in top_arcs], [r.direction for r in top_arcs])
plt_boot = grouped_bars(arc_labels, ["Arc strength P(edge)", "Direction P(u->v | edge)"],
                        M_boot;
                        ylabel="Bootstrap probability",
                        title="Estuarine BN bootstrap structural stability (GES, B = 60)",
                        xrotation=32, ylims=(0, 1.08), size=(700, 420))
hline!(plt_boot, [0.65]; linestyle=:dash, color=:crimson, label="Consensus threshold (0.65)")
png_figure(plt_boot)
```

    Consensus DAG SHD vs truth: 1

![](01_ecology_asia_and_river_water_quality_bn_files/figure-commonmark/cell-5-output-2.png)

Every true ecological arc achieves high bootstrap strength above the
`0.65` consensus threshold, while spurious associations remain weak,
recovering the estuarine eutrophication network structure cleanly.

## Part 3: Live ecosystem export to `BayesianNetworks.jl`, `FiniteKernels.jl`, and `ResilienceCore.jl`

Finally, we fit Dirichlet-conjugate posterior CPTs (`iss = 2.0`) on the
exact GES-learned DAG (`eco_ges`, `SHD = 0`), lift the learned model
directly into:

1.  **`BayesianNetworks.BayesModel`** via `to_bayes_model` to evaluate
    counterfactual catchment management interventions
    (`do(LandUse = forest)` versus passive observation),
2.  **`FiniteKernels.FiniteKernel{Rational{Int}}`** via
    `bn_to_finite_kernels(...; exact=true)` for exact rational
    stochastic kernel computations, and
3.  **`ResilienceCore.ModelLedger`** via `derivation_ledger` to record
    structure-learning and parameterisation provenance.

``` julia
eco_fit = fit_bn_bayes(eco_ges, eco_ds; iss=2.0)

# 1. Lift into BayesianNetworks.jl and compare passive observation vs Pearl do-intervention
bm = to_bayes_model(eco_fit; extras=Dict(:basin => :neuse_estuary))
p_base = vec(BayesianNetworks.marginal(bm, :FishHealth).table)
p_obs_agri = vec(BayesianNetworks.marginal(BayesianNetworks.observe(bm, :LandUse => :agri),
                                           :FishHealth).table)
p_do_forest = vec(BayesianNetworks.marginal(BayesianNetworks.do_intervention(bm, :LandUse => :forest),
                                            :FishHealth).table)
p_do_wet_forest = vec(BayesianNetworks.marginal(
    BayesianNetworks.do_intervention(BayesianNetworks.observe(bm, :Rainfall => :wet),
                                     :LandUse => :forest),
    :FishHealth).table)

# Verify exact parity between BayesianNetworks.jl and BayesianNetworkLearning.jl
p_bnl = bn_marginal(eco_fit, :FishHealth)
println("Max |P_BayesianNetworks - P_BNL| = ", maximum(abs.(p_base .- p_bnl)))

# 2. Convert into exact rational FiniteKernels stochastic kernels
exact_kernels = bn_to_finite_kernels(eco_fit; exact=true)
k_fish = exact_kernels[:FishHealth]
println("Exact rational FishHealth kernel eltype: ", eltype(k_fish),
        ", stochastic=", is_stochastic(k_fish; atol=0))

# 3. Record full structure + parameterisation provenance in ResilienceCore
ledger = derivation_ledger(eco_fit; name=:estuary_eutrophication_bn)
println("ResilienceCore ledger events: ", length(ledger.events),
        " (", join([string(e.kind) for e in ledger.events], " -> "), ")")

md_table(["Scenario", "P(FishHealth = healthy)", "P(FishHealth = stressed)"],
         [["Baseline marginal", p_base[1], p_base[2]],
          ["Observed agricultural catchment", p_obs_agri[1], p_obs_agri[2]],
          ["Intervention: do(LandUse = forest)", p_do_forest[1], p_do_forest[2]],
          ["Wet year + do(LandUse = forest)", p_do_wet_forest[1], p_do_wet_forest[2]]];
         digits=3)
```

    Max |P_BayesianNetworks - P_BNL| = 1.1102230246251565e-16
    Exact rational FishHealth kernel eltype: Rational{Int64}, stochastic=true
    ResilienceCore ledger events: 2 (derive -> parameterize)

| Scenario | P(FishHealth = healthy) | P(FishHealth = stressed) |
|:---|---:|---:|
| Baseline marginal | 0.614 | 0.386 |
| Observed agricultural catchment | 0.557 | 0.443 |
| Intervention: do(LandUse = forest) | 0.68 | 0.32 |
| Wet year + do(LandUse = forest) | 0.644 | 0.356 |

Converting agricultural catchments to forested riparian buffers
(`do(LandUse = forest)`) reduces the probability of stressed fish
populations substantially even during wet years, and the entire learned
model—together with its exact rational kernels and provenance
ledger—flows seamlessly into the downstream `ecorecipes`
Bayesian-network stack.
