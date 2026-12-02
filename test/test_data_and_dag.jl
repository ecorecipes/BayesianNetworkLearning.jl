@testset "Data representations and discretisation" begin
    tbl = (;
        Rain = [:dry, :wet, :wet, missing, :dry],
        Runoff = [:low, :high, :high, :low, :low],
    )
    ds = DiscreteDataset(tbl; states = Dict(:Rain => [:dry, :wet], :Runoff => [:low, :high]))
    @test n_observations(ds) == 5
    @test n_variables(ds) == 2
    @test variable_names(ds) == [:Rain, :Runoff]
    @test variable_states(ds, :Rain) == [:dry, :wet]
    @test !is_complete(ds)
    cc = complete_cases(ds)
    @test is_complete(cc)
    @test n_observations(cc) == 4
    @test Tables.istable(DiscreteDataset)
    @test length(Tables.columns(ds).Rain) == 5

    # ContinuousDataset and HybridDataset
    rng = Xoshiro(42)
    x1 = randn(rng, 120)
    x2 = 2.0 .* x1 .+ 0.5 .* randn(rng, 120)
    cds = ContinuousDataset((; X1 = x1, X2 = x2))
    @test n_observations(cds) == 120
    @test is_complete(cds)
    @test Tables.istable(ContinuousDataset)

    # Discretisation methods: equal_width, equal_frequency, hartemink, mdl
    d_ew = discretize_data(cds; method = :equal_width, n_bins = 3)
    @test d_ew.method === :equal_width
    @test length(variable_states(d_ew.dataset, :X1)) == 3
    @test length(d_ew.breaks[:X1]) == 4

    d_ef = discretize_data(cds; method = :equal_frequency, n_bins = 4)
    @test length(variable_states(d_ef.dataset, :X2)) == 4

    d_hm = discretize_data(cds; method = :hartemink, n_bins = 3, init_bins = 9)
    @test d_hm.method === :hartemink
    @test length(variable_states(d_hm.dataset, :X1)) == 3
    @test length(variable_states(d_hm.dataset, :X2)) == 3

    # Apply precomputed breaks to new data
    d_fixed = discretize_data(cds; breaks = d_ef.breaks)
    @test d_fixed.dataset == d_ef.dataset
    @test d_fixed.method === :fixed_breaks

    # Supervised Fayyad-Irani MDL on clearly separated classes
    x_sep = vcat(randn(rng, 40) .- 3.0, randn(rng, 40) .+ 3.0)
    y_sep = vcat(fill(:poor, 40), fill(:good, 40))
    hds = HybridDataset((; Habitat = y_sep, Nutrient = x_sep))
    @test n_observations(hds) == 80
    @test variable_states(hds, :Habitat) == [:good, :poor]
    @test Tables.istable(HybridDataset)
    d_mdl = discretize_data(hds; method = :mdl, target = :Habitat)
    @test length(d_mdl.breaks[:Nutrient]) >= 3
    @test -2.0 < d_mdl.breaks[:Nutrient][2] < 2.0
    @test variable_states(d_mdl.dataset, :Habitat) == [:good, :poor]
end

@testset "DAG, Markov equivalence, CPDAG, d-separation and SHD" begin
    # Classic Asia DAG
    asia = BNGraph(
        [:A, :S, :T, :L, :B, :E, :X, :D],
        [
            :A => :T, :S => :L, :S => :B, :T => :E, :L => :E,
            :E => :X, :B => :D, :E => :D,
        ]
    )
    @test is_acyclic(asia)
    @test n_nodes(asia) == 8
    @test n_edges(asia) == 8
    @test parents(asia, :E) == [:T, :L]
    @test children(asia, :S) == [:L, :B]
    @test Set(ancestors(asia, :X)) == Set([:A, :S, :T, :L, :E])
    @test Set(descendants(asia, :S)) == Set([:L, :B, :E, :X, :D])
    @test Set(markov_blanket(asia, :E)) == Set([:T, :L, :X, :D, :B])
    @test Set(v_structures(asia)) == Set([(:T, :E, :L), (:B, :D, :E)])

    # Topological order respects all edges
    ord = topological_order(asia)
    pos = Dict(nm => i for (i, nm) in enumerate(ord))
    for (u, v) in edges_list(asia)
        @test pos[u] < pos[v]
    end

    # d-separation tests (collider vs non-collider)
    @test d_separated(asia, :A, :S)
    @test d_separated(asia, :T, :L)
    @test !d_separated(asia, :T, :L, [:E])   # conditioning on collider opens path
    @test !d_separated(asia, :T, :L, [:X])   # conditioning on descendant of collider opens path
    @test d_separated(asia, :A, :X, [:E])
    @test d_separated(asia, :S, :D, [:B, :E])
    @test !d_separated(asia, :S, :D, [:B])

    # Moral graph has married co-parents (T-L and B-E)
    mg = moral_graph(asia)
    @test Graphs.has_edge(mg, 3, 4) # T-L
    @test Graphs.has_edge(mg, 5, 6) # B-E

    # Cycle detection
    @test_throws StructureLearningError BNGraph(
        [:A, :B, :C],
        [:A => :B, :B => :C, :C => :A]
    )
    @test_throws StructureLearningError BNGraph([:A, :B], [:A => :A])

    # CPDAG & Markov equivalence
    g1 = BNGraph([:A, :B, :C], [:A => :B, :B => :C])
    g2 = BNGraph([:A, :B, :C], [:C => :B, :B => :A])
    g3 = BNGraph([:A, :B, :C], [:B => :A, :B => :C])
    gv = BNGraph([:A, :B, :C], [:A => :B, :C => :B])
    @test markov_equivalent(g1, g2)
    @test markov_equivalent(g1, g3)
    @test !markov_equivalent(g1, gv)
    @test structural_hamming_distance(g1, g2; cpdag = true) == 0
    @test structural_hamming_distance(g1, g2; cpdag = false) == 2
    @test structural_hamming_distance(g1, gv; cpdag = true) == 2
    @test isempty(directed_edges(cpdag(g1)))
    @test length(undirected_edges(cpdag(g1))) == 2
    @test Set(directed_edges(cpdag(gv))) == Set([:A => :B, :C => :B])

    # Dor-Tarsi extension round-trips CPDAG exactly
    cp_asia = cpdag(asia)
    ext_asia = cpdag_to_dag(cp_asia)
    @test cpdag(ext_asia) == cp_asia

    # F1 score
    f1_same = dag_f1_score(asia, asia)
    @test f1_same.f1 == 1.0 && f1_same.precision == 1.0 && f1_same.recall == 1.0
    f1_skel = dag_f1_score(g1, g2; skeleton = true)
    @test f1_skel.f1 == 1.0
end
