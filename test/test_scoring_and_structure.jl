@testset "Decomposable scoring, CI tests, and structure learning" begin
    # Simulate a clean 4-node ecological BN: Rain -> Runoff, Fertilizer -> Runoff, Runoff -> Algae
    rng = Xoshiro(2026)
    dag_true = BNGraph([:Rain, :Fert, :Runoff, :Algae],
                       [:Rain => :Runoff, :Fert => :Runoff, :Runoff => :Algae])
    cpts = Dict(:Rain => DiscreteCPT(:Rain, Symbol[], [:low, :high], Vector{Symbol}[],
                                     [0.6, 0.4], zeros(2), nothing, zeros(2)),
                :Fert => DiscreteCPT(:Fert, Symbol[], [:low, :high], Vector{Symbol}[],
                                     [0.5, 0.5], zeros(2), nothing, zeros(2)),
                :Runoff => DiscreteCPT(:Runoff, [:Rain, :Fert], [:low, :high],
                                       [[:low, :high], [:low, :high]],
                                       reshape([0.92, 0.35, 0.40, 0.08,
                                                0.08, 0.65, 0.60, 0.92], 2, 2, 2),
                                       zeros(2, 2, 2), nothing, zeros(2, 2, 2)),
                :Algae => DiscreteCPT(:Algae, [:Runoff], [:clear, :bloom],
                                      [[:low, :high]],
                                      [0.88 0.12; 0.15 0.85],
                                      zeros(2, 2), nothing, zeros(2, 2)))
    true_fit = DiscreteBNFit(dag_true, cpts, :mle, 0.0, 0, 0.0, Float64[], Float64[], true,
                             Dict{Symbol,Any}())
    ds = sample_bn(true_fit, 1500; rng=rng)

    # All discrete scores finite and decomposable
    for sc in (:loglik, :aic, :bic, :bdeu, :k2)
        tot = bn_score(dag_true, ds; score=sc, iss=1.0)
        parts = sum(local_score(nm, parents(dag_true, nm), ds; score=sc, iss=1.0)
                    for nm in dag_true.names)
        @test isapprox(tot, parts; atol=1e-12)
    end

    # Conditional independence tests detect collider Rain -> Runoff <- Fert and chain Runoff -> Algae
    ci_rf = ci_test(ds, :Rain, :Fert; test=:g2)
    ci_rf_given_run = ci_test(ds, :Rain, :Fert, [:Runoff]; test=:g2)
    ci_ra_given_run = ci_test(ds, :Rain, :Algae, [:Runoff]; test=:x2)
    @test ci_rf.independent
    @test !ci_rf_given_run.independent
    @test ci_ra_given_run.independent

    # HC, Tabu, GES, and PC-stable all recover exact true CPDAG on N=1500
    res_hc = learn_hc(ds; score=:bic)
    res_tabu = learn_tabu(ds; score=:bic, tabu_length=10)
    res_ges = learn_ges(ds; score=:bic)
    res_pc = learn_pc(ds; test=:g2, alpha=0.01)

    @test structural_hamming_distance(res_hc, dag_true) == 0
    @test structural_hamming_distance(res_tabu, dag_true) == 0
    @test structural_hamming_distance(res_ges, dag_true) == 0
    @test structural_hamming_distance(res_pc, dag_true) == 0
    @test res_hc.dag == dag_true # unique CPDAG because collider + Meek R1 orients Runoff -> Algae

    # Blacklist, whitelist, max_parents, and restarts respected
    res_bl = learn_hc(ds; score=:bic, blacklist=[:Runoff => :Algae, :Algae => :Runoff],
                      whitelist=[:Rain => :Fert], max_parents=1, restarts=2,
                      rng=Xoshiro(7))
    @test !has_edge(res_bl.dag, :Runoff, :Algae)
    @test !has_edge(res_bl.dag, :Algae, :Runoff)
    @test has_edge(res_bl.dag, :Rain, :Fert)
    @test all(length(parents(res_bl.dag, nm)) <= 1 for nm in res_bl.dag.names)

    # Bootstrap arc strength & consensus averaged network
    boot = bootstrap_structure(ds; n_boot=30, method=:hc, score=:bic, rng=Xoshiro(99))
    @test Tables.istable(ArcStrengthResult)
    @test length(Tables.rows(boot)) == length(boot.arcs)
    avg = averaged_network(boot; threshold=0.7)
    @test structural_hamming_distance(avg, dag_true) == 0

    # Continuous Gaussian structure learning (HC, Tabu, GES, PC with Fisher-z)
    rng_g = Xoshiro(2026)
    n_g = 800
    xA = randn(rng_g, n_g)
    xB = 0.8 .* xA .+ 0.5 .* randn(rng_g, n_g)
    xC = -0.7 .* xB .+ 0.5 .* randn(rng_g, n_g)
    xD = 0.9 .* xA .+ 0.9 .* xC .+ 0.4 .* randn(rng_g, n_g)
    gds = ContinuousDataset((; A=xA, B=xB, C=xC, D=xD))
    g_true = BNGraph([:A, :B, :C, :D], [:A => :B, :B => :C, :A => :D, :C => :D])

    rg_hc = learn_hc(gds; score=:bic_g, restarts=3, rng=Xoshiro(2026))
    rg_tabu = learn_tabu(gds; score=:bic_g)
    rg_ges = learn_ges(gds; score=:bge)
    rg_pc = learn_pc(gds; test=:fisher_z, alpha=0.01)
    @test structural_hamming_distance(rg_hc, g_true) == 0
    @test structural_hamming_distance(rg_tabu, g_true) == 0
    @test structural_hamming_distance(rg_ges, g_true) == 0
    @test structural_hamming_distance(rg_pc, g_true) == 0
end
