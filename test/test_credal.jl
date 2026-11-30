@testset "Credal Bayesian networks and Imprecise Dirichlet Model" begin
    # Small-sample 3-node ecological network: Habitat -> Prey -> Persistence
    rows = vcat(fill((:good, :high, :persist), 7),
                fill((:good, :high, :decline), 1),
                fill((:good, :low, :persist), 2),
                fill((:good, :low, :decline), 2),
                fill((:poor, :high, :persist), 2),
                fill((:poor, :high, :decline), 1),
                fill((:poor, :low, :persist), 1),
                fill((:poor, :low, :decline), 4))
    ds = DiscreteDataset((; Habitat=[r[1] for r in rows],
                          Prey=[r[2] for r in rows],
                          Persist=[r[3] for r in rows]);
                         states=Dict(:Habitat => [:poor, :good],
                                     :Prey => [:low, :high],
                                     :Persist => [:decline, :persist]))
    dag = BNGraph([:Habitat, :Prey, :Persist],
                  [:Habitat => :Prey, :Prey => :Persist])

    cbn1 = fit_credal_bn(dag, ds; s=1.0)
    cbn2 = fit_credal_bn(dag, ds; s=2.0)

    # Exact IDM root bounds: Habitat counts = [8 poor, 12 good], N = 20
    cpt_h = cbn1.cpts[:Habitat]
    @test isapprox(cpt_h.lower, [8 / 21, 12 / 21]; atol=1e-14)
    @test isapprox(cpt_h.upper, [9 / 21, 13 / 21]; atol=1e-14)

    # Exact rational vertices
    v_exact = credal_extreme_points(cbn1, :Habitat; exact=true)
    @test v_exact == [[9 // 21, 12 // 21], [8 // 21, 13 // 21]]

    # General 3-state interval polytope extreme-point enumeration (de Campos-Huete-Moral)
    verts_3 = credal_extreme_points([0.1, 0.2, 0.3], [0.5, 0.6, 0.7])
    @test length(verts_3) >= 3
    for p in verts_3
        @test isapprox(sum(p), 1.0; atol=1e-12)
        @test all(0.1 - 1e-12 .<= p[1] .<= 0.5 + 1e-12)
        @test all(0.2 - 1e-12 .<= p[2] .<= 0.6 + 1e-12)
        @test all(0.3 - 1e-12 .<= p[3] .<= 0.7 + 1e-12)
    end
    # Exact minima/maxima across vertices equal reachable bounds
    @test isapprox(minimum(p[1] for p in verts_3), 0.1; atol=1e-12)
    @test isapprox(maximum(p[1] for p in verts_3), 0.5; atol=1e-12)
    @test isapprox(maximum(p[3] for p in verts_3), 0.7; atol=1e-12)

    # Infeasible interval throws ParameterLearningError
    @test_throws ParameterLearningError credal_extreme_points([0.6, 0.6], [0.9, 0.9])
    @test_throws ParameterLearningError credal_extreme_points([0.1, 0.1], [0.4, 0.4])

    # Exact strong-extension marginal and conditional bounds
    mb1 = credal_marginal_bounds(cbn1, :Persist)
    mb2 = credal_marginal_bounds(cbn2, :Persist)
    @test mb1.exact && mb2.exact
    @test all(mb2.lower .<= mb1.lower .+ 1e-12)
    @test all(mb2.upper .>= mb1.upper .- 1e-12)
    # MLE marginal must sit strictly inside credal bounds
    mle_m = bn_marginal(fit_bn_mle(dag, ds), :Persist)
    @test all(mb1.lower .- 1e-12 .<= mle_m .<= mb1.upper .+ 1e-12)

    # Conditional credal posterior given evidence
    cb_ev = credal_marginal_bounds(cbn1, :Persist; evidence=Dict(:Habitat => :good))
    @test cb_ev.exact
    @test cb_ev.lower[2] > mb1.lower[2] # good habitat lifts persistence lower bound

    # Heuristic multi-start fallback when max_combinations is deliberately small
    mb_heur = credal_marginal_bounds(cbn1, :Persist; max_combinations=4, n_restarts=12,
                                     rng=Xoshiro(7))
    @test !mb_heur.exact
    @test all(mb_heur.lower .>= mb1.lower .- 1e-10)
    @test all(mb_heur.upper .<= mb1.upper .+ 1e-10)
end
