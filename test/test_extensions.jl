@testset "Weak-dependency extensions (BayesianNetworks, FiniteKernels, DecisionAnalysis, ResilienceCore)" begin
    rng = Xoshiro(314)
    dag = BNGraph([:Climate, :Runoff, :Algae], [:Climate => :Runoff, :Runoff => :Algae])
    c_vec = rand(rng, [:dry, :wet], 400)
    r_vec = [
        c === :dry ? (rand(rng) < 0.8 ? :low : :high) :
            (rand(rng) < 0.2 ? :low : :high) for c in c_vec
    ]
    a_vec = [
        r === :low ? (rand(rng) < 0.85 ? :clear : :bloom) :
            (rand(rng) < 0.15 ? :clear : :bloom) for r in r_vec
    ]
    ds = DiscreteDataset(
        (; Climate = c_vec, Runoff = r_vec, Algae = a_vec);
        states = Dict(
            :Climate => [:dry, :wet],
            :Runoff => [:low, :high],
            :Algae => [:clear, :bloom]
        )
    )
    res = learn_hc(ds; score = :bic)
    fit_b = fit_bn_bayes(res, ds; iss = 1.0)
    fit_m = fit_bn_mle(dag, ds)

    # 1. BayesianNetworks extension
    @testset "BayesianNetworks extension" begin
        bm = to_bayes_model(fit_b; extras = Dict(:site => :estuary))
        @test bm isa BayesianNetworks.BayesModel
        @test BayesianNetworks.has_semantics(bm)
        @test bm.extras[:site] === :estuary
        # Exact marginal agreement between BayesianNetworks.jl and BayesianNetworkLearning.jl
        bn_m = BayesianNetworks.marginal(bm, :Algae)
        our_m = bn_marginal(fit_b, :Algae)
        @test isapprox(vec(bn_m.table), our_m; atol = 1.0e-12)
        # Conditional posterior parity under observation
        bm_obs = BayesianNetworks.observe(bm, :Climate => :wet)
        bn_post = BayesianNetworks.marginal(bm_obs, :Algae)
        our_post = bn_marginal(fit_b, :Algae; evidence = Dict(:Climate => :wet))
        @test isapprox(vec(bn_post.table), our_post; atol = 1.0e-12)

        # Round-trip from_bayes_model
        rt = from_bayes_model(bm)
        @test rt isa DiscreteBNFit
        @test rt.dag == fit_b.dag
        for nm in fit_b.dag.names
            @test isapprox(rt.cpts[nm].probs, fit_b.cpts[nm].probs; atol = 1.0e-12)
        end
    end

    # 2. FiniteKernels extension
    @testset "FiniteKernels extension" begin
        k_run = cpt_to_finite_kernel(fit_m.cpts[:Runoff])
        @test k_run isa FiniteKernels.FiniteKernel{Float64}
        @test FiniteKernels.is_stochastic(k_run)
        @test isapprox(FiniteKernels.cpt(k_run), fit_m.cpts[:Runoff].probs; atol = 1.0e-14)

        # Exact rational lifting from integer counts
        k_exact = cpt_to_finite_kernel(fit_m.cpts[:Runoff]; exact = true)
        @test k_exact isa FiniteKernels.FiniteKernel{Rational{Int}}
        @test FiniteKernels.is_stochastic(k_exact; atol = 0)
        @test isapprox(
            Float64.(FiniteKernels.cpt(k_exact)), fit_m.cpts[:Runoff].probs;
            atol = 1.0e-14
        )

        k_all = bn_to_finite_kernels(fit_b; exact = true)
        @test length(k_all) == 3
        @test all(k -> k isa FiniteKernels.FiniteKernel{Rational{Int}}, values(k_all))
    end

    # 3. DecisionAnalysis extension
    @testset "DecisionAnalysis extension" begin
        cbn = fit_credal_bn(dag, ds; s = 2.0)
        cs_cond = to_credal_set(cbn, :Algae, (:high,); exact = true)
        @test cs_cond isa DecisionAnalysis.CredalSet{Rational{Int}}
        @test DecisionAnalysis.state_labels(cs_cond) == [:clear, :bloom]
        @test length(DecisionAnalysis.extreme_points(cs_cond)) == 2

        cs_marg = credal_marginal_set(cbn, :Algae; evidence = Dict(:Climate => :wet))
        @test cs_marg isa DecisionAnalysis.CredalSet
        payoffs = DecisionAnalysis.PayoffTable(
            [:monitor_only, :buffer_strip],
            [:clear, :bloom],
            [100.0 10.0; 65.0 55.0]
        )
        prob = DecisionAnalysis.DecisionProblem(payoffs, cs_marg)
        r_gm = DecisionAnalysis.decide(prob, DecisionAnalysis.GammaMaximin())
        r_sa = DecisionAnalysis.decide(
            prob,
            DecisionAnalysis.DecisionRule(DecisionAnalysis.SmoothAmbiguity(0.05))
        )
        r_ea = DecisionAnalysis.decide(prob, DecisionAnalysis.EAdmissible())
        @test !isempty(r_gm.chosen)
        @test !isempty(r_sa.chosen)
        @test !isempty(r_ea.chosen)
    end

    # 4. ResilienceCore extension
    @testset "ResilienceCore extension" begin
        # Provenance ledgers for structure learning and all fit types
        led_s = ResilienceCore.derivation_ledger(res)
        @test led_s isa ResilienceCore.ModelLedger
        @test length(ResilienceCore.derivation_events(res)) == 1
        @test led_s.events[1].witness[:algorithm] === :hc

        led_b = ResilienceCore.derivation_ledger(fit_b)
        @test length(led_b.events) == 2 # upstream structure + parameterisation
        @test led_b.events[2].witness[:method] === :bayes
        @test led_b.events[2].witness[:iss] == 1.0

        # CoarseningBound between GaussianBNFit and its discretised DiscreteBNFit
        x1 = randn(rng, 1000)
        x2 = 0.85 .* x1 .+ 0.5 .* randn(rng, 1000)
        x3 = -0.75 .* x2 .+ 0.5 .* randn(rng, 1000)
        cds = ContinuousDataset((; X1 = x1, X2 = x2, X3 = x3))
        gdag = BNGraph([:X1, :X2, :X3], [:X1 => :X2, :X2 => :X3])
        gfit = fit_gaussian_bn(gdag, cds)
        disc3 = discretize_data(cds; method = :equal_frequency, n_bins = 3)
        dfit3 = fit_bn_bayes(gdag, disc3.dataset; iss = 1.0)

        led_disc = ResilienceCore.derivation_ledger(disc3)
        @test led_disc.events[1].kind === :coarsen
        led_g = ResilienceCore.derivation_ledger(gfit)
        @test led_g.events[1].kind === :parameterize

        cb = discretization_coarsening_bound(
            gfit, dfit3, disc3; metric = :tv, n_mc = 15_000,
            rng = Xoshiro(9)
        )
        @test cb isa ResilienceCore.CoarseningBound
        @test cb.metric === :tv
        @test cb.method === :discretization
        @test 0.0 <= cb.error_bound <= 1.0
        # Pinsker's inequality: TV <= sqrt(0.5 * KL)
        @test cb.witness[:tv_distance] <= cb.witness[:pinsker_bound] + 1.0e-12
        @test isapprox(cb.witness[:l1_distance], 2.0 * cb.witness[:tv_distance]; atol = 1.0e-14)
        # Direct ResilienceCore.coarsening_bound dispatch matches stub
        cb2 = ResilienceCore.coarsening_bound(
            gfit, dfit3, disc3; metric = :l1, n_mc = 15_000,
            rng = Xoshiro(9)
        )
        @test isapprox(cb2.error_bound, 2.0 * cb.error_bound; atol = 1.0e-12)
    end
end
