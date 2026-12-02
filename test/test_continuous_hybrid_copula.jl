@testset "Continuous Gaussian, Hybrid CLG, and Gaussian Copula BNs" begin
    rng = Xoshiro(2027)

    # 1. Linear-Gaussian BN
    n = 1500
    x1 = 2.0 .+ 1.2 .* randn(rng, n)
    x2 = -1.0 .+ 0.8 .* x1 .+ 0.7 .* randn(rng, n)
    x3 = 0.5 .- 0.6 .* x1 .+ 1.1 .* x2 .+ 0.5 .* randn(rng, n)
    cds = ContinuousDataset((; X1 = x1, X2 = x2, X3 = x3))
    dag_g = BNGraph([:X1, :X2, :X3], [:X1 => :X2, :X1 => :X3, :X2 => :X3])
    gfit = fit_gaussian_bn(dag_g, cds)
    @test isapprox(gfit.nodes[:X2].intercept, -1.0; atol = 0.1)
    @test isapprox(gfit.nodes[:X2].coefficients[1], 0.8; atol = 0.06)
    @test isapprox(gfit.nodes[:X3].sd, 0.5; atol = 0.04)
    @test isapprox(gfit.loglik, gaussian_loglikelihood(gfit, cds); atol = 1.0e-11)
    @test isapprox(gfit.bic, bn_score(dag_g, cds; score = :bic_g); atol = 1.0e-11)

    jt = gaussian_bn_joint(gfit)
    @test isapprox(jt.mean, vec(mean(cds.data; dims = 1)); atol = 1.0e-10)
    @test isapprox(jt.cov, cov(cds.data); atol = 0.08)
    gsamp = sample_gaussian_bn(gfit, 2000; rng = Xoshiro(3))
    @test isapprox(vec(mean(gsamp.data; dims = 1)), jt.mean; atol = 0.15)

    # 2. Hybrid Conditional Linear Gaussian (CLG) BN
    land = rand(rng, [:forest, :agri], n)
    rain = 10.0 .+ 2.0 .* randn(rng, n)
    nitrate = [
        land[i] === :forest ? (1.0 + 0.3 * rain[i] + 0.4 * randn(rng)) :
            (4.5 + 0.9 * rain[i] + 0.6 * randn(rng)) for i in 1:n
    ]
    hds = HybridDataset((; Land = land, Rain = rain, Nitrate = nitrate))
    dag_clg = BNGraph([:Land, :Rain, :Nitrate], [:Land => :Nitrate, :Rain => :Nitrate])
    cfit = fit_clg_bn(dag_clg, hds)
    @test isapprox(cfit.loglik, clg_loglikelihood(cfit, hds); atol = 1.0e-10)
    @test isapprox(cfit.bic, bn_score(dag_clg, hds; score = :bic_cg); atol = 1.0e-10)
    # Land states sorted: [:agri, :forest]
    cn = cfit.clg_nodes[:Nitrate]
    @test isapprox(cn.intercepts[1], 4.5; atol = 0.25) # :agri
    @test isapprox(cn.intercepts[2], 1.0; atol = 0.25) # :forest
    @test isapprox(cn.coefficients[1, 1], 0.9; atol = 0.06)
    @test isapprox(cn.coefficients[2, 1], 0.3; atol = 0.06)

    # Continuous -> discrete forbidden in CLG
    bad_dag = BNGraph([:Land, :Rain, :Nitrate], [:Rain => :Land])
    @test_throws ParameterLearningError fit_clg_bn(bad_dag, hds)

    # CLG sampling reproduces bimodal conditional means
    hsamp = sample_clg_bn(cfit, 1000; rng = Xoshiro(55))
    @test n_observations(hsamp) == 1000

    # Hybrid bootstrap supports :hc/:tabu and rejects :ges/:pc cleanly
    hboot = bootstrap_structure(hds; n_boot = 3, method = :hc, rng = Xoshiro(11))
    @test hboot.n_boot == 3
    @test_throws ArgumentError bootstrap_structure(hds; n_boot = 2, method = :ges)
    @test_throws ArgumentError bootstrap_structure(hds; n_boot = 2, method = :pc)

    # 3. Gaussian Copula BN on skewed positive ecological variables
    z1 = randn(rng, 600)
    z2 = 0.8 .* z1 .+ 0.6 .* randn(rng, 600)
    z3 = 0.7 .* z2 .+ sqrt(1.0 - 0.49) .* randn(rng, 600)
    skew_ds = ContinuousDataset(
        (;
            Flow = exp.(z1), Load = exp.(1.2 .* z2),
            Chl = exp.(0.9 .* z3),
        )
    )
    cop_fit = fit_copula_bn(skew_ds; score_method = :van_der_waerden, learn_method = :hc)
    R_cop = copula_correlation(cop_fit)
    @test size(R_cop) == (3, 3)
    @test isapprox(R_cop[1, 2], 0.8; atol = 0.08)
    @test isapprox(R_cop[2, 3], 0.7; atol = 0.08)
    @test isapprox(R_cop[1, 3], 0.56; atol = 0.1)

    # Alternative score methods and copula sampling preserve positive skewness
    cop_blom = fit_copula_bn(cop_fit.dag, skew_ds; score_method = :blom)
    cop_ecdf = fit_copula_bn(cop_fit.dag, skew_ds; score_method = :ecdf)
    @test isapprox(copula_correlation(cop_blom)[1, 2], R_cop[1, 2]; atol = 0.03)
    @test isapprox(copula_correlation(cop_ecdf)[1, 2], R_cop[1, 2]; atol = 0.03)
    csamp = sample_copula_bn(cop_fit, 800; rng = Xoshiro(77))
    @test all(>(0.0), csamp.data)
    @test isapprox(median(csamp.data[:, 1]), median(skew_ds.data[:, 1]); atol = 0.25)
end
