@testset "Categorical & algebraic laws (FinStoch, Gauss, Dirichlet monoid, IDM, EM)" begin
    rng = Xoshiro(202605)

    # 1. Markov category FinStoch & Gauss: d-separation implies exact conditional independence
    @testset "d-separation implies exact conditional independence in FinStoch & Gauss" begin
        # Chain X -> Y -> Z (X _|_ Z | Y) and fork X <- Y -> Z (X _|_ Z | Y)
        dag = BNGraph([:X, :Y, :Z], [:X => :Y, :Y => :Z])
        @test d_separated(dag, :X, :Z, [:Y])
        cpts = Dict(
            :X => DiscreteCPT(
                :X, Symbol[], [:x0, :x1], Vector{Symbol}[],
                [0.3, 0.7], zeros(2), nothing, zeros(2)
            ),
            :Y => DiscreteCPT(
                :Y, [:X], [:y0, :y1, :y2], [[:x0, :x1]],
                [0.6 0.3 0.1; 0.1 0.4 0.5], zeros(2, 3), nothing,
                zeros(2, 3)
            ),
            :Z => DiscreteCPT(
                :Z, [:Y], [:z0, :z1], [[:y0, :y1, :y2]],
                [0.9 0.1; 0.5 0.5; 0.2 0.8], zeros(3, 2), nothing,
                zeros(3, 2)
            )
        )
        fit = DiscreteBNFit(
            dag, cpts, :mle, 0.0, 0, 0.0, Float64[], Float64[], true,
            Dict{Symbol, Any}()
        )
        jt = bn_joint_distribution(fit)
        # Check P(X, Z | Y = y) == P(X | Y = y) * P(Z | Y = y) for all y
        for y in 1:3
            p_xz_y = jt[:, y, :] ./ sum(jt[:, y, :])
            p_x_y = vec(sum(p_xz_y; dims = 2))
            p_z_y = vec(sum(p_xz_y; dims = 1))
            @test isapprox(p_xz_y, p_x_y * p_z_y'; atol = 1.0e-14)
        end

        # In Gauss: precision matrix Sigma^-1 has exact zero at (X, Z) whenever X _|_ Z | Y
        n = 500
        x = randn(rng, n)
        y = 0.8 .* x .+ 0.6 .* randn(rng, n)
        z = -0.7 .* y .+ 0.5 .* randn(rng, n)
        gfit = fit_gaussian_bn(dag, ContinuousDataset((; X = x, Y = y, Z = z)))
        jt_g = gaussian_bn_joint(gfit)
        Prec = inv(jt_g.cov)
        @test abs(Prec[1, 3]) < 1.0e-12
        @test abs(Prec[3, 1]) < 1.0e-12
    end

    # 2. Markov equivalence implies exact score equivalence (< 1e-11)
    @testset "Markov equivalence implies exact score equivalence" begin
        # 4-node chordal equivalence class with 2 triangles sharing edge B-C:
        # G1: A->B, A->C, B->C, B->D, C->D
        # G2: B->A, B->C, C->A, B->D, C->D
        # G3: D->B, D->C, B->C, B->A, C->A
        nms = [:A, :B, :C, :D]
        g1 = BNGraph(nms, [:A => :B, :A => :C, :B => :C, :B => :D, :C => :D])
        g2 = BNGraph(nms, [:B => :A, :B => :C, :C => :A, :B => :D, :C => :D])
        g3 = BNGraph(nms, [:D => :B, :D => :C, :B => :C, :B => :A, :C => :A])
        @test markov_equivalent(g1, g2)
        @test markov_equivalent(g1, g3)
        @test cpdag(cpdag_to_dag(cpdag(g1))) == cpdag(g1) # idempotence

        ds = DiscreteDataset(
            (;
                A = rand(rng, [:a0, :a1], 200),
                B = rand(rng, [:b0, :b1, :b2], 200),
                C = rand(rng, [:c0, :c1], 200),
                D = rand(rng, [:d0, :d1, :d2], 200),
            )
        )
        for sc in (:loglik, :aic, :bic, :bdeu)
            s1 = bn_score(g1, ds; score = sc, iss = 3.5)
            s2 = bn_score(g2, ds; score = sc, iss = 3.5)
            s3 = bn_score(g3, ds; score = sc, iss = 3.5)
            @test abs(s1 - s2) < 1.0e-11
            @test abs(s1 - s3) < 1.0e-11
        end

        cds = ContinuousDataset(randn(rng, 200, 4), nms)
        for sc in (:loglik_g, :aic_g, :bic_g, :bge)
            s1 = bn_score(g1, cds; score = sc)
            s2 = bn_score(g2, cds; score = sc)
            s3 = bn_score(g3, cds; score = sc)
            @test abs(s1 - s2) < 1.0e-11
            @test abs(s1 - s3) < 1.0e-11
        end
    end

    # 3. Dirichlet conjugate updating is a monoid action on pseudo-count states
    @testset "Dirichlet conjugate updating as a monoid action" begin
        dag = BNGraph([:A, :B, :C], [:A => :B, :A => :C, :B => :C])
        st = Dict(:A => [:a0, :a1], :B => [:b0, :b1], :C => [:c0, :c1, :c2])
        d1 = DiscreteDataset(
            (;
                A = rand(rng, [:a0, :a1], 80),
                B = rand(rng, [:b0, :b1], 80),
                C = rand(rng, [:c0, :c1, :c2], 80),
            ); states = st
        )
        d2 = DiscreteDataset(
            (;
                A = rand(rng, [:a0, :a1], 120),
                B = rand(rng, [:b0, :b1], 120),
                C = rand(rng, [:c0, :c1, :c2], 120),
            ); states = st
        )
        d12 = DiscreteDataset(d1.names, d1.states, vcat(d1.codes, d2.codes))

        fit_joint = fit_bn_bayes(dag, d12; iss = 4.0)
        fit_seq = update_bn_bayes(fit_bn_bayes(dag, d1; iss = 4.0), d2)
        fit_seq_rev = update_bn_bayes(fit_bn_bayes(dag, d2; iss = 4.0), d1)
        for nm in dag.names
            @test isapprox(fit_seq.cpts[nm].probs, fit_joint.cpts[nm].probs; atol = 1.0e-14)
            @test isapprox(fit_seq_rev.cpts[nm].probs, fit_joint.cpts[nm].probs; atol = 1.0e-14)
        end
    end

    # 4. Imprecise Dirichlet Model (IDM) lax-monoidal / credal-monad laws
    @testset "IDM credal-monad monotonicity and MLE limit laws" begin
        dag = BNGraph([:A, :B], [:A => :B])
        ds = DiscreteDataset(
            (;
                A = rand(rng, [:a0, :a1], 40),
                B = rand(rng, [:b0, :b1, :b2], 40),
            )
        )
        mle = fit_bn_mle(dag, ds)
        c_tiny = fit_credal_bn(dag, ds; s = 1.0e-10)
        c_s1 = fit_credal_bn(dag, ds; s = 1.0)
        c_s2 = fit_credal_bn(dag, ds; s = 2.5)
        c_s5 = fit_credal_bn(dag, ds; s = 5.0)

        for nm in dag.names
            p_mle = mle.cpts[nm].probs
            # s -> 0 recovers MLE
            @test isapprox(c_tiny.cpts[nm].lower, p_mle; atol = 1.0e-8)
            @test isapprox(c_tiny.cpts[nm].upper, p_mle; atol = 1.0e-8)
            # Monotonic widening for s1 <= s2 <= s3
            @test all(c_s5.cpts[nm].lower .<= c_s2.cpts[nm].lower .+ 1.0e-14)
            @test all(c_s2.cpts[nm].lower .<= c_s1.cpts[nm].lower .+ 1.0e-14)
            @test all(c_s1.cpts[nm].upper .<= c_s2.cpts[nm].upper .+ 1.0e-14)
            @test all(c_s2.cpts[nm].upper .<= c_s5.cpts[nm].upper .+ 1.0e-14)
            # MLE always contained inside [lower, upper]
            @test all(
                c_s2.cpts[nm].lower .- 1.0e-14 .<= p_mle .<=
                    c_s2.cpts[nm].upper .+ 1.0e-14
            )
            # Coherent simplex bounds: sum(lower) <= 1 <= sum(upper) per parent config
            dims = size(c_s2.cpts[nm].lower)
            r = dims[end]
            q = div(length(c_s2.cpts[nm].lower), r)
            for cfg in 1:q
                slo = sum(c_s2.cpts[nm].lower[cfg + (k - 1) * q] for k in 1:r)
                shi = sum(c_s2.cpts[nm].upper[cfg + (k - 1) * q] for k in 1:r)
                @test slo <= 1.0 + 1.0e-14
                @test shi >= 1.0 - 1.0e-14
            end
        end
    end

    # 5. EM log-likelihood monotonicity
    @testset "EM log-likelihood monotonicity" begin
        dag = BNGraph([:A, :B, :C], [:A => :B, :A => :C, :B => :C])
        codes = rand(rng, 1:2, 150, 3)
        for i in 1:150, j in 1:3
            rand(rng) < 0.25 && (codes[i, j] = 0)
        end
        ds_m = DiscreteDataset([:A, :B, :C], [[:a0, :a1], [:b0, :b1], [:c0, :c1]], codes)
        em = fit_bn_em(
            dag, ds_m; iss = 0.0, max_iter = 100, tol = 1.0e-10, init = :random,
            rng = Xoshiro(19)
        )
        @test length(em.em_history) >= 2
        for t in 1:(length(em.em_history) - 1)
            @test em.em_history[t + 1] >= em.em_history[t] - 1.0e-10
        end
    end
end
