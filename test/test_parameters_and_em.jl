@testset "Discrete parameter learning, EM, inference, and EcologicalInterfaces" begin
    rng = Xoshiro(123)
    dag = BNGraph([:X, :Y, :Z], [:X => :Y, :Y => :Z])
    cpts = Dict(
        :X => DiscreteCPT(
            :X, Symbol[], [:x0, :x1], Vector{Symbol}[],
            [0.35, 0.65], zeros(2), nothing, zeros(2)
        ),
        :Y => DiscreteCPT(
            :Y, [:X], [:y0, :y1], [[:x0, :x1]],
            [0.85 0.15; 0.2 0.8], zeros(2, 2), nothing, zeros(2, 2)
        ),
        :Z => DiscreteCPT(
            :Z, [:Y], [:z0, :z1], [[:y0, :y1]],
            [0.9 0.1; 0.15 0.85], zeros(2, 2), nothing, zeros(2, 2)
        )
    )
    truth = DiscreteBNFit(
        dag, cpts, :mle, 0.0, 0, 0.0, Float64[], Float64[], true,
        Dict{Symbol, Any}()
    )

    ds = sample_bn(truth, 1200; rng = rng)
    fit_m = fit_bn_mle(dag, ds)
    fit_b = fit_bn_bayes(dag, ds; iss = 2.0)

    @test isapprox(fit_m.cpts[:X].probs, [0.35, 0.65]; atol = 0.05)
    @test isapprox(fit_m.cpts[:Y].probs, [0.85 0.15; 0.2 0.8]; atol = 0.06)
    @test isapprox(fit_b.loglik, bn_loglikelihood(fit_b, ds); atol = 1.0e-12)
    @test isapprox(fit_m.loglik, bn_score(dag, ds; score = :loglik); atol = 1.0e-9)

    # Exact joint and marginal checks
    jt = bn_joint_distribution(truth)
    @test isapprox(sum(jt), 1.0; atol = 1.0e-14)
    marg_z = bn_marginal(truth, :Z)
    marg_z_direct = vec(sum(jt; dims = (1, 2)))
    @test isapprox(marg_z, marg_z_direct; atol = 1.0e-14)
    # Conditional P(X | Z = z1)
    post_x = bn_marginal(truth, :X; evidence = Dict(:Z => :z1))
    num = vec(sum(jt[:, :, 2]; dims = 2))
    @test isapprox(post_x, num ./ sum(num); atol = 1.0e-14)

    # Node prediction accuracy
    pred = predict_node(fit_m, :Z, ds; return_probs = true)
    acc = mean(pred.predicted .== Tables.columns(ds).Z)
    @test acc > 0.8
    @test size(pred.probs) == (1200, 2)

    # BayesianNetworkLearning-001: holdout data missing a state level (different code mapping)
    # must remap by label rather than silently mis-indexing; unseen extra state must throw.
    dag3 = BNGraph([:A, :B], [(:A, :B)])
    train_tbl = (
        A = [:high, :high, :low, :low, :mid, :mid, :high, :low, :mid, :high, :low, :mid],
        B = [:yes, :yes, :no, :no, :yes, :no, :yes, :no, :yes, :yes, :no, :no],
    )
    ds_train = DiscreteDataset(train_tbl)
    fit3 = fit_bn_bayes(dag3, ds_train; iss = 1.0)
    # Holdout lacks :low, so inferred states are [:high, :mid] (code 2 is :mid, not :low!)
    holdout_tbl = (A = [:high, :mid, :mid, :high], B = [:yes, :yes, :no, :yes])
    ds_holdout_inferred = DiscreteDataset(holdout_tbl)
    @test ds_holdout_inferred.states[1] == [:high, :mid]
    ds_holdout_explicit = DiscreteDataset(
        [:A, :B],
        [[:high, :low, :mid], [:no, :yes]],
        [1 2; 3 2; 3 1; 1 2],
    )
    @test bn_loglikelihood(fit3, ds_holdout_inferred) ≈
        bn_loglikelihood(fit3, ds_holdout_explicit) atol = 1.0e-12
    p_inf = predict_node(fit3, :B, ds_holdout_inferred; return_probs = true)
    p_exp = predict_node(fit3, :B, ds_holdout_explicit; return_probs = true)
    @test p_inf.probs ≈ p_exp.probs atol = 1.0e-12
    @test p_inf.predicted == p_exp.predicted
    # Unseen extra state must raise ParameterLearningError instead of reading out of bounds
    ds_unseen = DiscreteDataset((A = [:high, :low, :mid, :ultra], B = [:yes, :no, :yes, :yes]))
    @test_throws ParameterLearningError bn_loglikelihood(fit3, ds_unseen)
    @test_throws ParameterLearningError predict_node(fit3, :B, ds_unseen)
    @test_throws ParameterLearningError update_bn_bayes(fit3, ds_holdout_inferred)

    # EM on incomplete data (20% missing entries)
    codes_inc = copy(ds.codes)
    for i in 1:size(codes_inc, 1), j in 1:size(codes_inc, 2)
        rand(rng) < 0.2 && (codes_inc[i, j] = 0)
    end
    # Ensure at least one observed entry per row (or even empty rows work in VE!)
    ds_inc = DiscreteDataset(ds.names, ds.states, codes_inc)
    @test !is_complete(ds_inc)
    em_mle = fit_bn_em(dag, ds_inc; iss = 0.0, max_iter = 150, tol = 1.0e-9, init = :uniform)
    @test em_mle.converged
    @test all(diff(em_mle.em_history) .>= -1.0e-10)
    @test isapprox(em_mle.cpts[:X].probs, [0.35, 0.65]; atol = 0.06)
    @test isapprox(em_mle.cpts[:Z].probs, [0.9 0.1; 0.15 0.85]; atol = 0.08)

    # EM with completely unobserved latent variable (:Y 100% missing)
    codes_lat = copy(ds.codes)
    codes_lat[:, 2] .= 0
    ds_lat = DiscreteDataset(ds.names, ds.states, codes_lat)
    em_lat = fit_bn_em(
        dag, ds_lat; iss = 1.0, max_iter = 500, tol = 1.0e-7, init = :auto,
        rng = Xoshiro(11)
    )
    @test em_lat.converged
    @test all(diff(em_lat.em_objective_history) .>= -1.0e-10)
    # Latent EM must recover observed marginal P(X, Z) accurately even up to label permutation
    jt_lat = bn_joint_distribution(em_lat)
    p_xz_lat = dropdims(sum(jt_lat; dims = 2); dims = 2)
    p_xz_emp = dropdims(sum(bn_joint_distribution(fit_m); dims = 2); dims = 2)
    @test maximum(abs.(p_xz_lat .- p_xz_emp)) < 0.04

    # EcologicalInterfaces verbs on BNDecisionModel
    dm = BNDecisionModel(truth, :Z)
    act_y1 = BNInterventionAction(:boost_y, Dict(:Y => :y1); cost = 5.0)
    sol_base = simulate(dm; rng = Xoshiro(1))
    sol_act = simulate(apply_action(dm, act_y1); rng = Xoshiro(1))
    out_act = outcome(dm, sol_act)
    @test isapprox(out_act.p_z1, 0.85; atol = 1.0e-12)
    @test out_act.cost == 5.0
    @test out_act.p_z1 > outcome(dm, sol_base).p_z1

    draws = parameter_draws(fit_b; n_draws = 10, rng = Xoshiro(5))
    wts = draw_weights(fit_b; n_draws = 10)
    @test length(draws.cpts) == 10
    @test isapprox(sum(wts), 1.0; atol = 1.0e-14)
    dm_draw = with_parameters(dm, (; cpts = draws.cpts[1]))
    @test isapprox(sum(simulate(dm_draw).probs), 1.0; atol = 1.0e-12)

    @testset "Keyword constructors and public accessors (BayesianNetworkLearning-003)" begin
        cpt_x_kw = DiscreteCPT(; node = :X, states = [:x0, :x1], probs = [0.35, 0.65])
        cpt_y_kw = DiscreteCPT(
            :Y, [:y0, :y1], [0.85 0.15; 0.2 0.8];
            parents = [:X], parent_states = [[:x0, :x1]],
        )
        cpt_z_kw = DiscreteCPT(;
            node = :Z, parents = [:Y], states = [:z0, :z1],
            parent_states = [[:y0, :y1]], probs = [0.9 0.1; 0.15 0.85],
        )
        fit_kw = DiscreteBNFit(dag, Dict(:X => cpt_x_kw, :Y => cpt_y_kw, :Z => cpt_z_kw))
        fit_kw2 = DiscreteBNFit(; dag = dag, cpts = Dict(:X => cpt_x_kw, :Y => cpt_y_kw, :Z => cpt_z_kw))
        @test fit_kw.method === :specified
        @test cpt_probabilities(node_cpt(fit_kw, :X)) == [0.35, 0.65]
        @test cpt_states(node_cpt(fit_kw2, :Y)) == [:y0, :y1]
        @test cpt_parents(node_cpt(fit_kw2, :Y)) == [:X]
        @test isapprox(bn_joint_distribution(fit_kw), bn_joint_distribution(truth); atol = 1.0e-14)
        @test_throws ParameterLearningError DiscreteBNFit(dag, Dict(:X => cpt_x_kw))
        @test_throws ArgumentError node_cpt(fit_kw, :NoSuchNode)

        # Dataset accessors: variable_values, mask_missing, repeat_observations
        vals_x = variable_values(ds, :X)
        @test length(vals_x) == n_observations(ds)
        @test all(v -> v in (:x0, :x1), vals_x)
        ds_masked = mask_missing(ds, 0.2; rng = Xoshiro(99))
        @test !is_complete(ds_masked)
        @test any(ismissing, variable_values(ds_masked, :X))
        @test_throws ArgumentError mask_missing(ds, 1.0)
        ds_rep = repeat_observations(ds, 3)
        @test n_observations(ds_rep) == 3 * n_observations(ds)
        @test variable_states(ds_rep, :X) == variable_states(ds, :X)
        @test_throws ArgumentError repeat_observations(ds, 0)

        # Continuous & CLG accessors: variable_values, node_fit, clg_regimes
        cds = ContinuousDataset((; A = [1.0, 2.0, 3.0, 4.0], B = [2.1, 3.9, 6.2, 8.1]))
        @test variable_values(cds, :B) == [2.1, 3.9, 6.2, 8.1]
        @test n_observations(repeat_observations(cds, 2)) == 8
        gfit = fit_gaussian_bn(BNGraph([:A, :B], [:A => :B]), cds)
        @test node_fit(gfit, :B).node === :B
        @test_throws ArgumentError node_fit(gfit, :Missing)

        hds_t = HybridDataset((
            G = repeat([:g1, :g2], 12),
            X = collect(1.0:24.0),
            Y = [isodd(i) ? 1.0 + 2.0 * i : 5.0 + 0.5 * i for i in 1:24],
        ))
        @test length(variable_values(hds_t, :G)) == 24
        @test length(variable_values(hds_t, :Y)) == 24
        hdag = BNGraph([:G, :X, :Y], [:G => :Y, :X => :Y])
        hfit = fit_clg_bn(hdag, hds_t)
        @test cpt_states(node_cpt(hfit, :G)) == [:g1, :g2]
        regs = clg_regimes(node_fit(hfit, :Y))
        @test length(regs) == 2
        @test regs[1].config == [:G => :g1]
        @test isapprox(regs[1].intercept, 1.0; atol = 1.0e-8)
        @test isapprox(regs[1].coefficients[1], 2.0; atol = 1.0e-8)
        @test regs[2].config == [:G => :g2]
        @test isapprox(regs[2].intercept, 5.0; atol = 1.0e-8)
    end
end
