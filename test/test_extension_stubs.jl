@testset "weak-dependency extension stubs (unloaded)" begin
    ds = DiscreteDataset((; A = [:a0, :a1, :a0, :a1], B = [:b0, :b1, :b0, :b1]))
    dag = BNGraph([:A, :B], [:A => :B])
    fit = fit_bn_mle(dag, ds)
    cbn = fit_credal_bn(dag, ds; s = 1.0)
    cds = ContinuousDataset([1.0 2.0; 2.0 4.1; 3.0 5.9; 4.0 8.2], [:A, :B])
    gfit = fit_gaussian_bn(dag, cds)
    disc = discretize_data(cds; method = :equal_frequency, n_bins = 2)
    dfit = fit_bn_mle(dag, disc.dataset)

    for (fn_sym, pkg_sym, thunk) in
        [
            (:to_bayes_model, :BayesianNetworks, () -> to_bayes_model(fit)),
            (:from_bayes_model, :BayesianNetworks, () -> from_bayes_model(nothing)),
            (:cpt_to_finite_kernel, :FiniteKernels, () -> cpt_to_finite_kernel(fit.cpts[:A])),
            (:bn_to_finite_kernels, :FiniteKernels, () -> bn_to_finite_kernels(fit)),
            (:to_credal_set, :DecisionAnalysis, () -> to_credal_set(cbn, :A)),
            (:credal_marginal_set, :DecisionAnalysis, () -> credal_marginal_set(cbn, :B)),
            (
                :discretization_coarsening_bound, :ResilienceCore,
                () -> discretization_coarsening_bound(gfit, dfit, disc),
            ),
        ]
        err = try
            thunk()
            nothing
        catch e
            e
        end
        @test err isa MissingBNLearningExtensionError
        @test err.fn === fn_sym
        @test err.pkg === pkg_sym
        @test occursin(String(pkg_sym), sprint(showerror, err))
    end
end
