@testset "Cross-language validation (R bnlearn 5.2.1 & Python scipy 1.13.1)" begin
    fix_dir = joinpath(@__DIR__, "fixtures", "validation")
    r_fix = JSON.parsefile(joinpath(fix_dir, "r_bnlearn_reference.json"))
    py_fix = JSON.parsefile(joinpath(fix_dir, "scipy_bnlearning_reference.json"))

    # Helpers to handle R jsonlite `auto_unbox = TRUE` length-1 scalars cleanly
    as_symvec(x) = x isa AbstractVector ? Symbol[Symbol(v) for v in x] : Symbol[Symbol(x)]
    as_fltvec(x) = x isa AbstractVector ? Float64[Float64(v) for v in x] :
        Float64[Float64(x)]

    # Helper to reconstruct DiscreteDataset from R JSON columns + states
    function r_discrete_dataset(section)
        col_dict = section["columns"]
        st_dict = section["states"]
        nms = Symbol.(sort!(collect(keys(col_dict))))
        states = Dict{Symbol, Vector{Symbol}}(
            nm => as_symvec(st_dict[String(nm)])
                for nm in nms
        )
        syms = Tuple(nms)
        cols = Tuple(as_symvec(col_dict[String(nm)]) for nm in nms)
        return DiscreteDataset(NamedTuple{syms}(cols); states)
    end

    function arcs_to_bngraph(nms::Vector{Symbol}, arcs)
        edges = Pair{Symbol, Symbol}[Symbol(a[1]) => Symbol(a[2]) for a in arcs]
        return BNGraph(nms, edges)
    end

    function arcs_to_cpdag(nms::Vector{Symbol}, arcs)
        n = length(nms)
        n2i = Dict(nm => i for (i, nm) in enumerate(nms))
        adj = falses(n, n)
        for a in arcs
            adj[n2i[Symbol(a[1])], n2i[Symbol(a[2])]] = true
        end
        return CPDAG(nms, adj)
    end

    # ==========================================================================
    # 1. R bnlearn: learning.test (discrete scoring, MLE/Bayes CPTs, CI, HC/Tabu/PC)
    # ==========================================================================
    @testset "R bnlearn: learning.test discrete benchmarks" begin
        lt = r_fix["learning_test"]
        ds = r_discrete_dataset(lt)
        dag_true = arcs_to_bngraph(variable_names(ds), lt["true_arcs"])

        # Exact network scores (< 1e-11)
        @test isapprox(
            bn_score(dag_true, ds; score = :loglik), lt["scores"]["loglik"];
            atol = 1.0e-11
        )
        @test isapprox(bn_score(dag_true, ds; score = :aic), lt["scores"]["aic"]; atol = 1.0e-11)
        @test isapprox(bn_score(dag_true, ds; score = :bic), lt["scores"]["bic"]; atol = 1.0e-11)
        @test isapprox(
            bn_score(dag_true, ds; score = :bdeu, iss = 1.0), lt["scores"]["bdeu_1"];
            atol = 1.0e-11
        )
        @test isapprox(
            bn_score(dag_true, ds; score = :bdeu, iss = 10.0),
            lt["scores"]["bdeu_10"]; atol = 1.0e-11
        )
        @test isapprox(bn_score(dag_true, ds; score = :k2), lt["scores"]["k2"]; atol = 1.0e-11)

        # Exact MLE and Bayes (iss=1, iss=10) CPT parity across every node
        for (fit_ours, ref_dict) in [
                (fit_bn_mle(dag_true, ds), lt["fit_mle"]),
                (
                    fit_bn_bayes(dag_true, ds; iss = 1.0),
                    lt["fit_bayes_1"],
                ),
                (
                    fit_bn_bayes(dag_true, ds; iss = 10.0),
                    lt["fit_bayes_10"],
                ),
            ]
            for nm in dag_true.names
                rnode = ref_dict[String(nm)]
                r_parents = as_symvec(rnode["parents"])
                cpt_ours = fit_ours.cpts[nm]
                # Align parent permutation if R's parent order differs from canonical index order
                probs_ours = cpt_ours.probs
                if cpt_ours.parents != r_parents && !isempty(r_parents)
                    perm = Int[findfirst(==(p), cpt_ours.parents) for p in r_parents]
                    push!(perm, length(perm) + 1)
                    probs_ours = permutedims(probs_ours, Tuple(perm))
                end
                ref_vals = as_fltvec(rnode["probs_colmajor"])
                @test isapprox(vec(probs_ours), ref_vals; atol = 1.0e-12)
            end
        end

        # Exact CI tests (mi/G^2 and x2)
        for item in lt["ci_tests"]
            z_syms = as_symvec(item["z"])
            r_g2 = ci_test(ds, Symbol(item["x"]), Symbol(item["y"]), z_syms; test = :g2)
            r_x2 = ci_test(ds, Symbol(item["x"]), Symbol(item["y"]), z_syms; test = :x2)
            @test isapprox(r_g2.statistic, item["mi_stat"]; atol = 1.0e-10)
            @test r_g2.df == item["mi_df"]
            @test isapprox(r_g2.p_value, item["mi_p"]; atol = 1.0e-10)
            @test isapprox(r_x2.statistic, item["x2_stat"]; atol = 1.0e-10)
            @test r_x2.df == item["x2_df"]
            @test isapprox(r_x2.p_value, item["x2_p"]; atol = 1.0e-10)
        end

        # Structure learning parity (HC BIC, HC BDeu, Tabu BIC, PC-stable)
        res_hc_bic = learn_hc(ds; score = :bic)
        res_hc_bde = learn_hc(ds; score = :bdeu, iss = 1.0)
        res_tabu = learn_tabu(ds; score = :bic, tabu_length = 10)
        res_pc = learn_pc(ds; test = :g2, alpha = 0.05)

        @test isapprox(res_hc_bic.score, lt["hc_bic_score"]; atol = 1.0e-9)
        @test isapprox(res_hc_bde.score, lt["hc_bde_score"]; atol = 1.0e-9)
        @test isapprox(res_tabu.score, lt["tabu_bic_score"]; atol = 1.0e-9)
        r_pc_cp = arcs_to_cpdag(variable_names(ds), lt["pc_cpdag_arcs"])
        @test structural_hamming_distance(res_pc.cpdag, r_pc_cp; cpdag = false) == 0
    end

    # ==========================================================================
    # 2. R bnlearn: Asia (scores, CPDAG, v-structures, Markov blankets, d-sep, SHD)
    # ==========================================================================
    @testset "R bnlearn: Asia graph & score benchmarks" begin
        as = r_fix["asia"]
        ds = r_discrete_dataset(as)
        dag_true = arcs_to_bngraph(variable_names(ds), as["true_arcs"])

        @test isapprox(
            bn_score(dag_true, ds; score = :loglik), as["scores"]["loglik"];
            atol = 1.0e-11
        )
        @test isapprox(bn_score(dag_true, ds; score = :aic), as["scores"]["aic"]; atol = 1.0e-11)
        @test isapprox(bn_score(dag_true, ds; score = :bic), as["scores"]["bic"]; atol = 1.0e-11)
        @test isapprox(
            bn_score(dag_true, ds; score = :bdeu, iss = 1.0), as["scores"]["bdeu_1"];
            atol = 1.0e-11
        )
        @test isapprox(
            bn_score(dag_true, ds; score = :bdeu, iss = 5.0), as["scores"]["bdeu_5"];
            atol = 1.0e-11
        )
        @test isapprox(bn_score(dag_true, ds; score = :k2), as["scores"]["k2"]; atol = 1.0e-11)

        # CPDAG exact match
        ref_cp = arcs_to_cpdag(variable_names(ds), as["cpdag_arcs"])
        @test cpdag(dag_true) == ref_cp

        # V-structures exact match
        our_vs = Set(
            Tuple(sort([u, w]; by = String)) => v
                for (u, v, w) in v_structures(dag_true)
        )
        ref_vs = Set(
            Tuple(sort([Symbol(t[1]), Symbol(t[3])]; by = String)) => Symbol(t[2])
                for t in as["vstructs"]
        )
        @test our_vs == ref_vs

        # Markov blankets exact match for every node
        for nm in dag_true.names
            @test sort(markov_blanket(dag_true, nm); by = String) ==
                as_symvec(as["markov_blankets"][String(nm)])
        end

        # d-separation queries exact match
        for q in as["dsep"]
            @test d_separated(
                dag_true, Symbol(q["x"]), Symbol(q["y"]),
                as_symvec(q["z"])
            ) ==
                Bool(q["result"])
        end

        # SHD exact match
        alt_edges = [e for e in edges_list(dag_true) if e != (:B => :D)]
        dag_alt = BNGraph(dag_true.names, alt_edges)
        @test structural_hamming_distance(dag_true, dag_alt) == as["shd"]["true_vs_alt"]
        eq1 = BNGraph([:A, :B, :C], [:A => :B, :B => :C])
        eq2 = BNGraph([:A, :B, :C], [:C => :B, :B => :A])
        gv = BNGraph([:A, :B, :C], [:A => :B, :C => :B])
        @test structural_hamming_distance(eq1, eq2) == as["shd"]["eq_chain"]
        @test structural_hamming_distance(eq1, gv) == as["shd"]["chain_vs_v"]
    end

    # ==========================================================================
    # 3. R bnlearn: gaussian.test (loglik-g, aic-g, bic-g, bge, OLS fit, Fisher-z, HC/PC)
    # ==========================================================================
    @testset "R bnlearn: gaussian.test continuous benchmarks" begin
        gt = r_fix["gaussian_test"]
        nms = Symbol.(gt["names"])
        rows = gt["matrix"]
        M = Matrix{Float64}(undef, length(rows), length(nms))
        for i in eachindex(rows), j in eachindex(nms)
            M[i, j] = Float64(rows[i][j])
        end
        cds = ContinuousDataset(nms, M)
        dag_true = arcs_to_bngraph(nms, gt["true_arcs"])

        @test isapprox(
            bn_score(dag_true, cds; score = :loglik_g), gt["scores"]["loglik_g"];
            atol = 1.0e-10
        )
        @test isapprox(
            bn_score(dag_true, cds; score = :aic_g), gt["scores"]["aic_g"];
            atol = 1.0e-10
        )
        @test isapprox(
            bn_score(dag_true, cds; score = :bic_g), gt["scores"]["bic_g"];
            atol = 1.0e-10
        )
        @test isapprox(bn_score(dag_true, cds; score = :bge), gt["scores"]["bge"]; atol = 1.0e-9)
        @test isapprox(
            bn_score(dag_true, cds; score = :bge, iss_mu = 2.0, iss_w = 12.0),
            gt["scores"]["bge_alt"]; atol = 1.0e-9
        )

        gfit = fit_gaussian_bn(dag_true, cds)
        for nm in nms
            rp = gt["params"][String(nm)]
            nf = gfit.nodes[nm]
            @test isapprox(nf.intercept, rp["intercept"]; atol = 1.0e-11)
            @test isapprox(nf.sd, rp["sd"]; atol = 1.0e-11)
            r_pa = as_symvec(rp["parents"])
            r_coefs = isempty(r_pa) ? Float64[] : as_fltvec(rp["coefficients"])
            for (k, pnm) in enumerate(r_pa)
                idx = findfirst(==(pnm), nf.parents)
                @test isapprox(nf.coefficients[idx], r_coefs[k]; atol = 1.0e-11)
            end
        end

        for item in gt["ci_tests"]
            r = ci_test(
                cds, Symbol(item["x"]), Symbol(item["y"]), as_symvec(item["z"]);
                test = :fisher_z
            )
            @test isapprox(r.statistic, item["stat"]; atol = 1.0e-10)
            @test isapprox(r.p_value, item["p"]; atol = 1.0e-10)
        end

        res_hc = learn_hc(cds; score = :bic_g)
        @test isapprox(res_hc.score, gt["hc_bic_g_score"]; atol = 1.0e-9)
        res_pc = learn_pc(cds; test = :fisher_z, alpha = 0.01)
        ref_pc = arcs_to_cpdag(nms, gt["pc_zf_cpdag"])
        @test structural_hamming_distance(res_pc.cpdag, ref_pc; cpdag = false) == 0
    end

    # ==========================================================================
    # 4. R bnlearn: clgaussian.test (Hybrid CLG scores and regression parameters)
    # ==========================================================================
    @testset "R bnlearn: clgaussian.test hybrid CLG benchmarks" begin
        clg = r_fix["clgaussian_test"]
        nms = Symbol.(clg["names"])
        col_dict = clg["columns"]
        is_disc = Bool.(clg["is_discrete"])
        st_dict = Dict{Symbol, Vector{Symbol}}(
            Symbol(k) => Symbol.(v)
                for (k, v) in clg["discrete_states"]
        )
        syms = Tuple(nms)
        cols = Tuple(
            is_disc[j] ? Symbol.(col_dict[String(nms[j])]) :
                Float64.(col_dict[String(nms[j])]) for j in eachindex(nms)
        )
        hds = HybridDataset(NamedTuple{syms}(cols); states = st_dict)
        dag_true = arcs_to_bngraph(nms, clg["true_arcs"])

        @test isapprox(
            bn_score(dag_true, hds; score = :loglik_cg),
            clg["scores"]["loglik_cg"];
            atol = 1.0e-9
        )
        @test isapprox(
            bn_score(dag_true, hds; score = :aic_cg), clg["scores"]["aic_cg"];
            atol = 1.0e-9
        )
        @test isapprox(
            bn_score(dag_true, hds; score = :bic_cg), clg["scores"]["bic_cg"];
            atol = 1.0e-9
        )

        cfit = fit_clg_bn(dag_true, hds)
        for nm in nms
            rp = clg["params"][String(nm)]
            kind = rp["kind"]
            if kind == "discrete"
                ref_vals = Float64.(rp["probs_colmajor"])
                @test isapprox(vec(cfit.discrete_cpts[nm].probs), ref_vals; atol = 1.0e-12)
            elseif kind == "gaussian"
                cn = cfit.clg_nodes[nm]
                @test isapprox(cn.intercepts[1], rp["intercepts"]; atol = 1.0e-11)
                @test isapprox(cn.sds[1], rp["sds"]; atol = 1.0e-11)
            else # "clg"
                cn = cfit.clg_nodes[nm]
                r_dp = as_symvec(rp["discrete_parents"])
                r_cp = as_symvec(rp["continuous_parents"])
                # Align discrete parent axis order if needed
                ints_ours = cn.intercepts
                sds_ours = cn.sds
                if cn.discrete_parents != r_dp && length(r_dp) > 1
                    perm = Tuple(Int[findfirst(==(p), cn.discrete_parents) for p in r_dp])
                    ints_ours = permutedims(ints_ours, perm)
                    sds_ours = permutedims(sds_ours, perm)
                end
                @test isapprox(vec(ints_ours), as_fltvec(rp["intercepts"]); atol = 1.0e-10)
                @test isapprox(vec(sds_ours), as_fltvec(rp["sds"]); atol = 1.0e-10)
                for (c_k, cp_nm) in enumerate(r_cp)
                    our_ck = findfirst(==(cp_nm), cn.continuous_parents)
                    qd = length(ints_ours)
                    sl = reshape(
                        cn.coefficients[(1 + (our_ck - 1) * qd):(our_ck * qd)],
                        size(cn.intercepts)
                    )
                    if cn.discrete_parents != r_dp && length(r_dp) > 1
                        perm = Tuple(
                            Int[
                                findfirst(==(p), cn.discrete_parents)
                                    for p in r_dp
                            ]
                        )
                        sl = permutedims(sl, perm)
                    end
                    @test isapprox(
                        vec(sl), as_fltvec(rp["coefficients_by_parent"][c_k]);
                        atol = 1.0e-10
                    )
                end
            end
        end
    end

    # ==========================================================================
    # 5. Python scipy/numpy reference benchmarks
    # ==========================================================================
    @testset "Python scipy: EM, Gaussian joint, Copula BN, IDM Credal, MDL" begin
        # 5a. EM on incomplete data (MLE & MAP iss=2)
        em_sec = py_fix["em_incomplete"]
        raw_codes = em_sec["codes_zero_based"]
        n_em = length(raw_codes)
        cmat = Matrix{Int}(undef, n_em, 3)
        for i in 1:n_em, j in 1:3
            v = Int(raw_codes[i][j])
            cmat[i, j] = v < 0 ? 0 : (v + 1)
        end
        ds_em = DiscreteDataset([:A, :B, :C], [[:a0, :a1], [:b0, :b1], [:c0, :c1]], cmat)
        dag_em = BNGraph([:A, :B, :C], [:A => :B, :B => :C])

        fit_em_mle = fit_bn_em(
            dag_em, ds_em; iss = 0.0, max_iter = 200, tol = 1.0e-10,
            init = :uniform
        )
        @test isapprox(fit_em_mle.loglik, em_sec["mle"]["final_ll"]; atol = 1.0e-9)
        @test isapprox(fit_em_mle.cpts[:A].probs, Float64.(em_sec["mle"]["pA"]); atol = 1.0e-8)
        ref_pB = reduce(vcat, [Float64.(r)' for r in em_sec["mle"]["pB"]])
        ref_pC = reduce(vcat, [Float64.(r)' for r in em_sec["mle"]["pC"]])
        @test isapprox(fit_em_mle.cpts[:B].probs, ref_pB; atol = 1.0e-8)
        @test isapprox(fit_em_mle.cpts[:C].probs, ref_pC; atol = 1.0e-8)

        fit_em_map = fit_bn_em(
            dag_em, ds_em; iss = 2.0, max_iter = 200, tol = 1.0e-10,
            init = :uniform
        )
        @test isapprox(fit_em_map.loglik, em_sec["map_iss2"]["final_ll"]; atol = 1.0e-9)
        @test isapprox(
            fit_em_map.cpts[:A].probs, Float64.(em_sec["map_iss2"]["pA"]);
            atol = 1.0e-8
        )

        # 5b. Gaussian BN exact induced joint MVN
        gj = py_fix["gaussian_joint"]
        nms5 = [:X1, :X2, :X3, :X4, :X5]
        B_rows = gj["B"]
        b0 = Float64.(gj["beta0"])
        sds5 = Float64.(gj["sds"])
        edges5 = Pair{Symbol, Symbol}[]
        nodes5 = Dict{Symbol, GaussianNodeFit}()
        for i in 1:5
            pa_sym = Symbol[]
            pa_c = Float64[]
            for j in 1:5
                val = Float64(B_rows[i][j])
                if val != 0.0
                    push!(edges5, nms5[j] => nms5[i])
                    push!(pa_sym, nms5[j])
                    push!(pa_c, val)
                end
            end
            nodes5[nms5[i]] = GaussianNodeFit(
                nms5[i], pa_sym, b0[i], pa_c, sds5[i],
                sds5[i], 100
            )
        end
        gfit5 = GaussianBNFit(
            BNGraph(nms5, edges5), nodes5, 100, 0.0, 0.0,
            Dict{Symbol, Any}()
        )
        jt5 = gaussian_bn_joint(gfit5)
        ref_mu5 = Float64.(gj["mean"])
        ref_cov5 = reduce(vcat, [Float64.(r)' for r in gj["cov"]])
        @test isapprox(jt5.mean, ref_mu5; atol = 1.0e-12)
        @test isapprox(jt5.cov, ref_cov5; atol = 1.0e-12)

        # 5c. Gaussian Copula BN (van der Waerden scores + correlation matrix)
        cop_sec = py_fix["copula_bn"]
        X_rows = cop_sec["X"]
        X_mat = reduce(vcat, [Float64.(r)' for r in X_rows])
        cop_ds = ContinuousDataset(X_mat, [:X1, :X2, :X3])
        dag_cop = BNGraph([:X1, :X2, :X3], [:X1 => :X2, :X2 => :X3])
        cop_fit = fit_copula_bn(dag_cop, cop_ds; score_method = :van_der_waerden)
        @test isapprox(
            cop_fit.gaussian_bn.nodes[:X2].coefficients[1],
            cop_sec["chain_params"]["X2"]["slope"]; atol = 1.0e-11
        )
        @test isapprox(
            cop_fit.gaussian_bn.nodes[:X3].sd,
            cop_sec["chain_params"]["X3"]["sd"]; atol = 1.0e-11
        )
        ref_R = reduce(vcat, [Float64.(r)' for r in cop_sec["copula_correlation"]])
        @test isapprox(copula_correlation(cop_fit), ref_R; atol = 1.0e-11)

        # 5d. IDM Credal BN exact strong-extension marginal & conditional bounds
        cred_sec = py_fix["credal_idm"]
        cr_rows = cred_sec["rows_zero_based"]
        cr_mat = Matrix{Int}(undef, length(cr_rows), 3)
        for i in eachindex(cr_rows), j in 1:3
            cr_mat[i, j] = Int(cr_rows[i][j]) + 1
        end
        ds_cr = DiscreteDataset([:A, :B, :C], [[:a0, :a1], [:b0, :b1], [:c0, :c1]], cr_mat)
        dag_cr = BNGraph([:A, :B, :C], [:A => :B, :B => :C])

        for (s_val, key) in [(1.0, "s1"), (2.0, "s2")]
            cbn = fit_credal_bn(dag_cr, ds_cr; s = s_val)
            b_ref = cred_sec[key]["bounds"]
            mc = credal_marginal_bounds(cbn, :C)
            pa_ev = credal_marginal_bounds(cbn, :A; evidence = Dict(:C => :c1))
            @test mc.exact && pa_ev.exact
            @test isapprox(mc.lower, Float64.(b_ref["marginal_C_lower"]); atol = 1.0e-12)
            @test isapprox(mc.upper, Float64.(b_ref["marginal_C_upper"]); atol = 1.0e-12)
            @test isapprox(
                pa_ev.lower, Float64.(b_ref["posterior_A_given_C_lower"]);
                atol = 1.0e-12
            )
            @test isapprox(
                pa_ev.upper, Float64.(b_ref["posterior_A_given_C_upper"]);
                atol = 1.0e-12
            )
        end

        # 5e. Fayyad-Irani supervised entropy-MDL exact cutpoints
        mdl_sec = py_fix["fayyad_irani_mdl"]
        for key in ("two_class", "three_class")
            xs = Float64.(mdl_sec[key]["x"])
            ys = Symbol.(["c$(y)" for y in mdl_sec[key]["y"]])
            res_mdl = discretize_data(
                ContinuousDataset(reshape(xs, :, 1), [:X]);
                method = :mdl, target = ys
            )
            our_cuts = res_mdl.breaks[:X][2:(end - 1)]
            ref_cuts = Float64.(mdl_sec[key]["cuts"])
            @test length(our_cuts) == length(ref_cuts)
            @test isapprox(our_cuts, ref_cuts; atol = 1.0e-12)
        end
    end
end
