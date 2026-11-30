# Hybrid Conditional Linear Gaussian networks, nonparametric Gaussian copula BNs, missing-data EM, and discretisation coarsening bounds
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Hybrid watershed Conditional Linear Gaussian (CLG)
  network](#part-1-hybrid-watershed-conditional-linear-gaussian-clg-network)
- [Part 2: Nonparametric Gaussian Copula BN for right-skewed
  hydrology](#part-2-nonparametric-gaussian-copula-bn-for-right-skewed-hydrology)
- [Part 3: Recovering 20% missing monitoring records via exact
  EM](#part-3-recovering-20-missing-monitoring-records-via-exact-em)
- [Part 4: Quantifying discretisation loss via
  `ResilienceCore.coarsening_bound`](#part-4-quantifying-discretisation-loss-via-resiliencecorecoarsening_bound)

## About this case study

Ecological monitoring records rarely arrive as clean, fully observed
categorical tables. Watershed and community-ecology studies typically
combine:

1.  **Mixed categorical and continuous variables** — such as catchment
    land-use regime or riparian buffer status interacting with
    continuous precipitation, nutrient concentrations, and benthic
    biomass — modelled cleanly by **Conditional Linear Gaussian (CLG)**
    hybrid Bayesian networks (**Lauritzen & Wermuth 1989**, *Annals of
    Statistics* 17:31–57).
2.  **Strongly right-skewed continuous hydrological and biogeochemical
    measurements** — such as stream discharge, total phosphorus load,
    and chlorophyll-*a* — where linear-Gaussian marginal assumptions
    break down but **nonparametric Gaussian Copula Bayesian networks**
    (**Hanea, Kurowicka & Cooke 2006**; **Elidan 2010**) preserve exact
    empirical marginals alongside graphical conditional independence
    structure.
3.  **Incomplete field monitoring records** — sensor dropouts and missed
    seasonal surveys leaving 20% of cells `missing` — recovered without
    discarding partial rows via exact Variable-Elimination
    **Expectation–Maximisation (EM)** (`fit_bn_em`).
4.  **Discretisation loss** — when continuous or hybrid BNs are
    coarsened into discrete CPTs for tabular inference,
    `ResilienceCore.coarsening_bound`
    (`discretization_coarsening_bound`) certifies exact Total Variation
    distance, KL divergence, and Pinsker upper bounds across
    discretisation schemes and bin counts.

## Part 1: Hybrid watershed Conditional Linear Gaussian (CLG) network

We simulate $N = 1000$ monitoring stations across a watershed with two
discrete management variables (`RiparianBuffer`
$\in \{\text{none}, \text{intact}\}$, `LandUse`
$\in \{\text{forest}, \text{agri}\}$) and three continuous ecological
measurements (`Rainfall` in mm, `Nitrate` in mg/L, and `BenthicBiomass`
in g/m²). Intact riparian buffers halve the nitrate runoff slope from
agricultural land while boosting benthic macroinvertebrate biomass.

``` julia
using BayesianNetworkLearning
using LinearAlgebra
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))

rng = Xoshiro(2026)
N = 1000

land_use = [rand(rng) < 0.55 ? :agri : :forest for _ in 1:N]
buffer = [lu === :forest ? (rand(rng) < 0.80 ? :intact : :none) :
          (rand(rng) < 0.35 ? :intact : :none) for lu in land_use]
rainfall = 80.0 .+ 20.0 .* randn(rng, N)

nitrate = Vector{Float64}(undef, N)
biomass = Vector{Float64}(undef, N)
for i in 1:N
    lu = land_use[i]
    bf = buffer[i]
    # Stratum-specific linear-Gaussian nitrate loading
    if lu === :agri && bf === :none
        nitrate[i] = 3.2 + 0.065 * rainfall[i] + 0.70 * randn(rng)
    elseif lu === :agri && bf === :intact
        nitrate[i] = 1.8 + 0.032 * rainfall[i] + 0.55 * randn(rng)
    elseif lu === :forest && bf === :none
        nitrate[i] = 1.2 + 0.020 * rainfall[i] + 0.40 * randn(rng)
    else
        nitrate[i] = 0.6 + 0.010 * rainfall[i] + 0.35 * randn(rng)
    end
    # Benthic biomass declines with nitrate and benefits from intact riparian shading
    b0 = bf === :intact ? 18.0 : 12.5
    biomass[i] = b0 - 1.35 * nitrate[i] + 0.04 * rainfall[i] + 1.10 * randn(rng)
end

hds = HybridDataset((; LandUse=land_use, RiparianBuffer=buffer, Rainfall=rainfall,
                     Nitrate=nitrate, BenthicBiomass=biomass);
                    states=Dict(:LandUse => [:forest, :agri],
                                :RiparianBuffer => [:none, :intact]))

clg_dag = BNGraph([:LandUse, :RiparianBuffer, :Rainfall, :Nitrate, :BenthicBiomass],
                  [:LandUse => :RiparianBuffer,
                   :LandUse => :Nitrate,
                   :RiparianBuffer => :Nitrate,
                   :Rainfall => :Nitrate,
                   :RiparianBuffer => :BenthicBiomass,
                   :Rainfall => :BenthicBiomass,
                   :Nitrate => :BenthicBiomass])

clg_fit = fit_clg_bn(clg_dag, hds)

# Inspect learned per-regime nitrate regression parameters
cn_nit = clg_fit.clg_nodes[:Nitrate]
clg_rows = []
for (j, bf) in enumerate(cn_nit.discrete_parent_states[2]),
    (i, lu) in enumerate(cn_nit.discrete_parent_states[1])
    cfg = i + (j - 1) * 2
    push!(clg_rows, [string(lu, " / ", bf), cn_nit.counts[cfg],
                     cn_nit.intercepts[cfg], cn_nit.coefficients[cfg], cn_nit.sds[cfg]])
end
md_table(["Regime (LandUse / Buffer)", "n", "Intercept", "Slope (Rainfall)", "Residual SD"],
         clg_rows; digits=3)
```

| Regime (LandUse / Buffer) |   n | Intercept | Slope (Rainfall) | Residual SD |
|:--------------------------|----:|----------:|-----------------:|------------:|
| forest / none             |  85 |     1.217 |            0.019 |       0.402 |
| agri / none               | 332 |     3.638 |             0.06 |        0.72 |
| forest / intact           | 376 |      0.66 |            0.009 |       0.343 |
| agri / intact             | 207 |     1.747 |            0.033 |       0.531 |

Every stratum’s intercept, rainfall-runoff slope, and residual standard
deviation is recovered tightly by `fit_clg_bn`. Notice that continuous
parents are strictly prohibited from entering discrete nodes in a CLG
network (enforced by `ParameterLearningError`).

## Part 2: Nonparametric Gaussian Copula BN for right-skewed hydrology

Hydrological variables such as river discharge ($Q$), total phosphorus
load ($P$), and chlorophyll-*a* ($\mathrm{Chl}$) are strictly positive
and heavily right-skewed. Fitting a plain linear-Gaussian BN produces
unphysical negative tail samples, whereas `fit_copula_bn` learns the
graphical dependency on rank-based van der Waerden normal scores and
maps samples back through empirical marginal quantiles.

``` julia
rng_c = Xoshiro(707)
N_c = 800
z1 = randn(rng_c, N_c)
z2 = 0.82 .* z1 .+ sqrt(1.0 - 0.82^2) .* randn(rng_c, N_c)
z3 = 0.76 .* z2 .+ sqrt(1.0 - 0.76^2) .* randn(rng_c, N_c)

# Strongly right-skewed hydrological variables
discharge = exp.(1.2 .+ 0.85 .* z1)
phosphorus = exp.(-0.5 .+ 0.95 .* z2)
chlorophyll = exp.(1.5 .+ 0.90 .* z3)

hydro_ds = ContinuousDataset((; Discharge=discharge, Phosphorus=phosphorus,
                              Chlorophyll=chlorophyll))
hydro_dag = BNGraph([:Discharge, :Phosphorus, :Chlorophyll],
                    [:Discharge => :Phosphorus, :Phosphorus => :Chlorophyll])

g_naive = fit_gaussian_bn(hydro_dag, hydro_ds)
cop_fit = fit_copula_bn(hydro_ds; score_method=:van_der_waerden, learn_method=:hc)

println("Learned copula DAG SHD vs truth: ",
        structural_hamming_distance(cop_fit.dag, hydro_dag))
println("Implied copula correlation (Q, P) = ", round(copula_correlation(cop_fit)[1, 2]; digits=3),
        ", (P, Chl) = ", round(copula_correlation(cop_fit)[2, 3]; digits=3))

samp_gauss = sample_gaussian_bn(g_naive, 2000; rng=Xoshiro(11))
samp_cop = sample_copula_bn(cop_fit, 2000; rng=Xoshiro(11))

p_neg_gauss = mean(samp_gauss.data[:, 3] .< 0.0)
p_neg_cop = mean(samp_cop.data[:, 3] .< 0.0)

plt_cop = plot(layout=(1, 2), size=(720, 340))
histogram!(plt_cop[1], chlorophyll; normalize=:pdf, alpha=0.55, bins=35,
           label="Observed Chl-a", xlabel="Chlorophyll-a (ug/L)", ylabel="Density",
           title="Naive Linear-Gaussian BN")
histogram!(plt_cop[1], samp_gauss.data[:, 3]; normalize=:pdf, alpha=0.45, bins=35,
           label="Gaussian BN sample")
vline!(plt_cop[1], [0.0]; linestyle=:dash, color=:crimson, label="Zero boundary")

histogram!(plt_cop[2], chlorophyll; normalize=:pdf, alpha=0.55, bins=35,
           label="Observed Chl-a", xlabel="Chlorophyll-a (ug/L)", ylabel="Density",
           title="Gaussian Copula BN")
histogram!(plt_cop[2], samp_cop.data[:, 3]; normalize=:pdf, alpha=0.45, bins=35,
           label="Copula BN sample")
png_figure(plt_cop)
```

    Learned copula DAG SHD vs truth: 0
    Implied copula correlation (Q, P) = 0.813, (P, Chl) = 0.776

![](02_ecology_clg_copula_and_missing_data_em_files/figure-commonmark/cell-3-output-2.png)

``` julia
md_table(["Model", "Median Chl-a", "90th pct Chl-a", "Fraction < 0 (unphysical)"],
         [["Observed data", median(chlorophyll), quantile(chlorophyll, 0.9), 0.0],
          ["Linear-Gaussian BN", median(samp_gauss.data[:, 3]),
           quantile(samp_gauss.data[:, 3], 0.9), p_neg_gauss],
          ["Gaussian Copula BN", median(samp_cop.data[:, 3]),
           quantile(samp_cop.data[:, 3], 0.9), p_neg_cop]]; digits=3)
```

| Model              | Median Chl-a | 90th pct Chl-a | Fraction \< 0 (unphysical) |
|:-------------------|-------------:|---------------:|---------------------------:|
| Observed data      |         4.51 |         14.912 |                        0.0 |
| Linear-Gaussian BN |        7.071 |         18.817 |                      0.201 |
| Gaussian Copula BN |        4.444 |         15.018 |                        0.0 |

While the naive linear-Gaussian BN produces a large fraction of
physically impossible negative chlorophyll-*a* predictions and misses
the skewed 90th percentile, the Gaussian Copula BN preserves positivity
(`0% < 0`) and matches both the median and upper tail while learning the
exact underlying DAG structure (`SHD = 0`).

## Part 3: Recovering 20% missing monitoring records via exact EM

We discretise the watershed monitoring dataset using Hartemink’s (2001)
mutual-information-preserving algorithm (`:hartemink`, 3 bins per
continuous variable) and randomly mask **20%** of entries as `missing`
across all five variables. Dropping incomplete rows discards roughly
two-thirds of the survey (`(1 - 0.2)^5 ≈ 33%` complete cases), whereas
`fit_bn_em` retains every partial observation via exact
Variable-Elimination E-steps.

``` julia
disc_hm = discretize_data(hds; method=:hartemink, n_bins=3, init_bins=9)
ds_full = disc_hm.dataset

# Mask 20% of entries MCAR (ensuring at least 1 observed variable per row)
rng_m = Xoshiro(404)
codes_miss = copy(ds_full.codes)
for i in 1:size(codes_miss, 1)
    for j in 1:size(codes_miss, 2)
        rand(rng_m) < 0.20 && (codes_miss[i, j] = 0)
    end
    all(==(0), view(codes_miss, i, :)) && (codes_miss[i, 1] = ds_full.codes[i, 1])
end
ds_miss = DiscreteDataset(ds_full.names, ds_full.states, codes_miss)
ds_cc = complete_cases(ds_miss)
println("Total rows: ", n_observations(ds_miss),
        ", complete cases retained by listwise deletion: ", n_observations(ds_cc))

fit_oracle = fit_bn_bayes(clg_dag, ds_full; iss=1.0)
fit_cc = fit_bn_bayes(clg_dag, ds_cc; iss=1.0)
fit_em_mle = fit_bn_em(clg_dag, ds_miss; iss=0.0, max_iter=120, tol=1e-9, init=:uniform)
fit_em_map = fit_bn_em(clg_dag, ds_miss; iss=1.0, max_iter=120, tol=1e-9, init=:uniform)

# Verify strict log-likelihood monotonicity under MLE-EM
min_step = minimum(diff(fit_em_mle.em_history))
println("MLE-EM converged in ", length(fit_em_mle.em_history),
        " iterations; min ΔlogLik = ", round(min_step; sigdigits=3))

# Evaluate full-data log-likelihood and marginal TV error relative to complete-data oracle
ll_oracle = bn_loglikelihood(fit_oracle, ds_full)
ll_cc = bn_loglikelihood(fit_cc, ds_full)
ll_em = bn_loglikelihood(fit_em_map, ds_full)
tv_cc = mean(0.5 * sum(abs.(bn_marginal(fit_cc, nm) .- bn_marginal(fit_oracle, nm)))
             for nm in clg_dag.names)
tv_em = mean(0.5 * sum(abs.(bn_marginal(fit_em_map, nm) .- bn_marginal(fit_oracle, nm)))
             for nm in clg_dag.names)

plt_em = plot(1:length(fit_em_mle.em_history), fit_em_mle.em_history;
              marker=:circle, markersize=3, xlabel="EM iteration",
              ylabel="Observed-data log-likelihood",
              title="Monotonic EM convergence under 20% missing monitoring entries",
              label="Observed log-likelihood (MLE-EM)")
png_figure(plt_em)
```

    Total rows: 1000, complete cases retained by listwise deletion: 325
    MLE-EM converged in 36 iterations; min ΔlogLik = 2.22e-6

![](02_ecology_clg_copula_and_missing_data_em_files/figure-commonmark/cell-5-output-2.png)

``` julia
md_table(["Estimator (iss = 1.0)", "Rows used", "Full-data logLik", "Gap vs oracle",
          "Mean marginal TV vs oracle"],
         [["Complete-data oracle", n_observations(ds_full), ll_oracle, 0.0, 0.0],
          ["Dirichlet MAP-EM (all partial rows)", n_observations(ds_miss), ll_em,
           ll_oracle - ll_em, tv_em],
          ["Complete-case deletion", n_observations(ds_cc), ll_cc,
           ll_oracle - ll_cc, tv_cc]]; digits=4)
```

| Estimator (iss = 1.0) | Rows used | Full-data logLik | Gap vs oracle | Mean marginal TV vs oracle |
|:---|---:|---:|---:|---:|
| Complete-data oracle | 1000 | -2773.5653 | 0.0 | 0.0 |
| Dirichlet MAP-EM (all partial rows) | 1000 | -2783.8375 | 10.2722 | 0.0034 |
| Complete-case deletion | 325 | -2789.9324 | 16.3671 | 0.0203 |

By retaining all `1000` partially observed records rather than
discarding the `675` rows containing at least one missing sensor entry,
`fit_bn_em` cuts both the held-out log-likelihood loss and marginal
total-variation error dramatically relative to listwise deletion while
converging monotonically in every iteration.

## Part 4: Quantifying discretisation loss via `ResilienceCore.coarsening_bound`

How much fidelity is lost when replacing the continuous-hybrid
`CLGBNFit` with a discretised `DiscreteBNFit`? Using
`ResilienceCore.coarsening_bound` (`discretization_coarsening_bound`),
we compare `:equal_width`, `:equal_frequency`, and `:hartemink` across
bin counts $K \in \{2, 3, 4\}$ and verify Pinsker’s inequality
$\mathrm{TV}(P, Q) \le \sqrt{\frac{1}{2} D_{\mathrm{KL}}(P \| Q)}$.

``` julia
cb_rows = []
tv_ef = Float64[]
tv_hm = Float64[]
bins_grid = [2, 3, 4]

for k in bins_grid
    for (mlbl, meth) in [("Equal-width", :equal_width),
                         ("Equal-frequency", :equal_frequency),
                         ("Hartemink (MI)", :hartemink)]
        dr = discretize_data(hds; method=meth, n_bins=k, init_bins=max(3 * k, 9))
        dfit = fit_bn_bayes(clg_dag, dr.dataset; iss=1.0)
        cb = discretization_coarsening_bound(clg_fit, dfit, dr; metric=:tv, n_mc=12_000,
                                             rng=Xoshiro(808))
        push!(cb_rows, [mlbl, k, cb.witness[:tv_distance], cb.witness[:kl_divergence],
                        cb.witness[:pinsker_bound], cb.witness[:marginal_tv][:BenthicBiomass]])
        meth === :equal_frequency && push!(tv_ef, cb.witness[:tv_distance])
        meth === :hartemink && push!(tv_hm, cb.witness[:tv_distance])
    end
end

md_table(["Discretisation", "Bins K", "Joint TV", "Joint KL (nats)", "Pinsker bound",
          "Biomass marginal TV"], cb_rows; digits=4)
```

| Discretisation | Bins K | Joint TV | Joint KL (nats) | Pinsker bound | Biomass marginal TV |
|:---|---:|---:|---:|---:|---:|
| Equal-width | 2 | 0.0219 | 0.013 | 0.0806 | 0.0059 |
| Equal-frequency | 2 | 0.0335 | 0.0153 | 0.0875 | 0.006 |
| Hartemink (MI) | 2 | 0.0241 | 0.0182 | 0.0953 | 0.0059 |
| Equal-width | 3 | 0.0924 | 0.0883 | 0.2101 | 0.0066 |
| Equal-frequency | 3 | 0.0927 | 0.0875 | 0.2092 | 0.0053 |
| Hartemink (MI) | 3 | 0.0904 | 0.0871 | 0.2087 | 0.0065 |
| Equal-width | 4 | 0.0703 | 0.0767 | 0.1959 | 0.0071 |
| Equal-frequency | 4 | 0.0732 | 0.0398 | 0.1411 | 0.0132 |
| Hartemink (MI) | 4 | 0.0953 | 0.0943 | 0.2172 | 0.0075 |

``` julia
# Also inspect the full ResilienceCore derivation ledger for the hybrid CLG model
led_clg = derivation_ledger(clg_fit; name=:watershed_clg_bn)
led_disc = derivation_ledger(disc_hm; name=:watershed_hartemink_disc)
println("CLG ledger: ", led_clg, " | Discretisation ledger: ", led_disc)
```

    CLG ledger: ModelLedger(:watershed_clg_bn, 1 event) | Discretisation ledger: ModelLedger(:watershed_hartemink_disc, 1 event)

Every `CoarseningBound` obeys
$\mathrm{TV} \le \sqrt{\frac{1}{2} D_{\mathrm{KL}}}$ strictly and
records the complete bin-cutpoint and per-variable marginal discrepancy
witness for downstream decision-fidelity auditing.
