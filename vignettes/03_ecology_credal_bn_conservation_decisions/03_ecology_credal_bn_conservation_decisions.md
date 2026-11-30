# Imprecise Dirichlet Credal Bayesian networks for small-sample conservation decisions (Walley 1996; Zaffalon 2002; Marcot et al. 2006)
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Small-sample amphibian persistence BN ($N = 24$ wetland
  sites)](#part-1-small-sample-amphibian-persistence-bn-n--24-wetland-sites)
- [Part 2: Propagating imprecision $s$ into
  `DecisionAnalysis.CredalSet`](#part-2-propagating-imprecision-s-into-decisionanalysiscredalset)
- [Part 3: Exact rational credal sets and the value of additional field
  sampling](#part-3-exact-rational-credal-sets-and-the-value-of-additional-field-sampling)

## About this case study

Conservation managers rarely enjoy thousands of survey records for
threatened species. Often only $N = 15\text{–}30$ field sites have been
monitored, leaving conditional probability tables (CPTs) of a
species-persistence Bayesian network deeply uncertain. Standard MLE or
single-prior Bayesian CPTs collapse this epistemic ambiguity into a
single point distribution, which can overconfidently endorse
high-variance management actions.

**Walley (1996)** (*JRSS-B* 58:3–57) and **Zaffalon (2002)** (*Journal
of Statistical Planning and Inference* 105:5–21) resolved this problem
through the **Imprecise Dirichlet Model (IDM)** and **Credal Bayesian
networks**: instead of committing to one Dirichlet prior, the IDM
considers the entire convex polytope of Dirichlet priors with equivalent
sample size $s > 0$, yielding exact lower and upper conditional
probability intervals:

$$\underline{P}(x_k \mid \pi) = \frac{n_{k,\pi}}{N_\pi + s}, \qquad
\overline{P}(x_k \mid \pi) = \frac{n_{k,\pi} + s}{N_\pi + s}.$$

This case study builds a small-sample threatened-amphibian habitat
Bayesian network ($N = 24$ wetland survey sites), fits its IDM Credal BN
with `fit_credal_bn`, propagates exact strong-extension probability
bounds (`credal_marginal_bounds`) across imprecision levels
$s \in [0.25, 8.0]$, and lifts those credal sets directly into
**`DecisionAnalysis.CredalSet`** (`to_credal_set`,
`credal_marginal_set`) to compare conservation recommendations under
`MaxExpectedUtility`, `GammaMaximin`, `SmoothAmbiguity`, and
`EAdmissible`.

## Part 1: Small-sample amphibian persistence BN ($N = 24$ wetland sites)

We model a threatened pond-breeding amphibian across three ecological
variables:

- `Hydroperiod` (`short`, `long`): seasonal pond water persistence.
- `InvasiveFish` (`absent`, `present`): predatory fish colonisation
  (more common in permanent/long-hydroperiod ponds).
- `Occupancy` (`extinct`, `declining`, `viable`): amphibian population
  status governed jointly by `Hydroperiod` and `InvasiveFish`.

``` julia
using BayesianNetworkLearning
using DecisionAnalysis
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))

# 24 surveyed wetland sites (realistic small-sample ecological monitoring record)
sites = vcat(
    # Long hydroperiod, no invasive fish (9 sites): mostly viable
    fill((:long, :absent, :viable), 6),
    fill((:long, :absent, :declining), 2),
    fill((:long, :absent, :extinct), 1),
    # Long hydroperiod, invasive fish present (6 sites): strong predation pressure
    fill((:long, :present, :viable), 1),
    fill((:long, :present, :declining), 2),
    fill((:long, :present, :extinct), 3),
    # Short hydroperiod, no invasive fish (7 sites): desiccation risk
    fill((:short, :absent, :viable), 2),
    fill((:short, :absent, :declining), 3),
    fill((:short, :absent, :extinct), 2),
    # Short hydroperiod, invasive fish present (2 sites): double jeopardy
    fill((:short, :present, :declining), 1),
    fill((:short, :present, :extinct), 1),
)

amphib_ds = DiscreteDataset(
    (; Hydroperiod=[r[1] for r in sites],
       InvasiveFish=[r[2] for r in sites],
       Occupancy=[r[3] for r in sites]);
    states=Dict(:Hydroperiod => [:short, :long],
                :InvasiveFish => [:absent, :present],
                :Occupancy => [:extinct, :declining, :viable]),
)

amphib_dag = BNGraph([:Hydroperiod, :InvasiveFish, :Occupancy],
                     [:Hydroperiod => :InvasiveFish,
                      :Hydroperiod => :Occupancy,
                      :InvasiveFish => :Occupancy])

# Compare precise Bayesian fit (iss = 1) against IDM Credal BN (s = 2)
fit_precise = fit_bn_bayes(amphib_dag, amphib_ds; iss=1.0)
cbn_s2 = fit_credal_bn(amphib_dag, amphib_ds; s=2.0)

# Exact strong-extension marginal bounds on Occupancy, and conditional bounds for a
# newly surveyed wetland with long hydroperiod and invasive fish present
marg_all = credal_marginal_bounds(cbn_s2, :Occupancy)
marg_inv = credal_marginal_bounds(cbn_s2, :Occupancy;
                                  evidence=Dict(:Hydroperiod => :long,
                                                :InvasiveFish => :present))
p_prec_inv = bn_marginal(fit_precise, :Occupancy;
                         evidence=Dict(:Hydroperiod => :long,
                                       :InvasiveFish => :present))

rows_bnd = [
    [String(st), p_prec_inv[i], marg_inv.lower[i], marg_inv.upper[i],
     marg_inv.upper[i] - marg_inv.lower[i]]
    for (i, st) in enumerate(marg_inv.states)
]
md_table(["Occupancy state (long + fish)", "Bayes (iss=1)", "IDM lower (s=2)",
          "IDM upper (s=2)", "Interval width"], rows_bnd; digits=3)
```

| Occupancy state (long + fish) | Bayes (iss=1) | IDM lower (s=2) | IDM upper (s=2) | Interval width |
|:---|---:|---:|---:|---:|
| extinct | 0.493 | 0.375 | 0.625 | 0.25 |
| declining | 0.333 | 0.25 | 0.5 | 0.25 |
| viable | 0.173 | 0.125 | 0.375 | 0.25 |

Because only $N_\pi = 6$ sites had `(long, present)`, the IDM interval
on `:extinct` spans `[0.375, 0.625]` (width `0.25`) — quantifying
epistemic data scarcity directly rather than hiding it behind a single
point estimate.

## Part 2: Propagating imprecision $s$ into `DecisionAnalysis.CredalSet`

Consider a manager choosing among three conservation actions for a newly
discovered long-hydroperiod wetland where invasive fish have not yet
been surveyed (`evidence = Dict(:Hydroperiod => :long)`):

1.  **`aggressive_translocation`**: introduce captive-reared frogs
    immediately — very high payoff (`+100`) if the site turns out
    `:viable`, moderate (`+35`) if `:declining`, but a costly failure
    (`-45`) if the site is `:extinct`/unsuitable.
2.  **`hedged_habitat_buffer`**: restore riparian wetland complexity and
    install fish barriers — balanced, resilient payoff (`+62`, `+54`,
    `+28`) across all three states.
3.  **`targeted_eDNA_survey`**: defer translocation and invest in an
    eDNA & habitat survey first — modest guaranteed baseline payoff
    (`+48`, `+48`, `+44`) preserving option value under deep ambiguity.

We lift the exact propagated credal set over `Occupancy` given
`Hydroperiod = :long` straight into `DecisionAnalysis.CredalSet` via
`credal_marginal_set` and sweep the IDM imprecision parameter
$s \in [0.25, 8.0]$.

``` julia
actions = [:aggressive_translocation, :hedged_habitat_buffer, :targeted_eDNA_survey]
states_occ = [:extinct, :declining, :viable]
payoff_mat = [
    -45.0   35.0  100.0;   # aggressive_translocation
     28.0   54.0   62.0;   # hedged_habitat_buffer
     44.0   48.0   48.0;   # targeted_eDNA_survey
]
payoffs = PayoffTable(actions, states_occ, payoff_mat)

# Precise Bayesian baseline (MaxExpectedUtility under iss = 1)
p_long_prec = bn_marginal(fit_precise, :Occupancy; evidence=Dict(:Hydroperiod => :long))
prob_prec = DecisionProblem(payoffs, FiniteBelief(states_occ, p_long_prec))
res_meu = decide(prob_prec, MaxExpectedUtility())
println("Precise Bayes (iss=1) MaxExpectedUtility choice: ", res_meu.chosen,
        " (scores = ", round.(res_meu.scores; digits=2), ")")

s_grid = [0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0]
lo_scores = zeros(length(s_grid), length(actions))
hi_scores = zeros(length(s_grid), length(actions))
sweep_rows = []

for (si, s_val) in enumerate(s_grid)
    cbn = fit_credal_bn(amphib_dag, amphib_ds; s=s_val)
    cs = credal_marginal_set(cbn, :Occupancy; evidence=Dict(:Hydroperiod => :long))
    prob = DecisionProblem(payoffs, cs)

    r_gm = decide(prob, GammaMaximin())
    r_sa = decide(prob, DecisionRule(SmoothAmbiguity(0.08)))
    r_ea = decide(prob, EAdmissible())
    lo_u = aggregate(LowerExpectation(), prob)
    hi_u = aggregate(UpperExpectation(), prob)
    lo_scores[si, :] .= lo_u
    hi_scores[si, :] .= hi_u

    push!(sweep_rows, [s_val, length(extreme_points(cs)),
                       first(r_gm.chosen), first(r_sa.chosen),
                       r_ea.chosen,
                       round(lo_u[1]; digits=1), round(lo_u[2]; digits=1),
                       round(lo_u[3]; digits=1)])
end

md_table(["IDM s", "Vertices", "GammaMaximin", "SmoothAmbiguity(0.08)", "E-Admissible",
          "Lower E[trans]", "Lower E[buffer]", "Lower E[survey]"], sweep_rows; digits=2)
```

    Precise Bayes (iss=1) MaxExpectedUtility choice: [:hedged_habitat_buffer] (scores = [43.55, 50.71, 46.92])

| IDM s | Vertices | GammaMaximin | SmoothAmbiguity(0.08) | E-Admissible | Lower E\[trans\] | Lower E\[buffer\] | Lower E\[survey\] |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 18 | `hedged_habitat_buffer` | `hedged_habitat_buffer` | `hedged_habitat_buffer` | 40.7 | 50.0 | 46.8 |
| 0.5 | 18 | `hedged_habitat_buffer` | `hedged_habitat_buffer` | `hedged_habitat_buffer` | 37.6 | 49.2 | 46.7 |
| 1.0 | 18 | `hedged_habitat_buffer` | `hedged_habitat_buffer` | `hedged_habitat_buffer` | 32.0 | 47.8 | 46.6 |
| 2.0 | 18 | `targeted_eDNA_survey` | `hedged_habitat_buffer` | `aggressive_translocation`, `hedged_habitat_buffer`, `targeted_eDNA_survey` | 22.5 | 45.4 | 46.2 |
| 4.0 | 18 | `targeted_eDNA_survey` | `hedged_habitat_buffer` | `aggressive_translocation`, `hedged_habitat_buffer`, `targeted_eDNA_survey` | 8.6 | 41.9 | 45.8 |
| 6.0 | 18 | `targeted_eDNA_survey` | `hedged_habitat_buffer` | `aggressive_translocation`, `hedged_habitat_buffer`, `targeted_eDNA_survey` | -1.0 | 39.4 | 45.5 |
| 8.0 | 18 | `targeted_eDNA_survey` | `hedged_habitat_buffer` | `aggressive_translocation`, `hedged_habitat_buffer`, `targeted_eDNA_survey` | -8.0 | 37.6 | 45.3 |

``` julia
plt_s = plot(; xlabel="IDM imprecision parameter s",
             ylabel="Expected conservation utility",
             title="Lower & upper expected utilities across IDM imprecision s",
             size=(700, 410))
cols = [:firebrick, :forestgreen, :royalblue]
lbls = ["Aggressive translocation", "Hedged habitat buffer", "Targeted eDNA survey"]
for (a_i, lbl) in enumerate(lbls)
    plot!(plt_s, s_grid, lo_scores[:, a_i]; color=cols[a_i], linewidth=2.5,
          marker=:circle, label=lbl * " (lower E)")
    plot!(plt_s, s_grid, hi_scores[:, a_i]; color=cols[a_i], linewidth=1.3,
          linestyle=:dash, label=lbl * " (upper E)")
end
png_figure(plt_s)
```

![](03_ecology_credal_bn_conservation_decisions_files/figure-commonmark/cell-4-output-1.png)

The decision transition is striking:

- Under a precise single-prior Bayesian BN (and low IDM imprecision
  $s \le 1.0$), `hedged_habitat_buffer` is the **unique** E-admissible,
  `GammaMaximin`, and `SmoothAmbiguity` choice (expected utility
  `50.71`), outperforming both `targeted_eDNA_survey` (`46.92`) and
  `aggressive_translocation` (`43.55`).
- Once epistemic caution reaches Walley’s canonical $s = 2.0$, the lower
  expected utility of `aggressive_translocation` plunges to `22.5` (and
  turns negative for $s \ge 6$), while **`GammaMaximin` switches from
  `hedged_habitat_buffer` (`45.4`) to `targeted_eDNA_survey` (`46.2`)**
  — signalling quantitatively that **gathering more eDNA data**
  dominates immediate physical intervention under small-sample
  ambiguity.
- Simultaneously, the `EAdmissible` set expands from
  `{hedged_habitat_buffer}` to all three actions for $s \ge 2.0$, while
  moderate ambiguity aversion (`SmoothAmbiguity(0.08)`) continues to
  favour `hedged_habitat_buffer`.

## Part 3: Exact rational credal sets and the value of additional field sampling

How fast does additional field sampling shrink the credal uncertainty
intervals? We replicate the empirical proportions at sample sizes
$N \in \{24, 48, 96, 240\}$ (holding $s = 2.0$ fixed) and also verify
exact rational `CredalSet{Rational{Int}}` lifting via
`to_credal_set(cbn, :Occupancy, (:long, :present); exact=true)`.

``` julia
# Exact rational conditional credal set for exact simplex LP verification
cs_exact = to_credal_set(cbn_s2, :Occupancy, (:long, :present); exact=true)
println("Exact rational CredalSet type: ", typeof(cs_exact))
println("Exact vertices at (Hydroperiod=long, InvasiveFish=present):")
for v in extreme_points(cs_exact)
    println("  ", v)
end

# Sample-size shrinkage curve (s = 2.0 fixed)
mults = [1, 2, 4, 10]
n_vals = Int[]
widths_viable = Float64[]
gm_choices = Symbol[]
ea_counts = Int[]

for m in mults
    codes_rep = repeat(amphib_ds.codes, m, 1)
    ds_rep = DiscreteDataset(amphib_ds.names, amphib_ds.states, codes_rep)
    cbn_rep = fit_credal_bn(amphib_dag, ds_rep; s=2.0)
    mb_rep = credal_marginal_bounds(cbn_rep, :Occupancy;
                                    evidence=Dict(:Hydroperiod => :long))
    cs_rep = to_credal_set(mb_rep)
    prob_rep = DecisionProblem(payoffs, cs_rep)
    push!(n_vals, n_observations(ds_rep))
    push!(widths_viable, mb_rep.upper[3] - mb_rep.lower[3])
    push!(gm_choices, first(decide(prob_rep, GammaMaximin()).chosen))
    push!(ea_counts, length(decide(prob_rep, EAdmissible()).chosen))
end

# Record provenance in ResilienceCore
cred_ledger = derivation_ledger(cbn_s2; name=:amphibian_credal_bn)
println("ResilienceCore ledger: ", cred_ledger)

md_table(["Survey sites N", "Viable interval width (s=2)", "GammaMaximin choice",
          "Number of E-admissible actions"],
         [[n_vals[i], widths_viable[i], gm_choices[i], ea_counts[i]]
          for i in eachindex(n_vals)]; digits=3)
```

    Exact rational CredalSet type: CredalSet{Rational{Int64}}
    Exact vertices at (Hydroperiod=long, InvasiveFish=present):
      Rational{Int64}[5//8, 1//4, 1//8]
      Rational{Int64}[3//8, 1//2, 1//8]
      Rational{Int64}[3//8, 1//4, 3//8]
    ResilienceCore ledger: ModelLedger(:amphibian_credal_bn, 1 event)

| Survey sites N | Viable interval width (s=2) | GammaMaximin choice | Number of E-admissible actions |
|:---|---:|---:|---:|
| 24 | 0.255 | `targeted_eDNA_survey` | 3 |
| 48 | 0.145 | `hedged_habitat_buffer` | 1 |
| 96 | 0.077 | `hedged_habitat_buffer` | 1 |
| 240 | 0.032 | `hedged_habitat_buffer` | 1 |

As monitoring sample size grows from $N = 24$ to $N = 240$, the
propagated credal interval width contracts by an order of magnitude,
shrinking the E-admissible set until a single robust conservation policy
emerges.
