# Cross-language validation against R and Python

Independent numerical cross-validation of `BayesianNetworkLearning.jl` against:

1. **R** (`R version 4.6.0 (2026-04-24)`):
   - **`bnlearn` 5.2.1** (`score` across `loglik`, `aic`, `bic`, `bde`, `k2`, `loglik-g`,
     `aic-g`, `bic-g`, `bge`, `loglik-cg`, `aic-cg`, `bic-cg`; `bn.fit` for discrete MLE,
     discrete Bayes `iss = 1` / `iss = 10`, Linear-Gaussian, and hybrid Conditional Linear
     Gaussian `clgaussian.test`; `ci.test` for `mi` ($G^2$), `x2`, and `zf` Fisher-$z$;
     `cpdag`, `vstructs`, `mb`, `dsep`, `shd`; and structure learners `hc`, `tabu`, and
     `pc.stable`).
2. **Python** (`Python 3.9.6`, `numpy` 2.0.2, `scipy` 1.13.1):
   - Independent exact brute-force Expectation–Maximisation on incomplete discrete data
     (both pure MLE `iss = 0` and Dirichlet MAP `iss = 2`), exact Linear-Gaussian joint MVN
     $(I - B)^{-1} \beta_0$ / $(I - B)^{-1} D (I - B)^{-\top}$, rank-based nonparametric
     Gaussian Copula BN normal scores and implied copula correlation matrix, Walley (1996) /
     Zaffalon (2002) Imprecise Dirichlet Model Credal BN extreme points and exact
     strong-extension marginal/conditional probability bounds, and Fayyad & Irani (1993)
     supervised entropy–MDL discretisation cutpoints.

The scripts in this directory write provenance-stamped JSON fixtures into
`test/fixtures/validation/`; `test/test_validation.jl` reads only those JSON fixtures so
`Pkg.test()` stays 100% pure Julia with zero R or Python runtime dependency.

**Licence boundary:** `bnlearn` is licensed under GPL-3, whereas
`BayesianNetworkLearning.jl` is licensed under the MIT licence. Zero R or C source code is
copied or translated; only public API numerical outputs are compared through the fixture
JSON files.

## What is compared

| Quantity | Reference | Script | Fixture |
|:--|:--|:--|:--|
| Discrete `loglik`/`aic`/`bic`/`bde`/`k2`, `bn.fit` (MLE & Bayes `iss`), `ci.test` ($G^2$, $\chi^2$), `hc`, `tabu`, `pc.stable` on `learning.test` (600 rows) | R `bnlearn` 5.2.1 | `validation/bnlearn_reference.R` | `test/fixtures/validation/r_bnlearn_reference.json` |
| Discrete scores, Chickering `cpdag`, `vstructs`, `mb`, `dsep`, and `shd` on Lauritzen–Spiegelhalter `asia` (1000 rows) | R `bnlearn` 5.2.1 | `validation/bnlearn_reference.R` | `test/fixtures/validation/r_bnlearn_reference.json` |
| Gaussian `loglik-g`/`aic-g`/`bic-g`/`bge`, OLS `bn.fit`, Fisher-$z$ `ci.test`, `hc`, `pc.stable` on `gaussian.test` (400 rows) | R `bnlearn` 5.2.1 | `validation/bnlearn_reference.R` | `test/fixtures/validation/r_bnlearn_reference.json` |
| Hybrid CLG `loglik-cg`/`aic-cg`/`bic-cg` and per-configuration OLS/discrete `bn.fit` on `clgaussian.test` (600 rows) | R `bnlearn` 5.2.1 | `validation/bnlearn_reference.R` | `test/fixtures/validation/r_bnlearn_reference.json` |
| Incomplete-data EM (MLE & MAP `iss = 2`), exact Gaussian joint $(\mu, \Sigma)$, Gaussian Copula BN correlation, IDM Credal strong-extension bounds (`s = 1, 2`), Fayyad–Irani MDL cutpoints | Python `numpy` 2.0.2 / `scipy` 1.13.1 | `validation/scipy_bnlearning_reference.py` | `test/fixtures/validation/scipy_bnlearning_reference.json` |

## How to reproduce

From the package root:

```sh
Rscript validation/bnlearn_reference.R
python3 validation/scipy_bnlearning_reference.py
julia +1.13 --project -e 'using Pkg; Pkg.test()'
```

## Results

### 1. R `bnlearn` 5.2.1 versus `BayesianNetworkLearning.jl`

| Benchmark | `BayesianNetworkLearning.jl` | R `bnlearn` 5.2.1 | Max abs. diff | Notes |
|:--|--:|--:|--:|:--|
| `learning.test` `loglik` / `aic` / `bic` | `-2821.441` / `-2862.441` / `-2952.578` | identical | `1.36e-12` | natural log, $k = 41$ free params |
| `learning.test` `bdeu` (`iss=1`, `iss=10`) & `k2` | `-2972.411` / `-2913.496` / `-2906.552` | identical | `3.64e-12` | exact `loggamma` BDeu / K2 |
| `learning.test` `bn.fit` MLE / Bayes (`iss=1`, `iss=10`) | all 6 CPTs | all 6 CPTs | `5.55e-16` | exact posterior mean parity |
| `learning.test` `ci_test` ($G^2$ / `mi` and $\chi^2$ / `x2`) | 5 conditioning queries | `ci.test` | `5.12e-13` | exact statistic, df, and p-value |
| `learning.test` `learn_hc` (`:bic`), `learn_tabu`, `learn_pc` | `SHD = 0` vs `bnlearn` | `hc`, `tabu`, `pc.stable` | `4.55e-13` | identical scores and PC CPDAG |
| `asia` all 6 discrete scores (`loglik`..`k2`) | 6 scores | `score` | `5.00e-12` | 1000 rows, 8 nodes |
| `asia` `cpdag`, `v_structures`, `markov_blanket`, `d_separated`, `shd` | exact structural match | `bnlearn` | `0` | 100% discrete topology parity |
| `gaussian.test` `loglik_g` / `aic_g` / `bic_g` | `-4214.508` / `-4235.508` / `-4277.419` | identical | `4.55e-12` | unbiased residual SD convention |
| `gaussian.test` `bge` (default & `iss_mu=2, iss_w=12`) | `-4314.448` / `-4365.252` | identical | `8.00e-11` | Kuipers, Moffa & Heckerman (2014) |
| `gaussian.test` `fit_gaussian_bn` (all 7 nodes) | intercepts, slopes, SDs | `bn.fit` | `2.79e-14` | QR OLS, exact residual SD |
| `gaussian.test` `ci_test` (`:fisher_z`) & `learn_pc` | 6 queries, `SHD = 0` | `ci.test("zf")`, `pc.stable` | `1.12e-12` | signed Fisher-$z$ statistic |
| `clgaussian.test` `loglik_cg` / `aic_cg` / `bic_cg` | `-2364.367` / `-2415.367` / `-2527.488` | identical | `2.41e-11` | hybrid discrete + CLG scoring |
| `clgaussian.test` `fit_clg_bn` (all 8 hybrid nodes) | CPTs & per-stratum OLS | `bn.fit` | `7.46e-13` | Lauritzen & Wermuth (1989) |

### 2. Python `numpy` 2.0.2 / `scipy` 1.13.1 versus `BayesianNetworkLearning.jl`

| Benchmark | `BayesianNetworkLearning.jl` | Python `scipy` | Max abs. diff |
|:--|--:|--:|--:|
| Incomplete-data EM MLE (`iss = 0.0`, 11 iterations) | `logLik = -274.403444` | `-274.403444` | `7.96e-13` |
| Incomplete-data EM MAP (`iss = 2.0`, 11 iterations) | `logLik = -274.428722` | `-274.428722` | `8.53e-13` |
| Linear-Gaussian induced joint MVN $(\mu, \Sigma)$ (5 nodes) | exact $(I-B)^{-1}$ | `scipy.linalg.inv` | `8.88e-16` / `2.22e-16` |
| Nonparametric Gaussian Copula BN correlation matrix $R$ | van der Waerden scores | `scipy.stats.rankdata` | `2.22e-16` |
| IDM Credal BN exact strong-extension bounds (`s = 1.0, 2.0`) | marginal & conditional | brute-force vertices | `2.22e-16` |
| Fayyad & Irani (1993) supervised entropy–MDL cutpoints | 2-class & 3-class | recursive base-2 MDL | `0.0` |

## Convention findings verified by cross-validation

1. **Gaussian residual variance and score equivalence**: `bnlearn`'s `loglik-g` and `bic-g`
   evaluate the Gaussian log-likelihood at the unbiased OLS residual standard deviation
   $s_i = \sqrt{\mathrm{RSS}_i / (N - |\mathrm{Pa}_i| - 1)}$ rather than the MLE
   $\sqrt{\mathrm{RSS}_i / N}$. Because every covered edge reversal swaps the parent-set
   cardinalities of its two endpoints, both `:unbiased` (default) and `:mle` remain
   strictly score-equivalent across Markov equivalence classes.
2. **Kuipers, Moffa & Heckerman (2014) BGe determinant exponents**: in the exact BGe local
   factor for node $i$ with parent set $Y$ ($l = |Y|$, $W = Y \cup \{i\}$), the prior and
   posterior determinant exponents differ by $\tfrac{1}{2}$ between $W$ and $Y$:
   $\tfrac{\alpha_w - n + l + 1}{2} \log|T_{WW}| - \tfrac{\alpha_w - n + l}{2} \log|T_{YY}|$
   (and similarly for $R$), matching `bnlearn::score(..., type="bge")` to `< 1e-10`.
3. **CPDAG-based Structural Hamming Distance**: `structural_hamming_distance` defaults to
   `cpdag = true` (Tsamardinos et al. 2006 / `bnlearn::shd`) so Markov-equivalent DAGs have
   `SHD == 0`, with `cpdag = false` available for raw directed-edge comparison.
