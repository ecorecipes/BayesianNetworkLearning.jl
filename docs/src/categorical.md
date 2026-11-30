# Categorical Blueprint

`BayesianNetworkLearning.jl` follows **ADR 0009**: the core package maintains a lean,
standalone numerical implementation (never defining or exporting reserved categorical or
regret identifiers such as `compose`, `otimes`, `id`, `mcopy`, `delete`, `braid`, `dom`,
`codom`, `regret`, `regrets`, or generic `ConvergenceError`), while grounding every
learning, scoring, updating, and coarsening operation in exact categorical and algebraic
laws verified computationally in `test/test_algebraic_laws.jl`.

---

## 1. Markov Categories **FinStoch** and **Gauss**

Following **Fritz (2020)** (*A synthetic approach to Markov kernels, conditional
independence and theorems on sufficient statistics*, *Advances in Mathematics*
370:107239) and **Cho & Jacobs (2019)**:

1. **Discrete Bayesian networks in FinStoch**: a fitted [`DiscreteBNFit`](@ref) assigns to
   each node ``X_i`` a stochastic kernel
   ``k_i : \bigotimes_{p \in \mathrm{Pa}_G(i)} X_p \longrightarrow X_i`` (lifted directly
   into `FiniteKernels.FiniteKernel` via [`cpt_to_finite_kernel`](@ref) and into
   `BayesianNetworks.BayesModel` via [`to_bayes_model`](@ref)). The joint law
   ([`bn_joint_distribution`](@ref)) is the string-diagram composite of these kernels along
   the causal DAG ``G``.
2. **Linear-Gaussian Bayesian networks in Gauss**: a fitted [`GaussianBNFit`](@ref)
   realises each conditional regression
   ``X_i \mid \mathrm{Pa}_i \sim \mathcal{N}(\beta_{0i} + \beta_i^\top X_{\mathrm{Pa}_i}, \sigma_i^2)``
   as an affine-Gaussian morphism in **Gauss**, whose exact string-diagram composite is the
   induced multivariate normal distribution ([`gaussian_bn_joint`](@ref)):
   ```math
   \mu = (I - B)^{-1} \beta_0, \qquad
   \Sigma = (I - B)^{-1} D (I - B)^{-\top}.
   ```
3. **d-Separation as Categorical Conditional Independence**: for every triple of disjoint
   node sets ``(X, Y, Z)``, graphical separation [`d_separated`](@ref)`(G, X, Y, Z)`
   implies exact conditional independence in the induced joint morphism:
   - In **FinStoch**: ``P(X, Y \mid Z = z) = P(X \mid Z = z) \otimes P(Y \mid Z = z)`` for
     every configuration ``z`` with ``P(Z = z) > 0``.
   - In **Gauss**: the conditional covariance vanishes (equivalently, the corresponding
     entry of the precision matrix ``\Sigma^{-1}`` is identically zero when conditioning on
     all remaining nodes).

---

## 2. Markov Equivalence Classes & Exact Score Equivalence

Two DAGs ``G_1, G_2`` generate the same set of **FinStoch** / **Gauss** distributions
(Markov equivalence, [`markov_equivalent`](@ref)) if and only if they share the same
Completed Partially Directed Acyclic Graph [`cpdag`](@ref)`(G_1) == cpdag(G_2)`
(Verma & Pearl 1990; Chickering 1995).

- **CPDAG Idempotence**: the Dor & Tarsi (1992) extension [`cpdag_to_dag`](@ref) is a
  right inverse to [`cpdag`](@ref):
  ```math
  \mathrm{cpdag}\bigl(\mathrm{cpdag\_to\_dag}(\mathrm{cpdag}(G))\bigr) = \mathrm{cpdag}(G).
  ```
- **Score Equivalence Invariance**: every score-equivalent criterion (`:loglik`, `:aic`,
  `:bic`, `:bdeu`, `:loglik_g`, `:aic_g`, `:bic_g`, `:bge`) descends cleanly from the
  category of DAGs to the quotient of Markov equivalence classes:
  ```math
  \mathrm{cpdag}(G_1) = \mathrm{cpdag}(G_2) \implies
  \mathrm{bn\_score}(G_1, D) = \mathrm{bn\_score}(G_2, D)
  ```
  (verified to `< 1e-11` in `test/test_algebraic_laws.jl`). Because every covered edge
  reversal simply swaps the parent-set cardinalities of the two endpoints, even the
  unbiased-variance Gaussian log-likelihood and `bic_g` (matching `bnlearn`) remain
  strictly score-equivalent.

---

## 3. Dirichlet Conjugate Updating as a Monoid Action

For fixed DAG ``G`` and BDeu prior pseudo-counts ``\alpha_{ijk} = \mathrm{iss} / (r_i q_i)``,
sufficient-statistic count tables form a commutative monoid ``(\mathcal{N}_G, +, 0)``
under dataset concatenation ``D_1 \sqcup D_2``. Bayesian Dirichlet parameter estimation
([`fit_bn_bayes`](@ref), [`update_bn_bayes`](@ref)) is an exact **monoid action**:

```math
\mathrm{update\_bn\_bayes}\bigl(\mathrm{fit\_bn\_bayes}(G, D_1; \mathrm{iss}),\, D_2\bigr)
\;=\;
\mathrm{fit\_bn\_bayes}(G, D_1 \sqcup D_2; \mathrm{iss}),
```

independent of batch order or batch splitting (associativity and commutativity verified
to `< 1e-14`).

---

## 4. Imprecise Dirichlet Model as a Lax Monoidal / Credal-Monad Functor

The Walley (1996) / Zaffalon (2002) Imprecise Dirichlet Model ([`fit_credal_bn`](@ref))
maps each finite family count table ``(n_{1,\pi}, \dots, n_{r,\pi})`` and imprecision
parameter ``s \in (0, \infty)`` to a closed convex credal set
``\mathcal{K}_s(\pi) \subseteq \Delta_r`` (lifted directly into `DecisionAnalysis.CredalSet`
via [`to_credal_set`](@ref)):

```math
\underline{P}_s(x_k \mid \pi) = \frac{n_{k,\pi}}{N_\pi + s}, \qquad
\overline{P}_s(x_k \mid \pi) = \frac{n_{k,\pi} + s}{N_\pi + s}.
```

It satisfies four structural laws verified in `test/test_algebraic_laws.jl`:

1. **Order monotonicity in ``s``**: ``0 < s_1 \le s_2 \implies \mathcal{K}_{s_1}(\pi) \subseteq \mathcal{K}_{s_2}(\pi)``
   (intervals widen monotonically at both local CPT and strong-extension marginal levels).
2. **MLE containment**: ``\hat{p}_{\mathrm{MLE}}(\cdot \mid \pi) \in \mathcal{K}_s(\pi)``
   for every ``s > 0``.
3. **Precise MLE limit**: ``\lim_{s \to 0^+} \underline{P}_s = \lim_{s \to 0^+} \overline{P}_s = \hat{p}_{\mathrm{MLE}}``.
4. **Simplex coherence**: ``\sum_k \underline{P}_s(x_k \mid \pi) \le 1 \le \sum_k \overline{P}_s(x_k \mid \pi)``.

---

## 5. EM Monotonicity & Discretisation Coarsening Bounds

- **EM Monotonicity**: exact Variable-Elimination Expectation–Maximisation
  ([`fit_bn_em`](@ref)) satisfies Jensen's variational lower-bound inequality at every
  iteration:
  ```math
  \ell(\theta^{(t+1)}) \ge \ell(\theta^{(t)}) - 10^{-10}
  ```
  (and similarly for the Dirichlet-penalised MAP objective when ``\mathrm{iss} > 0``).
- **Discretisation as a Quantified Coarsening Morphism**: replacing a continuous
  [`GaussianBNFit`](@ref), hybrid [`CLGBNFit`](@ref), or [`CopulaBNFit`](@ref) with a
  discretised [`DiscreteBNFit`](@ref) emits a `ResilienceCore.CoarseningBound`
  ([`discretization_coarsening_bound`](@ref)) certifying Total Variation distance
  ``\mathrm{TV}(P_{\mathrm{fine}}^{\mathrm{bin}}, Q_{\mathrm{coarse}})``, KL divergence
  ``D_{\mathrm{KL}}(P_{\mathrm{fine}}^{\mathrm{bin}} \| Q_{\mathrm{coarse}})``, and
  Pinsker's bound ``\mathrm{TV} \le \sqrt{\frac{1}{2} D_{\mathrm{KL}}}``.
