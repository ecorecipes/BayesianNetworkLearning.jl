#!/usr/bin/env Rscript
# Independent numerical validation reference using R `bnlearn` 5.2.1.
# Zero GPL R source code is copied into BayesianNetworkLearning.jl; only public API
# numerical outputs are saved to test/fixtures/validation/r_bnlearn_reference.json.

suppressPackageStartupMessages({
  library(bnlearn)
  library(jsonlite)
})

out_dir <- file.path("test", "fixtures", "validation")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
out_path <- file.path(out_dir, "r_bnlearn_reference.json")

# Helper: extract directed/undirected edge list from a bn object
extract_arcs <- function(net) {
  a <- arcs(net)
  if (nrow(a) == 0) return(list())
  lapply(seq_len(nrow(a)), function(i) c(as.character(a[i, 1]), as.character(a[i, 2])))
}

# Helper: flatten R array CPT in column-major order matching parents-first?
# Wait: bnlearn stores CPT as array with dim 1 = child, dims 2..k = parents!
# We convert explicitly to (parents..., child) order AND record parent order so
# comparison is completely unambiguous.
extract_discrete_fit <- function(fit) {
  res <- list()
  for (nm in names(fit)) {
    node <- fit[[nm]]
    pa <- as.character(node$parents)
    tab <- node$prob
    dn <- dimnames(tab)
    child_states <- if (length(pa) == 0) names(tab) else dn[[1]]
    if (length(pa) == 0) {
      vals <- as.numeric(tab)
      dims <- length(vals)
    } else {
      # R bnlearn layout is (child, p1, p2, ...); permute to (p1, p2, ..., child)
      nd <- length(dim(tab))
      perm <- c(2:nd, 1L)
      ptab <- aperm(tab, perm)
      vals <- as.numeric(ptab) # column-major in (p1, ..., pk, child)
      dims <- as.integer(dim(ptab))
    }
    res[[nm]] <- list(
      parents = pa,
      states = as.character(child_states),
      dims = dims,
      probs_colmajor = vals
    )
  }
  res
}

# ==============================================================================
# 1. Discrete Benchmark A: learning.test (600 rows, 6 nodes)
# ==============================================================================
data(learning.test)
lt_df <- learning.test[1:600, ]
lt_true <- model2network("[A][C][F][B|A][D|A:C][E|B:F]")

# Markov equivalent pair on subset {A, B, C} (chain A->B->C vs C->B->A)
lt_sub <- lt_df[, c("A", "B", "C")]
lt_eq1 <- model2network("[A][B|A][C|B]")
lt_eq2 <- model2network("[C][B|C][A|B]")
lt_eq3 <- model2network("[B][A|B][C|B]")

lt_scores <- list(
  loglik = as.numeric(score(lt_true, lt_df, type = "loglik")),
  aic    = as.numeric(score(lt_true, lt_df, type = "aic")),
  bic    = as.numeric(score(lt_true, lt_df, type = "bic")),
  bdeu_1 = as.numeric(score(lt_true, lt_df, type = "bde", iss = 1)),
  bdeu_10 = as.numeric(score(lt_true, lt_df, type = "bde", iss = 10)),
  k2     = as.numeric(score(lt_true, lt_df, type = "k2"))
)

lt_fit_mle <- bn.fit(lt_true, lt_df, method = "mle")
lt_fit_b1  <- bn.fit(lt_true, lt_df, method = "bayes", iss = 1)
lt_fit_b10 <- bn.fit(lt_true, lt_df, method = "bayes", iss = 10)

lt_hc_bic  <- hc(lt_df, score = "bic")
lt_hc_bde  <- hc(lt_df, score = "bde", iss = 1)
lt_tabu_bic <- tabu(lt_df, score = "bic", tabu = 10)
lt_pc_mi   <- pc.stable(lt_df, test = "mi", alpha = 0.05)

# CI tests on learning.test
ci_specs <- list(
  list(x = "A", y = "B", z = character(0)),
  list(x = "A", y = "C", z = character(0)),
  list(x = "A", y = "C", z = c("D")),
  list(x = "A", y = "E", z = c("B")),
  list(x = "A", y = "B", z = c("D"))
)
lt_ci <- lapply(ci_specs, function(sp) {
  r_mi <- ci.test(sp$x, sp$y, sp$z, data = lt_df, test = "mi")
  r_x2 <- ci.test(sp$x, sp$y, sp$z, data = lt_df, test = "x2")
  list(
    x = sp$x, y = sp$y, z = sp$z,
    mi_stat = as.numeric(r_mi$statistic), mi_df = as.numeric(r_mi$parameter), mi_p = as.numeric(r_mi$p.value),
    x2_stat = as.numeric(r_x2$statistic), x2_df = as.numeric(r_x2$parameter), x2_p = as.numeric(r_x2$p.value)
  )
})

# ==============================================================================
# 2. Discrete Benchmark B: Asia (Lauritzen & Spiegelhalter 1988, 1000 rows)
# ==============================================================================
data(asia)
asia_df <- asia[1:1000, ]
asia_true <- model2network("[A][S][T|A][L|S][B|S][E|T:L][X|E][D|B:E]")
asia_cp <- cpdag(asia_true)
asia_vs <- vstructs(asia_true)

asia_scores <- list(
  loglik  = as.numeric(score(asia_true, asia_df, type = "loglik")),
  aic     = as.numeric(score(asia_true, asia_df, type = "aic")),
  bic     = as.numeric(score(asia_true, asia_df, type = "bic")),
  bdeu_1  = as.numeric(score(asia_true, asia_df, type = "bde", iss = 1)),
  bdeu_5  = as.numeric(score(asia_true, asia_df, type = "bde", iss = 5)),
  k2      = as.numeric(score(asia_true, asia_df, type = "k2"))
)

asia_mb <- setNames(lapply(nodes(asia_true), function(nd) sort(mb(asia_true, nd))), nodes(asia_true))
asia_dsep <- list(
  list(x = "A", y = "S", z = character(0), result = dsep(asia_true, "A", "S")),
  list(x = "A", y = "X", z = c("E"),       result = dsep(asia_true, "A", "X", "E")),
  list(x = "T", y = "L", z = character(0), result = dsep(asia_true, "T", "L")),
  list(x = "T", y = "L", z = c("E"),       result = dsep(asia_true, "T", "L", "E")),
  list(x = "T", y = "L", z = c("X"),       result = dsep(asia_true, "T", "L", "X")),
  list(x = "S", y = "D", z = c("B", "E"),  result = dsep(asia_true, "S", "D", c("B", "E"))),
  list(x = "S", y = "D", z = c("B"),       result = dsep(asia_true, "S", "D", c("B")))
)

asia_alt <- model2network("[A][S][T|A][L|S][B|S][E|T:L][X|E][D|E]") # missing B->D
asia_shd <- list(
  true_vs_alt = as.integer(shd(asia_true, asia_alt)),
  eq_chain    = as.integer(shd(lt_eq1, lt_eq2)),
  chain_vs_v  = as.integer(shd(lt_eq1, model2network("[A][C][B|A:C]")))
)

# ==============================================================================
# 3. Continuous Linear-Gaussian Benchmark: gaussian.test (400 rows, 7 nodes)
# ==============================================================================
data(gaussian.test)
gt_df <- gaussian.test[1:400, ]
gt_true <- model2network("[A][B][E][G][C|A:B][D|B][F|A:D:E:G]")
gt_fit <- bn.fit(gt_true, gt_df)

gt_scores <- list(
  loglik_g = as.numeric(score(gt_true, gt_df, type = "loglik-g")),
  aic_g    = as.numeric(score(gt_true, gt_df, type = "aic-g")),
  bic_g    = as.numeric(score(gt_true, gt_df, type = "bic-g")),
  bge      = as.numeric(score(gt_true, gt_df, type = "bge")),
  bge_alt  = as.numeric(score(gt_true, gt_df, type = "bge", iss.mu = 2, iss.w = 12))
)

gt_params <- lapply(names(gt_fit), function(nm) {
  nd <- gt_fit[[nm]]
  co <- as.numeric(nd$coefficients)
  list(
    node = nm,
    parents = as.character(nd$parents),
    intercept = co[1],
    coefficients = if (length(co) > 1) co[-1] else numeric(0),
    sd = as.numeric(nd$sd)
  )
})
names(gt_params) <- names(gt_fit)

gt_ci_specs <- list(
  list(x = "A", y = "C", z = character(0)),
  list(x = "A", y = "C", z = c("B")),
  list(x = "A", y = "B", z = character(0)),
  list(x = "A", y = "B", z = c("C")),
  list(x = "C", y = "D", z = c("B")),
  list(x = "B", y = "F", z = c("A", "D"))
)
gt_ci <- lapply(gt_ci_specs, function(sp) {
  r <- ci.test(sp$x, sp$y, sp$z, data = gt_df, test = "zf")
  list(x = sp$x, y = sp$y, z = sp$z, stat = as.numeric(r$statistic), p = as.numeric(r$p.value))
})

gt_hc <- hc(gt_df, score = "bic-g")
gt_pc <- pc.stable(gt_df, test = "zf", alpha = 0.01)

# ==============================================================================
# 4. Hybrid CLG Benchmark: clgaussian.test (600 rows, 8 nodes)
# ==============================================================================
data(clgaussian.test)
clg_df <- clgaussian.test[1:600, ]
clg_true <- model2network("[A][B][C][H][D|A:H][F|B:C][E|B:D][G|A:D:E:F]")
clg_fit <- bn.fit(clg_true, clg_df)

clg_scores <- list(
  loglik_cg = as.numeric(score(clg_true, clg_df, type = "loglik-cg")),
  aic_cg    = as.numeric(score(clg_true, clg_df, type = "aic-cg")),
  bic_cg    = as.numeric(score(clg_true, clg_df, type = "bic-cg"))
)

clg_params <- list()
for (nm in names(clg_fit)) {
  nd <- clg_fit[[nm]]
  if (inherits(nd, "bn.fit.dnode")) {
    clg_params[[nm]] <- list(
      kind = "discrete",
      parents = as.character(nd$parents),
      states = as.character(if (length(nd$parents) == 0) names(nd$prob) else dimnames(nd$prob)[[1]]),
      probs_colmajor = as.numeric(if (length(nd$parents) == 0) nd$prob else aperm(nd$prob, c(2:length(dim(nd$prob)), 1L)))
    )
  } else if (inherits(nd, "bn.fit.gnode")) {
    co <- as.numeric(nd$coefficients)
    clg_params[[nm]] <- list(
      kind = "gaussian",
      discrete_parents = character(0),
      continuous_parents = as.character(nd$parents),
      intercepts = co[1],
      coefficients = if (length(co) > 1) co[-1] else numeric(0),
      sds = as.numeric(nd$sd)
    )
  } else if (inherits(nd, "bn.fit.cgnode")) {
    # Note: in bnlearn cgnode, coefficients is a matrix (1 + n_cont_parents) x n_configs
    # Columns follow the mixed-radix order of nd$dparents (first dparent varies fastest!)
    co_mat <- as.matrix(nd$coefficients)
    clg_params[[nm]] <- list(
      kind = "clg",
      discrete_parents = as.character(nd$parents[nd$dparents]),
      continuous_parents = as.character(nd$parents[nd$gparents]),
      intercepts = as.numeric(co_mat[1, ]),
      coefficients_by_parent = if (nrow(co_mat) > 1) lapply(2:nrow(co_mat), function(r) as.numeric(co_mat[r, ])) else list(),
      sds = as.numeric(nd$sd)
    )
  }
}

# ==============================================================================
# Assemble and write JSON fixture
# ==============================================================================
payload <- list(
  provenance = list(
    r_version = R.version.string,
    bnlearn_version = as.character(packageVersion("bnlearn")),
    jsonlite_version = as.character(packageVersion("jsonlite")),
    generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
  ),
  learning_test = list(
    columns = lapply(lt_df, as.character),
    states = lapply(lt_df, levels),
    true_arcs = extract_arcs(lt_true),
    scores = lt_scores,
    equiv_scores = list(
      bic_eq1 = as.numeric(score(lt_eq1, lt_sub, type = "bic")),
      bic_eq2 = as.numeric(score(lt_eq2, lt_sub, type = "bic")),
      bic_eq3 = as.numeric(score(lt_eq3, lt_sub, type = "bic")),
      bde_eq1 = as.numeric(score(lt_eq1, lt_sub, type = "bde", iss = 1)),
      bde_eq2 = as.numeric(score(lt_eq2, lt_sub, type = "bde", iss = 1)),
      bde_eq3 = as.numeric(score(lt_eq3, lt_sub, type = "bde", iss = 1))
    ),
    fit_mle = extract_discrete_fit(lt_fit_mle),
    fit_bayes_1 = extract_discrete_fit(lt_fit_b1),
    fit_bayes_10 = extract_discrete_fit(lt_fit_b10),
    hc_bic_arcs = extract_arcs(lt_hc_bic),
    hc_bic_score = as.numeric(score(lt_hc_bic, lt_df, type = "bic")),
    hc_bde_score = as.numeric(score(lt_hc_bde, lt_df, type = "bde", iss = 1)),
    tabu_bic_score = as.numeric(score(lt_tabu_bic, lt_df, type = "bic")),
    pc_cpdag_arcs = extract_arcs(lt_pc_mi),
    ci_tests = lt_ci
  ),
  asia = list(
    columns = lapply(asia_df, as.character),
    states = lapply(asia_df, levels),
    true_arcs = extract_arcs(asia_true),
    cpdag_arcs = extract_arcs(asia_cp),
    vstructs = lapply(seq_len(nrow(asia_vs)), function(i) as.character(asia_vs[i, ])),
    scores = asia_scores,
    markov_blankets = asia_mb,
    dsep = asia_dsep,
    shd = asia_shd
  ),
  gaussian_test = list(
    names = colnames(gt_df),
    matrix = unname(as.matrix(gt_df)),
    true_arcs = extract_arcs(gt_true),
    scores = gt_scores,
    params = gt_params,
    ci_tests = gt_ci,
    hc_bic_g_score = as.numeric(score(gt_hc, gt_df, type = "bic-g")),
    hc_bic_g_cpdag = extract_arcs(cpdag(gt_hc)),
    pc_zf_cpdag = extract_arcs(gt_pc)
  ),
  clgaussian_test = list(
    names = colnames(clg_df),
    is_discrete = sapply(clg_df, is.factor),
    columns = lapply(clg_df, function(col) if (is.factor(col)) as.character(col) else as.numeric(col)),
    discrete_states = lapply(clg_df[sapply(clg_df, is.factor)], levels),
    true_arcs = extract_arcs(clg_true),
    scores = clg_scores,
    params = clg_params
  )
)

write_json(payload, out_path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat("Wrote R bnlearn reference fixture to", out_path, "\n")
