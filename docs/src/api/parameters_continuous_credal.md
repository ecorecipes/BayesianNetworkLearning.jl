# Parameter Learning, Continuous/Hybrid and Credal BNs

```@meta
CurrentModule = BayesianNetworkLearning
```

## Discrete Parameter Learning, EM and Exact Inference

```@docs
DiscreteCPT
DiscreteBNFit
node_cpt
cpt_probabilities
cpt_states
cpt_parents
fit_bn_mle
fit_bn_bayes
update_bn_bayes
fit_bn_em
bn_loglikelihood
bn_marginal
bn_joint_distribution
predict_node
sample_bn
```

## Continuous Linear-Gaussian, Hybrid CLG and Gaussian Copula BNs

```@docs
GaussianNodeFit
GaussianBNFit
fit_gaussian_bn
gaussian_bn_joint
gaussian_loglikelihood
sample_gaussian_bn
CLGNodeFit
CLGBNFit
node_fit
clg_regimes
fit_clg_bn
clg_loglikelihood
sample_clg_bn
CopulaBNFit
fit_copula_bn
copula_correlation
sample_copula_bn
```

## Credal Bayesian Networks and Imprecise Dirichlet Model

```@docs
CredalCPT
CredalBNFit
CredalMarginalResult
fit_credal_bn
credal_extreme_points
credal_marginal_bounds
```
