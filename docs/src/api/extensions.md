# Ecosystem Interfaces, Extensions and Exceptions

```@meta
CurrentModule = BayesianNetworkLearning
```

## `EcologicalInterfaces` Interventions and Management Models

```@docs
BNInterventionAction
BNDecisionModel
```

## Weak-Dependency Extension Entry Points

```@docs
to_bayes_model
from_bayes_model
cpt_to_finite_kernel
bn_to_finite_kernels
to_credal_set
credal_marginal_set
discretization_coarsening_bound
```

## Typed Exception Hierarchy (ADR 0013)

```@docs
BNLearningError
StructureLearningError
ParameterLearningError
MissingBNLearningExtensionError
```
