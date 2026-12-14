# Datasets, Discretisation and DAG Primitives

```@meta
CurrentModule = BayesianNetworkLearning
```

## Module Overview

```@docs
BayesianNetworkLearning
```

## Dataset Containers and Accessors

```@docs
DiscreteDataset
ContinuousDataset
HybridDataset
DiscretizationResult
n_observations
n_variables
variable_names
variable_states
variable_values
is_complete
complete_cases
mask_missing
repeat_observations
discretize_data
```

## Directed Acyclic Graphs, CPDAGs and Equivalence Classes

```@docs
BNGraph
CPDAG
is_acyclic
n_nodes
node_names
has_edge
edges_list
n_edges
directed_edges
undirected_edges
parents
children
ancestors
descendants
topological_order
markov_blanket
moral_graph
d_separated
v_structures
cpdag
cpdag_to_dag
markov_equivalent
structural_hamming_distance
dag_f1_score
```
