# Directed Acyclic Graphs (BNGraph), Markov blankets, moralisation, d-separation,
# Chickering (1995) CPDAG equivalence classes, Dor-Tarsi (1992) PDAG-to-DAG extension,
# Structural Hamming Distance (Tsamardinos et al. 2006), and DAG F1 metrics.

# ==============================================================================
# 1. Core Acyclicity & Topological Ordering Primitives
# ==============================================================================

"""
    is_acyclic(adj::AbstractMatrix{Bool}) -> Bool
    is_acyclic(g::BNGraph) -> Bool

Return `true` if the directed adjacency matrix `adj` (where `adj[u, v] == true` denotes
`u -> v`) contains no directed cycles (including self-loops).
"""
function is_acyclic(adj::AbstractMatrix{Bool})
    n, m = size(adj)
    n == m || throw(ArgumentError("adjacency matrix must be square, got ($n, $m)"))
    indeg = zeros(Int, n)
    @inbounds for v in 1:n
        adj[v, v] && return false
        s = 0
        for u in 1:n
            adj[u, v] && (s += 1)
        end
        indeg[v] = s
    end
    queue = Int[]
    sizehint!(queue, n)
    for v in 1:n
        indeg[v] == 0 && push!(queue, v)
    end
    visited = 0
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        visited += 1
        @inbounds for v in 1:n
            if adj[u, v]
                indeg[v] -= 1
                indeg[v] == 0 && push!(queue, v)
            end
        end
    end
    return visited == n
end

function _topological_order_indices(adj::AbstractMatrix{Bool})
    n = size(adj, 1)
    indeg = zeros(Int, n)
    @inbounds for v in 1:n, u in 1:n
        adj[u, v] && (indeg[v] += 1)
    end
    # Deterministic Kahn's algorithm picking smallest ready index at each step
    order = Int[]
    sizehint!(order, n)
    done = falses(n)
    for _ in 1:n
        chosen = 0
        for v in 1:n
            if !done[v] && indeg[v] == 0
                chosen = v
                break
            end
        end
        chosen == 0 && throw(StructureLearningError("graph contains a directed cycle"))
        push!(order, chosen)
        done[chosen] = true
        @inbounds for v in 1:n
            if adj[chosen, v]
                indeg[v] -= 1
            end
        end
    end
    return order
end

# ==============================================================================
# 2. BNGraph & CPDAG Types
# ==============================================================================

"""
    BNGraph(names::AbstractVector{Symbol})
    BNGraph(names::AbstractVector{Symbol}, edges::AbstractVector)
    BNGraph(names::AbstractVector{Symbol}, adj::AbstractMatrix{Bool})

Immutable named Directed Acyclic Graph (DAG) for a Bayesian network.

`adj[u, v] == true` denotes the directed edge `names[u] -> names[v]`. Construction
validates acyclicity and throws [`StructureLearningError`](@ref) if any cycle or
self-loop is present. Caller arrays are copied on construction.
"""
struct BNGraph
    names::Vector{Symbol}
    name_to_idx::Dict{Symbol, Int}
    adj::BitMatrix

    function BNGraph(names::AbstractVector{Symbol}, adj::AbstractMatrix{Bool})
        n = length(names)
        n > 0 || throw(ArgumentError("BNGraph requires at least one node"))
        allunique(names) || throw(ArgumentError("node names must be distinct, got $names"))
        size(adj) == (n, n) ||
            throw(ArgumentError("adjacency matrix size $(size(adj)) != ($n, $n)"))
        bm = BitMatrix(adj)
        is_acyclic(bm) ||
            throw(StructureLearningError("directed graph contains a cycle or self-loop"))
        n2i = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(names))
        return new(collect(Symbol, names), n2i, bm)
    end
end

function BNGraph(names::AbstractVector{Symbol})
    return BNGraph(names, falses(length(names), length(names)))
end

function BNGraph(names::AbstractVector{Symbol}, edges::AbstractVector)
    n = length(names)
    allunique(names) || throw(ArgumentError("node names must be distinct, got $names"))
    n2i = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(names))
    adj = falses(n, n)
    for e in edges
        u_raw, v_raw = e isa Pair ? (e.first, e.second) : (e[1], e[2])
        u = u_raw isa Integer ? Int(u_raw) :
            get(n2i, Symbol(u_raw), 0)
        v = v_raw isa Integer ? Int(v_raw) :
            get(n2i, Symbol(v_raw), 0)
        (1 <= u <= n) || throw(ArgumentError("unknown source node $u_raw"))
        (1 <= v <= n) || throw(ArgumentError("unknown target node $v_raw"))
        u == v &&
            throw(StructureLearningError("self-loop on node :$(names[u]) is disallowed"))
        adj[u, v] = true
    end
    return BNGraph(names, adj)
end

is_acyclic(::BNGraph) = true

function Base.:(==)(a::BNGraph, b::BNGraph)
    return a.names == b.names && a.adj == b.adj
end

function Base.hash(g::BNGraph, h::UInt)
    return hash(g.adj, hash(g.names, hash(:BNGraph, h)))
end

"""
    CPDAG(names::AbstractVector{Symbol}, adj::AbstractMatrix{Bool})

Immutable Completed Partially Directed Acyclic Graph (CPDAG) representing a Markov
equivalence class of Bayesian network DAGs.

In `adj`, a compelled directed edge `u -> v` has `adj[u, v] == true && adj[v, u] == false`,
while a reversible undirected edge `u - v` has `adj[u, v] == true && adj[v, u] == true`.
"""
struct CPDAG
    names::Vector{Symbol}
    name_to_idx::Dict{Symbol, Int}
    adj::BitMatrix

    function CPDAG(names::AbstractVector{Symbol}, adj::AbstractMatrix{Bool})
        n = length(names)
        n > 0 || throw(ArgumentError("CPDAG requires at least one node"))
        allunique(names) || throw(ArgumentError("node names must be distinct, got $names"))
        size(adj) == (n, n) ||
            throw(ArgumentError("adjacency matrix size $(size(adj)) != ($n, $n)"))
        bm = BitMatrix(adj)
        @inbounds for i in 1:n
            bm[i, i] &&
                throw(StructureLearningError("CPDAG cannot contain self-loop on :$(names[i])"))
        end
        n2i = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(names))
        return new(collect(Symbol, names), n2i, bm)
    end
end

function Base.:(==)(a::CPDAG, b::CPDAG)
    return a.names == b.names && a.adj == b.adj
end

function Base.hash(c::CPDAG, h::UInt)
    return hash(c.adj, hash(c.names, hash(:CPDAG, h)))
end

# ==============================================================================
# 3. Graph Inspection & Structural Primitives
# ==============================================================================

function _node_idx(g::Union{BNGraph, CPDAG}, v::Integer)
    idx = Int(v)
    (1 <= idx <= length(g.names)) ||
        throw(ArgumentError("node index $idx out of bounds 1:$(length(g.names))"))
    return idx
end

function _node_idx(g::Union{BNGraph, CPDAG}, v::Symbol)
    idx = get(g.name_to_idx, v, 0)
    idx == 0 && throw(ArgumentError("unknown node :$v (available: $(g.names))"))
    return idx
end

"""
    n_nodes(g) -> Int

Return the number of nodes in a [`BNGraph`](@ref) or [`CPDAG`](@ref).
"""
n_nodes(g::Union{BNGraph, CPDAG}) = length(g.names)

"""
    node_names(g) -> Vector{Symbol}

Return a copy of the ordered node names of `g`.
"""
node_names(g::Union{BNGraph, CPDAG}) = copy(g.names)

"""
    has_edge(g::BNGraph, u, v) -> Bool
    has_edge(c::CPDAG, u, v) -> Bool

Return `true` if `g` contains the edge `u -> v` (or, for a `CPDAG`, `u -> v` or `u - v`).
"""
function Graphs.has_edge(g::Union{BNGraph, CPDAG}, u, v)
    return g.adj[_node_idx(g, u), _node_idx(g, v)]
end

"""
    edges_list(g::BNGraph) -> Vector{Pair{Symbol,Symbol}}

Return all directed edges `u => v` of `g` in canonical node-index order.
"""
function edges_list(g::BNGraph)
    n = length(g.names)
    out = Pair{Symbol, Symbol}[]
    @inbounds for u in 1:n, v in 1:n
        g.adj[u, v] && push!(out, g.names[u] => g.names[v])
    end
    return out
end

"""
    n_edges(g::BNGraph) -> Int
    n_edges(c::CPDAG) -> Int

Return the total number of edges in `g` (counting each undirected edge of a `CPDAG` once).
"""
n_edges(g::BNGraph) = count(g.adj)

function n_edges(c::CPDAG)
    n = length(c.names)
    cnt = 0
    @inbounds for u in 1:n, v in (u + 1):n
        (c.adj[u, v] || c.adj[v, u]) && (cnt += 1)
    end
    return cnt
end

"""
    directed_edges(c::CPDAG) -> Vector{Pair{Symbol,Symbol}}

Return all compelled (strictly directed) edges `u => v` of `c`.
"""
function directed_edges(c::CPDAG)
    n = length(c.names)
    out = Pair{Symbol, Symbol}[]
    @inbounds for u in 1:n, v in 1:n
        (c.adj[u, v] && !c.adj[v, u]) && push!(out, c.names[u] => c.names[v])
    end
    return out
end

"""
    undirected_edges(c::CPDAG) -> Vector{Pair{Symbol,Symbol}}

Return all reversible (undirected) edges `u => v` (with `idx(u) < idx(v)`) of `c`.
"""
function undirected_edges(c::CPDAG)
    n = length(c.names)
    out = Pair{Symbol, Symbol}[]
    @inbounds for u in 1:n, v in (u + 1):n
        (c.adj[u, v] && c.adj[v, u]) && push!(out, c.names[u] => c.names[v])
    end
    return out
end

function _parent_indices(adj::AbstractMatrix{Bool}, v::Int)
    n = size(adj, 1)
    out = Int[]
    @inbounds for u in 1:n
        adj[u, v] && push!(out, u)
    end
    return out
end

function _child_indices(adj::AbstractMatrix{Bool}, u::Int)
    n = size(adj, 1)
    out = Int[]
    @inbounds for v in 1:n
        adj[u, v] && push!(out, v)
    end
    return out
end

"""
    parents(g::BNGraph, v) -> Vector{Symbol}

Return the ordered parent node names of `v` in `g`.
"""
function parents(g::BNGraph, v)
    idx = _node_idx(g, v)
    return Symbol[g.names[u] for u in _parent_indices(g.adj, idx)]
end

"""
    children(g::BNGraph, v) -> Vector{Symbol}

Return the ordered child node names of `v` in `g`.
"""
function children(g::BNGraph, v)
    idx = _node_idx(g, v)
    return Symbol[g.names[c] for c in _child_indices(g.adj, idx)]
end

function _ancestor_indices(adj::AbstractMatrix{Bool}, start_nodes::AbstractVector{Int})
    n = size(adj, 1)
    visited = falses(n)
    stack = Int[]
    for s in start_nodes
        if !visited[s]
            visited[s] = true
            push!(stack, s)
        end
    end
    while !isempty(stack)
        cur = pop!(stack)
        @inbounds for u in 1:n
            if adj[u, cur] && !visited[u]
                visited[u] = true
                push!(stack, u)
            end
        end
    end
    return findall(visited)
end

function _descendant_indices(adj::AbstractMatrix{Bool}, start_nodes::AbstractVector{Int})
    n = size(adj, 1)
    visited = falses(n)
    stack = Int[]
    for s in start_nodes
        if !visited[s]
            visited[s] = true
            push!(stack, s)
        end
    end
    while !isempty(stack)
        cur = pop!(stack)
        @inbounds for v in 1:n
            if adj[cur, v] && !visited[v]
                visited[v] = true
                push!(stack, v)
            end
        end
    end
    return findall(visited)
end

"""
    ancestors(g::BNGraph, v) -> Vector{Symbol}

Return all proper ancestors of node `v` in `g`.
"""
function ancestors(g::BNGraph, v)
    idx = _node_idx(g, v)
    anc = _ancestor_indices(g.adj, [idx])
    return Symbol[g.names[i] for i in anc if i != idx]
end

"""
    descendants(g::BNGraph, v) -> Vector{Symbol}

Return all proper descendants of node `v` in `g`.
"""
function descendants(g::BNGraph, v)
    idx = _node_idx(g, v)
    desc = _descendant_indices(g.adj, [idx])
    return Symbol[g.names[i] for i in desc if i != idx]
end

"""
    topological_order(g::BNGraph) -> Vector{Symbol}

Return a deterministic topological ordering of the nodes of `g` such that every directed
edge `u -> v` has `u` appearing before `v`.
"""
function topological_order(g::BNGraph)
    return Symbol[g.names[i] for i in _topological_order_indices(g.adj)]
end

"""
    markov_blanket(g::BNGraph, v) -> Vector{Symbol}

Return the Markov blanket of node `v` in `g`: its parents, its children, and the other
parents (spouses) of its children, in canonical node-index order.
"""
function markov_blanket(g::BNGraph, v)
    idx = _node_idx(g, v)
    n = length(g.names)
    in_mb = falses(n)
    @inbounds for u in 1:n
        g.adj[u, idx] && (in_mb[u] = true)
    end
    @inbounds for c in 1:n
        if g.adj[idx, c]
            in_mb[c] = true
            for sp in 1:n
                g.adj[sp, c] && (in_mb[sp] = true)
            end
        end
    end
    in_mb[idx] = false
    return Symbol[g.names[i] for i in 1:n if in_mb[i]]
end

"""
    moral_graph(g::BNGraph) -> Graphs.SimpleGraph{Int}

Construct the undirected moral graph of `g`: marry (connect by an undirected edge) all
pairs of co-parents sharing any child, and drop edge directions.
"""
function moral_graph(g::BNGraph)
    n = length(g.names)
    mg = Graphs.SimpleGraph{Int}(n)
    @inbounds for v in 1:n
        pa = _parent_indices(g.adj, v)
        for p in pa
            Graphs.add_edge!(mg, p, v)
        end
        np = length(pa)
        for i in 1:(np - 1), j in (i + 1):np
            Graphs.add_edge!(mg, pa[i], pa[j])
        end
    end
    return mg
end

function _resolve_node_set(g::BNGraph, x)
    if x isa Symbol || x isa Integer
        return Int[_node_idx(g, x)]
    end
    out = Int[]
    for item in x
        push!(out, _node_idx(g, item))
    end
    return unique!(out)
end

"""
    d_separated(g::BNGraph, x, y, z = Symbol[]) -> Bool

Test exact d-separation ``X \\perp_G Y \\mid Z`` in `g` using Lauritzen's ancestral
moral-graph criterion: form the ancestral subgraph of ``X \\cup Y \\cup Z``, moralise it,
remove ``Z``, and check whether any path connects ``X`` to ``Y``.

`x`, `y`, and `z` may each be a single node (`Symbol` or `Int`) or a collection of nodes.
"""
function d_separated(g::BNGraph, x, y, z = Symbol[])
    xs = _resolve_node_set(g, x)
    ys = _resolve_node_set(g, y)
    zs = _resolve_node_set(g, z)
    (isempty(xs) || isempty(ys)) && return true
    zset = Set{Int}(zs)
    # Any shared non-conditioned node is trivially not d-separated
    for u in xs
        (u in ys && !(u in zset)) && return false
    end

    anc = _ancestor_indices(g.adj, vcat(xs, ys, zs))
    in_anc = falses(length(g.names))
    for a in anc
        in_anc[a] = true
    end

    # Moral graph of ancestral subgraph, with Z removed
    n = length(g.names)
    undir = falses(n, n)
    @inbounds for v in anc
        pa = Int[]
        for u in anc
            if g.adj[u, v]
                push!(pa, u)
                undir[u, v] = true
                undir[v, u] = true
            end
        end
        np = length(pa)
        for i in 1:(np - 1), j in (i + 1):np
            undir[pa[i], pa[j]] = true
            undir[pa[j], pa[i]] = true
        end
    end

    blocked = falses(n)
    for zi in zs
        blocked[zi] = true
    end
    target = falses(n)
    for yi in ys
        blocked[yi] || (target[yi] = true)
    end

    # BFS from unblocked X avoiding blocked Z
    visited = falses(n)
    queue = Int[]
    for xi in xs
        if !blocked[xi] && !visited[xi]
            visited[xi] = true
            push!(queue, xi)
        end
    end
    head = 1
    while head <= length(queue)
        cur = queue[head]
        head += 1
        target[cur] && return false
        @inbounds for nb in anc
            if undir[cur, nb] && !blocked[nb] && !visited[nb]
                visited[nb] = true
                push!(queue, nb)
            end
        end
    end
    return true
end

"""
    v_structures(g::BNGraph) -> Vector{Tuple{Symbol,Symbol,Symbol}}

Return all unshielded colliders `(u, v, w)` in `g` where `u -> v <- w`, `u` and `w` are
non-adjacent, and `idx(u) < idx(w)`.
"""
function v_structures(g::BNGraph)
    n = length(g.names)
    out = Tuple{Symbol, Symbol, Symbol}[]
    @inbounds for v in 1:n
        pa = _parent_indices(g.adj, v)
        np = length(pa)
        for i in 1:(np - 1), j in (i + 1):np
            u = pa[i]
            w = pa[j]
            if !g.adj[u, w] && !g.adj[w, u]
                push!(out, (g.names[u], g.names[v], g.names[w]))
            end
        end
    end
    return out
end

# ==============================================================================
# 4. Chickering (1995) CPDAG & Dor-Tarsi (1992) Extension
# ==============================================================================

"""
    cpdag(g::BNGraph) -> CPDAG

Compute the exact Completed Partially Directed Acyclic Graph (CPDAG) representing the
Markov equivalence class of `g`, using Chickering (1995) Algorithm 1 (`Label-Edges`).
"""
function cpdag(g::BNGraph)
    n = length(g.names)
    topo = _topological_order_indices(g.adj)
    rank_of = zeros(Int, n)
    for (r, v) in enumerate(topo)
        rank_of[v] = r
    end

    # Order all edges (x, y) by ascending rank(y), then descending rank(x)
    edges = Tuple{Int, Int}[]
    @inbounds for y in 1:n, x in 1:n
        g.adj[x, y] && push!(edges, (x, y))
    end
    sort!(edges; by = e -> (rank_of[e[2]], -rank_of[e[1]]))

    # Edge labels: 0 = unknown, 1 = compelled, 2 = reversible
    labels = zeros(Int8, n, n)
    for (x, y) in edges
        labels[x, y] != 0 && continue
        marked_compelled = false

        # Step 1: check compelled edges (w, x) into x
        for w in 1:n
            if labels[w, x] == 1
                if !g.adj[w, y]
                    # Label (x, y) and every edge (z, y) into y as compelled
                    for z in 1:n
                        g.adj[z, y] && (labels[z, y] = 1)
                    end
                    marked_compelled = true
                    break
                else
                    labels[w, y] = 1
                end
            end
        end
        marked_compelled && continue

        # Step 2: check for unshielded collider z -> y with z not a parent of x
        has_unshielded = false
        for z in 1:n
            if z != x && g.adj[z, y] && !g.adj[z, x]
                has_unshielded = true
                break
            end
        end
        new_lbl = has_unshielded ? Int8(1) : Int8(2)
        for z in 1:n
            if g.adj[z, y] && labels[z, y] == 0
                labels[z, y] = new_lbl
            end
        end
    end

    cadj = falses(n, n)
    @inbounds for (x, y) in edges
        if labels[x, y] == 1
            cadj[x, y] = true
        else
            cadj[x, y] = true
            cadj[y, x] = true
        end
    end
    return CPDAG(g.names, cadj)
end

"""
    cpdag_to_dag(c::CPDAG) -> BNGraph

Extend a partially directed acyclic graph / [`CPDAG`](@ref) `c` into a consistent
[`BNGraph`](@ref) (same skeleton and v-structures, no new cycles) using the exact
Dor & Tarsi (1992) sink-elimination algorithm. Throws [`StructureLearningError`](@ref) if
`c` admits no consistent DAG extension.
"""
function cpdag_to_dag(c::CPDAG)
    n = length(c.names)
    # Directed-only adjacency and undirected adjacency on remaining active nodes
    active = trues(n)
    out_adj = falses(n, n)
    # Copy already directed edges
    @inbounds for u in 1:n, v in 1:n
        if c.adj[u, v] && !c.adj[v, u]
            out_adj[u, v] = true
        end
    end

    rem = n
    while rem > 0
        chosen = 0
        for x in 1:n
            active[x] || continue
            # 1. x must have no outgoing directed edges among active nodes
            has_out = false
            @inbounds for y in 1:n
                if active[y] && c.adj[x, y] && !c.adj[y, x]
                    has_out = true
                    break
                end
            end
            has_out && continue

            # 2. Every undirected neighbour y of x (active) must be adjacent to every
            #    other neighbour z of x (active, whether directed into x or undirected)
            undir_nbs = Int[]
            all_nbs = Int[]
            @inbounds for y in 1:n
                active[y] || continue
                if c.adj[x, y] && c.adj[y, x]
                    push!(undir_nbs, y)
                    push!(all_nbs, y)
                elseif c.adj[y, x] && !c.adj[x, y]
                    push!(all_nbs, y)
                end
            end
            clique_ok = true
            @inbounds for y in undir_nbs
                for z in all_nbs
                    y == z && continue
                    if !(c.adj[y, z] || c.adj[z, y])
                        clique_ok = false
                        break
                    end
                end
                clique_ok || break
            end
            if clique_ok
                chosen = x
                # Orient all active undirected edges incident to x into x
                for y in undir_nbs
                    out_adj[y, x] = true
                end
                break
            end
        end
        chosen == 0 &&
            throw(StructureLearningError("PDAG/CPDAG does not admit a consistent DAG extension"))
        active[chosen] = false
        rem -= 1
    end
    return BNGraph(c.names, out_adj)
end

"""
    markov_equivalent(g1::BNGraph, g2::BNGraph) -> Bool

Return `true` if `g1` and `g2` belong to the same Markov equivalence class (identical
CPDAGs, equivalently identical skeletons and v-structures).
"""
function markov_equivalent(g1::BNGraph, g2::BNGraph)
    return cpdag(g1) == cpdag(g2)
end

# ==============================================================================
# 5. Structural Evaluation Metrics (SHD, F1)
# ==============================================================================

function _align_adj(g::Union{BNGraph, CPDAG}, target_names::Vector{Symbol})
    n = length(target_names)
    g.names == target_names && return g.adj
    length(g.names) == n ||
        throw(ArgumentError("graphs have different node counts ($(length(g.names)) vs $n)"))
    perm = Int[_node_idx(g, nm) for nm in target_names]
    out = falses(n, n)
    @inbounds for u in 1:n, v in 1:n
        out[u, v] = g.adj[perm[u], perm[v]]
    end
    return out
end

"""
    structural_hamming_distance(g1, g2; cpdag = true) -> Int

Compute the Structural Hamming Distance (SHD; Tsamardinos, Brown & Aliferis 2006) between
two graphs `g1` and `g2` (each a [`BNGraph`](@ref) or [`CPDAG`](@ref)).

By default (`cpdag = true`), [`BNGraph`](@ref) inputs are converted to their [`CPDAG`](@ref)
equivalence classes before comparison (matching `bnlearn::shd`), so Markov-equivalent
DAGs have `SHD == 0`. Pass `cpdag = false` to compare raw directed edges directly.
"""
function structural_hamming_distance(
        g1::Union{BNGraph, CPDAG}, g2::Union{BNGraph, CPDAG};
        cpdag::Bool = true
    )
    c1 = (cpdag && g1 isa BNGraph) ? BayesianNetworkLearning.cpdag(g1) : g1
    c2 = (cpdag && g2 isa BNGraph) ? BayesianNetworkLearning.cpdag(g2) : g2
    a1 = c1.adj
    a2 = _align_adj(c2, c1.names)
    n = length(c1.names)
    shd = 0
    @inbounds for u in 1:n, v in (u + 1):n
        s1 = (a1[u, v], a1[v, u])
        s2 = (a2[u, v], a2[v, u])
        s1 != s2 && (shd += 1)
    end
    return shd
end

"""
    dag_f1_score(learned::BNGraph, truth::BNGraph; skeleton = false) -> NamedTuple

Compute edge-level `(; precision, recall, f1, tp, fp, fn)` comparing `learned` against
`truth`. Set `skeleton = true` to evaluate undirected skeleton recovery ignoring arc
orientations.
"""
function dag_f1_score(learned::BNGraph, truth::BNGraph; skeleton::Bool = false)
    a_l = learned.adj
    a_t = _align_adj(truth, learned.names)
    n = length(learned.names)
    tp = 0
    fp = 0
    fn = 0
    if skeleton
        @inbounds for u in 1:n, v in (u + 1):n
            el = a_l[u, v] || a_l[v, u]
            et = a_t[u, v] || a_t[v, u]
            if el && et
                tp += 1
            elseif el && !et
                fp += 1
            elseif !el && et
                fn += 1
            end
        end
    else
        @inbounds for u in 1:n, v in 1:n
            u == v && continue
            el = a_l[u, v]
            et = a_t[u, v]
            if el && et
                tp += 1
            elseif el && !et
                fp += 1
            elseif !el && et
                fn += 1
            end
        end
    end
    prec = (tp + fp) == 0 ? 1.0 : tp / (tp + fp)
    rec = (tp + fn) == 0 ? 1.0 : tp / (tp + fn)
    f1 = (prec + rec) == 0.0 ? 0.0 : 2.0 * prec * rec / (prec + rec)
    return (; precision = prec, recall = rec, f1, tp, fp, fn)
end
