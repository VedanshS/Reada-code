"""
graph_properties.py – Compute ALL graph-theoretic properties of the multiplex graph.

Every property is:
  1. Computed from the graph
  2. Normalised to [0, 1]
  3. Annotated with:
       - Mathematical formula
       - Normalisation formula
       - Readability interpretation

Properties are grouped into seven families:

  A. Degree / Distribution  (5 properties)
  B. Connectivity           (5 properties)
  C. Centrality             (5 properties)
  D. Spectral               (5 properties)
  E. Community              (4 properties)
  F. Assortativity          (1 property)
  G. Weight-based           (3 properties)
  H. Multiplex-specific     (4 properties)
  I. Semantic readability   (3 properties)
                            ─────────────
                            Total: 35 normalised properties

All returned in a flat dict[str, float] with values ∈ [0, 1].
"""

from __future__ import annotations

import logging
import math
import random
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def _safe(value: float, default: float = 0.0) -> float:
    """Return default if value is NaN or infinite."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return default
    return float(value)


def _entropy(dist: List[float], base: Optional[float] = None) -> float:
    """
    Shannon entropy  H = -Σ p_i log p_i
    dist need not be normalised; zero entries are skipped.
    """
    arr = np.array([x for x in dist if x > 0], dtype=float)
    if len(arr) == 0:
        return 0.0
    arr /= arr.sum()
    h   = -float(np.sum(arr * np.log(arr)))
    if base is not None and base > 1:
        h /= math.log(base)
    return h


def _giant_component(G: nx.Graph) -> nx.Graph:
    """Return the largest connected component of G as a subgraph."""
    if G.number_of_nodes() == 0:
        return G
    gcc_nodes = max(nx.connected_components(G), key=len)
    return G.subgraph(gcc_nodes).copy()


# def _laplacian_eigenvalues(G: nx.Graph, normalised: bool = False) -> np.ndarray:
#     """Return sorted eigenvalues of the (normalised) Laplacian."""
#     if G.number_of_nodes() < 2:
#         return np.array([0.0])
#     if normalised:
#         L = nx.normalized_laplacian_matrix(G, weight='weight')
#     else:
#         L = nx.laplacian_matrix(G, weight='weight')
#     eigs = np.linalg.eigvalsh(L.toarray())
#     return np.sort(eigs)


# def _adjacency_eigenvalues(G: nx.Graph) -> np.ndarray:
#     """Return sorted eigenvalues of the adjacency matrix."""
#     if G.number_of_nodes() < 2:
#         return np.array([0.0])
#     A    = nx.to_numpy_array(G, weight='weight')
#     eigs = np.linalg.eigvalsh(A)
#     return np.sort(eigs)[::-1]          # descending


def _laplacian_eigenvalues(G: nx.Graph, normalised: bool = False) -> np.ndarray:
    """Return sorted eigenvalues of the (normalised) Laplacian."""
    if G.number_of_nodes() < 2:
        return np.array([0.0])
    
    # CIRCUIT BREAKER: Matrix math is too slow for graphs > 800 nodes
    if G.number_of_nodes() > 800:
        logger.warning(f"Graph too large ({G.number_of_nodes()} nodes) for Laplacian eigenvalues. Skipping.")
        return np.array([0.0, 0.0])

    if normalised:
        L = nx.normalized_laplacian_matrix(G, weight='weight')
    else:
        L = nx.laplacian_matrix(G, weight='weight')
    eigs = np.linalg.eigvalsh(L.toarray())
    return np.sort(eigs)

def _adjacency_eigenvalues(G: nx.Graph) -> np.ndarray:
    """Return sorted eigenvalues of the adjacency matrix."""
    if G.number_of_nodes() < 2:
        return np.array([0.0])

    # CIRCUIT BREAKER: Matrix math is too slow for graphs > 800 nodes
    if G.number_of_nodes() > 800:
        logger.warning(f"Graph too large ({G.number_of_nodes()} nodes) for Adjacency eigenvalues. Skipping.")
        return np.array([0.0, 0.0])

    A    = nx.to_numpy_array(G, weight='weight')
    eigs = np.linalg.eigvalsh(A)
    return np.sort(eigs)[::-1]          # descending



# ══════════════════════════════════════════════════════════════════════════════
# A. Degree / Distribution
# ══════════════════════════════════════════════════════════════════════════════

def _degree_properties(G: nx.Graph) -> Dict[str, float]:
    """
    ─────────────────────────────────────────────────────────────────────────
    A1. Mean Degree (Normalised)
        Formula:      <k> = (2|E|) / N
        Normalised:   <k>_norm = <k> / (N-1)
        Note: equals graph density δ for simple graphs.
        Readability:  Higher <k> → more interconnected concepts → denser
                      semantic web → potentially HARDER to parse (high cognitive load).

    A2. Degree Entropy (Normalised)
        Formula:      H(k) = -Σ_{k'} P(k') log P(k')
                      where P(k') = fraction of nodes with degree k'.
        Normalised:   H_norm = H(k) / log(N)   ∈ [0, 1]
        Readability:  High entropy → heterogeneous degree dist → unpredictable
                      concept connectivity → increased reading difficulty.

    A3. Degree Heterogeneity (Normalised)
        Formula:      κ = <k²> / <k>²
        Normalised:   κ_norm = (κ - 1) / (N - 2)
                      (κ = 1 for regular graph; κ_max ≈ N-1 for star)
        Readability:  High κ → hub-dominated graph → a few 'master themes'
                      organise many concepts; moderately helps comprehension.

    A4. Max Degree Fraction
        Formula:      k_max / (N-1)   ∈ [0, 1]
        Readability:  High k_max → one hub node dominates (e.g., a central
                      protagonist or theme).

    A5. Degree Gini Coefficient
        Formula:      Gini(k) = (Σᵢ Σⱼ |kᵢ - kⱼ|) / (2 N² <k>)
        Normalised:   already ∈ [0, 1]
        Readability:  High Gini → strong inequality in concept importance →
                      star-like structure → central theme dominates.
    ─────────────────────────────────────────────────────────────────────────
    """
    N = G.number_of_nodes()
    E = G.number_of_edges()
    if N < 2:
        return {k: 0.0 for k in [
            'mean_degree_norm', 'degree_entropy_norm', 'degree_heterogeneity_norm',
            'max_degree_fraction', 'degree_gini']}

    degrees = [d for _, d in G.degree()]
    mean_k  = np.mean(degrees)
    max_k   = max(degrees)

    # A1
    mean_k_norm = mean_k / (N - 1)

    # A2
    deg_entropy_norm = _entropy(degrees, base=N)

    # A3
    mean_k2  = np.mean([d**2 for d in degrees])
    kappa    = mean_k2 / (mean_k**2 + 1e-9)
    kappa_norm = _safe((kappa - 1) / max(N - 2, 1))
    kappa_norm = min(kappa_norm, 1.0)

    # A4
    max_k_fraction = max_k / (N - 1)

    # A5 – Gini
    deg_arr = np.sort(degrees).astype(float)
    n       = len(deg_arr)
    idx     = np.arange(1, n + 1)
    gini    = _safe((2 * np.sum(idx * deg_arr) / (n * deg_arr.sum()) - (n + 1) / n)
                    if deg_arr.sum() > 0 else 0.0)
    gini    = max(0.0, min(gini, 1.0))

    return {
        'mean_degree_norm':              _safe(mean_k_norm),
        'degree_entropy_norm':           _safe(deg_entropy_norm),
        'degree_heterogeneity_norm':     _safe(kappa_norm),
        'max_degree_fraction':           _safe(max_k_fraction),
        'degree_gini':                   _safe(gini),
    }


# ══════════════════════════════════════════════════════════════════════════════
# B. Connectivity
# ══════════════════════════════════════════════════════════════════════════════

def _connectivity_properties(G: nx.Graph) -> Dict[str, float]:
    """
    ─────────────────────────────────────────────────────────────────────────
    B1. Graph Density
        Formula:      δ = 2|E| / (N(N-1))   ∈ [0, 1]
        Readability:  High δ → almost every concept pair is related →
                      extreme thematic saturation → very hard to read.

    B2. Average Local Clustering Coefficient
        Formula:      <C> = (1/N) Σᵢ Cᵢ
                      Cᵢ = (triangles at i) / (kᵢ(kᵢ-1)/2)   ∈ [0,1]
        Normalised:   already ∈ [0, 1]
        Readability:  High <C> → local cohesion; tightly-knit concept groups →
                      well-defined sub-topics → easier to process locally.

    B3. Global Clustering (Transitivity)
        Formula:      T = 3 × closed_triplets / all_triplets   ∈ [0, 1]
        Readability:  Same interpretation as <C> but globally weighted by degree.

    B4. Average Shortest Path Length (Normalised)
        Formula:      L = (1/(N(N-1))) Σᵢ≠ⱼ d(i,j)
                      Computed on the giant connected component.
        Normalised:   L_norm = (L - 1) / (N_gcc - 1)   ∈ [0, 1]
                      (L=1 → complete graph; L=N_gcc-1 → path graph)
        Readability:  High L_norm → concepts far apart in semantic space →
                      reader must make long 'inferential leaps'.

    B5. Giant Component Fraction
        Formula:      f_gcc = |V_gcc| / N   ∈ [0, 1]
        Readability:  Low f_gcc → fragmented semantic graph → isolated themes →
                      hard to integrate into a coherent mental model.
    ─────────────────────────────────────────────────────────────────────────
    """
    N = G.number_of_nodes()
    if N < 2:
        return {k: 0.0 for k in [
            'density', 'avg_local_clustering', 'transitivity',
            'avg_path_length_norm', 'giant_component_fraction']}

    density  = nx.density(G)
    avg_clus = _safe(nx.average_clustering(G, weight='weight'))
    trans    = _safe(nx.transitivity(G))

    gcc  = _giant_component(G)
    n_gcc = gcc.number_of_nodes()
    gcc_frac = n_gcc / N

    if n_gcc >= 2:
        try:
            apl   = nx.average_shortest_path_length(gcc, weight=None)
            apl_n = (apl - 1) / max(n_gcc - 1, 1)
        except Exception:
            # Approximate with BFS samples
            sample_nodes = random.sample(list(gcc.nodes()), min(200, n_gcc))
            paths = []
            for src in sample_nodes:
                lengths = nx.single_source_shortest_path_length(gcc, src)
                paths.extend(lengths.values())
            apl   = float(np.mean(paths)) if paths else 1.0
            apl_n = (apl - 1) / max(n_gcc - 1, 1)
    else:
        apl_n = 0.0

    return {
        'density':                  _safe(density),
        'avg_local_clustering':     _safe(avg_clus),
        'transitivity':             _safe(trans),
        'avg_path_length_norm':     _safe(min(apl_n, 1.0)),
        'giant_component_fraction': _safe(gcc_frac),
    }


# ══════════════════════════════════════════════════════════════════════════════
# C. Centrality
# ══════════════════════════════════════════════════════════════════════════════

def _centrality_properties(G: nx.Graph, sample_k: int = 200) -> Dict[str, float]:
    """
    ─────────────────────────────────────────────────────────────────────────
    C1. Mean Betweenness Centrality (Normalised)
        Formula:      b(v) = Σ_{s≠v≠t} σ(s,t|v)/σ(s,t)
                      Normalised by networkx: b_norm(v) = b(v) / ((N-1)(N-2)/2)
        Property:     mean_betweenness = mean_v b_norm(v) ∈ [0,1]
        Readability:  High mean betweenness → a few 'bridge' concepts carry
                      the discourse; removing them would disconnect the text.

    C2. Betweenness Entropy (Normalised)
        Formula:      H_b = -Σ p_b(v) log p_b(v),  p_b(v) = b(v)/Σb
        Normalised:   H_b / log(N)   ∈ [0, 1]
        Readability:  High H_b → uniformly distributed bridging → balanced
                      narrative; low H_b → one bottleneck concept.

    C3. Mean Closeness Centrality
        Formula:      c(v) = (N-1) / Σⱼ d(v,j)   ∈ [0,1]
        Property:     mean_closeness = mean_v c(v)
        Readability:  High closeness → every concept is semantically close
                      to all others → easy lateral retrieval for the reader.

    C4. Mean Eigenvector Centrality
        Formula:      Ax = λx; eigenvector centrality = x_max
                      Normalised: max entry = 1 by convention.
        Property:     mean value of the normalised eigenvector
        Readability:  High mean eigenvector → many nodes are 'important'
                      (connected to other important nodes) → rich semantic neighbourhood.

    C5. PageRank Entropy (Normalised)
        Formula:      PR(v) = (1-d)/N + d Σ_{u→v} PR(u)/out(u)
        Property:     H_PR = -Σ PR(v) log PR(v) / log(N)   ∈ [0,1]
        Readability:  High H_PR → concepts equally salient; no 'star' theme.
    ─────────────────────────────────────────────────────────────────────────
    """
    N = G.number_of_nodes()
    if N < 3:
        return {k: 0.0 for k in [
            'mean_betweenness_norm', 'betweenness_entropy_norm',
            'mean_closeness', 'mean_eigenvector_centrality', 'pagerank_entropy_norm']}

    gcc = _giant_component(G)

    # C1, C2 – betweenness (approximate for large graphs)
    bc_dict = nx.betweenness_centrality(gcc, normalized=True,
                                        k=min(sample_k, gcc.number_of_nodes()))
    bc_vals = list(bc_dict.values())
    mean_bc = float(np.mean(bc_vals))
    bc_ent  = _entropy(bc_vals, base=N)

    # C3 – closeness
    cc_dict = nx.closeness_centrality(gcc)
    mean_cc = float(np.mean(list(cc_dict.values())))

    # C4 – eigenvector centrality
    try:
        ec_dict = nx.eigenvector_centrality(gcc, max_iter=300, weight='weight')        
        mean_ec = float(np.mean(list(ec_dict.values())))
    except nx.PowerIterationFailedConvergence:
        mean_ec = 0.0

    # C5 – PageRank entropy
    pr_dict  = nx.pagerank(gcc, alpha=0.85, weight='weight')
    pr_ent   = _entropy(list(pr_dict.values()), base=N)

    return {
        'mean_betweenness_norm':      _safe(mean_bc),
        'betweenness_entropy_norm':   _safe(bc_ent),
        'mean_closeness':             _safe(mean_cc),
        'mean_eigenvector_centrality':_safe(mean_ec),
        'pagerank_entropy_norm':      _safe(pr_ent),
    }


# ══════════════════════════════════════════════════════════════════════════════
# D. Spectral
# ══════════════════════════════════════════════════════════════════════════════

def _spectral_properties(G: nx.Graph) -> Dict[str, float]:
    """
    ─────────────────────────────────────────────────────────────────────────
    D1. Algebraic Connectivity (Normalised Fiedler Value)
        Formula:      λ₂ = second-smallest eigenvalue of Laplacian L
        Normalised:   λ₂_norm = λ₂ / N   ∈ [0, 1]
                      (max value N achieved only for complete graph K_N)
        Readability:  High λ₂ → strongly connected semantic network →
                      harder to partition the text's concepts → denser reading.

    D2. Spectral Gap (Normalised)
        Formula:      gap = (λ₁_A - λ₂_A) / λ₁_A
                      where λ₁_A ≥ λ₂_A are the two largest eigenvalues of A.
        Normalised:   already ∈ [0, 1]
        Readability:  Large gap → dominant community structure → well-defined themes.

    D3. Spectral Radius (Normalised)
        Formula:      ρ(A) = λ_max(A)
        Normalised:   ρ_norm = ρ(A) / (N - 1)   ∈ [0, 1]
                      (K_N has spectral radius N-1)
        Readability:  High ρ → graph has hub nodes; high local density.

    D4. Graph Energy (Normalised)
        Formula:      E(G) = Σᵢ |λᵢ(A)|
        Upper bound (McClelland):  E(G) ≤ √(N · 2|E|)
        Normalised:   E_norm = E(G) / √(N · 2|E|)   ∈ [0, 1]
        Readability:  High graph energy → more complex eigenvalue structure →
                      more heterogeneous semantic connectivity patterns.

    D5. Von Neumann Entropy (Normalised)
        Formula:      S = -Tr(ρ̂ log ρ̂)
                      where ρ̂ = L̃ / Tr(L̃), L̃ = normalised Laplacian
                      Equivalently: S = -Σᵢ μᵢ log μᵢ, μᵢ = λᵢ(L̃)/N
        Normalised:   S_norm = S / log(N)   ∈ [0, 1]
        Readability:  Maximum entropy (uniform eigenvalues) → most complex
                      semantic graph topology → hardest to read.
    ─────────────────────────────────────────────────────────────────────────
    """
    N = G.number_of_nodes()
    E = G.number_of_edges()
    if N < 3 or E == 0:
        return {k: 0.0 for k in [
            'algebraic_connectivity_norm', 'spectral_gap_norm',
            'spectral_radius_norm', 'graph_energy_norm', 'von_neumann_entropy_norm']}

    gcc  = _giant_component(G)
    Ngcc = gcc.number_of_nodes()
    Egcc = gcc.number_of_edges()

    # D1 – Algebraic connectivity
    lap_eigs = _laplacian_eigenvalues(gcc, normalised=False)
    lam2     = lap_eigs[1] if len(lap_eigs) > 1 else 0.0
    alg_conn_norm = lam2 / Ngcc

    # D2 – Spectral gap from adjacency matrix
    adj_eigs  = _adjacency_eigenvalues(gcc)
    lam1_A    = adj_eigs[0]  if len(adj_eigs) > 0 else 0.0
    lam2_A    = adj_eigs[1]  if len(adj_eigs) > 1 else 0.0
    spec_gap  = (lam1_A - lam2_A) / (lam1_A + 1e-9) if lam1_A > 0 else 0.0
    spec_gap  = _safe(max(0.0, min(spec_gap, 1.0)))

    # D3 – Spectral radius
    spec_radius = lam1_A / max(Ngcc - 1, 1)
    spec_radius = _safe(min(spec_radius, 1.0))

    # # D4 – Graph energy
    # energy = float(np.sum(np.abs(adj_eigs)))
    # mcclel = math.sqrt(Ngcc * 2 * Egcc) if Egcc > 0 else 1.0
    # energy_norm = _safe(min(energy / mcclel, 1.0))

    # # D5 – Von Neumann entropy
    # nl_eigs = _laplacian_eigenvalues(gcc, normalised=True)
    # mu      = nl_eigs / (np.sum(nl_eigs) + 1e-9)
    # vn_ent  = _entropy(mu.tolist(), base=Ngcc)

    # return {
    #     'algebraic_connectivity_norm':  _safe(min(alg_conn_norm, 1.0)),
    #     'spectral_gap_norm':            _safe(spec_gap),
    #     'spectral_radius_norm':         _safe(spec_radius),
    #     'graph_energy_norm':            _safe(energy_norm),
    #     'von_neumann_entropy_norm':     _safe(vn_ent),
    # }

# D4 – Graph energy
    energy = float(np.sum(np.abs(adj_eigs)))
    mcclel = math.sqrt(Ngcc * 2 * Egcc) if Egcc > 0 else 1.0
    energy_norm = _safe(min(energy / mcclel, 1.0))

    # D5 – Von Neumann entropy
    nl_eigs = _laplacian_eigenvalues(gcc, normalised=True)
    # Safely handle the circuit breaker dummy array
    if len(nl_eigs) <= 2 and Ngcc > 800:
        vn_ent = 0.0
    else:
        mu      = nl_eigs / (np.sum(nl_eigs) + 1e-9)
        vn_ent  = _entropy(mu.tolist(), base=Ngcc)

    return {
        'algebraic_connectivity_norm':  _safe(min(alg_conn_norm, 1.0)),
        'spectral_gap_norm':            _safe(spec_gap),
        'spectral_radius_norm':         _safe(spec_radius),
        'graph_energy_norm':            _safe(energy_norm),
        'von_neumann_entropy_norm':     _safe(vn_ent),
    }

# ══════════════════════════════════════════════════════════════════════════════
# E. Community Structure
# ══════════════════════════════════════════════════════════════════════════════

def _community_properties(G: nx.Graph) -> Dict[str, float]:
    """
    ─────────────────────────────────────────────────────────────────────────
    E1. Modularity (Normalised)
        Formula:      Q = Σ_c [L_c/|E| - (d_c/(2|E|))²]
                      where L_c = edges within community c,
                            d_c = sum of degrees in c.
        Range:        Q ∈ [-0.5, 1]
        Normalised:   Q_norm = (Q + 0.5) / 1.5   ∈ [0, 1]
        Readability:  High Q → well-separated thematic communities →
                      distinct topics → EASIER reading (clear structure).

    E2. Number of Communities (Normalised)
        Formula:      n_c = number of Louvain communities
        Normalised:   n_c_norm = 1 - (n_c - 1)/(N - 1)   ∈ [0, 1]
        Readability:  Many small communities → fragmented topics → harder reading.

    E3. Community Size Entropy (Normalised)
        Formula:      H_c = -Σ_c (|c|/N) log(|c|/N)
        Normalised:   H_c / log(n_c)   ∈ [0, 1]
        Readability:  High H_c → communities of similar size →
                      balanced thematic complexity.

    E4. Coverage (Intra-Community Edge Fraction)
        Formula:      cov = |E_intra| / |E|   ∈ [0, 1]
        Readability:  High coverage → most semantic connections are
                      within-theme → cohesive, self-contained discourse.
    ─────────────────────────────────────────────────────────────────────────
    """
    N = G.number_of_nodes()
    if N < 3:
        return {k: 0.0 for k in [
            'modularity_norm', 'num_communities_norm',
            'community_size_entropy_norm', 'community_coverage']}

    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G, weight='weight',
                                                     random_state=42)
        Q = community_louvain.modularity(partition, G, weight='weight')
    except ImportError:
        # Fallback: greedy modularity
        from networkx.algorithms.community import greedy_modularity_communities
        comms = greedy_modularity_communities(G, weight='weight')
        partition = {}
        for cid, comm in enumerate(comms):
            for node in comm:
                partition[node] = cid
        Q = nx.community.modularity(G, [set(c) for c in comms], weight='weight')

    # E1
    Q_norm = _safe((Q + 0.5) / 1.5)
    Q_norm = max(0.0, min(Q_norm, 1.0))

    # E2
    n_c = len(set(partition.values()))
    n_c_norm = 1.0 - (n_c - 1) / max(N - 1, 1)
    n_c_norm = max(0.0, min(n_c_norm, 1.0))

    # E3
    comm_sizes = list({c: 0 for c in partition.values()}.keys())
    size_dist  = [sum(1 for v in partition.values() if v == c)
                  for c in set(partition.values())]
    h_c = _entropy(size_dist, base=max(n_c, 2))

    # E4 – intra-community edge fraction
    intra = sum(1 for u, v in G.edges() if partition.get(u) == partition.get(v))
    coverage = intra / max(G.number_of_edges(), 1)

    return {
        'modularity_norm':              _safe(Q_norm),
        'num_communities_norm':         _safe(n_c_norm),
        'community_size_entropy_norm':  _safe(h_c),
        'community_coverage':           _safe(coverage),
    }


# ══════════════════════════════════════════════════════════════════════════════
# F. Assortativity
# ══════════════════════════════════════════════════════════════════════════════

def _assortativity_properties(G: nx.Graph) -> Dict[str, float]:
    """
    ─────────────────────────────────────────────────────────────────────────
    F1. Degree Assortativity (Normalised)
        Formula:      r = [Σ_{ij} ij(e_{ij} - q_i q_j)] / σ_q²
                      where e_{ij} = fraction of edges connecting degrees i,j
                            q_i = excess degree distribution
        Range:        r ∈ [-1, 1]
        Normalised:   r_norm = (r + 1) / 2   ∈ [0, 1]
        Readability:  r > 0 (assortative) → high-degree hubs connect to hubs →
                      core-periphery structure; strong thematic anchors.
                      r < 0 (dissortative) → hubs bridge low-degree nodes →
                      star-like global structure with one dominant topic.
    ─────────────────────────────────────────────────────────────────────────
    """
    if G.number_of_edges() < 2:
        return {'degree_assortativity_norm': 0.5}

    try:
        r = nx.degree_assortativity_coefficient(G)
    except Exception:
        r = 0.0
    r_norm = (r + 1) / 2
    return {'degree_assortativity_norm': _safe(r_norm)}


# ══════════════════════════════════════════════════════════════════════════════
# G. Weight-based Properties
# ══════════════════════════════════════════════════════════════════════════════

def _weight_properties(G: nx.Graph) -> Dict[str, float]:
    """
    ─────────────────────────────────────────────────────────────────────────
    G1. Mean Edge Weight
        Formula:      w̄ = (1/|E|) Σ_{(u,v)} w_{uv}   ∈ [0, 1]
                      (weights already normalised to [0,1] by graph builder)
        Readability:  High w̄ → most concept pairs are strongly semantically
                      related → tight, specialised vocabulary → harder reading.

    G2. Weight Entropy (Normalised)
        Formula:      H_w = -Σ p_w log p_w,
                      where weights are discretised into 20 bins.
        Normalised:   H_w / log(20)   ∈ [0, 1]
        Readability:  High H_w → heterogeneous semantic relatedness levels →
                      complex discourse with both strong and weak links.

    G3. Disparity (Normalised)
        Formula:      Y(i) = Σⱼ (w_{ij}/sᵢ)²  where sᵢ = Σⱼ w_{ij} (strength)
                      Average over all nodes: Ȳ = (1/N) Σᵢ Y(i)
                      Range:  [1/k_max, 1]
        Normalised:   Ȳ_norm = (Ȳ - 1/k_max) / (1 - 1/k_max)   ∈ [0, 1]
        Readability:  High Ȳ → each node's strength concentrated on few edges →
                      sparse local semantic focus → specialised, hard-to-read text.
    ─────────────────────────────────────────────────────────────────────────
    """
    if G.number_of_edges() == 0:
        return {'mean_edge_weight': 0.0, 'weight_entropy_norm': 0.0, 'disparity_norm': 0.0}

    weights = [d.get('weight', 1.0) for _, _, d in G.edges(data=True)]

    # G1
    mean_w = float(np.mean(weights))

    # G2
    bins = np.histogram(weights, bins=20, range=(0, 1))[0]
    w_ent = _entropy(bins.tolist(), base=20)

    # G3
    disparities = []
    for node in G.nodes():
        nbrs = list(G[node].items())
        if not nbrs:
            continue
        ws = np.array([d.get('weight', 1.0) for _, d in nbrs])
        s  = ws.sum()
        if s == 0:
            continue
        Y  = float(np.sum((ws / s) ** 2))
        disparities.append(Y)

    if disparities:
        mean_Y  = float(np.mean(disparities))
        k_max   = max(d for _, d in G.degree())
        y_min   = 1.0 / max(k_max, 1)
        disp_n  = (mean_Y - y_min) / max(1.0 - y_min, 1e-9)
        disp_n  = max(0.0, min(disp_n, 1.0))
    else:
        disp_n = 0.0

    return {
        'mean_edge_weight':   _safe(mean_w),
        'weight_entropy_norm':_safe(w_ent),
        'disparity_norm':     _safe(disp_n),
    }


# ══════════════════════════════════════════════════════════════════════════════
# H. Multiplex-specific Properties
# ══════════════════════════════════════════════════════════════════════════════

def _multiplex_properties(
    G_co:  nx.Graph,
    G_sim: nx.Graph,
    G_dis: nx.Graph,
) -> Dict[str, float]:
    """
    ─────────────────────────────────────────────────────────────────────────
    H1. Interlayer Degree Correlation (Normalised)
        Formula:      ρ = Pearson(k_co(v), k_sim(v))  for all v ∈ V
                      Averaged over the 3 layer pairs.
        Range:        ρ ∈ [-1, 1]
        Normalised:   ρ_norm = (mean_ρ + 1) / 2   ∈ [0, 1]
        Readability:  High ρ → nodes important in one layer important in all →
                      consistent conceptual centrality.

    H2. Edge Overlap (Normalised)
        Formula:      O_{αβ} = |E_α ∩ E_β| / |E_α ∪ E_β|   (Jaccard for edges)
                      Averaged over layer pairs.
        Range:        ∈ [0, 1]
        Readability:  High overlap → layers agree on what's connected →
                      robust, unambiguous semantic associations.

    H3. Multiplex Participation Coefficient (Normalised)
        Formula:      P(v) = B/(B-1) · (1 - Σ_α (k_{vα}/k_v)²)
                      B = number of layers, k_{vα} = degree in layer α,
                      k_v = total degree across all layers.
        Range:        ∈ [0, 1]; 1 = perfectly balanced across layers.
        Property:     Mean P(v) over all nodes.
        Readability:  High P̄ → nodes engage all three semantic relation types →
                      rich multi-dimensional conceptual representation.

    H4. Layer Redundancy
        Formula:      Redundancy = mean_v [1 - unique_layers(v)/B]
                      where unique_layers(v) = # layers in which v has ≥ 1 edge
        Range:        ∈ [0, 1]
        Readability:  High redundancy → nodes appear in all layers →
                      multi-modal semantic saturation → complex text.
    ─────────────────────────────────────────────────────────────────────────
    """
    layers = [G_co, G_sim, G_dis]
    B      = len(layers)
    all_nodes = set()
    for G in layers:
        all_nodes.update(G.nodes())

    if not all_nodes:
        return {k: 0.0 for k in [
            'interlayer_correlation_norm', 'edge_overlap_norm',
            'multiplex_participation_norm', 'layer_redundancy']}

    nodes_list = list(all_nodes)

    # H1 – interlayer degree correlation
    deg_matrix = np.array([
        [G.degree(n) if n in G.nodes() else 0 for G in layers]
        for n in nodes_list
    ], dtype=float)   # (N, B)

    corrs = []
    for i in range(B):
        for j in range(i + 1, B):
            a, b = deg_matrix[:, i], deg_matrix[:, j]
            if np.std(a) > 0 and np.std(b) > 0:
                corrs.append(float(np.corrcoef(a, b)[0, 1]))
    mean_corr      = float(np.mean(corrs)) if corrs else 0.0
    il_corr_norm   = (mean_corr + 1) / 2

    # H2 – edge overlap (Jaccard per pair)
    overlaps = []
    for i in range(B):
        for j in range(i + 1, B):
            Ei  = set(frozenset(e) for e in layers[i].edges())
            Ej  = set(frozenset(e) for e in layers[j].edges())
            inter = len(Ei & Ej)
            union = len(Ei | Ej)
            overlaps.append(inter / union if union > 0 else 0.0)
    mean_overlap = float(np.mean(overlaps)) if overlaps else 0.0

    # H3 – multiplex participation coefficient
    participations = []
    for n in nodes_list:
        k_alpha = np.array([G.degree(n) if n in G.nodes() else 0
                            for G in layers], dtype=float)
        k_total = k_alpha.sum()
        if k_total == 0:
            participations.append(0.0)
            continue
        P = (B / (B - 1)) * (1.0 - np.sum((k_alpha / k_total) ** 2))
        participations.append(float(np.clip(P, 0, 1)))
    mean_P = float(np.mean(participations))

    # H4 – layer redundancy
    redundancies = []
    for n in nodes_list:
        active = sum(1 for G in layers if n in G.nodes() and G.degree(n) > 0)
        redundancies.append(active / B)
    mean_red = float(np.mean(redundancies))

    return {
        'interlayer_correlation_norm':  _safe(min(il_corr_norm, 1.0)),
        'edge_overlap_norm':            _safe(mean_overlap),
        'multiplex_participation_norm': _safe(mean_P),
        'layer_redundancy':             _safe(mean_red),
    }


# ══════════════════════════════════════════════════════════════════════════════
# I. Semantic Readability Properties
# ══════════════════════════════════════════════════════════════════════════════

def _semantic_readability_properties(G: nx.Graph) -> Dict[str, float]:
    """
    ─────────────────────────────────────────────────────────────────────────
    I1. Thematic Coherence
        Formula:      TC = (1/|E_intra|) Σ_{(u,v) ∈ E_intra} w_sim(u,v)
                      E_intra = edges whose endpoints share the same community.
        Range:        ∈ [0, 1]  (w_sim already in [0,1])
        Readability:  High TC → concepts within the same theme are strongly
                      semantically related → clear, coherent topic clusters →
                      EASIER reading.

    I2. Inferential Leap Index (Normalised)
        Formula:      ILI = (1/|E_inter|) Σ_{(u,v) ∈ E_inter} w_sim(u,v)
        Range:        ∈ [0, 1]
        Readability:  High ILI → across-theme concept pairs still have
                      moderate semantic similarity → bridging ideas help →
                      MODERATE difficulty; low ILI → sudden jumps between themes.

    I3. Narrative Flow
        Formula:      NF = average_clustering(G_discourse)  ∈ [0, 1]
        Readability:  High NF → consecutive discourse segments form tightly
                      connected triplets → smooth, well-structured narrative.
    ─────────────────────────────────────────────────────────────────────────
    """
    if G.number_of_edges() == 0:
        return {'thematic_coherence': 0.0, 'inferential_leap_norm': 0.0,
                'narrative_flow': 0.0}

    # Community detection
    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G, weight='weight',
                                                     random_state=42)
    except ImportError:
        from networkx.algorithms.community import greedy_modularity_communities
        comms = greedy_modularity_communities(G, weight='weight')
        partition = {}
        for cid, comm in enumerate(comms):
            for node in comm:
                partition[node] = cid

    intra_weights, inter_weights = [], []
    for u, v, d in G.edges(data=True):
        w = d.get('w_sim', d.get('weight', 0.0))
        if partition.get(u) == partition.get(v):
            intra_weights.append(w)
        else:
            inter_weights.append(w)

    tc  = float(np.mean(intra_weights)) if intra_weights else 0.0
    ili = float(np.mean(inter_weights)) if inter_weights else 0.0

    # Narrative flow from discourse layer (stored as 'w_dis' edge attribute)
    dis_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('w_dis', 0) > 0]
    if dis_edges:
        G_dis_view = G.edge_subgraph(dis_edges)
        nf = _safe(nx.average_clustering(G_dis_view, weight='w_dis'))
    else:
        nf = 0.0

    return {
        'thematic_coherence':    _safe(tc),
        'inferential_leap_norm': _safe(ili),
        'narrative_flow':        _safe(nf),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Master function
# ══════════════════════════════════════════════════════════════════════════════

def compute_all_properties(
    G_agg: nx.Graph,
    G_co:  nx.Graph,
    G_sim: nx.Graph,
    G_dis: nx.Graph,
    betweenness_sample: int = 200,
) -> Dict[str, float]:
    """
    Compute all 35 normalised graph-theoretic properties.

    Parameters
    ----------
    G_agg : aggregate weighted multiplex graph
    G_co  : co-occurrence layer
    G_sim : semantic similarity layer
    G_dis : discourse adjacency layer

    Returns
    -------
    dict[str, float]  — all values ∈ [0, 1]
    """
    logger.info("Computing graph properties …")
    props: Dict[str, float] = {}

    logger.info("  A. Degree properties …")
    props.update(_degree_properties(G_agg))

    logger.info("  B. Connectivity properties …")
    props.update(_connectivity_properties(G_agg))

    logger.info("  C. Centrality properties …")
    props.update(_centrality_properties(G_agg, sample_k=betweenness_sample))

    logger.info("  D. Spectral properties …")
    props.update(_spectral_properties(G_agg))

    logger.info("  E. Community properties …")
    props.update(_community_properties(G_agg))

    logger.info("  F. Assortativity …")
    props.update(_assortativity_properties(G_agg))

    logger.info("  G. Weight-based properties …")
    props.update(_weight_properties(G_agg))

    logger.info("  H. Multiplex properties …")
    props.update(_multiplex_properties(G_co, G_sim, G_dis))

    logger.info("  I. Semantic readability properties …")
    props.update(_semantic_readability_properties(G_agg))

    # Sanity-clip all to [0,1]
    for key in props:
        props[key] = max(0.0, min(1.0, _safe(props[key])))

    logger.info(f"  ✓ {len(props)} properties computed.")
    return props