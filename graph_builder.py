"""
graph_builder.py – Build the three-layer multiplex semantic knowledge graph.

Layer 1 – Co-occurrence (G_co)
    Two nodes share an edge if their source sentences appear within the
    same sliding window of COOCCURRENCE_WINDOW consecutive sentences.
    Edge weight = normalised co-occurrence count.

    w_co(u,v) = count(u,v) / max_count   ∈ (0, 1]

Layer 2 – Semantic Similarity (G_sim)
    Two nodes share an edge if their embeddings have cosine similarity
    above SIMILARITY_THRESHOLD.

    w_sim(u,v) = cos(e_u, e_v)   ∈ [threshold, 1]

Layer 3 – Discourse Adjacency (G_dis)
    Two nodes share an edge if any of their source sentences lie in the
    same or adjacent paragraphs.  Weight decays with discourse distance.

    d(u,v) = min sentence-index distance
    w_dis(u,v) = exp(-λ · d(u,v))   ∈ (0, 1]

Aggregate graph (G_agg)
    Weighted sum of all three layers' adjacency matrices.
    w_agg(u,v) = α·w_co + β·w_sim + γ·w_dis,  then re-normalised to [0,1].
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from src.node_extractor import GraphNode, EmbeddingCache
from src.text_processor  import TextDocument

logger = logging.getLogger(__name__)


# ── Helper ─────────────────────────────────────────────────────────────────────

def _add_or_update_edge(G: nx.Graph, u: str, v: str, weight: float,
                        layer: str) -> None:
    """Add edge (u,v) to G; accumulate weight if already present."""
    if G.has_edge(u, v):
        G[u][v]['weight']        = G[u][v]['weight'] + weight
        G[u][v][f'w_{layer}']   = G[u][v].get(f'w_{layer}', 0.0) + weight
    else:
        G.add_edge(u, v, weight=weight, **{f'w_{layer}': weight})


def _normalise_weights(G: nx.Graph, attr: str = 'weight') -> None:
    """Scale all edge weights in G to [0, 1]."""
    if G.number_of_edges() == 0:
        return
    w_vals = [d[attr] for _, _, d in G.edges(data=True) if attr in d]
    w_max  = max(w_vals) if w_vals else 1.0
    if w_max == 0:
        return
    for u, v in G.edges():
        if attr in G[u][v]:
            G[u][v][attr] /= w_max


# ── Layer 1 – Co-occurrence ────────────────────────────────────────────────────

def build_cooccurrence_layer(
    nodes:   List[GraphNode],
    doc:     TextDocument,
    window:  int = 5,
) -> nx.Graph:
    """
    w_co(u,v) = count(u,v) / max_count

    Mathematical definition
    -----------------------
    Let S_u = set of sentence indices containing node u.
    Define cooccurrence:
        count(u,v) = |{(i,j) : i ∈ S_u, j ∈ S_v, |i-j| < window}|
    Then normalise: w_co(u,v) = count(u,v) / max_{(u',v')} count(u',v')
    """
    G = nx.Graph()
    for n in nodes:
        G.add_node(n.node_id, **{
            'node_type': n.node_type,
            'text':      n.text,
            'frequency': n.frequency,
        })

    # Build sentence_id → list of nodes lookup
    sent_to_nodes: Dict[int, List[str]] = defaultdict(list)
    for n in nodes:
        for sid in n.sentence_ids:
            sent_to_nodes[sid].append(n.node_id)

    co_count: Dict[Tuple[str, str], int] = defaultdict(int)

    n_sents = doc.n_sentences
    for i in range(n_sents):
        window_sents = range(max(0, i - window), min(n_sents, i + window + 1))
        window_nodes = []
        for j in window_sents:
            window_nodes.extend(sent_to_nodes[j])
        for u, v in combinations(set(window_nodes), 2):
            key = tuple(sorted([u, v]))
            co_count[key] += 1

    if not co_count:
        return G

    max_count = max(co_count.values())
    for (u, v), cnt in co_count.items():
        w = cnt / max_count
        _add_or_update_edge(G, u, v, w, 'co')

    logger.info(f"Co-occurrence layer: {G.number_of_edges()} edges.")
    return G


# ── Layer 2 – Semantic Similarity ─────────────────────────────────────────────

def build_similarity_layer(
    nodes:     List[GraphNode],
    threshold: float = 0.40,
) -> nx.Graph:
    """
    w_sim(u,v) = cos(e_u, e_v)   if above threshold, else no edge.

    Cosine similarity with L2-normalised embeddings simplifies to dot product:
        cos(e_u, e_v) = e_u · e_v

    We keep only edges where cos(e_u, e_v) ≥ threshold to avoid a dense
    near-complete graph.
    """
    G = nx.Graph()
    for n in nodes:
        G.add_node(n.node_id, node_type=n.node_type,
                   text=n.text, frequency=n.frequency)

    if not nodes:
        return G

    embs = np.stack([n.embedding for n in nodes])       # (N, D), L2-normalised
    sim  = embs @ embs.T                                 # (N, N) cosine similarities

    ids  = [n.node_id for n in nodes]
    n    = len(ids)
    for i in range(n):
        for j in range(i + 1, n):
            cos_sim = float(sim[i, j])
            if cos_sim >= threshold:
                _add_or_update_edge(G, ids[i], ids[j], cos_sim, 'sim')

    logger.info(f"Similarity layer: {G.number_of_edges()} edges "
                f"(threshold={threshold}).")
    return G


# ── Layer 3 – Discourse Adjacency ─────────────────────────────────────────────

def build_discourse_layer(
    nodes:   List[GraphNode],
    doc:     TextDocument,
    decay:   float = 1.0,
) -> nx.Graph:
    """
    Discourse adjacency with exponential distance decay.

    d(u,v) = min_{i ∈ S_u, j ∈ S_v} |i - j|   (sentence-level distance)

    w_dis(u,v) = exp(-λ · d(u,v))

    λ = decay controls how quickly adjacency fades with distance.
    d = 0 → w = 1   (co-referential)
    d = 1 → w = e^{-λ}  (adjacent sentences)
    """
    G = nx.Graph()
    for n in nodes:
        G.add_node(n.node_id, node_type=n.node_type,
                   text=n.text, frequency=n.frequency)

    # paragraph membership: node → set of paragraph indices
    sent_to_para: Dict[int, int] = {}
    for para_idx, sent_ids in enumerate(doc.paragraphs):
        for sid in sent_ids:
            sent_to_para[sid] = para_idx

    ids = [n.node_id for n in nodes]
    for i in range(len(nodes)):
        ni = nodes[i]
        for j in range(i + 1, len(nodes)):
            nj = nodes[j]
            # Minimum sentence distance
            min_d = float('inf')
            for si in ni.sentence_ids:
                for sj in nj.sentence_ids:
                    d = abs(si - sj)
                    if d < min_d:
                        min_d = d

            if min_d == float('inf'):
                continue

            w = math.exp(-decay * min_d)
            if w > 1e-4:                         # prune negligible edges
                _add_or_update_edge(G, ids[i], ids[j], w, 'dis')

    logger.info(f"Discourse adjacency layer: {G.number_of_edges()} edges.")
    return G


# ── Aggregate graph ────────────────────────────────────────────────────────────

def build_aggregate_graph(
    G_co:   nx.Graph,
    G_sim:  nx.Graph,
    G_dis:  nx.Graph,
    alpha:  float = 1.0,
    beta:   float = 1.0,
    gamma:  float = 1.0,
) -> nx.Graph:
    """
    w_agg(u,v) = α·w_co(u,v) + β·w_sim(u,v) + γ·w_dis(u,v)

    The result is re-normalised so that max(w_agg) = 1.

    Node attributes are merged from all three layers.
    """
    # Start from the union of all nodes
    all_nodes = set(G_co.nodes()) | set(G_sim.nodes()) | set(G_dis.nodes())
    G_agg = nx.Graph()

    for nid in all_nodes:
        attrs = {}
        for G in (G_co, G_sim, G_dis):
            if nid in G.nodes():
                attrs.update(G.nodes[nid])
        G_agg.add_node(nid, **attrs)

    # Merge edges
    all_edges = (set(G_co.edges()) | set(G_sim.edges()) | set(G_dis.edges()))
    for u, v in all_edges:
        w = (alpha * G_co[u][v]['w_co'] if G_co.has_edge(u, v) else 0.0) + \
            (beta  * G_sim[u][v]['w_sim'] if G_sim.has_edge(u, v) else 0.0) + \
            (gamma * G_dis[u][v]['w_dis'] if G_dis.has_edge(u, v) else 0.0)

        w_co_  = G_co[u][v].get('w_co',  0.0) if G_co.has_edge(u, v)  else 0.0
        w_sim_ = G_sim[u][v].get('w_sim',0.0) if G_sim.has_edge(u, v) else 0.0
        w_dis_ = G_dis[u][v].get('w_dis',0.0) if G_dis.has_edge(u, v) else 0.0

        G_agg.add_edge(u, v, weight=w,
                       w_co=w_co_, w_sim=w_sim_, w_dis=w_dis_)

    _normalise_weights(G_agg, 'weight')
    logger.info(f"Aggregate graph: {G_agg.number_of_nodes()} nodes, "
                f"{G_agg.number_of_edges()} edges.")
    return G_agg


# ── Multiplex container ────────────────────────────────────────────────────────

class MultiplexGraph:
    """
    Container for the three-layer multiplex graph + aggregate.

    Attributes
    ----------
    layers  : dict mapping layer name → nx.Graph
    G_agg   : aggregate weighted graph
    nodes   : list of GraphNode objects (the conceptual elements)
    """

    def __init__(
        self,
        G_co:   nx.Graph,
        G_sim:  nx.Graph,
        G_dis:  nx.Graph,
        G_agg:  nx.Graph,
        nodes:  List[GraphNode],
    ):
        self.layers = {
            "cooccurrence": G_co,
            "similarity":   G_sim,
            "discourse":    G_dis,
        }
        self.G_agg = G_agg
        self.nodes = nodes
        self._node_lookup = {n.node_id: n for n in nodes}

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        return self._node_lookup.get(node_id)

    def summary(self) -> str:
        lines = [f"MultiplexGraph — {len(self.nodes)} conceptual nodes",
                 f"  Aggregate   : {self.G_agg.number_of_edges()} edges"]
        for name, G in self.layers.items():
            lines.append(f"  {name:<14}: {G.number_of_edges()} edges")
        return "\n".join(lines)


# ── Full pipeline ──────────────────────────────────────────────────────────────

def build_multiplex_graph(
    nodes:      List[GraphNode],
    doc:        TextDocument,
    sim_threshold: float  = 0.40,
    window:        int    = 5,
    decay:         float  = 1.0,
    alpha:         float  = 1.0,
    beta:          float  = 1.0,
    gamma:         float  = 1.0,
) -> MultiplexGraph:
    """
    End-to-end graph construction from a node list and a TextDocument.
    """
    logger.info("Building Layer 1: Co-occurrence …")
    G_co  = build_cooccurrence_layer(nodes, doc, window)

    logger.info("Building Layer 2: Semantic Similarity …")
    G_sim = build_similarity_layer(nodes, sim_threshold)

    logger.info("Building Layer 3: Discourse Adjacency …")
    G_dis = build_discourse_layer(nodes, doc, decay)

    logger.info("Building Aggregate Graph …")
    G_agg = build_aggregate_graph(G_co, G_sim, G_dis, alpha, beta, gamma)

    return MultiplexGraph(G_co, G_sim, G_dis, G_agg, nodes)