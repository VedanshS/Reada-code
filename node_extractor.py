"""
node_extractor.py – Extract three node types for the multiplex graph.

Node types
----------
Entity (E)
    Named real-world things: persons, places, orgs, etc.
    Extracted with SpaCy NER; deduplicated and frequency-filtered.

TopicCluster (T)
    Latent thematic clusters discovered by embedding sentences into a
    vector space and running K-Means.  Each cluster's centroid becomes a node.

Proposition (P)
    Salient sentences selected by TextRank-style graph saliency scoring.

All nodes carry:
    node_id      : str          unique identifier (e.g. "E_sherlock_holmes")
    node_type    : str          "entity" | "topic" | "proposition"
    text         : str          human-readable label
    embedding    : np.ndarray   dense vector (from sentence-transformers)
    frequency    : int / float  salience weight
    sentence_ids : list[int]    sentence positions where this node appears
"""

from __future__ import annotations

import re
import logging
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from src.text_processor import TextDocument

logger = logging.getLogger(__name__)


# ── Data structure ─────────────────────────────────────────────────────────────

@dataclass
class GraphNode:
    node_id:     str
    node_type:   str                      # "entity" | "topic" | "proposition"
    text:        str
    embedding:   np.ndarray
    frequency:   float                    = 1.0
    sentence_ids: List[int]              = field(default_factory=list)

    def __hash__(self):  return hash(self.node_id)
    def __eq__(self, o): return self.node_id == o.node_id if isinstance(o, GraphNode) else False


# ── Embedding helper ───────────────────────────────────────────────────────────

class EmbeddingCache:
    """Lazy-loaded sentence-transformers encoder with memoisation."""

    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        self._model_name = model_name
        self._model      = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model '{self._model_name}' …")
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: List[str], batch_size: int = 64,
               show_progress: bool = False) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,          # L2-normalised → cosine = dot
        )
        return vecs.astype(np.float32)


# ── Entity extraction ──────────────────────────────────────────────────────────

_SLUG = re.compile(r'[^a-z0-9_]')

def _slugify(text: str) -> str:
    return _SLUG.sub('_', text.lower().strip())[:60]


def extract_entities(
    doc: TextDocument,
    spacy_model: str        = "en_core_web_lg",
    entity_types: List[str] = None,
    min_freq: int           = 2,
    encoder: EmbeddingCache = None,
) -> List[GraphNode]:
    """
    Run SpaCy NER over the book and return deduplicated entity nodes.

    Entity text is normalised (lower-cased, leading articles dropped).
    Nodes whose raw frequency < *min_freq* are discarded.
    The node embedding is the mean embedding of all sentences containing it.
    """
    import spacy

    if entity_types is None:
        from config import ENTITY_TYPES
        entity_types = ENTITY_TYPES
    if encoder is None:
        encoder = EmbeddingCache()

    logger.info("Extracting entities with SpaCy NER …")
    try:
        nlp = spacy.load(spacy_model)
    except OSError:
        raise OSError(f"SpaCy model '{spacy_model}' not found. "
                      f"Run: python -m spacy download {spacy_model}")
    nlp.max_length = 3_000_000

    # Process sentences in batches
    entity_sents: Dict[str, List[int]] = defaultdict(list)   # normalised text → sent ids
    entity_labels: Dict[str, str]      = {}                   # normalised → label

    batch_size = 500
    sentences  = doc.sentences

    for batch_start in range(0, len(sentences), batch_size):
        batch = sentences[batch_start : batch_start + batch_size]
        for rel_i, spacy_doc in enumerate(nlp.pipe(batch, batch_size=64)):
            abs_i = batch_start + rel_i
            for ent in spacy_doc.ents:
                if ent.label_ not in entity_types:
                    continue
                norm = _slugify(ent.text)
                if len(norm) < 2:
                    continue
                entity_sents[norm].append(abs_i)
                entity_labels[norm] = ent.text.strip()

    # Filter by frequency
    entity_sents = {k: v for k, v in entity_sents.items()
                    if len(set(v)) >= min_freq}

    if not entity_sents:
        logger.warning("No entities found above min_freq threshold.")
        return []

    # Embed: mean of the sentences containing each entity
    sent_embs = encoder.encode(sentences, show_progress=True)
    nodes: List[GraphNode] = []

    for norm, sent_ids in entity_sents.items():
        unique_ids  = sorted(set(sent_ids))
        mean_emb    = sent_embs[unique_ids].mean(axis=0)
        mean_emb    /= (np.linalg.norm(mean_emb) + 1e-9)
        nodes.append(GraphNode(
            node_id      = f"E_{norm}",
            node_type    = "entity",
            text         = entity_labels[norm],
            embedding    = mean_emb,
            frequency    = float(len(sent_ids)),
            sentence_ids = unique_ids,
        ))

    logger.info(f"  → {len(nodes)} entity nodes extracted.")
    return nodes


# ── Topic-cluster extraction ───────────────────────────────────────────────────

def _optimal_k(embeddings: np.ndarray, k_min: int, k_max: int) -> int:
    """Pick k that maximises silhouette score."""
    best_k, best_score = k_min, -1.0
    sample = embeddings
    if len(sample) > 2000:
        idx    = np.random.choice(len(sample), 2000, replace=False)
        sample = sample[idx]
    for k in range(k_min, min(k_max + 1, len(sample))):
        km  = KMeans(n_clusters=k, random_state=42, n_init=5)
        lbl = km.fit_predict(sample)
        sc  = silhouette_score(sample, lbl, sample_size=min(500, len(sample)))
        if sc > best_score:
            best_k, best_score = k, sc
    logger.info(f"  Optimal k = {best_k} (silhouette = {best_score:.3f})")
    return best_k


def extract_topics(
    doc: TextDocument,
    encoder: EmbeddingCache   = None,
    num_topics: int | str     = "auto",
    k_min: int                = 5,
    k_max: int                = 30,
    top_sentences_per_cluster: int = 3,
) -> List[GraphNode]:
    """
    Embed every sentence, cluster with K-Means, create one node per cluster.

    The cluster label is formed from the *top_sentences_per_cluster*
    sentences closest to the centroid.
    The cluster embedding IS the centroid (L2-normalised).
    Each cluster node carries the sentence_ids of its member sentences.
    """
    if encoder is None:
        encoder = EmbeddingCache()

    logger.info("Computing sentence embeddings for topic discovery …")
    sentences = doc.sentences
    embs      = encoder.encode(sentences, show_progress=True)  # (N, D)

    if num_topics == "auto":
        k = _optimal_k(embs, k_min, k_max)
    else:
        k = int(num_topics)

    logger.info(f"Clustering {len(sentences)} sentences into {k} topics …")
    km     = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    labels = km.fit_predict(embs)

    nodes: List[GraphNode] = []
    for cluster_id in range(k):
        mask    = (labels == cluster_id)
        indices = np.where(mask)[0].tolist()
        if not indices:
            continue
        centroid = km.cluster_centers_[cluster_id]
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)

        # Label: sentences closest to centroid
        dists = np.linalg.norm(embs[indices] - centroid, axis=1)
        top   = np.argsort(dists)[:top_sentences_per_cluster]
        label_sents = [sentences[indices[t]][:80] for t in top]
        label = " | ".join(label_sents)

        nodes.append(GraphNode(
            node_id      = f"T_{cluster_id:03d}",
            node_type    = "topic",
            text         = label,
            embedding    = centroid.astype(np.float32),
            frequency    = float(len(indices)),
            sentence_ids = indices,
        ))

    logger.info(f"  → {len(nodes)} topic-cluster nodes extracted.")
    return nodes


# ── Proposition extraction ─────────────────────────────────────────────────────

def _textrank_scores(embs: np.ndarray, damping: float = 0.85,
                     max_iter: int = 100) -> np.ndarray:
    """
    TextRank-style salience scoring.

    Builds a fully-connected similarity graph between sentences,
    then runs power-iteration PageRank to score each sentence.
    """
    n   = len(embs)
    sim = embs @ embs.T                         # cosine similarities (L2-normalised)
    np.fill_diagonal(sim, 0.0)
    sim = np.clip(sim, 0.0, None)               # keep only positive similarities

    # Row-normalise → transition matrix
    row_sums = sim.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    P = sim / row_sums

    # Power iteration
    rank = np.ones(n) / n
    for _ in range(max_iter):
        rank_new = damping * (P.T @ rank) + (1 - damping) / n
        if np.linalg.norm(rank_new - rank) < 1e-6:
            break
        rank = rank_new
    return rank


def extract_propositions(
    doc: TextDocument,
    encoder: EmbeddingCache = None,
    num_propositions: int   = 50,
    min_tokens: int         = 6,
) -> List[GraphNode]:
    """
    Score every sentence with TextRank and return the top-*num_propositions*
    as 'proposition' nodes.

    Each proposition node has:
        sentence_ids = [the single sentence index]
        embedding    = its own sentence embedding
        frequency    = its TextRank salience score (normalised to [0,1])
    """
    if encoder is None:
        encoder = EmbeddingCache()

    sentences = doc.sentences
    # Filter by minimum token length
    valid_mask = [len(s.split()) >= min_tokens for s in sentences]
    valid_idx  = [i for i, ok in enumerate(valid_mask) if ok]
    if not valid_idx:
        return []

    valid_sents = [sentences[i] for i in valid_idx]

    logger.info(f"Scoring {len(valid_sents)} sentences with TextRank …")
    embs   = encoder.encode(valid_sents, show_progress=True)
    scores = _textrank_scores(embs)

    # Normalise scores to [0, 1]
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    top_relative = np.argsort(scores)[::-1][:num_propositions]

    nodes: List[GraphNode] = []
    for rel_i in top_relative:
        abs_i = valid_idx[rel_i]
        nodes.append(GraphNode(
            node_id      = f"P_{abs_i:06d}",
            node_type    = "proposition",
            text         = sentences[abs_i],
            embedding    = embs[rel_i],
            frequency    = float(scores[rel_i]),
            sentence_ids = [abs_i],
        ))

    logger.info(f"  → {len(nodes)} proposition nodes extracted.")
    return nodes


# ── Combined extractor ─────────────────────────────────────────────────────────

def extract_all_nodes(
    doc:               TextDocument,
    spacy_model:       str      = "en_core_web_lg",
    embedding_model:   str      = "all-mpnet-base-v2",
    entity_types:      List[str] = None,
    min_entity_freq:   int      = 2,
    num_topics:        int|str  = "auto",
    k_min:             int      = 5,
    k_max:             int      = 30,
    num_propositions:  int      = 50,
    min_proposition_tokens: int = 6,
) -> Tuple[List[GraphNode], EmbeddingCache]:
    """
    Full node extraction pipeline.

    Returns
    -------
    nodes   : combined list of entity + topic + proposition nodes
    encoder : the shared EmbeddingCache (reuse for graph construction)
    """
    encoder = EmbeddingCache(embedding_model)

    entities     = extract_entities(doc, spacy_model, entity_types,
                                    min_entity_freq, encoder)
    topics       = extract_topics(doc, encoder, num_topics, k_min, k_max)
    propositions = extract_propositions(doc, encoder, num_propositions,
                                        min_proposition_tokens)

    nodes = entities + topics + propositions

    # Deduplicate by node_id (should not happen, but guard anyway)
    seen: Dict[str, GraphNode] = {}
    for n in nodes:
        if n.node_id not in seen:
            seen[n.node_id] = n
    nodes = list(seen.values())

    logger.info(f"Total nodes: {len(nodes)} "
                f"(E={len(entities)}, T={len(topics)}, P={len(propositions)})")
    return nodes, encoder