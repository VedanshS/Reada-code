"""
config.py – Central configuration for the Literary Readability Graph Framework.

All thresholds, model names, and hyperparameters live here so that the
rest of the codebase stays declarative.
"""

# ── Embedding model ────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-mpnet-base-v2"          # SentenceTransformer model
SPACY_MODEL     = "en_core_web_lg"              # SpaCy model for NER

# ── Text segmentation ──────────────────────────────────────────────────────────
MAX_TOKENS_PER_CHUNK = 512                      # Max tokens sent to encoder
SENTENCE_WINDOW      = 3                        # Co-occurrence window (sentences)
COOCCURRENCE_WINDOW  = 5                        # Sentence window for co-occurrence edges

# ── Node extraction ────────────────────────────────────────────────────────────
# Entities
ENTITY_TYPES = [                                # SpaCy entity labels to keep
    "PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART",
    "EVENT", "LAW", "PRODUCT", "NORP", "FAC"
]
MIN_ENTITY_FREQ = 2                             # Ignore entities appearing < N times

# Topic clusters
NUM_TOPICS   = "auto"                           # 'auto' or integer
MIN_TOPICS   = 5
MAX_TOPICS   = 30
TOPIC_SAMPLE = 3                               # Top-N sentences per cluster as label

# Propositions (salient sentences)
NUM_PROPOSITIONS = 50                           # Max salient propositions to extract
PROPOSITION_MIN_TOKENS = 6                      # Ignore very short sentences

# ── Graph construction ─────────────────────────────────────────────────────────
# Layer weights (relative importance when building aggregate graph)
LAYER_WEIGHTS = {
    "cooccurrence":  1.0,
    "similarity":    1.0,
    "discourse":     1.0,
}

# Edge thresholds
SIMILARITY_THRESHOLD    = 0.40   # Min cosine similarity to draw Layer-2 edge
COOCCURRENCE_WEIGHT_CAP = 1.0    # Normalize co-occurrence counts to this ceiling
DISCOURSE_DECAY         = 1.0    # Exponential decay factor for discourse distance

# ── Graph property computation ─────────────────────────────────────────────────
SHORTEST_PATH_SAMPLE = 500        # Sample pairs for large-graph approximation
BETWEENNESS_SAMPLE   = 200        # k-sample for approximate betweenness

# ── Readability metric ─────────────────────────────────────────────────────────
# Default (equal) weights — override by fitting to human ratings
DEFAULT_WEIGHTS = {
    # Degree / connectivity
    "mean_degree_norm":              0.03,
    "degree_entropy_norm":           0.03,
    "degree_heterogeneity_norm":     0.02,
    "density":                       0.02,
    # Clustering / transitivity
    "avg_local_clustering":          0.04,
    "global_clustering":             0.03,
    "transitivity":                  0.02,
    # Path structure
    "avg_path_length_norm":          0.04,
    "diameter_norm":                 0.02,
    "giant_component_fraction":      0.02,
    # Centrality
    "mean_betweenness_norm":         0.03,
    "betweenness_entropy_norm":      0.03,
    "mean_closeness":                0.03,
    "mean_eigenvector_centrality":   0.02,
    "pagerank_entropy_norm":         0.02,
    # Spectral
    "algebraic_connectivity_norm":   0.04,
    "spectral_gap_norm":             0.03,
    "graph_energy_norm":             0.02,
    "von_neumann_entropy_norm":      0.03,
    # Community
    "modularity_norm":               0.05,
    "community_size_entropy_norm":   0.02,
    # Assortativity
    "degree_assortativity_norm":     0.02,
    # Weight-based
    "mean_edge_weight":              0.04,
    "weight_entropy_norm":           0.02,
    "disparity_norm":                0.02,
    # Multiplex
    "interlayer_correlation_norm":   0.03,
    "edge_overlap_norm":             0.02,
    "multiplex_participation_norm":  0.02,
    # Semantic / readability
    "thematic_coherence":            0.05,
    "inferential_leap_norm":         0.05,
    "narrative_flow":                0.04,
}