"""
readability_metric.py – Weighted readability metric.

The Readability Score R is a weighted sum of 35 normalised graph properties:

        R = Σᵢ αᵢ · fᵢ(pᵢ)   ∈ [0, 1]

where
  pᵢ      = normalised graph property  ∈ [0, 1]
  αᵢ      = non-negative coefficient   (Σ αᵢ = 1)
  fᵢ      = optional monotone transform (identity or complement 1-p)

Each property's fᵢ is pre-set based on its readability polarity:
  POSITIVE  → fᵢ(p) = p       (higher value → higher readability)
  NEGATIVE  → fᵢ(p) = 1 - p   (higher value → LOWER readability)

The unknown αᵢ can be:
  1. Set to equal weights (DEFAULT_WEIGHTS in config.py)
  2. Fitted by OLS regression against human readability ratings
  3. Fitted by LASSO for sparse, interpretable coefficients
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Polarity map  (True = higher prop → easier reading)
# ══════════════════════════════════════════════════════════════════════════════
#   The complement transform 1-p is applied for NEGATIVE (False) polarities
#   BEFORE weighting, so that all contributions move in the same direction.

PROPERTY_POLARITY: Dict[str, bool] = {
    # A. Degree
    "mean_degree_norm":              False,  # denser → harder
    "degree_entropy_norm":           False,  # heterogeneous → harder
    "degree_heterogeneity_norm":     True,   # hub-dominated → slightly easier
    "max_degree_fraction":           True,   # dominant theme → easier
    "degree_gini":                   True,   # skewed → one main theme → easier

    # B. Connectivity
    "density":                       False,  # over-connected → harder
    "avg_local_clustering":          True,   # local clusters → easier
    "transitivity":                  True,   # triplet closure → easier
    "avg_path_length_norm":          False,  # long paths → harder (inferential leaps)
    "giant_component_fraction":      True,   # connected → easier

    # C. Centrality
    "mean_betweenness_norm":         False,  # bottleneck bridging → harder
    "betweenness_entropy_norm":      True,   # balanced bridging → easier
    "mean_closeness":                True,   # concepts reachable → easier
    "mean_eigenvector_centrality":   True,   # rich neighbourhood → easier
    "pagerank_entropy_norm":         False,  # all nodes equally salient → harder

    # D. Spectral
    "algebraic_connectivity_norm":   False,  # strongly connected → harder
    "spectral_gap_norm":             True,   # clear community structure → easier
    "spectral_radius_norm":          False,  # hubs + density → harder
    "graph_energy_norm":             False,  # complex eigenstructure → harder
    "von_neumann_entropy_norm":      False,  # maximal complexity → harder

    # E. Community
    "modularity_norm":               True,   # well-separated topics → easier
    "num_communities_norm":          True,   # fewer communities → easier
    "community_size_entropy_norm":   False,  # balanced complexity → harder
    "community_coverage":            True,   # coherent within-topic links → easier

    # F. Assortativity
    "degree_assortativity_norm":     True,   # hubs cluster → easier navigation

    # G. Weight-based
    "mean_edge_weight":              True,   # strong links → clear meaning
    "weight_entropy_norm":           False,  # heterogeneous strengths → harder
    "disparity_norm":                False,  # concentrated strength → harder

    # H. Multiplex
    "interlayer_correlation_norm":   True,   # consistent centrality → easier
    "edge_overlap_norm":             True,   # layers agree → clearer meaning
    "multiplex_participation_norm":  False,  # multi-modal complexity → harder
    "layer_redundancy":              False,  # nodes everywhere → saturation

    # I. Semantic
    "thematic_coherence":            True,   # tight themes → easier
    "inferential_leap_norm":         False,  # hard cross-theme bridges → harder
    "narrative_flow":                True,   # smooth discourse → easier
}


# ══════════════════════════════════════════════════════════════════════════════
# Core readability computation
# ══════════════════════════════════════════════════════════════════════════════

def compute_readability(
    properties: Dict[str, float],
    weights:    Optional[Dict[str, float]] = None,
) -> Dict:
    """
    Compute the readability score R ∈ [0, 1].

    Formula
    -------
    For each property pᵢ:
        xᵢ = pᵢ           if POSITIVE polarity
        xᵢ = 1 - pᵢ       if NEGATIVE polarity

    Normalise weights to sum to 1:
        ᾱᵢ = αᵢ / Σⱼ αⱼ

    Readability score:
        R = Σᵢ ᾱᵢ · xᵢ

    Parameters
    ----------
    properties : dict of normalised graph properties (all ∈ [0,1])
    weights    : dict of raw coefficients αᵢ (need not sum to 1)
                 Defaults to equal weights across all known properties.

    Returns
    -------
    dict with keys:
        'score'              : float ∈ [0, 1]
        'label'              : str  ("Very Easy" … "Very Hard")
        'contributions'      : dict[str, float]  per-property contribution
        'polarity_applied'   : dict[str, float]  polarity-transformed values
        'weights_used'       : dict[str, float]  normalised weights
    """
    from config import DEFAULT_WEIGHTS

    if weights is None:
        weights = DEFAULT_WEIGHTS

    # Only use properties that are both computed and weighted
    active_keys = [k for k in weights if k in properties and weights[k] > 0]

    if not active_keys:
        logger.warning("No active properties found for readability computation.")
        return {'score': 0.5, 'label': 'Unknown',
                'contributions': {}, 'polarity_applied': {},
                'weights_used': {}}

    # Step 1: apply polarity transform
    polarised: Dict[str, float] = {}
    for k in active_keys:
        p = properties[k]
        if PROPERTY_POLARITY.get(k, True):          # positive → keep
            polarised[k] = p
        else:                                         # negative → complement
            polarised[k] = 1.0 - p

    # Step 2: normalise weights to sum to 1
    raw_weights  = np.array([weights[k] for k in active_keys])
    norm_weights = raw_weights / raw_weights.sum()
    w_dict       = {k: float(w) for k, w in zip(active_keys, norm_weights)}

    # Step 3: weighted sum
    score = float(sum(w_dict[k] * polarised[k] for k in active_keys))
    score = max(0.0, min(1.0, score))

    # Per-property contributions
    contributions = {k: w_dict[k] * polarised[k] for k in active_keys}

    return {
        'score':           score,
        'label':           _score_to_label(score),
        'contributions':   contributions,
        'polarity_applied':polarised,
        'weights_used':    w_dict,
    }


def _score_to_label(score: float) -> str:
    """Map readability score to a qualitative label."""
    if score >= 0.85: return "Very Easy"
    if score >= 0.70: return "Easy"
    if score >= 0.55: return "Moderate"
    if score >= 0.40: return "Hard"
    if score >= 0.25: return "Very Hard"
    return "Extremely Hard"


# ══════════════════════════════════════════════════════════════════════════════
# Coefficient fitting (when human ratings are available)
# ══════════════════════════════════════════════════════════════════════════════

def fit_weights_ols(
    X: np.ndarray,          # (n_docs, n_properties) — property matrix
    y: np.ndarray,          # (n_docs,) — human readability ratings ∈ [0,1]
    feature_names: List[str],
    apply_polarity: bool = True,
) -> Dict[str, float]:
    """
    Fit readability weights by Ordinary Least Squares.

    Model:   y_hat = X_pol @ α
             minimise ||y - X_pol @ α||²
             subject to α ≥ 0 (non-negativity for interpretability)

    Uses scipy.optimize.lsq_linear for constrained OLS.

    Parameters
    ----------
    X              : property matrix, each column is one normalised property
    y              : human readability ratings
    feature_names  : names of the properties (columns of X)
    apply_polarity : if True, flip negative-polarity columns before regression

    Returns
    -------
    dict[property_name → coefficient]  (unnormalised; use as 'weights' argument)
    """
    from scipy.optimize import lsq_linear

    X_pol = X.copy()
    if apply_polarity:
        for i, name in enumerate(feature_names):
            if not PROPERTY_POLARITY.get(name, True):
                X_pol[:, i] = 1.0 - X_pol[:, i]

    result = lsq_linear(X_pol, y, bounds=(0, np.inf), method='bvls')
    coeffs = result.x

    logger.info(f"OLS fit R² = {1 - result.cost / np.var(y) / len(y):.4f}")
    return {name: float(c) for name, c in zip(feature_names, coeffs)}


def fit_weights_lasso(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    apply_polarity: bool = True,
    alpha: float = 0.01,
) -> Dict[str, float]:
    """
    Fit readability weights by LASSO (L1-regularised regression).

    Produces sparse coefficients — good for identifying the most predictive
    graph properties when you have many features.

    Model:   minimise (1/2n)||y - Xα||² + λ||α||₁

    Parameters
    ----------
    alpha : LASSO regularisation parameter λ (larger → sparser solution)
    """
    from sklearn.linear_model import Lasso
    from sklearn.preprocessing import StandardScaler

    X_pol = X.copy()
    if apply_polarity:
        for i, name in enumerate(feature_names):
            if not PROPERTY_POLARITY.get(name, True):
                X_pol[:, i] = 1.0 - X_pol[:, i]

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X_pol)

    lasso  = Lasso(alpha=alpha, positive=True, max_iter=10000)
    lasso.fit(X_sc, y)

    logger.info(f"LASSO selected {np.sum(lasso.coef_ > 0)} / {len(feature_names)} features.")
    return {name: max(0.0, float(c))
            for name, c in zip(feature_names, lasso.coef_)}


# ══════════════════════════════════════════════════════════════════════════════
# Reporting
# ══════════════════════════════════════════════════════════════════════════════

def print_readability_report(result: Dict, properties: Dict[str, float]) -> None:
    """Pretty-print the full readability analysis to stdout."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        console = Console()
    except ImportError:
        _plain_report(result, properties)
        return

    score = result['score']
    label = result['label']

    bar_len  = 40
    filled   = int(score * bar_len)
    bar      = "█" * filled + "░" * (bar_len - filled)

    console.print(Panel(
        f"[bold]Readability Score[/bold]:  {score:.4f}  [{bar}]  [bold]{label}[/bold]",
        title="Literary Readability Graph Framework",
        style="cyan",
    ))

    table = Table(title="Property Contributions (sorted by impact)",
                  show_header=True, header_style="bold magenta")
    table.add_column("Property", style="dim", width=38)
    table.add_column("Raw Value", justify="right")
    table.add_column("Polarity", justify="center")
    table.add_column("Transformed", justify="right")
    table.add_column("Weight", justify="right")
    table.add_column("Contribution", justify="right")

    items = sorted(result['contributions'].items(),
                   key=lambda x: x[1], reverse=True)
    for prop, contrib in items:
        raw     = properties.get(prop, 0.0)
        polar   = result['polarity_applied'].get(prop, raw)
        w       = result['weights_used'].get(prop, 0.0)
        polarity_str = "+" if PROPERTY_POLARITY.get(prop, True) else "−"
        table.add_row(
            prop,
            f"{raw:.4f}",
            polarity_str,
            f"{polar:.4f}",
            f"{w:.4f}",
            f"{contrib:.4f}",
        )

    console.print(table)


def _plain_report(result: Dict, properties: Dict[str, float]) -> None:
    score = result['score']
    label = result['label']
    print(f"\n{'='*60}")
    print(f"  Readability Score: {score:.4f}  [{label}]")
    print(f"{'='*60}")
    items = sorted(result['contributions'].items(),
                   key=lambda x: x[1], reverse=True)
    print(f"{'Property':<40} {'Raw':>6}  {'Transf':>6}  {'Weight':>6}  {'Contrib':>7}")
    print("-" * 75)
    for prop, contrib in items:
        raw   = properties.get(prop, 0.0)
        polar = result['polarity_applied'].get(prop, raw)
        w     = result['weights_used'].get(prop, 0.0)
        print(f"{prop:<40} {raw:>6.4f}  {polar:>6.4f}  {w:>6.4f}  {contrib:>7.4f}")
    print("=" * 60)