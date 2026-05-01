"""
visualizer.py – Visualisations for the literary readability graph.

Functions
---------
plot_multiplex_graph   : side-by-side node-link diagrams for all 3 layers
plot_aggregate_graph   : single spring-layout of the aggregate graph
plot_property_radar    : radar/spider chart of all 35 properties
plot_property_heatmap  : heatmap of property values across multiple books
plot_readability_bar   : horizontal bar chart of contributions
save_all               : convenience function that saves every plot
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as mpatches
import numpy as np
import networkx as nx

from src.graph_builder import MultiplexGraph


# ── Colour palette ─────────────────────────────────────────────────────────────
NODE_COLORS = {
    "entity":      "#E74C3C",   # red
    "topic":       "#3498DB",   # blue
    "proposition": "#2ECC71",   # green
}
LAYER_COLORS = {
    "cooccurrence": "#F39C12",
    "similarity":   "#9B59B6",
    "discourse":    "#1ABC9C",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _node_colors(G: nx.Graph) -> List[str]:
    return [NODE_COLORS.get(G.nodes[n].get('node_type', 'entity'), "#888")
            for n in G.nodes()]


def _node_sizes(G: nx.Graph, scale: float = 300.0) -> List[float]:
    freqs = [G.nodes[n].get('frequency', 1.0) for n in G.nodes()]
    f_arr = np.array(freqs, dtype=float)
    if f_arr.max() > 0:
        f_arr = f_arr / f_arr.max()
    return (f_arr * scale + 50).tolist()


def _edge_widths(G: nx.Graph, attr: str = 'weight',
                 scale: float = 3.0) -> List[float]:
    ws = [d.get(attr, 0.5) for _, _, d in G.edges(data=True)]
    w_arr = np.array(ws, dtype=float)
    if w_arr.max() > 0:
        w_arr = w_arr / w_arr.max()
    return (w_arr * scale + 0.2).tolist()


# ── Plot: multiplex layer comparison ──────────────────────────────────────────

def plot_multiplex_graph(
    mpg:      MultiplexGraph,
    max_nodes: int  = 60,
    out_path:  Optional[str] = None,
    dpi:       int  = 150,
) -> plt.Figure:
    """
    Three-panel figure showing each semantic layer separately.
    Large graphs are sampled to max_nodes most-connected nodes.
    """
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    fig.patch.set_facecolor("#0F1117")

    for ax, (layer_name, G) in zip(axes, mpg.layers.items()):
        ax.set_facecolor("#0F1117")
        ax.set_title(layer_name.capitalize(), color="white",
                     fontsize=14, fontweight="bold", pad=12)
        ax.axis("off")

        if G.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "No edges", ha='center', va='center',
                    color='grey', transform=ax.transAxes)
            continue

        # Sample top-degree nodes if graph is large
        if G.number_of_nodes() > max_nodes:
            top = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:max_nodes]
            G   = G.subgraph([n for n, _ in top]).copy()

        pos    = nx.spring_layout(G, weight='weight', seed=42, k=1.5)
        colors = _node_colors(G)
        sizes  = _node_sizes(G, scale=400)
        widths = _edge_widths(G, scale=2.5)
        e_col  = LAYER_COLORS[layer_name]

        nx.draw_networkx_edges(G, pos, ax=ax, width=widths,
                               edge_color=e_col, alpha=0.5)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors,
                               node_size=sizes, alpha=0.9)

        # Label only high-degree nodes
        deg_thresh = sorted([d for _, d in G.degree()], reverse=True)
        thresh     = deg_thresh[min(10, len(deg_thresh) - 1)]
        labels     = {n: G.nodes[n].get('text', n)[:18]
                      for n, d in G.degree() if d >= thresh}
        nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                                font_size=6, font_color='white')

    # Legend
    legend_patches = [mpatches.Patch(color=c, label=t.capitalize())
                      for t, c in NODE_COLORS.items()]
    fig.legend(handles=legend_patches, loc='lower center', ncol=3,
               frameon=False, labelcolor='white', fontsize=10,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Multiplex Semantic Knowledge Graph – Layer View",
                 color="white", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=dpi, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
    return fig


# ── Plot: aggregate graph ──────────────────────────────────────────────────────

def plot_aggregate_graph(
    mpg:       MultiplexGraph,
    max_nodes: int  = 80,
    out_path:  Optional[str] = None,
    dpi:       int  = 150,
) -> plt.Figure:
    """
    Single spring-layout diagram of the aggregate weighted graph.
    Node colour = type; node size ∝ frequency; edge width ∝ weight.
    Community membership encoded by node border colour.
    """
    fig, ax = plt.subplots(figsize=(14, 11))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#0F1117")
    ax.axis("off")
    ax.set_title("Aggregate Semantic Knowledge Graph",
                 color="white", fontsize=16, fontweight="bold", pad=15)

    G = mpg.G_agg
    if G.number_of_nodes() > max_nodes:
        top = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:max_nodes]
        G   = G.subgraph([n for n, _ in top]).copy()

    pos    = nx.spring_layout(G, weight='weight', seed=0, k=1.2, iterations=100)
    colors = _node_colors(G)
    sizes  = _node_sizes(G, scale=600)
    widths = _edge_widths(G, scale=4.0)

    # Draw edges with gradient alpha based on weight
    for (u, v, d), w in zip(G.edges(data=True), widths):
        wt = d.get('weight', 0.5)
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], ax=ax,
                               width=w, edge_color='white', alpha=wt * 0.6)

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors,
                           node_size=sizes, alpha=0.92,
                           linewidths=1.2, edgecolors='white')

    # Labels for most prominent nodes
    deg_vals = sorted([d for _, d in G.degree()], reverse=True)
    thresh   = deg_vals[min(15, len(deg_vals) - 1)]
    labels   = {n: G.nodes[n].get('text', n)[:22]
                for n, d in G.degree() if d >= thresh}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                            font_size=7, font_color='white', font_weight='bold')

    legend_patches = [mpatches.Patch(color=c, label=t.capitalize())
                      for t, c in NODE_COLORS.items()]
    ax.legend(handles=legend_patches, frameon=False,
              labelcolor='white', fontsize=11,
              loc='lower left', bbox_to_anchor=(0.0, 0.0))

    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=dpi, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
    return fig


# ── Plot: radar chart ──────────────────────────────────────────────────────────

_RADAR_GROUPS = {
    "Degree":       ["mean_degree_norm", "degree_entropy_norm",
                     "degree_heterogeneity_norm", "max_degree_fraction", "degree_gini"],
    "Connectivity": ["density", "avg_local_clustering", "transitivity",
                     "avg_path_length_norm", "giant_component_fraction"],
    "Centrality":   ["mean_betweenness_norm", "betweenness_entropy_norm",
                     "mean_closeness", "mean_eigenvector_centrality",
                     "pagerank_entropy_norm"],
    "Spectral":     ["algebraic_connectivity_norm", "spectral_gap_norm",
                     "spectral_radius_norm", "graph_energy_norm",
                     "von_neumann_entropy_norm"],
    "Community":    ["modularity_norm", "num_communities_norm",
                     "community_size_entropy_norm", "community_coverage"],
    "Multiplex":    ["interlayer_correlation_norm", "edge_overlap_norm",
                     "multiplex_participation_norm", "layer_redundancy"],
    "Semantic":     ["thematic_coherence", "inferential_leap_norm", "narrative_flow"],
}


def plot_property_radar(
    properties: Dict[str, float],
    title:      str = "Graph-Theoretic Property Radar",
    out_path:   Optional[str] = None,
    dpi:        int = 150,
) -> plt.Figure:
    """
    Radar / spider chart with one spoke per group (mean of group properties).
    """
    group_names  = list(_RADAR_GROUPS.keys())
    group_values = []
    for grp, keys in _RADAR_GROUPS.items():
        vals = [properties.get(k, 0.0) for k in keys]
        group_values.append(float(np.mean(vals)))

    N     = len(group_names)
    theta = np.linspace(0, 2 * math.pi, N, endpoint=False)
    vals  = np.array(group_values + [group_values[0]])   # close the loop
    theta = np.append(theta, theta[0])

    fig, ax = plt.subplots(subplot_kw=dict(polar=True), figsize=(9, 9))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#0F1117")

    ax.plot(theta, vals, color="#00D4FF", linewidth=2.5)
    ax.fill(theta, vals, color="#00D4FF", alpha=0.25)

    ax.set_thetagrids(np.degrees(theta[:-1]), group_names,
                      fontsize=13, color='white')
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], color='grey', fontsize=9)
    ax.grid(color='grey', linewidth=0.5, alpha=0.5)
    ax.spines['polar'].set_color('grey')

    ax.set_title(title, color='white', fontsize=15, fontweight='bold',
                 pad=25, va='bottom')

    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=dpi, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
    return fig


# ── Plot: full property heatmap ────────────────────────────────────────────────

def plot_property_heatmap(
    books_properties: Dict[str, Dict[str, float]],
    out_path: Optional[str] = None,
    dpi:      int = 150,
) -> plt.Figure:
    """
    Heatmap of all properties across multiple books.
    Rows = properties, Columns = books.
    """
    import pandas as pd
    df = pd.DataFrame(books_properties).T     # books × properties
    df = df.fillna(0.0)

    fig, ax = plt.subplots(figsize=(max(10, len(df) * 1.5), 16))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#0F1117")

    import seaborn as sns
    sns.heatmap(df.T, ax=ax, cmap="viridis", vmin=0, vmax=1,
                linewidths=0.4, linecolor='#222',
                cbar_kws={'label': 'Normalised value [0,1]'})
    ax.set_title("Graph-Theoretic Properties Heatmap",
                 color='white', fontsize=15, fontweight='bold', pad=12)
    ax.set_xlabel("Books", color='white')
    ax.set_ylabel("Properties", color='white')
    ax.tick_params(colors='white', labelsize=8)
    plt.xticks(rotation=30, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=dpi, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
    return fig


# ── Plot: readability contribution bar chart ───────────────────────────────────

def plot_readability_bar(
    result:   Dict,
    out_path: Optional[str] = None,
    dpi:      int = 150,
) -> plt.Figure:
    """
    Horizontal bar chart showing each property's weighted contribution to R.
    """
    contributions = result['contributions']
    items = sorted(contributions.items(), key=lambda x: x[1], reverse=True)
    props = [k for k, _ in items]
    vals  = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(10, max(8, len(props) * 0.32)))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#0F1117")

    cmap    = cm.get_cmap("plasma", len(vals))
    colors  = [cmap(i / max(len(vals) - 1, 1)) for i in range(len(vals))]
    bars    = ax.barh(props, vals, color=colors, edgecolor='none', height=0.7)

    ax.set_xlabel("Contribution to Readability Score", color='white', fontsize=12)
    ax.set_xlim(0, max(vals) * 1.3 if vals else 0.1)
    ax.tick_params(colors='white', labelsize=9)
    ax.spines[:].set_color('grey')
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    # Score annotation
    score = result['score']
    label = result['label']
    ax.set_title(f"Readability Contributions  |  R = {score:.4f}  [{label}]",
                 color='white', fontsize=13, fontweight='bold', pad=12)

    ax.axvline(x=np.mean(vals) if vals else 0.0, color='cyan',
               linewidth=1.0, linestyle='--', alpha=0.6, label='Mean contribution')
    ax.legend(frameon=False, labelcolor='white', fontsize=9)

    plt.gca().invert_yaxis()
    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=dpi, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
    return fig


# ── Save all ───────────────────────────────────────────────────────────────────

def save_all(
    mpg:        MultiplexGraph,
    properties: Dict[str, float],
    result:     Dict,
    output_dir: str = "output",
    title:      str = "book",
    dpi:        int = 150,
) -> List[str]:
    """Save all four visualisation types to *output_dir*."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    saved = []
    slug  = title.replace(" ", "_").lower()[:40]

    paths = {
        "multiplex":   str(out / f"{slug}_multiplex_layers.png"),
        "aggregate":   str(out / f"{slug}_aggregate_graph.png"),
        "radar":       str(out / f"{slug}_property_radar.png"),
        "bar":         str(out / f"{slug}_readability_bar.png"),
    }

    plot_multiplex_graph(mpg, out_path=paths["multiplex"], dpi=dpi)
    saved.append(paths["multiplex"])

    plot_aggregate_graph(mpg, out_path=paths["aggregate"], dpi=dpi)
    saved.append(paths["aggregate"])

    plot_property_radar(properties, title=title, out_path=paths["radar"], dpi=dpi)
    saved.append(paths["radar"])

    plot_readability_bar(result, out_path=paths["bar"], dpi=dpi)
    saved.append(paths["bar"])

    plt.close('all')
    return saved