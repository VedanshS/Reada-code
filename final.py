import os
import math
import PyPDF2
import spacy
import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.stats import pearsonr
import itertools
from collections import Counter

# Load NLP model
try:
    nlp = spacy.load("en_core_web_sm")
    nlp.max_length = 2000000 # Increase limit for larger texts
except OSError:
    print("Please install the spacy model: python -m spacy download en_core_web_sm")
    exit()

def extract_text(file_path):
    """Extracts text from a .txt or .pdf file."""
    ext = os.path.splitext(file_path)[1].lower()
    text = ""
    if ext == '.txt':
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    elif ext == '.pdf':
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + " "
    else:
        raise ValueError("Unsupported file format. Please use .txt or .pdf")
    return text

def build_multiplex_graph(text, max_nodes=1500):
    """Builds a semantic and syntactic multiplex graph from text."""
    doc = nlp(text)
    
    G_sem = nx.Graph()
    G_syn = nx.Graph()
    
    # Filter for significant tokens (Nouns, Verbs, Adjectives, Proper Nouns)
    valid_pos = {'NOUN', 'PROPN', 'VERB', 'ADJ'}
    
    # Count frequencies to limit graph size for massive books
    lemma_counts = Counter([token.lemma_.lower() for token in doc 
                            if token.pos_ in valid_pos and not token.is_stop and token.is_alpha])
    core_vocabulary = set([word for word, count in lemma_counts.most_common(max_nodes)])
    
    for sent in doc.sents:
        sent_nodes = []
        # Build Syntactic Layer (Dependencies)
        for token in sent:
            u = token.lemma_.lower()
            if u in core_vocabulary:
                sent_nodes.append(u)
                if not G_sem.has_node(u):
                    G_sem.add_node(u)
                    G_syn.add_node(u)
                
                # Dependency relation
                head = token.head.lemma_.lower()
                if head in core_vocabulary and u != head:
                    G_syn.add_edge(u, head)

        # Build Semantic Layer (Co-occurrence within sentence)
        for u, v in itertools.combinations(set(sent_nodes), 2):
            G_sem.add_edge(u, v)

    # Ensure node sets are identical for matrix alignment
    G_syn.add_nodes_from(G_sem.nodes())
    
    return G_sem, G_syn

def safe_norm(value):
    """Clamps a value strictly between 0.0 and 1.0"""
    return max(0.0, min(1.0, float(value)))

def calculate_metrics(G_sem, G_syn):
    """Calculates all 10 topological properties, normalized [0, 1]."""
    metrics = {}
    N = G_sem.number_of_nodes()
    
    if N < 2:
        raise ValueError("Graph is too small to calculate metrics.")

    # 1. Giant Component Fraction (GC)
    components = sorted(nx.connected_components(G_sem), key=len, reverse=True)
    gcc_nodes = components[0]
    G_gcc = G_sem.subgraph(gcc_nodes).copy()
    metrics['giant_component_fraction'] = safe_norm(len(gcc_nodes) / N)

    # Calculate Laplacian Eigenvalues for AC and SG
    # Using dense array only on GCC if it's manageable, otherwise sparse
    L = nx.laplacian_matrix(G_gcc).astype(float)
    if len(gcc_nodes) > 2:
        try:
            # Get smallest 3 eigenvalues to find algebraic connectivity
            eigenvalues_small = sp.linalg.eigsh(L, k=3, which='SM', return_eigenvectors=False)
            # Get largest eigenvalue
            eigenvalues_large = sp.linalg.eigsh(L, k=1, which='LM', return_eigenvectors=False)
            
            eigenvalues_small = np.sort(eigenvalues_small)
            lambda_1 = max(0, eigenvalues_small[0]) # Should be ~0
            lambda_2 = eigenvalues_small[1]
            lambda_n = eigenvalues_large[0]
            
            # 2. Algebraic Connectivity Norm (AC)
            metrics['algebraic_connectivity_norm'] = safe_norm(lambda_2 / lambda_n if lambda_n > 0 else 0)
            
            # 3. Spectral Gap Norm (SG)
            metrics['spectral_gap_norm'] = safe_norm((lambda_2 - lambda_1) / lambda_n if lambda_n > 0 else 0)
        except Exception:
            # Fallback if matrix is completely disconnected or fails convergence
            metrics['algebraic_connectivity_norm'] = 0.0
            metrics['spectral_gap_norm'] = 0.0
    else:
        metrics['algebraic_connectivity_norm'] = 0.0
        metrics['spectral_gap_norm'] = 0.0

    # 4. Thematic Coherence (TC)
    communities = list(nx.community.greedy_modularity_communities(G_sem))
    metrics['thematic_coherence'] = safe_norm(1.0 - (len(communities) / N))

    # 5. Interlayer Correlation Norm (IC)
    A_sem = nx.adjacency_matrix(G_sem, nodelist=G_sem.nodes()).toarray().flatten()
    A_syn = nx.adjacency_matrix(G_syn, nodelist=G_sem.nodes()).toarray().flatten()
    # Adding a small epsilon to avoid zero variance in empty graphs
    corr, _ = pearsonr(A_sem + 1e-10, A_syn + 1e-10)
    metrics['interlayer_correlation_norm'] = safe_norm((corr + 1) / 2) # Mapping [-1, 1] to [0, 1]

    # 6. Mean Betweenness Norm (MB)
    # nx.betweenness_centrality is already normalized by default
    betweenness = nx.betweenness_centrality(G_sem)
    mean_bw = np.mean(list(betweenness.values()))
    metrics['mean_betweenness_norm'] = safe_norm(mean_bw)

    # 7. Degree Entropy Norm (DE)
    degrees = [d for n, d in G_sem.degree()]
    total_degree = sum(degrees)
    if total_degree > 0:
        p_k = [d / total_degree for d in degrees if d > 0]
        H_k = -sum(p * math.log(p) for p in p_k)
        metrics['degree_entropy_norm'] = safe_norm(H_k / math.log(N))
    else:
        metrics['degree_entropy_norm'] = 0.0

    # 8. PageRank Entropy Norm (PGE)
    pageranks = nx.pagerank(G_sem)
    p_pr = list(pageranks.values())
    H_pr = -sum(p * math.log(p) for p in p_pr if p > 0)
    metrics['pagerank_entropy_norm'] = safe_norm(H_pr / math.log(N))

    # 9. Average Path Length Norm (APL)
    if len(gcc_nodes) > 1:
        try:
            apl = nx.average_shortest_path_length(G_gcc)
            diam = nx.diameter(G_gcc)
            metrics['avg_path_length_norm'] = safe_norm(apl / diam if diam > 0 else 0)
        except Exception:
            metrics['avg_path_length_norm'] = 1.0 # Max strain if disconnected inside GCC
    else:
         metrics['avg_path_length_norm'] = 0.0

    # 10. Inferential Leap Norm (IL)
    # W_cross / W_total across clusters
    total_edges = G_sem.number_of_edges()
    if total_edges > 0:
        # Create a mapping of node to community ID
        node_to_comm = {}
        for i, comm in enumerate(communities):
            for node in comm:
                node_to_comm[node] = i
        
        cross_edges = 0
        for u, v in G_sem.edges():
            if node_to_comm[u] != node_to_comm[v]:
                cross_edges += 1
        metrics['inferential_leap_norm'] = safe_norm(cross_edges / total_edges)
    else:
        metrics['inferential_leap_norm'] = 0.0

    return metrics

def calculate_gri(metrics):
    """Calculates GRI_Easy and GRI_Adv using the provided equations."""
    
    # Extract values for readability
    AC = metrics['algebraic_connectivity_norm']
    TC = metrics['thematic_coherence']
    GC = metrics['giant_component_fraction']
    IC = metrics['interlayer_correlation_norm']
    MB = metrics['mean_betweenness_norm']
    SG = metrics['spectral_gap_norm']
    DE = metrics['degree_entropy_norm']
    PGE = metrics['pagerank_entropy_norm']
    APL = metrics['avg_path_length_norm']
    IL = metrics['inferential_leap_norm']

    # --- GRI_Easy (A) ---
    C = np.mean([AC, TC, GC, IC])
    L = np.mean([APL, IL, MB])
    F = np.mean([SG, 1 - PGE, 1 - DE])
    
    GRI_easy = (0.40 * C) + (0.35 * (1 - L)) + (0.25 * F)
    
    # --- GRI_Adv (B) ---
    GRI_adv = (0.096 * AC) + (0.054 * TC) + (0.157 * GC) + \
              (0.121 * IC) + (0.157 * MB) + (0.208 * (1 - SG)) + \
              (0.207 * (1 - DE))
              
    return GRI_easy, GRI_adv

def process_book(file_path):
    print(f"Reading {file_path}...")
    text = extract_text(file_path)
    
    print("Building Multiplex Graph (this may take a minute)...")
    G_sem, G_syn = build_multiplex_graph(text)
    
    print("Calculating Network Properties...")
    metrics = calculate_metrics(G_sem, G_syn)
    
    print("Calculating GRI Scores...")
    gri_easy, gri_adv = calculate_gri(metrics)
    
    print("\n" + "="*40)
    print("GRAPH PROPERTIES (Normalized [0, 1]):")
    print("="*40)
    for key, val in metrics.items():
        print(f"{key.ljust(30)} : {val:.4f}")
        
    print("\n" + "="*40)
    print("GRI SCORES:")
    print("="*40)
    print(f"GRI_Easy (A) : {gri_easy:.4f}")
    print(f"GRI_Adv (B)  : {gri_adv:.4f}")
    print("="*40)

# --- EXECUTION ---
if __name__ == "__main__":
    # Replace with your PDF or TXT path
    target_file = r"C:\Users\vedan\OneDrive\Desktop\Stuff\literary_readability\books\The life and opinions of Tristram Shandy.txt" 
    
    if os.path.exists(target_file):
        process_book(target_file)
    else:
        print(f"File not found: {target_file}. Please update 'target_file' variable with your file path.")