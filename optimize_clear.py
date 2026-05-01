import csv
import math

print("--- RUNNING GRID SEARCH FOR SHORT-TEXT GRI ---")

# --- Math Helpers ---
def get_pearson(x, y):
    n = len(x)
    if n == 0: return 0
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    num = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
    den_x = sum((x[i] - mean_x)**2 for i in range(n))
    den_y = sum((y[i] - mean_y)**2 for i in range(n))
    if den_x == 0 or den_y == 0: return 0
    return num / math.sqrt(den_x * den_y)

def get_spearman(x, y):
    def rank_data(arr):
        temp = sorted((val, i) for i, val in enumerate(arr))
        ranks = [0] * len(arr)
        for rank, (val, i) in enumerate(temp):
            ranks[i] = rank + 1
        return ranks
    return get_pearson(rank_data(x), rank_data(y))
# --------------------

def optimize_weights():
    truth_dict = {}
    try:
        with open("clear_ground_truth.csv", "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                clean_name = row["File Name"].replace(".txt", "").strip()
                truth_dict[clean_name] = float(row["CLEAR_Score"])
    except Exception as e:
        print(f"Error loading truth data: {e}")
        return

    data_points = []
    
    try:
        with open("clear_summary.csv", "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fname = row.get("File Name", "").split("/")[-1].split("\\")[-1]
                fname = fname.replace(".txt", "").replace(".json", "").strip()
                
                if fname in truth_dict:
                    try:
                        # Extract the 3 core pillars
                        c_vals = [float(row.get('algebraic_connectivity_norm', 0)),
                                  float(row.get('thematic_coherence', 0)),
                                  float(row.get('giant_component_fraction', 0)),
                                  float(row.get('interlayer_correlation_norm', 0))]
                        C = sum(c_vals) / 4.0
                        
                        l_vals = [float(row.get('avg_path_length_norm', 0)),
                                  float(row.get('inferential_leap_norm', 0)),
                                  float(row.get('mean_betweenness_norm', 0))]
                        L = sum(l_vals) / 3.0
                        
                        f_vals = [float(row.get('spectral_gap_norm', 0)),
                                  1.0 - float(row.get('pagerank_entropy_norm', 0)),
                                  1.0 - float(row.get('degree_entropy_norm', 0))]
                        F = sum(f_vals) / 3.0
                        
                        data_points.append({"C": C, "L": L, "F": F, "Target": truth_dict[fname]})
                    except ValueError:
                        continue
    except Exception as e:
        print(f"Error loading summary data: {e}")
        return

    if not data_points:
        print("No valid data points found.")
        return

    print(f"Loaded {len(data_points)} texts. Running Grid Search...")

    # FIX: Properly initialized tracking variables!
    best_abs_corr = -1.0 
    best_spearman = 0.0
    best_weights = (0, 0, 0)
    
    # Grid search across all combinations of weights from 0.0 to 1.0
    steps = [x / 20.0 for x in range(21)] # 0.0, 0.05, 0.10, ... 1.0
    
    target_scores = [d["Target"] for d in data_points]

    for w_c in steps:
        for w_l in steps:
            w_f = 1.0 - w_c - w_l
            if w_f < -0.001 or w_f > 1.001: 
                continue # Weights must sum to 1.0
                
            # Calculate test scores for this weight combination
            test_scores = []
            for d in data_points:
                score = (w_c * d["C"]) + (w_l * (1.0 - d["L"])) + (w_f * d["F"])
                test_scores.append(score)
                
            corr = get_spearman(test_scores, target_scores)
            
            # Update if the absolute correlation is higher than our previous best
            if abs(corr) > best_abs_corr:
                best_abs_corr = abs(corr)
                best_spearman = corr
                best_weights = (w_c, w_l, w_f)

    print("\n" + "="*55)
    print("      OPTIMAL SHORT-TEXT WEIGHTS DISCOVERED")
    print("="*55)
    print(f" Coherence (C):      {best_weights[0]:.2f} ({best_weights[0]*100:.0f}%)")
    print(f" Cognitive Load (L): {best_weights[1]:.2f} ({best_weights[1]*100:.0f}%)")
    print(f" Focus (F):          {best_weights[2]:.2f} ({best_weights[2]*100:.0f}%)")
    print("-" * 55)
    print(f" Max Spearman Correlation: {best_spearman:.3f}")
    print("="*55 + "\n")
    
    if abs(best_spearman) < 0.2:
        print("Conclusion: Graph metrics are inherently unstable on texts under 200 words.")
        print("Recommendation: GRI is strictly a 'Long-Form' readability index.")
    else:
        print("Conclusion: Short texts require a vastly different Graph topological profile than full books!")

if __name__ == "__main__":
    optimize_weights()