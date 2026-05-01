import csv
import math

print("--- BOOTING UP VALIDATOR (Bypassing Pandas/Scipy) ---")

# --- Math Helper Functions (Replaces Scipy) ---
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
# ----------------------------------------------

def validate_gri():
    truth_dict = {}
    print("Loading Ground Truth scores...")
    try:
        with open("clear_ground_truth.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # FIX: Remove '.txt' so we just have 'clear_123' as the key
                clean_name = row["File Name"].replace(".txt", "").strip()
                truth_dict[clean_name] = float(row["CLEAR_Score"])
    except Exception as e:
        print(f"Error loading clear_ground_truth.csv: {e}")
        return

    x_gri = []
    y_clear = []

    print("Loading machine-generated Graph metrics...")
    try:
        with open("clear_summary.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Extract file name and clean it up completely
                fname = row.get("File Name", "").split("/")[-1].split("\\")[-1]
                
                # FIX: Remove any extensions that might have snuck in
                fname = fname.replace(".txt", "").replace(".json", "").strip()
                
                if fname not in truth_dict:
                    continue
                
                try:
                    # 1. Coherence (C)
                    c_vals = [float(row.get('algebraic_connectivity_norm', 0)),
                              float(row.get('thematic_coherence', 0)),
                              float(row.get('giant_component_fraction', 0)),
                              float(row.get('interlayer_correlation_norm', 0))]
                    C = sum(c_vals) / 4.0
                    
                    # 2. Cognitive Load (L)
                    l_vals = [float(row.get('avg_path_length_norm', 0)),
                              float(row.get('inferential_leap_norm', 0)),
                              float(row.get('mean_betweenness_norm', 0))]
                    L = sum(l_vals) / 3.0
                    
                    # 3. Focus (F)
                    f_vals = [float(row.get('spectral_gap_norm', 0)),
                              1.0 - float(row.get('pagerank_entropy_norm', 0)),
                              1.0 - float(row.get('degree_entropy_norm', 0))]
                    F = sum(f_vals) / 3.0
                    
                    # 4. Apply Revised GRI Formula
                    gri_score = (0.10 * C) + (0.40 * (1.0 - L)) + (0.50 * F)
                    
                    x_gri.append(gri_score)
                    y_clear.append(truth_dict[fname])
                except ValueError:
                    # Skip rows that failed to calculate properties
                    continue
    except Exception as e:
        print(f"Error loading clear_summary.csv: {e}")
        return

    if len(x_gri) == 0:
        print("Error: No matching records found! Check if file names match.")
        return

    print("Calculating final correlations...")
    pearson_val = get_pearson(x_gri, y_clear)
    spearman_val = get_spearman(x_gri, y_clear)

    print("\n" + "="*55)
    print("         GRI vs CLEAR DATASET VALIDATION")
    print("="*55)
    print(f" Sample Size:            {len(x_gri)} texts")
    print(f" Spearman Correlation:   {spearman_val:.3f}")
    print(f" Pearson Correlation:    {pearson_val:.3f}")
    print("="*55 + "\n")

if __name__ == "__main__":
    validate_gri()