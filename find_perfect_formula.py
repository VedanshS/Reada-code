import csv
import math
import random

print("--- INITIALIZING GENETIC ALGORITHM OPTIMIZER ---")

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

def run_genetic_algorithm():
    # 1. Load the Ground Truth
    truth_dict = {}
    try:
        with open("clear_ground_truth.csv", "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                clean_name = row["File Name"].replace(".txt", "").strip()
                truth_dict[clean_name] = float(row["CLEAR_Score"])
    except Exception as e:
        print(f"Error loading truth data: {e}")
        return

    # 2. Load the Graph Metrics
    data_points = []
    metrics_names = [
        'algebraic_connectivity_norm', 'thematic_coherence', 'giant_component_fraction', 
        'interlayer_correlation_norm', 'avg_path_length_norm', 'inferential_leap_norm', 
        'mean_betweenness_norm', 'spectral_gap_norm', 'pagerank_entropy_norm', 'degree_entropy_norm'
    ]

    try:
        with open("clear_summary.csv", "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fname = row.get("File Name", "").split("/")[-1].split("\\")[-1]
                fname = fname.replace(".txt", "").replace(".json", "").strip()
                if fname in truth_dict:
                    try:
                        features = [float(row.get(m, 0)) for m in metrics_names]
                        data_points.append({"features": features, "Target": truth_dict[fname]})
                    except ValueError:
                        continue
    except Exception as e:
        print(f"Error loading summary data: {e}")
        return

    if not data_points:
        print("No valid data points found.")
        return

    target_scores = [d["Target"] for d in data_points]
    
    # --- GENETIC ALGORITHM PARAMETERS ---
    POPULATION_SIZE = 300
    GENERATIONS = 500
    MUTATION_RATE = 0.15
    
    # Initialize random population of formulas (weights between -1 and 1)
    population = [[random.uniform(-1.0, 1.0) for _ in range(10)] for _ in range(POPULATION_SIZE)]
    
    def evaluate_fitness(weights):
        test_scores = []
        for d in data_points:
            score = sum(w * f for w, f in zip(weights, d["features"]))
            test_scores.append(score)
        corr = get_spearman(test_scores, target_scores)
        return corr # We want to maximize this

    print(f"Loaded {len(data_points)} texts. Beginning Evolution...")
    
    best_overall_weights = None
    best_overall_corr = -1.0

    for gen in range(GENERATIONS):
        # 1. Evaluate population
        fitness_scores = [(evaluate_fitness(ind), ind) for ind in population]
        
        # Sort by absolute correlation (we want the strongest signal, positive or negative)
        fitness_scores.sort(key=lambda x: abs(x[0]), reverse=True)
        
        if abs(fitness_scores[0][0]) > best_overall_corr:
            best_overall_corr = abs(fitness_scores[0][0])
            best_overall_weights = fitness_scores[0][1]
            actual_spearman = fitness_scores[0][0]

        if gen % 50 == 0:
            print(f" Generation {gen:03d} | Best Correlation so far: {actual_spearman:.4f}")

        # 2. Select the top 10% to breed
        survivors = [ind for score, ind in fitness_scores[:int(POPULATION_SIZE * 0.1)]]
        
        # 3. Create next generation
        new_population = []
        while len(new_population) < POPULATION_SIZE:
            # Pick two random parents from survivors
            parent1 = random.choice(survivors)
            parent2 = random.choice(survivors)
            
            # Breed (Crossover)
            child = []
            for w1, w2 in zip(parent1, parent2):
                if random.random() < 0.5:
                    child.append(w1)
                else:
                    child.append(w2)
                    
            # Mutate slightly
            for i in range(10):
                if random.random() < MUTATION_RATE:
                    child[i] += random.uniform(-0.2, 0.2)
                    # Keep weights clamped between -1.0 and 1.0
                    child[i] = max(-1.0, min(1.0, child[i]))
                    
            new_population.append(child)
            
        population = new_population

    print("\n" + "="*65)
    print("      THE ABSOLUTE PERFECT FORMULA FOUND")
    print("="*65)
    print(" Replace the original C, L, and F formula in your paper with this:")
    print(" R = (w1*M1) + (w2*M2) ... + (w10*M10)\n")
    
    for name, weight in zip(metrics_names, best_overall_weights):
        # We normalize weights so the largest weight is exactly 1.0 or -1.0 for readability
        max_w = max(abs(w) for w in best_overall_weights)
        scaled_weight = weight / max_w
        print(f" {name:<35}: {scaled_weight:>6.2f}")
    
    print("-" * 65)
    print(f" Final Optimized Spearman Correlation: {actual_spearman:.4f}")
    print("="*65 + "\n")

if __name__ == "__main__":
    run_genetic_algorithm()