import csv

print("--- GENERATING ABSOLUTE 0-to-1 READABILITY REPORT ---")

def generate_absolute_report():
    # 1. Load Ground Truth (CLEAR Scores)
    truth_dict = {}
    try:
        with open("clear_ground_truth.csv", "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                clean_name = row["File Name"].replace(".txt", "").strip()
                truth_dict[clean_name] = float(row["CLEAR_Score"])
    except Exception as e:
        print(f"Error loading truth data: {e}")
        return

    # 2. Calculate the Absolute GRI (Proportional Weights summing to 1.0)
    # Total sum of absolute weights from the AI: 4.79
    W_AC = 0.46 / 4.79  # 0.096
    W_TC = 0.26 / 4.79  # 0.054
    W_GC = 0.75 / 4.79  # 0.157
    W_IC = 0.58 / 4.79  # 0.121
    W_MB = 0.75 / 4.79  # 0.157
    W_SG = 1.00 / 4.79  # 0.209 (Penalty Inverted)
    W_DE = 0.99 / 4.79  # 0.207 (Penalty Inverted)

    results = []
    try:
        with open("clear_summary.csv", "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fname = row.get("File Name", "").split("/")[-1].split("\\")[-1]
                clean_name = fname.replace(".txt", "").replace(".json", "").strip()
                
                if clean_name in truth_dict:
                    try:
                        AC = float(row.get('algebraic_connectivity_norm', 0))
                        TC = float(row.get('thematic_coherence', 0))
                        GC = float(row.get('giant_component_fraction', 0))
                        IC = float(row.get('interlayer_correlation_norm', 0))
                        MB = float(row.get('mean_betweenness_norm', 0))
                        SG = float(row.get('spectral_gap_norm', 0))
                        DE = float(row.get('degree_entropy_norm', 0))
                        
                        # The Absolute Formula (All inputs 0-1, All weights sum to 1.0)
                        absolute_gri = (W_AC * AC) + (W_TC * TC) + (W_GC * GC) + \
                                       (W_IC * IC) + (W_MB * MB) + \
                                       (W_SG * (1.0 - SG)) + (W_DE * (1.0 - DE))
                                  
                        results.append({
                            "File": clean_name,
                            "Absolute_GRI_0_to_1": absolute_gri,
                            "Raw_CLEAR": truth_dict[clean_name]
                        })
                    except ValueError:
                        continue
    except Exception as e:
        print(f"Error loading summary data: {e}")
        return

    # 3. Absolute Normalization for the Human CLEAR Ratings
    # The CLEAR corpus theoretical range is generally -3.5 (Hard) to +1.5 (Easy).
    THEORETICAL_MIN_CLEAR = -3.5
    THEORETICAL_MAX_CLEAR = 1.5
    
    for r in results:
        raw_clear = r["Raw_CLEAR"]
        
        # Clamp it just in case an extreme outlier falls slightly outside our theoretical bounds
        clamped_clear = max(THEORETICAL_MIN_CLEAR, min(THEORETICAL_MAX_CLEAR, raw_clear))
        
        # Map to an absolute 0 to 1 scale
        absolute_clear = (clamped_clear - THEORETICAL_MIN_CLEAR) / (THEORETICAL_MAX_CLEAR - THEORETICAL_MIN_CLEAR)
        r["Absolute_CLEAR_0_to_1"] = absolute_clear

    # 4. Sort by our Absolute GRI score
    results.sort(key=lambda x: x["Absolute_GRI_0_to_1"], reverse=True)

    # 5. Export to CSV
    output_filename = "Absolute_ShortText_Readability_Scores.csv"
    with open(output_filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Text Name", "Absolute GRI (0 to 1)", "Absolute CLEAR (0 to 1)", "Raw Human CLEAR Score"])
        
        for r in results:
            writer.writerow([
                r["File"], 
                round(r["Absolute_GRI_0_to_1"], 4), 
                round(r["Absolute_CLEAR_0_to_1"], 4), 
                r["Raw_CLEAR"]
            ])

    print("\n" + "="*60)
    print("                 SUCCESS! ABSOLUTE REPORT GENERATED")
    print("="*60)
    print(f" Exported perfectly bounded 0-to-1 rankings to: '{output_filename}'")
    print("="*60 + "\n")

if __name__ == "__main__":
    generate_absolute_report()