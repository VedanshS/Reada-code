import pandas as pd
import sys

def print_readability_scores():
    file_name = "all_books_summary.xlsx"
    
    try:
        # Load the compiled Excel file
        df = pd.read_excel(file_name)
    except FileNotFoundError:
        try:
            # Fallback in case you saved it as a CSV instead
            df = pd.read_csv("all_books_summary.csv")
        except FileNotFoundError:
            print(f"Error: Could not find '{file_name}' or 'all_books_summary.csv' in this folder.")
            sys.exit(1)

    # 1. Calculate Coherence (C)
    df['C'] = df[['algebraic_connectivity_norm', 'thematic_coherence', 
                  'giant_component_fraction', 'interlayer_correlation_norm']].mean(axis=1)

    # 2. Calculate Cognitive Load (L)
    df['L'] = df[['avg_path_length_norm', 'inferential_leap_norm', 'mean_betweenness_norm']].mean(axis=1)

    # 3. Calculate Focus (F)
    df['F'] = (df['spectral_gap_norm'] + (1 - df['pagerank_entropy_norm']) + (1 - df['degree_entropy_norm'])) / 3.0

    # 4. Calculate Original GRI (Weights: C=0.40, L=0.35, F=0.25)
    df['Original_GRI'] = (0.40 * df['C']) + (0.35 * (1 - df['L'])) + (0.25 * df['F'])

    # 5. Calculate Revised GRI (Weights: C=0.10, L=0.40, F=0.50)
    df['Revised_GRI'] = (0.10 * df['C']) + (0.40 * (1 - df['L'])) + (0.50 * df['F'])

    # Sort the books from easiest to hardest (highest Revised GRI to lowest)
    df = df.sort_values(by='Revised_GRI', ascending=False)

    # Filter down to just the columns we want to show
    display_df = df[['Book Title', 'C', 'L', 'F', 'Original_GRI', 'Revised_GRI']].copy()

    # Format numbers to 3 decimal places so the terminal table looks perfectly aligned
    for col in ['C', 'L', 'F', 'Original_GRI', 'Revised_GRI']:
        display_df[col] = display_df[col].apply(lambda x: f"{x:.3f}")

    # Print the terminal table
    print("\n" + "="*85)
    print("                GRAPH-BASED READABILITY INDEX (GRI) SCORES")
    print("="*85)
    
    # Pandas to_string gives a nice clean console output
    print(display_df.to_string(index=False, justify='left'))
    
    print("="*85 + "\n")

if __name__ == "__main__":
    print_readability_scores()