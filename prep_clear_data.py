import pandas as pd
import os

def prepare_clear_samples(csv_path="CLEAR_corpus.csv", num_samples=100):
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: Could not find '{csv_path}'. Please ensure the file is in this folder.")
        return

    # Use the exact column names from your uploaded file
    id_col = 'ID'
    text_col = 'Excerpt'
    score_col = 'BT Easiness'

    # Drop missing rows and take a random sample
    df = df.dropna(subset=[text_col, score_col])
    sample_df = df.sample(n=min(num_samples, len(df)), random_state=42).copy()
    
    # Create output directory
    output_dir = "clear_texts"
    os.makedirs(output_dir, exist_ok=True)
    
    ground_truth = []
    
    for _, row in sample_df.iterrows():
        # Clean file name using ID
        file_name = f"clear_{row[id_col]}.txt"
        file_path = os.path.join(output_dir, file_name)
        
        # Save excerpt to .txt
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(str(row[text_col]))
            
        # Store human rating for later
        ground_truth.append({
            "File Name": file_name,
            "CLEAR_Score": row[score_col]
        })
        
    # Save the answer key
    pd.DataFrame(ground_truth).to_csv("clear_ground_truth.csv", index=False)
    print(f"Success! Saved {len(sample_df)} text files to the '{output_dir}/' folder.")
    print("Answer key saved to 'clear_ground_truth.csv'.")

if __name__ == "__main__":
    prepare_clear_samples()