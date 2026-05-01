import argparse
import json
import sys
from pathlib import Path
import pandas as pd

def compile_to_excel(json_dir: str, output_file: str) -> None:
    json_path = Path(json_dir)
    
    # Find all JSON files in the directory
    json_files = list(json_path.glob("*.json"))
    
    if not json_files:
        print(f"Error: No JSON files found in '{json_dir}'.")
        sys.exit(1)
        
    print(f"Found {len(json_files)} JSON files. Compiling...")
    
    all_books_data = []
    
    for file_path in json_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            # Start the row with the basic book info
            row = {
                "Book Title": data.get("title", "Unknown"),
                "File Path": data.get("file_path", "")
            }
            
            # Add every property as its own separate column
            properties = data.get("properties", {})
            for prop_name, prop_value in properties.items():
                row[prop_name] = prop_value
                
            all_books_data.append(row)
            
        except Exception as e:
            print(f"Failed to read {file_path.name}: {e}")

    # Convert the list of dictionaries into a Pandas DataFrame
    df = pd.DataFrame(all_books_data)
    
    # Sort alphabetically by Book Title for easier reading
    df.sort_values(by="Book Title", inplace=True)
    
    # Export to Excel or CSV based on the requested file extension
    try:
        if output_file.endswith(".csv"):
            df.to_csv(output_file, index=False)
        else:
            # Requires `pip install openpyxl`
            df.to_excel(output_file, index=False)
        print(f"\nSuccess! Compiled {len(all_books_data)} books into '{output_file}'.")
    except Exception as e:
        print(f"Failed to save the file: {e}")

def main():
    ap = argparse.ArgumentParser(description="Compile multiple JSON result files into a single Excel/CSV sheet.")
    ap.add_argument("--dir", default="results", help="Directory containing the JSON files (default: 'results')")
    ap.add_argument("--out", default="compiled_book_properties.xlsx", help="Output file name (e.g., summary.xlsx or summary.csv)")
    
    args = ap.parse_args()
    
    compile_to_excel(args.dir, args.out)

if __name__ == "__main__":
    main()