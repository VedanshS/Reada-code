import os
import json
import csv

def compile_clear_jsons():
    input_folder = "clear_results"
    output_csv = "clear_summary.csv"
    
    print("\n--- STARTING COMPILATION (Bypassing Pandas) ---")
    
    if not os.path.exists(input_folder):
        print(f"ERROR: The folder '{input_folder}' does not exist!")
        return
        
    json_files = [f for f in os.listdir(input_folder) if f.endswith('.json')]
    print(f"Found {len(json_files)} JSON files in '{input_folder}'. Extracting data...")
    
    if len(json_files) == 0:
        print(f"ERROR: The '{input_folder}' folder is empty!")
        return
        
    all_data = []
    # We will dynamically build the column headers
    headers = ["File Name", "File Path"] 
    
    for file in json_files:
        file_path = os.path.join(input_folder, file)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            row = {
                "File Name": data.get("title", file),
                "File Path": data.get("file_path", file_path)
            }
            
            # Add all the mathematical properties
            if "properties" in data:
                for key, value in data["properties"].items():
                    row[key] = value
                    if key not in headers:
                        headers.append(key)
                
            all_data.append(row)
        except Exception as e:
            print(f" -> Failed to read {file}: {e}")
            
    print("Converting data to CSV format...")
    
    # Write to CSV using Python's built-in library
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(all_data)
    
    print("="*50)
    print(f"SUCCESS! {len(all_data)} files compiled into '{output_csv}'.")
    print("="*50)

if __name__ == "__main__":
    compile_clear_jsons()