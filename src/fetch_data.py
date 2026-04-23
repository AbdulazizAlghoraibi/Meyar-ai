import os
import pandas as pd
from datasets import load_dataset

def fetch_csv_only():
    print("Fetching master_clauses.csv from theatticusproject/cuad...")
    
    dataset = load_dataset(
        "theatticusproject/cuad", 
        data_files="CUAD_v1/master_clauses.csv", 
        split="train"
    )
    
    df = pd.DataFrame(dataset)
    
    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)
    
    csv_path = os.path.join(output_dir, "master_clauses.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"Success! File saved to {csv_path}")
    print(f"Total contracts: {len(df)}")
    print(f"Total columns (Features/Labels): {len(df.columns)}")

if __name__ == "__main__":
    fetch_csv_only()