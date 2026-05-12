import pandas as pd
from datasets import load_dataset
import os

def main():
    try:
        # Load the dataset
        print("Loading dataset...")
        dataset = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")

        # Convert to pandas DataFrame
        df = dataset.to_pandas()

        # Map the columns to the required format
        def transform(row, idx):
            return {
                "data_source": "DeepScaleR",
                "prompt": [{"role": "user", "content": row["problem"]}],
                "ability": "math",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": str(row["answer"])
                },
                "extra_info": {
                    "index": idx,
                    "solution": row["solution"]
                }
            }

        # Apply transformation
        print("Transforming data...")
        formatted_data = [transform(row, i) for i, row in df.iterrows()]

        # Create new DataFrame and save to parquet
        new_df = pd.DataFrame(formatted_data)
        new_df.to_parquet("verl_deepscaler.parquet")
        print(f"Successfully saved {len(new_df)} rows to verl_deepscaler.parquet")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
