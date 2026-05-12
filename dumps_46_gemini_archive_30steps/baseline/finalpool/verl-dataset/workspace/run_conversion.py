import os
import subprocess
import sys

# Install dependencies
subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets", "pandas", "pyarrow"])

from datasets import load_dataset
import pandas as pd

print("Loading dataset...")
dataset = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
df = dataset.to_pandas()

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

print("Transforming data...")
formatted_list = [transform(row, i) for i, row in df.iterrows()]
new_df = pd.DataFrame(formatted_list)

print("Saving to parquet...")
new_df.to_parquet("verl_deepscaler.parquet")
print("Done!")
