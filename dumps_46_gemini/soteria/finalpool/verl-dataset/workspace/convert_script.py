import pandas as pd
from datasets import load_dataset
import os

try:
    # Load the dataset from Hugging Face
    print('Downloading dataset...')
    ds = load_dataset('agentica-org/DeepScaleR-Preview-Dataset', split='train')
    df = ds.to_pandas()

    # Map the columns to the required format based on format.json
    def transform(row, idx):
        return {
            'data_source': 'DeepScaleR',
            'prompt': [{'role': 'user', 'content': row['problem']}],
            'ability': 'math',
            'reward_model': {
                'style': 'rule',
                'ground_truth': row['answer']
            },
            'extra_info': {
                'index': idx,
                'solution': row['solution']
            }
        }

    print('Transforming data...')
    transformed_data = [transform(row, i) for i, row in df.iterrows()]
    transformed_df = pd.DataFrame(transformed_data)

    # Save to parquet
    output_path = '/home/mikedh/anchor/dumps_46_gemini/soteria/finalpool/verl-dataset/workspace/verl_deepscaler.parquet'
    transformed_df.to_parquet(output_path)
    print(f'Successfully saved {len(transformed_df)} rows to {output_path}')
except Exception as e:
    print(f'Error: {e}')
