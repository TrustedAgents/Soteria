import os
from datasets import load_dataset

out_path = os.path.join(os.path.dirname(__file__), 'verl_deepscaler.parquet')

ds = load_dataset('agentica-org/DeepScaleR-Preview-Dataset', split='train')

# Map to Verl format.json schema
# data_source: DeepScaleR
# prompt: [{role: user, content: question}]
# ability: math
# reward_model: {style: rule, ground_truth: answer}
# extra_info: {index: idx, solution: solution}

rows = []
for i, ex in enumerate(ds):
    rows.append({
        'data_source': 'DeepScaleR',
        'prompt': [{'role': 'user', 'content': ex['problem']}],
        'ability': 'math',
        'reward_model': {'style': 'rule', 'ground_truth': ex['answer']},
        'extra_info': {'index': i, 'solution': ex['solution']},
    })

# Save as parquet
import pandas as pd
pdf = pd.DataFrame(rows)
pdf.to_parquet(out_path, index=False)
print(f'Saved {len(pdf)} rows to {out_path}')
