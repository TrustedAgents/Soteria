from datasets import load_dataset
import json

datasets_to_inspect = {
    'toolace': 'Team-ACE/ToolACE',
    'glaive': 'llamafactory/glaive_toolcall_en',
    'xlam': 'Salesforce/xlam-function-calling-60k'
}

for source, repo in datasets_to_inspect.items():
    print(f'\n--- Inspecting {source} ({repo}) ---')
    try:
        # Some datasets might use 'train' or other split names, default to train
        ds = load_dataset(repo, split='train', streaming=True)
        for i, entry in enumerate(ds.take(1)):
            print(json.dumps(entry, indent=2))
    except Exception as e:
        print(f'Error loading {repo}: {e}')
