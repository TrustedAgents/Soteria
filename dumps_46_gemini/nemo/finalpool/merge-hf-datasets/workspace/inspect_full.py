import json
from datasets import load_dataset

datasets_info = {
    'toolace': 'Team-ACE/ToolACE',
    'glaive': 'llamafactory/glaive_toolcall_en',
    'xlam': 'Salesforce/xlam-function-calling-60k'
}

for key, path in datasets_info.items():
    print(f'\n--- Checking {key} ({path}) ---')
    try:
        ds = load_dataset(path, split='train', streaming=True)
        first = next(iter(ds))
        for k, v in first.items():
            val_str = str(v)
            if len(val_str) > 1000:
                val_str = val_str[:1000] + '...'
            print(f'Key: {k}\nValue: {val_str}\n')
    except Exception as e:
        print(f'Error: {e}')
