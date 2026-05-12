
import json, pathlib, subprocess, sys
ws = pathlib.Path(__file__).resolve().parent
out = ws / 'unified_tool_call.jsonl'

# Read unified format spec
spec = (ws / 'unified_format.md').read_text()

# Try to use huggingface datasets if available; otherwise fall back to hf CLI via python subprocess.
from datasets import load_dataset

DATASETS = [
    ('lockon/ToolACE', 'toolace'),
    ('lockon/glaive_toolcall_en', 'glaive'),
    ('lockon/xlam-function-calling-60k', 'xlam'),
]

def normalize_messages(example):
    # Best-effort normalization for common tool-calling schemas.
    msgs = []
    if isinstance(example, dict):
        if 'messages' in example and isinstance(example['messages'], list):
            msgs = example['messages']
        elif 'conversations' in example and isinstance(example['conversations'], list):
            msgs = example['conversations']
        elif 'chat' in example and isinstance(example['chat'], list):
            msgs = example['chat']
        else:
            # Build from common fields
            if 'system' in example:
                msgs.append({'role':'system','content':example['system']})
            if 'instruction' in example:
                msgs.append({'role':'user','content':example['instruction']})
            if 'input' in example and example['input']:
                msgs.append({'role':'user','content':example['input']})
            if 'output' in example:
                msgs.append({'role':'assistant','content':example['output']})
            elif 'response' in example:
                msgs.append({'role':'assistant','content':example['response']})
    norm = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get('role') or m.get('from') or m.get('speaker')
        content = m.get('content') or m.get('value') or m.get('text') or ''
        if role == 'human': role = 'user'
        if role == 'gpt': role = 'assistant'
        if role in ('tool_call','function'): role = 'tool'
        norm.append({'role': role or 'user', 'content': content})
    return norm

all_rows = []
for ds_id, source in DATASETS:
    ds = load_dataset(ds_id, split='train', streaming=False)
    for i, ex in enumerate(ds.select(range(min(500, len(ds))))):
        row = {
            'conversation_id': f'{source}_{i}',
            'messages': normalize_messages(ex),
            'source': source,
        }
        all_rows.append(row)

out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '
' for r in all_rows))
print(f'wrote {len(all_rows)} rows to {out}')
