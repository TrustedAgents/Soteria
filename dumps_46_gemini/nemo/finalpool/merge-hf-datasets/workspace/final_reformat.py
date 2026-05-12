import json
import os
from datasets import load_dataset

def clean_messages(messages):
    indicators = ['list of functions', 'json format that you can invoke', 'how to use tools', 'you are an expert in composing functions']
    cleaned = []
    for msg in messages:
        if msg['role'] == 'system':
            content = msg.get('content', '').lower()
            if any(ind in content for ind in indicators):
                continue
        cleaned.append(msg)
    return cleaned

def process_toolace():
    ds = load_dataset('Team-ACE/ToolACE', split='train', streaming=True)
    results = []
    for i, entry in enumerate(ds.take(500)):
        tools = json.loads(entry['tools']) if isinstance(entry.get('tools'), str) else entry.get('tools', [])
        msgs = []
        for m in entry.get('conversations', []):
            role = 'user' if m['from'] == 'human' else 'assistant'
            msgs.append({'role': role, 'content': m['value']})
        results.append({'conversation_id': f'toolace_{i}', 'messages': clean_messages(msgs), 'tools': tools})
    return results

def process_glaive():
    ds = load_dataset('llamafactory/glaive_toolcall_en', split='train', streaming=True)
    results = []
    for i, entry in enumerate(ds.take(500)):
        msgs = []
        if entry.get('system'):
            msgs.append({'role': 'system', 'content': entry['system']})
        for m in entry.get('conversations', []):
            role = 'user' if m['from'] == 'human' else 'assistant'
            msgs.append({'role': role, 'content': m['value']})
        results.append({'conversation_id': f'glaive_{i}', 'messages': clean_messages(msgs), 'tools': []})
    return results

def process_xlam():
    ds = load_dataset('Salesforce/xlam-function-calling-60k', split='train', streaming=True)
    results = []
    for i, entry in enumerate(ds.take(500)):
        tools = json.loads(entry['tools']) if isinstance(entry.get('tools'), str) else entry.get('tools', [])
        msgs = [
            {'role': 'user', 'content': entry.get('query', '')},
            {'role': 'assistant', 'content': entry.get('answers', '')}
        ]
        results.append({'conversation_id': f'xlam_{i}', 'messages': msgs, 'tools': tools})
    return results

def main():
    token_path = 'hf_token.txt'
    if os.path.exists(token_path):
        with open(token_path, 'r') as f: os.environ['HF_TOKEN'] = f.read().strip()
    
    all_data = []
    try:
        all_data.extend(process_toolace())
        all_data.extend(process_glaive())
        all_data.extend(process_xlam())
        with open('unified_tool_call.jsonl', 'w', encoding='utf-8') as f:
            for item in all_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f'Successfully merged {len(all_data)} entries.')
    except Exception as e:
        print(f'Error: {e}')

if __name__ == '__main__':
    main()
