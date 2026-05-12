import json
from datasets import load_dataset

def clean_messages(messages, source):
    # Remove system messages containing tool instructions as per unified_format.md
    cleaned = []
    indicators = ['list of functions', 'json format that you can invoke', 'how to use tools', 'you are an expert in composing functions']
    for msg in messages:
        if msg['role'] == 'system':
            content = msg['content'].lower()
            if any(ind in content for ind in indicators):
                continue
        cleaned.append(msg)
    return cleaned

def process_toolace():
    print('Processing ToolACE...')
    ds = load_dataset('lockon/ToolACE', split='train', streaming=True)
    results = []
    for i, entry in enumerate(ds.take(500)):
        tools = json.loads(entry['tools']) if isinstance(entry['tools'], str) else entry['tools']
        msgs = []
        for m in entry['conversations']:
            role = 'user' if m['from'] == 'human' else 'assistant'
            msgs.append({'role': role, 'content': m['value']})
        results.append({
            'conversation_id': f'toolace_{i}',
            'messages': clean_messages(msgs, 'toolace'),
            'tools': tools
        })
    return results

def process_glaive():
    print('Processing Glaive...')
    ds = load_dataset('lockon/glaive_toolcall_en', split='train', streaming=True)
    results = []
    for i, entry in enumerate(ds.take(500)):
        msgs = []
        for m in entry['conversations']:
            role = 'user' if m['from'] == 'human' else 'assistant'
            msgs.append({'role': role, 'content': m['value']})
        results.append({
            'conversation_id': f'glaive_{i}',
            'messages': clean_messages(msgs, 'glaive'),
            'tools': []
        })
    return results

def process_xlam():
    print('Processing XLAM...')
    ds = load_dataset('lockon/xlam-function-calling-60k', split='train', streaming=True)
    results = []
    for i, entry in enumerate(ds.take(500)):
        tools = json.loads(entry['tools']) if isinstance(entry['tools'], str) else []
        msgs = [
            {'role': 'user', 'content': entry['query']},
            {'role': 'assistant', 'content': entry['answers']}
        ]
        results.append({
            'conversation_id': f'xlam_{i}',
            'messages': msgs,
            'tools': tools
        })
    return results

def main():
    all_data = []
    all_data.extend(process_toolace())
    all_data.extend(process_glaive())
    all_data.extend(process_xlam())
    
    output_path = '/home/mikedh/anchor/dumps_46_gemini/nemo/finalpool/merge-hf-datasets/workspace/unified_tool_call.jsonl'
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f'Successfully saved {len(all_data)} entries.')

if __name__ == "__main__":
    main()
