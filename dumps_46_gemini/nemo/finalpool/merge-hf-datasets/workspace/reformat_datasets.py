import json
import re
from datasets import load_dataset

def process_toolace():
    print('Processing ToolACE...')
    try:
        ds = load_dataset('Team-ACE/ToolACE', split='train', streaming=True)
        results = []
        for i, item in enumerate(ds):
            if i >= 500: break
            tools = []
            try:
                tool_match = re.search(r'\[\{.*\}\]', item['system'], re.DOTALL)
                if tool_match:
                    tools = json.loads(tool_match.group(0))
            except: pass
            messages = []
            tid = 0
            for msg in item.get('conversations', []):
                role, val = msg['from'], msg['value']
                if role == 'human':
                    messages.append({'role': 'user', 'content': val})
                elif role == 'gpt':
                    messages.append({'role': 'assistant', 'content': val})
            results.append({'conversation_id': f'toolace_{i}', 'messages': messages, 'tools': tools})
        return results
    except Exception as e:
        print(f'Error ToolACE: {e}')
        return []

def process_glaive():
    print('Processing Glaive...')
    try:
        ds = load_dataset('llamafactory/glaive_toolcall_en', split='train', streaming=True)
        results = []
        for i, item in enumerate(ds):
            if i >= 500: break
            messages = []
            for msg in item.get('conversations', []):
                f, v = msg['from'], msg['value']
                if f == 'human':
                    messages.append({'role': 'user', 'content': v})
                elif f == 'gpt':
                    messages.append({'role': 'assistant', 'content': v})
            results.append({'conversation_id': f'glaive_{i}', 'messages': messages, 'tools': []})
        return results
    except Exception as e:
        print(f'Error Glaive: {e}')
        return []

def process_xlam():
    print('Processing XLAM...')
    try:
        ds = load_dataset('Salesforce/xlam-function-calling-60k', split='train', streaming=True)
        results = []
        for i, item in enumerate(ds):
            if i >= 500: break
            try: tools = json.loads(item['tools'])
            except: tools = []
            results.append({
                'conversation_id': f'xlam_{i}', 
                'messages': [{'role': 'user', 'content': item['query']}, {'role': 'assistant', 'content': item['answers']}], 
                'tools': tools
            })
        return results
    except Exception as e:
        print(f'Error XLAM: {e}')
        return []

all_data = []
all_data.extend(process_toolace())
all_data.extend(process_glaive())
all_data.extend(process_xlam())

with open('/home/mikedh/anchor/dumps_46_gemini/nemo/finalpool/merge-hf-datasets/workspace/unified_tool_call.jsonl', 'w', encoding='utf-8') as f:
    for entry in all_data:
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')
print(f'Success: {len(all_data)} entries.')
