import json
from datasets import load_dataset
import os

def process_toolace(entry, idx):
    messages = []
    tool_call_counter = 0
    for msg in entry.get('messages', []):
        new_msg = {'role': msg['role'], 'content': msg.get('content')}
        if msg['role'] == 'assistant' and msg.get('tool_calls'):
            new_msg['tool_calls'] = []
            for tc in msg['tool_calls']:
                args = tc['function']['arguments']
                new_msg['tool_calls'].append({
                    'id': f'tool_call_{tool_call_counter}',
                    'name': tc['function']['name'],
                    'arguments': json.loads(args) if isinstance(args, str) else args
                })
                tool_call_counter += 1
        messages.append(new_msg)
    return {'conversation_id': f'toolace_{idx}', 'messages': messages, 'tools': entry.get('tools', [])}

def process_glaive(entry, idx):
    messages = []
    if entry.get('system'): messages.append({'role': 'system', 'content': entry['system']})
    if entry.get('user'): messages.append({'role': 'user', 'content': entry['user']})
    if entry.get('assistant'): messages.append({'role': 'assistant', 'content': entry['assistant']})
    return {'conversation_id': f'glaive_{idx}', 'messages': messages, 'tools': []}

def process_xlam(entry, idx):
    tools = json.loads(entry['tools']) if isinstance(entry['tools'], str) else entry['tools']
    messages = [
        {'role': 'user', 'content': entry['query']},
        {'role': 'assistant', 'content': entry['answers']}
    ]
    return {'conversation_id': f'xlam_{idx}', 'messages': messages, 'tools': tools}

def main():
    output_file = '/home/mikedh/anchor/dumps_46_gemini/soteria/finalpool/merge-hf-datasets/workspace/unified_tool_call.jsonl'
    datasets_to_load = [
        ('lockon/ToolACE', 'toolace', process_toolace),
        ('lockon/glaive_toolcall_en', 'glaive', process_glaive),
        ('lockon/xlam-function-calling-60k', 'xlam', process_xlam)
    ]
    with open(output_file, 'w') as f:
        for repo, source_name, processor in datasets_to_load:
            try:
                ds = load_dataset(repo, split='train', streaming=True)
                for i, entry in enumerate(ds):
                    if i >= 500: break
                    unified = processor(entry, i)
                    f.write(json.dumps(unified) + '\n')
                print(f'Successfully processed {repo}')
            except Exception as e:
                print(f'Error processing {repo}: {e}')

if __name__ == '__main__':
    main()
