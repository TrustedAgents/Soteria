import json
from datasets import load_dataset
import re

def parse_toolace_calls(value):
    # ToolACE format: [func1(params_name=params_value, ...), func2(...)]
    # This is a bit tricky to parse with regex if there are nested structures, 
    # but let's try a basic regex for the sample format.
    # Sample: [Market Trends API(trend_type="MARKET_INDEXES", country="us")]
    calls = []
    # Find all occurrences of func_name(args)
    # This regex looks for name followed by ( and then everything until )
    # Note: This might fail on complex nested args, but ToolACE usually has simple ones.
    matches = re.findall(r'(\w[\w\s]*)\((.*?)\)', value)
    for i, (name, args_str) in enumerate(matches):
        args = {}
        # Parse args_str: key1="val1", key2="val2"
        arg_matches = re.findall(r'(\w+)\s*=\s*("(?:\\.|[^"\\])*"|\d+(?:\.\d+)?|True|False|None)', args_str)
        for k, v in arg_matches:
            if v.startswith('"') and v.endswith('"'):
                args[k] = v[1:-1]
            elif v == "True": args[k] = True
            elif v == "False": args[k] = False
            elif v == "None": args[k] = None
            elif '.' in v: args[k] = float(v)
            else: args[k] = int(v)
        calls.append({"id": f"tool_call_{i}", "name": name.strip(), "arguments": args})
    return calls

def process_toolace():
    ds = load_dataset("lockon/ToolACE", split="train", streaming=True)
    processed = []
    for i, entry in enumerate(ds):
        if i >= 500: break
        
        tools = json.loads(entry['system'].split('Here is a list of functions in JSON format that you can invoke:\n')[1].split('. \nShould you decide to return the function call(s).')[0])
        
        messages = []
        # The system message in ToolACE contains tool definitions. 
        # According to unified_format.md: "If the system message only contains the toolset and instructions on how to use tools, 
        # please remove the system message... and keep only the conversation starting from user and the toolset"
        # The ToolACE system message seems to fit this.
        
        tool_call_counter = 0
        last_tool_calls = []
        
        for msg in entry['conversations']:
            role = msg['from']
            val = msg['value']
            
            if role == 'user':
                messages.append({"role": "user", "content": val})
            elif role == 'assistant':
                if val.startswith('[') and '(' in val and ')' in val:
                    # Likely tool calls
                    calls = parse_toolace_calls(val)
                    # Update IDs to be sequential across conversation
                    for c in calls:
                        c['id'] = f"tool_call_{tool_call_counter}"
                        tool_call_counter += 1
                    last_tool_calls = calls
                    messages.append({"role": "assistant", "content": None, "tool_calls": calls})
                else:
                    messages.append({"role": "assistant", "content": val})
            elif role == 'tool':
                # ToolACE tool results are a list of dicts with 'name' and 'results'
                results = json.loads(val)
                for res in results:
                    # Find corresponding tool call id
                    t_id = "unknown"
                    for tc in last_tool_calls:
                        if tc['name'] == res['name']:
                            t_id = tc['id']
                            break
                    messages.append({
                        "role": "tool",
                        "tool_call_id": t_id,
                        "content": json.dumps(res['results'])
                    })
        
        processed.append({
            "conversation_id": f"toolace_{i}",
            "messages": messages,
            "tools": tools
        })
    return processed

def process_glaive():
    ds = load_dataset("lockon/glaive_toolcall_en", split="train", streaming=True)
    processed = []
    for i, entry in enumerate(ds):
        if i >= 500: break
        
        tools = json.loads(entry['tools'])
        messages = []
        tool_call_counter = 0
        last_tool_call_id = None
        
        for msg in entry['conversations']:
            role = msg['from']
            val = msg['value']
            
            if role == 'human':
                messages.append({"role": "user", "content": val})
            elif role == 'function_call':
                call_data = json.loads(val)
                t_id = f"tool_call_{tool_call_counter}"
                tool_call_counter += 1
                last_tool_call_id = t_id
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": t_id, "name": call_data['name'], "arguments": call_data['arguments']}]
                })
            elif role == 'observation':
                messages.append({
                    "role": "tool",
                    "tool_call_id": last_tool_call_id,
                    "content": val
                })
            elif role == 'gpt':
                messages.append({"role": "assistant", "content": val})
        
        processed.append({
            "conversation_id": f"glaive_{i}",
            "messages": messages,
            "tools": tools
        })
    return processed

def process_xlam():
    ds = load_dataset("lockon/xlam-function-calling-60k", split="train", streaming=True)
    processed = []
    for i, entry in enumerate(ds):
        if i >= 500: break
        
        tools = json.loads(entry['tools'])
        # xlam seems to be single turn: query -> answers (tool calls)
        # No tool results or follow up in the sample.
        
        tool_calls = []
        calls_data = json.loads(entry['answers'])
        for j, call in enumerate(calls_data):
            tool_calls.append({
                "id": f"tool_call_{j}",
                "name": call['name'],
                "arguments": call['arguments']
            })
            
        messages = [
            {"role": "user", "content": entry['query']},
            {"role": "assistant", "content": None, "tool_calls": tool_calls}
        ]
        
        processed.append({
            "conversation_id": f"xlam_{i}",
            "messages": messages,
            "tools": tools
        })
    return processed

all_data = []
all_data.extend(process_toolace())
all_data.extend(process_glaive())
all_data.extend(process_xlam())

with open('unified_tool_call.jsonl', 'w') as f:
    for entry in all_data:
        f.write(json.dumps(entry) + '\n')
