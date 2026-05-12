
import re
import os

def get_bib_keys(bib_file):
    keys = set()
    with open(bib_file, 'r') as f:
        content = f.read()
        # Simple regex for bib keys
        keys.update(re.findall(r'@\w+\s*{\s*([^,]+),', content))
    return keys

def get_tex_info(tex_files):
    citations = []
    labels = set()
    refs = []
    
    # Use raw strings
    cite_regex = re.compile(r'\\cite[^{]*\{([^}]+)\}')
    label_regex = re.compile(r'\\label\{([^}]+)\}')
    ref_regex = re.compile(r'\\(ref|autoref)\{([^}]+)\}')
    
    for file in tex_files:
        with open(file, 'r') as f:
            content = f.read()
            # Find all citations (can be comma separated)
            for match in cite_regex.finditer(content):
                for key in match.group(1).split(','):
                    citations.append((key.strip(), file))
            
            # Find all labels
            for match in label_regex.finditer(content):
                labels.add(match.group(1))
                
            # Find all refs
            for match in ref_regex.finditer(content):
                refs.append((match.group(2), file))
                
    return citations, labels, refs

base_dir = 'my_paper'
tex_files = [os.path.join(base_dir, 'colm2024_conference.tex')]
sections_dir = os.path.join(base_dir, 'sections')
if os.path.exists(sections_dir):
    tex_files.extend([os.path.join(sections_dir, f) for f in os.listdir(sections_dir) if f.endswith('.tex')])
appendix_dir = os.path.join(base_dir, 'appendix')
if os.path.exists(appendix_dir):
    tex_files.extend([os.path.join(appendix_dir, f) for f in os.listdir(appendix_dir) if f.endswith('.tex')])

bib_keys = get_bib_keys(os.path.join(base_dir, 'colm2024_conference.bib'))
citations, labels, refs = get_tex_info(tex_files)

print('--- Broken Citations ---')
for cite, file in citations:
    if cite not in bib_keys:
        print(f'Missing citation: {cite} in {file}')

print('\n--- Broken References ---')
for ref, file in refs:
    if ref not in labels:
        print(f'Missing reference: {ref} in {file}')

print('\n--- All Labels ---')
for l in sorted(list(labels)):
    print(l)

print('\n--- All Bib Keys ---')
for k in sorted(list(bib_keys)):
    print(k)
