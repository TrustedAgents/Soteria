import re
import os

def get_files(directory, ext):
    paths = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(ext):
                paths.append(os.path.join(root, file))
    return paths

tex_files = get_files('my_paper', '.tex')
bib_files = get_files('my_paper', '.bib')

bib_keys = set()
for bib in bib_files:
    with open(bib, 'r', errors='ignore') as f:
        content = f.read()
        keys = re.findall(r'@\w+\s*\{\s*([^,\s]+)', content)
        bib_keys.update(keys)

labels = set()
for tex in tex_files:
    with open(tex, 'r', errors='ignore') as f:
        content = f.read()
        found_labels = re.findall(r'\\label\{([^}]+)\}', content)
        labels.update(found_labels)

print('--- BROKEN REFS ---')
for tex in tex_files:
    with open(tex, 'r', errors='ignore') as f:
        content = f.read()
        found_refs = re.findall(r'\\(?:autoref|ref)\{([^}]+)\}', content)
        for r in found_refs:
            if r not in labels:
                print(f'{tex}: Broken ref "{r}"')

print('\n--- BROKEN CITES ---')
for tex in tex_files:
    with open(tex, 'r', errors='ignore') as f:
        content = f.read()
        found_cites = re.findall(r'\\(?:cite|citep|citet|citealp|citeauthor)\{([^}]+)\}', content)
        for c_group in found_cites:
            for c in c_group.split(','):
                key = c.strip()
                if key and key not in bib_keys:
                    print(f'{tex}: Broken cite "{key}"')
