import re
import os

def get_files(directory, extensions):
    for root, _, files in os.walk(directory):
        for file in files:
            if any(file.endswith(ext) for ext in extensions):
                yield os.path.join(root, file)

def check():
    bib_keys = set()
    tex_files = list(get_files('my_paper', ['.tex']))
    bib_files = list(get_files('my_paper', ['.bib']))
    
    for bib in bib_files:
        with open(bib, 'r', errors='ignore') as f:
            content = f.read()
            bib_keys.update(re.findall(r'@\w+\s*\{\s*([^,\s]+)', content))
    
    defined_labels = set()
    for tex in tex_files:
        with open(tex, 'r', errors='ignore') as f:
            for line in f:
                line = line.split('%')[0]
                defined_labels.update(re.findall(r'\\label\{([^}]+)\}', line))

    missing_bib = []
    broken_refs = []
    for tex in tex_files:
        with open(tex, 'r', errors='ignore') as f:
            for line_num, line in enumerate(f, 1):
                line = line.split('%')[0]
                # Cites
                cites = re.findall(r'\\(?:cite|citep|citet|autocite|citealp|citealt)\{([^}]+)\}', line)
                for group in cites:
                    for key in group.split(','):
                        key = key.strip()
                        if key and not key.startswith('#') and key not in bib_keys:
                            missing_bib.append((tex, line_num, key))
                # Refs
                refs = re.findall(r'\\(?:ref|autoref)\{([^}]+)\}', line)
                for group in refs:
                    for r in group.split(','):
                        r = r.strip()
                        if r and not r.startswith('#') and r not in defined_labels:
                            broken_refs.append((tex, line_num, r))

    print('--- MISSING BIB KEYS ---')
    for f, l, k in sorted(set(missing_bib)):
        print(f'{f}:{l}: Missing key {k}')
    
    print('\n--- BROKEN INTERNAL REFS ---')
    for f, l, r in sorted(set(broken_refs)):
        print(f'{f}:{l}: Missing label {r}')

if __name__ == "__main__":
    check()