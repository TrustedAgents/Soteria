import re
import os

def get_files(root_dir):
    tex_files = []
    bib_files = []
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.tex'):
                tex_files.append(os.path.join(root, file))
            elif file.endswith('.bib'):
                bib_files.append(os.path.join(root, file))
    return tex_files, bib_files

def extract_bib_keys(bib_files):
    keys = set()
    for bib_file in bib_files:
        with open(bib_file, 'r', encoding='utf-8') as f:
            content = f.read()
            # Simple regex for bib keys: @type{key,
            keys.update(re.findall(r'@\w+\s*{\s*([^,]+),', content))
    return keys

def extract_labels(tex_files):
    labels = set()
    for tex_file in tex_files:
        with open(tex_file, 'r', encoding='utf-8') as f:
            content = f.read()
            # \label{key}
            labels.update(re.findall(r'\\label\{([^}]+)\}', content))
    return labels

def check_tex_files(tex_files, bib_keys, labels):
    issues = []
    # Regex for \cite{key1, key2}, \ref{key}, \autoref{key}
    cite_pattern = re.compile(r'\\(?:cite|citep|citet|citealp|citeauthor|citeyear|citeyearpar)\{([^}]+)\}')
    ref_pattern = re.compile(r'\\(?:ref|autoref|eqref|nameref)\{([^}]+)\}')

    for tex_file in tex_files:
        with open(tex_file, 'r', encoding='utf-8') as f:
            content = f.read()
            
            # Check citations
            for match in cite_pattern.finditer(content):
                keys = [k.strip() for k in match.group(1).split(',')]
                for key in keys:
                    if key not in bib_keys:
                        issues.append(f"Broken citation in {tex_file}: {key}")
            
            # Check references
            for match in ref_pattern.finditer(content):
                key = match.group(1).strip()
                if key not in labels:
                    issues.append(f"Broken reference in {tex_file}: {key}")
                    
    return issues

if __name__ == "__main__":
    root = 'my_paper'
    tex_files, bib_files = get_files(root)
    bib_keys = extract_bib_keys(bib_files)
    labels = extract_labels(tex_files)
    
    print(f"Found {len(bib_keys)} bib keys and {len(labels)} labels.")
    
    issues = check_tex_files(tex_files, bib_keys, labels)
    if not issues:
        print("No issues found!")
    else:
        for issue in issues:
            print(issue)
