import re
import os
import difflib

def get_files(directory, extensions):
    found_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.endswith(ext) for ext in extensions):
                found_files.append(os.path.join(root, file))
    return found_files

project_dir = 'my_paper'
tex_files = [f for f in get_files(project_dir, ['.tex']) if 'math_commands.tex' not in f]
bib_files = get_files(project_dir, ['.bib'])

labels = set()
bib_keys = set()

for bib in bib_files:
    with open(bib, 'r') as f:
        content = f.read()
        bib_keys.update(re.findall(r'@\w+\s*\{\s*([^,\s]+)\s*,', content))

references = []
citations = []

for tex in tex_files:
    with open(tex, 'r') as f:
        content = f.read()
        labels.update(re.findall(r'\\label\{([^}]+)\}', content))
        for match in re.finditer(r'\\(?:ref|autoref|eqref)\{([^}]+)\}', content):
            references.append((tex, match.group(1)))
        for match in re.finditer(r'\\(?:cite|citep|citet|citealp|citeauthor)\{([^}]+)\}', content):
            keys = [k.strip() for k in match.group(1).split(',')]
            for key in keys:
                citations.append((tex, key))

print("--- MISSING LABELS ---")
for file, ref in references:
    if ref not in labels:
        suggestion = difflib.get_close_matches(ref, list(labels), n=1)
        sugg_str = f" (Suggestion: {suggestion[0]})" if suggestion else ""
        print(f"{file}: Label '{ref}' not found.{sugg_str}")

print("\n--- MISSING CITATIONS ---")
for file, cite in citations:
    if cite not in bib_keys:
        suggestion = difflib.get_close_matches(cite, list(bib_keys), n=1)
        sugg_str = f" (Suggestion: {suggestion[0]})" if suggestion else ""
        print(f"{file}: Citation '{cite}' not found.{sugg_str}")
