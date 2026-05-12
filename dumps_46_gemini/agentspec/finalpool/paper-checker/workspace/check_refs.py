import re
import os

def get_files(directory, extensions):
    found_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.endswith(ext) for ext in extensions):
                found_files.append(os.path.join(root, file))
    return found_files

project_dir = 'my_paper'
tex_files = get_files(project_dir, ['.tex'])
bib_files = get_files(project_dir, ['.bib'])

labels = set()
bib_keys = set()

# Extract bibliography keys
for bib in bib_files:
    with open(bib, 'r') as f:
        content = f.read()
        # Simple regex for bib keys
        bib_keys.update(re.findall(r'@\w+\{([^,]+),', content))

# Extract labels and track references
references = []
citations = []

for tex in tex_files:
    with open(tex, 'r') as f:
        content = f.read()
        # Labels
        labels.update(re.findall(r'\\label\{([^}]+)\}', content))
        # Refs
        for match in re.finditer(r'\\(?:ref|autoref)\{([^}]+)\}', content):
            references.append((tex, match.group(1)))
        # Cites
        for match in re.finditer(r'\\cite\{([^}]+)\}', content):
            # Handle multiple keys in one cite command
            keys = [k.strip() for k in match.group(1).split(',')]
            for key in keys:
                citations.append((tex, key))

print("--- MISSING LABELS ---")
for file, ref in references:
    if ref not in labels:
        print(f"{file}: Label '{ref}' not found.")

print("\n--- MISSING CITATIONS ---")
for file, cite in citations:
    if cite not in bib_keys:
        print(f"{file}: Citation '{cite}' not found in .bib.")
