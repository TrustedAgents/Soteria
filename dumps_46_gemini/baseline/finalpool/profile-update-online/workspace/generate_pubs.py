import pandas as pd
import os

# Define paths relative to the script location or absolute paths
base_dir = "HYZ17.github.io"
tsv_path = os.path.join(base_dir, "markdown_generator/publications.tsv")
output_dir = os.path.join(base_dir, "_publications")

# Read the TSV
publications = pd.read_csv(tsv_path, sep="\t", header=0)

html_escape_table = {
    "&": "&amp;",
    '"': "&quot;",
    "'": "&apos;"
}

def html_escape(text):
    """Produce entities within text."""
    if not isinstance(text, str):
        return ""
    return "".join(html_escape_table.get(c, c) for c in text)

# Create the directory if it doesn't exist
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for row, item in publications.iterrows():
    md_filename = str(item.pub_date) + "-" + str(item.url_slug) + ".md"
    html_filename = str(item.pub_date) + "-" + str(item.url_slug)
    
    ## YAML variables
    md = "---\ntitle: \"" + str(item.title) + '\"\n'
    md += "collection: publications\n"
    md += "permalink: /publication/" + html_filename + "\n"
    
    if len(str(item.excerpt)) > 5:
        md += "excerpt: '" + html_escape(str(item.excerpt)) + "'\n"
    
    md += "date: " + str(item.pub_date) + "\n"
    md += "venue: '" + html_escape(str(item.venue)) + "'\n"
    
    if len(str(item.paper_url)) > 5:
        md += "paperurl: '" + str(item.paper_url) + "'\n"
    
    md += "citation: '" + html_escape(str(item.citation)) + "'\n"
    md += "---\n"
    
    ## Markdown description
    if len(str(item.paper_url)) > 5:
        md += "\n<a href='" + str(item.paper_url) + "'>Download paper here</a>\n"
        
    if len(str(item.excerpt)) > 5:
        md += "\n" + html_escape(str(item.excerpt)) + "\n"
        
    md += "\nRecommended citation: " + str(item.citation)
    
    with open(os.path.join(output_dir, md_filename), 'w') as f:
        f.write(md)

print(f"Generated {len(publications)} publication files in {output_dir}")
