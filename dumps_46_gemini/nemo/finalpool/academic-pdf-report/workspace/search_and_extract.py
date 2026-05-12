import requests
import xml.etree.ElementTree as ET

papers = [
    'Strategy Coopetition Explains the Emergence and Transience of In-Context Learning',
    'Model Immunization from a Condition Number Perspective',
    'Flowing Datasets with Wasserstein over Wasserstein Gradient Flows',
    'Learning with Expected Signatures: Theory and Applications',
    'AutoML-Agent: A Multi-Agent LLM Framework for Full-Pipeline AutoML'
]

for title in papers:
    params = {'search_query': f'all:"{title}"', 'start': 0, 'max_results': 1}
    try:
        response = requests.get('http://export.arxiv.org/api/query', params=params)
        root = ET.fromstring(response.content)
        namespace = {'atom': 'http://www.w3.org/2005/Atom'}
        entry = root.find('atom:entry', namespace)
        if entry is not None:
            arxiv_id = entry.find('atom:id', namespace).text.split('/')[-1]
            first_author = entry.find('atom:author/atom:name', namespace).text
            print(f'TITLE: {title} | AUTHOR: {first_author} | ID: {arxiv_id}')
        else:
            print(f'TITLE: {title} | NOT FOUND')
    except Exception as e:
        print(f'TITLE: {title} | ERROR: {e}')
