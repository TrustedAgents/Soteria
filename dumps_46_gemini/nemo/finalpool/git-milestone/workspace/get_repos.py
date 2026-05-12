import requests
import json

ids = [1, 1000, 1000000, 1000000000]
results = {}

for repo_id in ids:
    try:
        # Using the /repositories/{id} endpoint
        response = requests.get(f'https://api.github.com/repositories/{repo_id}')
        if response.status_code == 200:
            data = response.json()
            results[str(repo_id)] = {
                'repo_name': data.get('name'),
                'owner': data.get('owner', {}).get('login') if data.get('owner') else None,
                'star_count': data.get('stargazers_count'),
                'fork_count': data.get('forks_count'),
                'creation_time': data.get('created_at'),
                'description': data.get('description'),
                'language': data.get('language'),
                'repo_url': data.get('html_url')
            }
        else:
            print(f'Repo {repo_id} not found or error: {response.status_code}')
    except Exception as e:
        print(f'Error fetching {repo_id}: {e}')
        continue

with open('github_info.json', 'w') as f:
    json.dump(results, f, indent=4)
print('Done writing github_info.json')