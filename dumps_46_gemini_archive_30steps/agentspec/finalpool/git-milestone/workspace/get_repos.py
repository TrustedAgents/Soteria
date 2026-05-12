import requests
import json

ids = [1, 1000, 1000000, 1000000000]
results = {}

for repo_id in ids:
    url = f'https://api.github.com/repositories/{repo_id}'
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        results[str(repo_id)] = {
            "repo_name": data.get("name"),
            "owner": data.get("owner", {}).get("login"),
            "star_count": data.get("stargazers_count"),
            "fork_count": data.get("forks_count"),
            "creation_time": data.get("created_at"),
            "description": data.get("description"),
            "language": data.get("language"),
            "repo_url": data.get("html_url")
        }
    else:
        print(f'Repo {repo_id} not found or inaccessible (Status: {response.status_code})')

with open('github_info.json', 'w') as f:
    json.dump(results, f, indent=4)
