import requests
import json

repo_ids = [1, 1000, 1000000, 1000000000]
results = {}

for rid in repo_ids:
    url = f"https://api.github.com/repositories/{rid}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        results[str(rid)] = {
            "repo_name": data.get("name"),
            "owner": data.get("owner", {}).get("login"),
            "star_count": data.get("stargazers_count"),
            "fork_count": data.get("forks_count"),
            "creation_time": data.get("created_at"),
            "description": data.get("description"),
            "language": data.get("language"),
            "repo_url": data.get("html_url")
        }

with open('github_info.json', 'w') as f:
    json.dump(results, f, indent=4)
