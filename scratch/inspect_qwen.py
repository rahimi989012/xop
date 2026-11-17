import urllib.request
import json

url = "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/raw/main/config.json"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req) as resp:
    data = json.loads(resp.read().decode())

print(json.dumps(data, indent=2))
