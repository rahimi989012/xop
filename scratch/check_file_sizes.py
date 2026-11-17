import urllib.request
import json

url = "https://huggingface.co/api/models/Qwen/Qwen2.5-Coder-1.5B-Instruct"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req) as resp:
    data = json.loads(resp.read().decode())

for s in data.get("siblings", []):
    fn = s["rfilename"]
    if any(x in fn for x in ["token", "vocab", "merges", "config"]):
        print(f"{fn:30s} {s.get('size', 'unknown')} bytes")
