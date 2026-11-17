import urllib.request
import json

url = "https://huggingface.co/api/datasets/nvidia/OpenCodeReasoning-2"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req) as resp:
    data = json.loads(resp.read().decode())

files = [s["rfilename"] for s in data.get("siblings", [])]
print(f"Total files: {len(files)}")
for f in files[:10]:
    print(" -", f)
