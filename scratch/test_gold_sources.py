import urllib.request
import json

datasets = [
    "https://huggingface.co/api/datasets/nvidia/OpenCodeReasoning-2",
    "https://huggingface.co/api/datasets/glaiveai/glaive-function-calling-v2",
    "https://huggingface.co/api/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K",
]

for url in datasets:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode())
            print(f"[OK] {url.split('/')[-1]}: {len(data.get('siblings', []))} files")
    except Exception as e:
        print(f"[FAIL] {url.split('/')[-1]}: {e}")
