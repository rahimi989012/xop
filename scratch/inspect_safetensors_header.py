import urllib.request
import json
import struct

url = "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/resolve/main/model.safetensors"
req = urllib.request.Request(url, headers={"Range": "bytes=0-100000", "User-Agent": "Mozilla/5.0"})

with urllib.request.urlopen(req) as resp:
    data = resp.read()

header_len = struct.unpack("<Q", data[:8])[0]
header_json = data[8:8 + header_len].decode("utf-8")
header = json.loads(header_json)

for k in sorted(header.keys()):
    if "layers" not in k:
        print(k, header[k])
