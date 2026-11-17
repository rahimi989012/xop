import os
import sys
import time
import urllib.request

REPO_URL = "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/resolve/main"
TARGET_DIR = os.path.join("checkpoints", "qwen2.5_coder_1.5b")

FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors"
]

os.makedirs(TARGET_DIR, exist_ok=True)

def download_file(filename):
    url = f"{REPO_URL}/{filename}"
    target_path = os.path.join(TARGET_DIR, filename)

    if os.path.exists(target_path):
        remote_size = None
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                cl = r.headers.get("Content-Length")
                if cl:
                    remote_size = int(cl)
        except Exception:
            pass
        local_size = os.path.getsize(target_path)
        if remote_size is not None and local_size == remote_size:
            print(f"[SKIP] {filename} already complete ({local_size} bytes)")
            return True

    print(f"[DOWNLOADING] {filename} from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    
    max_retries = 5
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(target_path + ".tmp", "wb") as f:
                total_bytes = int(resp.headers.get("Content-Length", 0))
                downloaded = 0
                last_time = time.time()
                last_downloaded = 0
                chunk_size = 1024 * 1024

                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)

                    now = time.time()
                    if now - last_time >= 3.0:
                        speed_mb = (downloaded - last_downloaded) / (now - last_time) / (1024 * 1024)
                        pct = (downloaded / total_bytes * 100) if total_bytes > 0 else 0
                        print(f"  {downloaded / (1024*1024):.1f} MB / {total_bytes / (1024*1024):.1f} MB ({pct:.1f}%) @ {speed_mb:.2f} MB/s")
                        last_time = now
                        last_downloaded = downloaded

            if os.path.exists(target_path):
                os.remove(target_path)
            os.rename(target_path + ".tmp", target_path)
            print(f"[DONE] {filename} ({os.path.getsize(target_path)} bytes)")
            return True
        except Exception as e:
            print(f"[RETRY {attempt + 1}/{max_retries}] error: {e}")
            time.sleep(2)

    return False

for fn in FILES:
    ok = download_file(fn)
    if not ok:
        sys.exit(1)

print("All donor files acquired successfully.")
