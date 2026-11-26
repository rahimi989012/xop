import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def fetch_magicoder(target_count=10000):
    print(f"Fetching {target_count} samples from Magicoder-OSS-Instruct-75K...")
    url = "https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K/resolve/main/data-oss_instruct-decontaminated.jsonl"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    samples = []
    t0 = time.time()
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            line_str = line.decode("utf-8").strip()
            if not line_str:
                continue
            try:
                row = json.loads(line_str)
                problem = (row.get("problem") or "").strip()
                solution = (row.get("solution") or "").strip()
                if problem and solution:
                    samples.append({
                        "messages": [
                            {"role": "user", "content": problem},
                            {"role": "assistant", "content": solution},
                        ]
                    })
                    if len(samples) >= target_count:
                        break
            except Exception:
                continue
    print(f"Loaded {len(samples)} Magicoder samples in {time.time() - t0:.2f}s")
    return samples


def fetch_glaive(target_count=6000):
    print(f"Fetching {target_count} samples from Glaive-Function-Calling-v2...")
    url = "https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2/resolve/main/glaive-function-calling-v2.json"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    samples = []
    t0 = time.time()
    cur = []
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            line_str = line.decode("utf-8", errors="replace")
            s = line_str.rstrip("\r\n")
            if s == "    {":
                cur = ["{"]
            elif cur:
                if s in ("    },", "    }"):
                    cur.append("}")
                    try:
                        obj = json.loads("\n".join(cur))
                        system = obj.get("system", "")
                        chat = obj.get("chat", "")
                        if chat:
                            turns = []
                            parts = re.split(r"\n\s*(USER|ASSISTANT|FUNCTION RESPONSE):\s*", chat)
                            if len(parts) > 1:
                                if system:
                                    turns.append({"role": "system", "content": system})
                                i = 1
                                while i < len(parts):
                                    role_label = parts[i].strip()
                                    content = parts[i + 1].strip() if i + 1 < len(parts) else ""
                                    r = "user" if role_label in ("USER", "FUNCTION RESPONSE") else "assistant"
                                    turns.append({"role": r, "content": content})
                                    i += 2
                                if len(turns) >= 2:
                                    samples.append({"messages": turns})
                                    if len(samples) >= target_count:
                                        break
                    except Exception:
                        pass
                    cur = []
                else:
                    cur.append(line_str)

    print(f"Loaded {len(samples)} Glaive samples in {time.time() - t0:.2f}s")
    return samples


def generate_agent_synthetic(target_count=4000):
    print(f"Generating {target_count} synthetic agent reasoning trajectories with <think> tokens...")
    from gptmodel.data_sources import synthetic_tool_conversations

    base_convs = synthetic_tool_conversations(n=target_count)
    augmented = []
    thoughts = [
        "First inspect the workspace or file to understand existing behavior.",
        "Check parameters, return values, or syntax to locate the defect.",
        "The logic needs to handle edge cases, error conditions, and boundary values.",
        "Plan tool invocations carefully to make minimal, verifiable changes.",
        "Execute the system command or test suite to verify the solution.",
        "Use AST refactoring and symbol index to navigate and update dependencies safely.",
        "Inspect system environment and process status before running external operations.",
        "Review language server diagnostics and error logs to confirm clean resolution.",
    ]

    for i, c in enumerate(base_convs):
        msgs = list(c["messages"])
        new_msgs = []
        for m in msgs:
            if m["role"] == "assistant":
                th = thoughts[i % len(thoughts)]
                content = f"<think>\n{th}\n</think>\n" + m["content"]
                new_msgs.append({"role": "assistant", "content": content})
            else:
                new_msgs.append(m)
        augmented.append({"messages": new_msgs})

    print(f"Generated {len(augmented)} synthetic agent trajectories.")
    return augmented


def load_base_data(out_dir="data"):
    out_path = Path(out_dir)
    train_file = out_path / "train_20k.jsonl"
    val_file = out_path / "val_20k.jsonl"
    magicoder = []
    glaive = []
    if train_file.exists() and val_file.exists():
        for p in (train_file, val_file):
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    msgs = row.get("messages", [])
                    content = json.dumps(msgs)
                    if "<think>" in content:
                        continue
                    if "FUNCTION RESPONSE" in content or any("function" in m.get("content", "").lower() for m in msgs if m.get("role") == "system"):
                        glaive.append(row)
                    else:
                        magicoder.append(row)
    if len(magicoder) < 10000:
        magicoder = fetch_magicoder(10000)
    if len(glaive) < 6000:
        glaive = fetch_glaive(6000)
    return magicoder[:10000], glaive[:6000]


def build_dataset_25k(out_dir="data"):
    out_path = Path(out_dir)
    out_path.mkdir(exist_ok=True)

    magicoder, glaive = load_base_data(out_dir)
    synthetic = generate_agent_synthetic(9000)

    all_data = magicoder + glaive + synthetic
    random.seed(42)
    random.shuffle(all_data)

    print(f"Total dataset size: {len(all_data)} samples.")
    train_split = all_data[:23500]
    val_split = all_data[23500:]

    train_file = out_path / "train_25k.jsonl"
    val_file = out_path / "val_25k.jsonl"
    corpus_file = out_path / "corpus_25k.txt"

    with open(train_file, "w", encoding="utf-8") as f:
        for item in train_split:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(val_file, "w", encoding="utf-8") as f:
        for item in val_split:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(corpus_file, "w", encoding="utf-8") as f:
        for item in train_split[:3000]:
            for m in item["messages"]:
                f.write(m.get("content", "") + "\n")

    print(f"Saved: {train_file} ({len(train_split)} rows)")
    print(f"Saved: {val_file} ({len(val_split)} rows)")
    print(f"Saved: {corpus_file}")


def build_dataset(out_dir="data"):
    out_path = Path(out_dir)
    out_path.mkdir(exist_ok=True)

    magicoder = fetch_magicoder(10000)
    glaive = fetch_glaive(6000)
    synthetic = generate_agent_synthetic(4000)

    all_data = magicoder + glaive + synthetic
    random.seed(42)
    random.shuffle(all_data)

    print(f"Total dataset size: {len(all_data)} samples.")
    train_split = all_data[:19000]
    val_split = all_data[19000:]

    train_file = out_path / "train_20k.jsonl"
    val_file = out_path / "val_20k.jsonl"
    corpus_file = out_path / "corpus_20k.txt"

    with open(train_file, "w", encoding="utf-8") as f:
        for item in train_split:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(val_file, "w", encoding="utf-8") as f:
        for item in val_split:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(corpus_file, "w", encoding="utf-8") as f:
        for item in train_split[:3000]:
            for m in item["messages"]:
                f.write(m.get("content", "") + "\n")

    print(f"Saved: {train_file} ({len(train_split)} rows)")
    print(f"Saved: {val_file} ({len(val_split)} rows)")
    print(f"Saved: {corpus_file}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "20k":
        build_dataset()
    else:
        build_dataset_25k()
