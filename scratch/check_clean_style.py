import tokenize
import io

files_to_check = [
    "gptpkg/gptmodel/model.py",
    "gptpkg/gptmodel/transplant.py",
    "gptpkg/gptmodel/tokenizer.py",
    "build_gold_25k.py",
    "train_qwen_gold_25k.py",
    "test_gold_capabilities.py"
]

all_clean = True
for fpath in files_to_check:
    with open(fpath, "r", encoding="utf-8") as f:
        src = f.read()
    tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
    comments = [t for t in tokens if t.type == tokenize.COMMENT]
    if comments:
        print(f"[FAIL] {fpath} contains {len(comments)} comments:")
        for c in comments[:5]:
            print(f"  Line {c.start[0]}: {c.string}")
        all_clean = False
    else:
        print(f"[PASS] {fpath}: 0 comments")

if all_clean:
    print("ALL FILES 100% CLEAN PER AGENTS.MD!")
