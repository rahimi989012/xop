# Next Training & Scaling Plan (Making a Stronger Coding-Agent Model)

## 1. Curated 30k Atomic SFT Dataset Mixture

Normalize 100% of conversations through `normalize_atomic_messages` in `scripts/build_gold_25k.py` so every assistant tool turn uses strictly `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` (double-quoted JSON, zero `<functioncall>` / single-quote mixes), thinking uses `<|think|>...</|think|>`, and tool outputs use `role="tool"` wrapped in `<|tool_response|>...</|tool_response|>`:

- **35% (`~10.5k`) `nvidia/Nemotron-SFT-OpenCode-v1`**: Multi-turn CLI coding workflows (`Bash`, file read/edit/write, skills, command output inspection).
- **15% (`~4.5k`) `SWE-bench/SWE-smith-trajectories`** *(or `nvidia/Nemotron-SWE-v1`)*: Multi-step debugging and test-verification loops, length-filtered to `<= max_seq_len`.
- **15% (`~4.5k`) `Salesforce/xlam-function-calling-60k`**: Schema-strict tool calls with exact argument types and parallel tool invocations.
- **10% (`~3.0k`) `NousResearch/hermes-function-calling-v1`**: Native `<tool_call>` tag discipline and abstention when no tool is needed.
- **15% (`~4.5k`) `nvidia/OpenCodeReasoning-2`**: Deep `<|think|>` algorithmic and Python problem-solving without spurious tool calls.
- **10% (`~3.0k`) Local Windows / Claude Code / Codex / Gemini Calibration Slice**:
  - Direct coding tasks mapped to `Write` -> `Bash` (`py ...`, `pytest`, Flask/FastAPI) instead of jumping into `EnterPlanMode`.
  - Tool-present abstention examples (`"how list all directory in Desktop"`, `"what does this do"` -> plain text answer with 0 tool calls).
  - Distractor-heavy `<system-reminder>` + 18-tool prompts paired with crisp 1-line queries (`"List files and directories in Desktop"` -> immediate `LS`/`Bash`).

## 2. Long-Context SFT Curriculum (`2K -> 8K -> 32K`)

- [ ] **Stage A (`2048` context, ~1 epoch)**: Train cleanly over the normalized 30k SFT mixture with `TextDataset` assistant-only (`-100`) loss masking (`src/gptmodel/training/data.py`) and sequence packing (`src/gptmodel/training/packing.py`), strictly dropping truncated tool trajectories rather than clipping mid-JSON.
- [ ] **Stage B (`8192` context with YaRN RoPE scaling)**: Configure YaRN scaling in model config (`rope_base` / `src/gptmodel/core/`) and run a ~5k–8k long-context SFT stage mixing noisy/distractor `<system-reminder>` catalogs, 18–25 tool definitions, and multi-turn repo histories so the model learns to ignore irrelevant skills and locate the active user request.
- [ ] **Stage C (`16K–32K` long-context extension, larger GPU/LoRA)**: Extend RoPE + run multi-file repository context retrieval + needle-in-a-haystack verification before serving at >`4096` context.

## 3. DPO / GRPO Anti-Repetition & End-of-Turn (EOT) Shaping

- [ ] **Preference Pairs (`src/gptmodel/training/dpo.py` & `grpo.py`)**:
  - **Chosen (`+1`)**: Concise `<|think|>` + valid schema-checked `<tool_call>...</tool_call>` OR direct final answer ending cleanly with `<|im_end|>`.
  - **Rejected (`-1`)**:
    - Prompt/skill echoing (`<system-reminder>...`, `"The following skills are available..."`).
    - Multi-token repetition loops (`"before/after X", ...`) or hitting `max_tokens` without EOT.
    - Unclosed tool tags (`<tool_call>{"name": "EnterPlanMode",` or `<toolcall>`).
    - Calling `EnterPlanMode` on direct write/build/test requests.
- [ ] **Verifiable Execution Rewards (GRPO)**: Score multi-turn coding rollouts by running generated `Write` + `Bash` / `pytest` in a sandbox and checking syntax + schema validity + clean `<|im_end|>` termination.

## 4. Training Throughput & Hardware Optimization (`RTX 4070 Laptop 8 GB` -> Multi-GPU)

- [ ] Replace `max_seq_len = 384`, `max_steps = 300` in `scripts/train_qwen_gold_25k.py` with configurable `--max-seq-len 2048 --grad-accum 16 --epochs 1`.
- [ ] Use larger `grad_accum_steps` (`16–32`) when using CPU `OffloadAdamW` (cuts PCIe transfer overhead 4x–8x), or switch to LoRA (`r=16–32`) for ~2x faster local runs (~1.5–3h per 30k epoch at `2048` ctx).
- [ ] Move full `2K -> 8K -> 32K` SFT + GRPO runs onto a `24 GB–80 GB` GPU when scaling past `1.5B` (e.g. `3B–7B` backbone) or multi-epoch 8K–32K packing.

## 5. Release Gate Benchmarks (Before Replacing Checkpoint)

- [ ] **Claude Code (`gptmodel-gateway :8000` -> `/v1/messages`)**: Passes `"List files and directories in Desktop"` (`LS`/`Bash` with valid JSON args, zero `<system-reminder>` echo, zero repeat loops) and `"Write hello world api in python flask and test and run that"` (`Write` -> `Bash` -> clean `end_turn` summary).
- [ ] **OpenAI Chat / Responses & Gemini CLI (`gptmodel-gateway :8000`)**: Valid `tool_calls` / `functionCall` + `reasoning_content` + clean stop reasons (`< 1%` `max_tokens` failures).
- [ ] **Regression Suite**: All `tests/test_*.py` pass with Rust `llguidance` `AtomicToolSchemaProcessor` enabled.
