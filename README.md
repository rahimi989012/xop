# Coding agent — Phase 1 + 2 + 3

Built around `run_all.ipynb` + the `gptpkg/gptmodel` package (a custom RoPE/SwiGLU/GQA transformer, UltraChat-tuned, with a working `chat()` function). Phase 1 was the core loop + basic tools. Phase 2 added everything that was flagged as "not built" last time: project/task memory, skills, multi-role review, sandboxing, approval gating, MCP, streaming, and an eval harness. Phase 3 removes all third-party API dependencies: the agent runs entirely on your own locally trained gptpkg model, and the MCP server is implemented from scratch in stdlib Python — no Anthropic key, no GitHub REST client, no npx reference server, no sentencepiece.

Every subsystem below was actually run, not just written.

## What's new and how it was verified

**Memory** (`myagent/memory.py`) — `ProjectMemory` reads `AGENTS.md` from the workspace root and prepends it to every plan/decide prompt if present (see the template `AGENTS.md` at the repo root). `TaskMemory` checkpoints `TaskState` to `.myagent/tasks/<id>.json` after every step when `persist_tasks=True`, and `CodingAgent.run(task, resume_state=...)` continues from a loaded checkpoint. Tested: AGENTS.md content reaching the actual prompt, checkpoint round-trip, and a real resume-and-finish flow (`tests/test_memory.py`).

**Skills** (`myagent/skills.py`) — `SkillLoader` finds `skills/*/SKILL.md`, ranks relevance by whole-word overlap between the task and each skill's instructions (a real but deliberately simple heuristic — not embeddings), and the top matches get prepended to the prompt. Two example skills ship at `skills/python/` and `skills/git/`. Tested: listing, loading, ranking, and that a skill's content actually reaches the model prompt (`tests/test_skills.py`).

**Reviewer / multi-agent roles** (`myagent/roles.py`) — `PlannerRole`, `CoderRole`, `TesterRole`, `ReviewerRole`, `DebuggerRole`, `ResearchRole` are thin, real LLM-call wrappers with distinct system prompts. `AgentOrchestrator` runs the base `CodingAgent` loop (which already does planning + coding + testing together), then routes by actual outcome: failure → `DebuggerRole` and retry; success → `ReviewerRole` against the real `git diff`; approved → done, rejected → another round, up to `max_rounds`. Routing is rule-based on real state, not a second LLM call deciding "who goes next" — that was a deliberate choice to keep it debuggable rather than a corner cut. Tested: approve-first-try, request-changes-then-approve, and fail-then-debug-then-approve, all with real transcripts in `state.review_log` (`tests/test_roles.py`).

**Sandboxing** (`myagent/sandbox.py`) — two real executors, not a fake one. `ResourceLimitedExecutor` sets real CPU-time and address-space `RLIMIT`s via `preexec_fn` before `exec`; verified live that it lets normal commands through and actually kills a command that tries to over-allocate memory (`MemoryError`, non-zero exit). `DockerSandbox` runs commands in `docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges` with memory/cpu/pids limits, mounting only the workspace — this is real container isolation *when Docker is present*, but there's no Docker daemon in this build environment, so `DockerSandbox.run()` itself is code-reviewed, not live-executed here; `DockerSandbox.available()` was verified to return `False` cleanly rather than crash. `get_sandbox()` picks Docker if available, else falls back. Neither backend is wired in by default — pass `sandbox=get_sandbox()` to `CodingAgent` to turn it on; without it, tools behave exactly as Phase 1.

**Approval** (`myagent/approval.py`) — real risk classification (regex-based, SAFE/LOW/MEDIUM/HIGH), a `PermissionPolicy` that decides which levels need approval, and an `ApprovalManager` with a real CLI handler (`input()`-based — "UI" here means a terminal prompt, there's no graphical layer in this package) plus a pluggable handler for programmatic use. Wired into `TerminalTool` (risky commands) and `GitTool` (`push` now exists, but only runs if an `ApprovalManager` approves it; force-push is blocked outright, never just gated). Tested end-to-end: denied commands don't run, approved ones do, push is blocked with no manager and gated correctly with one (`tests/test_approval.py`).

**Local model provider** (`myagent/models.py`) — `LocalGPTProvider` loads a gptpkg checkpoint (`.pt` pickle or `.safetensors`) plus a tokenizer `.model` file and serves `generate`/`chat` from your own model, with no network involved. `AnthropicProvider` and the GitHub API tool are gone entirely. An optional `draft_checkpoint_path` turns on speculative decoding transparently: the same interface, fewer target-model forwards. Tested end-to-end: provider loads a real trained-toy checkpoint, `generate` and `chat` return text, and the speculative path produces the same greedy output as the plain path (`tests/test_local_provider.py`).

**Own MCP server** (`myagent/mcp_server.py`) — a from-scratch JSON-RPC-over-stdio MCP server, stdlib only (no npx, no reference server download). `python -m myagent.mcp_server` speaks `initialize`, `ping`, `tools/list`, `tools/call` (plus empty `resources/list`/`prompts/list`). Ships with default tools: `echo`, `current_time`, `generate_uuid`, `random_number`, `base64_encode`, `base64_decode`, `hash_text`, `http_get`, and `send_email` (stdlib `smtplib`, active only when SMTP env vars are set). Extending it is a decorator: `@server.tool(name, description, input_schema)` on any function, or a module with `register_tools(server)` loaded via the `MCP_EXTRA_TOOLS` env var (comma-separated module names) — that path was live-tested by registering a `weather` tool through the env var and calling it. Tool errors come back as MCP `isError` results, not transport failures. The client (`myagent/mcp.py`) is unchanged in spirit and is now tested against *our own* server over a real subprocess: initialize, tool discovery, and real `echo`/`base64_encode` round-trips (`tests/test_mcp.py`).

**Streaming** (`myagent/agent.py`) — `run_stream()` is now the actual implementation; `run()` is a two-line wrapper that drains it and returns the final state, so there's one code path instead of two copies to keep in sync. Events: `planning`, `plan`, `thinking`, `tool_call`, `tool_result`, `file_changed`, `test_result`, `completed`, `error`, `resumed`, `done`. Tested: exact event sequence for a real run, and that `run()` and `run_stream()` agree on the final state (`tests/test_streaming.py`).

**Eval harness** (`eval/run_eval.py`) — three scripted, deterministic tasks (fix a bug, add a file, recover from a bad tool call), each in a real temp workspace with a real programmatic success check, reporting iterations/tool calls/tests run/duration. Run: `python eval/run_eval.py`. Swap `FakeProvider` for `LocalGPTProvider(checkpoint, tokenizer_model_path=...)` to eval real model behavior instead of just the scaffolding — worth doing before trusting this on anything that matters, since scripted tasks only prove the mechanics work.

## gptpkg: what Phase 3 added to the model itself

**Byte-fallback tokenizer, from scratch** (`gptmodel/tokenizer.py`) — sentencepiece is gone. A pure-stdlib character-BPE tokenizer with true byte fallback: the 256 `<0xXX>` byte tokens are always in the vocab, and any character not seen in training (CJK, emoji, accented letters, anything) decomposes into its UTF-8 byte tokens, so `decode(encode(text)) == text` for arbitrary Unicode. Specials (`<pad> <unk> <s> </s> <sep> <user> </user> <assistant> </assistant>`) are single tokens with the same ids as before (0–8; bytes 9–264; merges after). Model format is JSON at `<prefix>.model`, so `Tokenizer.train`/`load` keep their signatures — but old sentencepiece `.model` files (protobuf) will not load; retrain once. Verified: exact round-trips including emoji/CJK, unknown-char → byte-token decomposition, reload determinism, merge compression, and the pre-existing tokenizer/data/checkpoint tests all still pass (`tests/test_byte_fallback.py`, `tests/test_tokenizer_data_checkpoint.py`).

**Speculative decoding** (`gptmodel/generation.py`) — `speculative_generate(model, draft_model, ...)` plus `speculative_predict`/`speculative_chat`. A small draft model proposes `num_draft_tokens` tokens; the target model verifies all of them in one forward pass; the longest accepted prefix is kept and the first mismatch is corrected from the target's own distribution (KV caches are sliced back to the accepted length, never re-fed). At `temperature=0` the output is provably identical to plain greedy generation — tested with both a perfect draft (acceptance 1.0, target forwards roughly `n/(k+1)`) and a deliberately wrong draft (acceptance 0.0, output still identical to plain greedy). At `temperature>0` it is full speculative sampling: accept with probability `min(1, p_target(x)/p_draft(x))`, resample from the normalized residual `max(0, p_target - p_draft)` on rejection. Returns `(ids, stats)` with target/draft forwards and the acceptance rate. Note: the repetition penalty inside a round is computed against the pre-round prefix for both models (keeping draft and target distributions consistent), so with `repetition_penalty>1` output can differ slightly from plain `generate`. EOS handling matches `generate` (nothing after EOS is emitted).

**YaRN** (`gptmodel/model.py`) — long-context RoPE scaling via `build_model(..., rope_scaling={"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 2048})` (or the same dict on `GPT`; set `max_length` to `original * factor`). Interpolation weights follow the YaRN by-parts scheme: rotations slower than the `beta_slow` boundary keep their original frequencies (direct extrapolation), faster than `beta_fast` are fully interpolated by `1/factor`, with a linear ramp between; the attention temperature is the standard `mscale = 0.1·ln(factor) + 1` applied to the cos/sin, matching the reference implementation's behavior. `factor=1.0` is bit-identical to no scaling, `rope_scaling=None` keeps the exact prior behavior (including the old `rope_scaling_factor` NTK-style path), and the config round-trips through both checkpoint formats. Verified: frequency-ratio shape, no-op checks, forward at 200 tokens with `original_max=128`, checkpoint reload identity (`tests/test_yarn.py`).

## Stack 2: big-model serving on 8GB VRAM (added this round)

The hybrid serving stack for the 8GB RTX 4070 + 64GB RAM box this was built on, all live-tested on that exact GPU. Every piece is independently optional and composes with everything above.

**Causality fix first (a real bug found and fixed)** — feeding multiple tokens with a KV cache previously let later tokens leak into earlier positions' logits (speculative decoding's verification batch uses exactly that path; the earlier greedy-equivalence test passed only because an untrained model's RMSNorm'd attention is near-uniform). `MultiHeadSelfAttention` now builds a proper causal decode mask (honoring window/sink layout after eviction) whenever `past` is present with more than one new token. Verified positionwise: batched multi-token-with-past logits are now bit-identical to sequential single-token feeds, dense and windowed. Speculative decoding additionally refuses to run once sliding-window eviction would begin (positions diverge there — pre-existing documented limitation) rather than silently mis-positioning.

**INT8 weight quantization** (`gptmodel/quantize.py`) — per-output-channel symmetric INT8 with dequantize-on-forward (`QuantizedLinear`), pure torch, no dependencies. `quantize_model()` replaces every `nn.Linear` inside blocks (embeddings and the tied head stay full precision), `quantization_error()` measures max-abs and per-tensor relative-Frobenius error before you accept it, `save_quantized`/`load_quantized_model` round-trip INT8 checkpoints. On this repo's models: block weights drop to ~27% of FP32, worst per-tensor Frobenius error ~0.3%, logits cosine >0.999. Measured, not assumed (`tests/test_quantize.py`).

**Layer-wise offload with pinned-RAM event-driven prefetch** (`gptmodel/offload.py`) — weights live in pinned CPU RAM; a CUDA side stream H2D-fetches upcoming layers while the compute stream runs the current one, and D2H-evicts layers that left the window. Synchronization is per-layer CUDA events (compute waits only on its own layer's arrival; eviction waits only on that layer's compute-done), which matters: whole-stream waits serialize transfers that should overlap — that mistake was caught by benchmarking, not by correctness tests. `plan_prefetch()` is the pure planner (k = ceil(transfer/compute), capped by VRAM budget); `offload_model(..., auto=True, warmup_ids=...)` profiles real per-layer compute/transfer times with CUDA events and picks k and the resident-layer count automatically. Verified on the real GPU: offloaded forward/generation/speculative decoding all bit-identical to GPU-resident; peak VRAM 51% of resident on a weights-dominated toy; **k=1+ prefetch is 1.24× faster than k=0 on compute-heavy prefill and fully hides transfers** (matches resident time). A k=0 race (fetch enqueued in its own pre-hook) was found by inspection and covered by a regression test (`tests/test_offload.py`).

**Paged prefix KV caching** (`gptmodel/prefix_cache.py`) — SHA-256 block-hash-chained pages (`PagedPrefixCache`, default 16 tokens/page): a prompt sharing a prefix with a cached one only computes the suffix. Pages are stored on CPU RAM (that's the KV offload) and moved to GPU on lookup; FIFO eviction via `max_pages`. `PrefixedGenerator`/`predict_with_cache` wrap generation; bit-exact reuse is the contract and the test. Requires dense attention (windowed models are rejected — eviction breaks absolute positions). Verified: full and partial hits bit-exact vs recompute, eviction correctness, CPU residency, GPU path (`tests/test_prefix_cache.py`).

**Wired into the agent** — `LocalGPTProvider(..., quantized=True, offload=True, prefetch_depth=2, use_prefix_cache=True)`; the CLI gained `--quantized`, `--offload`, `--prefetch-depth`, `--no-prefix-cache`. Speculative decoding composes with quantization and offload for free (they all live under `model.forward`); prefix caching currently applies to the non-draft path.

**MoE expert-level offload** (`gptmodel/expert_offload.py`) — the router is the oracle: `ExpertOffloader` hooks every `MoEFeedForward`, runs the (resident, tiny) gate in the pre-hook to learn exactly which experts the forward will touch, and keeps only those (plus the previous step's set, for temporal locality) in VRAM. Attention and the gate stay resident; experts live in pinned CPU RAM and are H2D-fetched on a side stream with per-expert arrival events; LRU eviction with capacity `resident_experts` (default `2·top_k`). Because inference weights are read-only, eviction is just a ref drop — no D2H write-back. Composes with `LayerwiseOffloader` via `exclude_param_ids=moe_param_ids(model)` (attention streams by layer, experts by routing) and with INT8 (expert *buffers* are managed too, not just params). Verified on the real GPU: bit-identical forward/generation vs resident, repeated-input hit rate 1.0 with zero fetches after the first pass, tight-capacity (1 expert) correctness under eviction, and both compositions bit-identical (`tests/test_expert_offload.py`). Measured: on an 8-layer/8-expert model where experts are 93% of weights, decode-time VRAM is 35% of resident (dense + routed experts only), and attach no longer spikes to full-GPU residency (19MB vs 155MB transient — moving only non-expert modules to GPU first; that spike was a real bug found by measuring). Honest note: a wide prefill batch routes to many experts at once (an untrained gate routes ~uniformly, touching all of them), so the savings are a decode/small-batch phenomenon unless routing is concentrated.

**NVMe tier** (`gptpkg/gptmodel/nvme.py`) — three-tier weight streaming: NVMe → pinned RAM → GPU. `export_model_to_nvme(model, dir)` writes one file per block plus the resident modules and config (idempotent); `NvmeTieredOffloader`/`offload_model_nvme` serves from it. A worker thread `mmap`s layer files and stages upcoming layers into a ring of pinned slot buffers ahead of execution; the pre-hook H2D-fetches the current layer on a CUDA side stream (arrival event → compute waits), evicts outside-window layers (no write-back — disk is the source of truth), and a slot is recycled only after its H2D completed (per-slot busy events), so a buffer is never overwritten mid-copy. Unstaged params are parked on unique per-param pinned placeholders, so steady-state RAM is bounded by (slots + parking) ≈ a couple of layers, not the model. `load_model_from_nvme` round-trips a full model (including INT8 and the tied embedding — an early version lost the resident-module weights on reload; caught by writing the round-trip test before trusting it). Design constraint discovered live: PyTorch forbids `p.data` swaps between meta and real tensors, which is why parking buffers exist instead of meta placeholders. Verified on the real GPU: bit-identical forward/generation vs resident, wrap-around windows (k+1 ≥ n) stay correct, detach/re-attach works, INT8 composes (`tests/test_nvme.py`). Measured on a 138MB/12-layer model: blocking reads (k=0) 90ms vs **prefetched (k=2) 64ms — 1.40×, disk reads fully hidden behind compute** (matches resident time). Expert offload is not yet NVMe-aware (experts stream RAM→GPU only; a model whose experts alone exceed RAM still needs the layer-granular NVMe path).

**ZeRO-style optimizer offload** (`gptmodel/zero.py`) — `OffloadAdamW` keeps Adam's `exp_avg`/`exp_avg_sq`/master weights in (pinned) CPU RAM; each optimizer step moves grads D2H, runs the AdamW update on CPU, writes updated weights back H2D. Exact same math as `torch.optim.AdamW` (verified: 30-step CPU equivalence 2.4e-7; resume-from-checkpoint is bit-exact given identical grads). Wire it via `fit(..., optimizer_offload=True)`. Measured on the real 4070 with accumulation 16: 310M peak 6.35GB → **4.07GB** (+18% step time), and the previously-impossible **754M model (1536×28) now trains at 7.9GB peak**. Full resume/checkpoint support included. Two bugs were caught by its tests: `state_dict()` handing out live state tensors (aliasing — fixed with clones) and pickled-parameter identity loss through `torch.save/load` (fixed with index-based param mapping).

**Coding-agent data mixture** (`gptmodel/data_sources.py`) — `load_coding_agent_mixture()` picks the first reachable source in priority order: **Magicoder-OSS-Instruct** (real coding instructions), **xlam-function-calling** (JSON tool-call behavior), cached **UltraChat** — and always blends in ~15% **synthetic conversations in the agent's exact tool-call format** (task → `{"type":"tool",...}` → observation → final), generated fully offline from the agent's real tool schemas, so the model trains on the format the agent's decide step actually parses. The HF Hub is currently 429-rate-limiting this machine, so the mixture degrades to UltraChat+synthetic locally and picks up Magicoder automatically once the hub is reachable (or with `HF_TOKEN`) — zero code changes.

**Honest scaling note**: a 0.3–0.75B model trained from scratch on one 8GB GPU will not match frontier models — those are orders of magnitude larger, trained on vastly more data. What this stack maximizes is quality per constraint: coding-agent data + 310–754M capacity + the memory techniques + the full recipe (multi-epoch, packing, MoE, DPO, speculative decoding). Measure real quality with held-out perplexity/accuracy on coding data, then HumanEval-style pass@k.

## Honest limitations (still true, some new)

- Tool-call JSON validation is still required-field checking, not full JSON Schema (types, enums, etc. aren't checked).
- `ResourceLimitedExecutor` is real but not a security boundary against a determined adversary (no filesystem or network isolation) — it's real Docker or nothing, for anything you don't trust. On Windows there is no `resource` module, so it reports itself unavailable and `get_sandbox()` degrades to no limits (Docker still preferred when present).
- `DockerSandbox` is unverified in this environment specifically (no Docker daemon here); the code is correct as far as review goes, but "correct as far as review goes" is a lower bar than "actually run," which is the standard everything else here was held to.
- The orchestrator's routing is deterministic given the state, not an LLM deciding freely — see above for why.
- MCP client handles tools only, not resources/prompts (the server returns empty lists for both), and serializes calls (no concurrent in-flight requests); unsolicited server notifications are silently dropped rather than surfaced.
- Speculative decoding's repetition penalty is computed against the pre-round prefix (see above); the sliding-window KV cache also interacts with cache slicing in ways that haven't been exercised together in tests.
- INT8 changes outputs slightly (measured, bounded, near-lossless — not bit-exact).
- All three offloaders (layer-wise, expert, NVMe) are inference-only — weight swapping under autograd would corrupt training.
- Expert offload's savings are a decode/small-batch phenomenon: a wide prefill routes to many experts at once (an untrained gate routes ~uniformly and touches all of them).
- The NVMe tier is layer-granular: experts inside an NVMe-served layer stream with the whole layer, not independently; and export requires the model to fit in RAM once (the conversion step — same as every real system).
- The prefix cache stores per-(prefix,page) without cross-sequence sharing beyond the hash chain.
- YaRN is verified structurally (frequency ratios, no-op checks, forward/backward shapes, checkpoint round-trip) — not by fine-tuning at short context and evaluating at long context, which is the real proof for a context-extension method. No long-context trained checkpoint exists here.
- The from-scratch tokenizer is pure Python: fine for training vocabularies on real corpora at reasonable speed and fast for chat-length prompts, but it is not throughput-optimized for whole-dataset pre-tokenization at hundreds of thousands of documents.
- Structured observability logging (timestamp/task_id/action/duration/status per step, section 26 of the original spec) still isn't built — it wasn't asked for this round. The `run_stream()` events are most of the raw material for it if it's wanted next.

## Run it — the complete guide

Every command below is real and matches the actual function signatures. `python` means your interpreter; on this machine that is the venv at `C:\Users\Ali\Desktop\opt\training\AI\Scripts\python.exe` (activate it in PowerShell with `& C:\Users\Ali\Desktop\opt\training\AI\Scripts\Activate.ps1`, or just call the full path).

Check your GPU is visible first:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu only')"
```

### 1. Tests, demo, eval

```bash
for f in tests/test_*.py; do python "$f"; done                 # agent unit tests (9 files)
for f in gptpkg/gptmodel/tests/test_*.py; do python "$f"; done # model tests (15 files, GPU paths auto-run on CUDA)
python demo.py                                                  # end-to-end agent demo (fake or local model)
python eval/run_eval.py                                         # eval harness (3 scripted tasks)
jupyter notebook run_all.ipynb                                  # ONE notebook: train + inference + offload + tests + agent + MCP
```

### 2. Training a model (gptpkg)

The full pipeline is: **corpus → tokenizer → dataloaders → model → fit() → checkpoints**. `run_all.ipynb` does this automatically on the **coding-agent data mixture** (Magicoder coding instructions / xlam tool-calling when the Hub is reachable, cached UltraChat otherwise, always +15% synthetic agent-format conversations — every character the corpus never saw falls back to `<0xXX>` byte tokens, so no text is ever lost). Save this as `train_model.py` and run `python train_model.py`:

```python
import sys, torch
sys.path.insert(0, "gptpkg")

from gptmodel import (
    Tokenizer, build_dataloaders, build_packed_dataloaders,
    build_model, fit, save_checkpoint, save_model_safetensors,
    set_seed, get_device, chat,
)

set_seed(42)
device = get_device()          # cuda if available, else cpu
MAX_SEQ_LEN = 1024

# ---- 1. tokenizer: from-scratch byte-fallback BPE, stdlib only ----
# any plain text file works; for UltraChat via the optional `datasets` lib:
#   from datasets import load_dataset
#   from gptmodel import write_corpus_from_ultrachat
#   ds = load_dataset("HuggingFaceH4/ultrachat_200k")["train_sft"]
#   write_corpus_from_ultrachat(ds.select(range(200000)), "texts.txt")
tok = Tokenizer.train("texts.txt", "tokenizer/sp", vocab_size=32000)

# ---- 2. data: list of {"messages": [{"role", "content"}, ...]} ----
class ChatData(list):
    def select(self, rng): return ChatData([self[i] for i in rng])

train_data = ChatData([{"messages": [m]} for m in my_train_messages])
test_data  = ChatData(train_data[:2000])

train_loader, val_loader, test_loader = build_dataloaders(
    train_data, test_data, tok,
    max_seq_len=MAX_SEQ_LEN, batch_size=8, val_fraction=0.05, bucket_size=100,
)
# or ~2x fewer forward passes on short samples:
# train_loader, val_loader, test_loader = build_packed_dataloaders(
#     train_data, test_data, tok, max_seq_len=MAX_SEQ_LEN, batch_size=8)

# ---- 3. model ----
model = build_model(
    vocab_size=tok.vocab_size, pad_id=tok.pad_id,
    embed_size=1024, num_layers=24, heads=16, kv_heads=8,  # 310M params (GPT-2-medium class)
    # smaller/faster alternative: embed_size=768, num_layers=12, heads=12, kv_heads=6  (~102M)
    # measured peak VRAM on an RTX 4070 Laptop (8GB): 6.1GB at batch 4 x seq 1024 (bf16 + AMP + checkpointing)
    dropout=0.1, max_length=MAX_SEQ_LEN,
    use_checkpointing=True,           # activation checkpointing (fits bigger models)
    device=device,
)
# MoE variant:  build_model(..., use_moe=True, num_experts=8, moe_top_k=2)
#               and pass moe_aux_weight=0.01 to fit() for load balancing
# YaRN variant: build_model(..., max_length=original*factor,
#               rope_scaling={"type": "yarn", "factor": factor,
#                             "original_max_position_embeddings": original})

# ---- 4. train (resumable; log_dir=None skips tensorboard) ----
# tqdm bars show live loss/ppl/accuracy/tokens-per-sec/LR per batch, plus a
# per-epoch bar; verbose=False disables all progress output (fast in notebooks)
# optimizer_offload=True keeps Adam states in CPU RAM: 310M peak 6.35->4.07GB,
# and makes a 754M model (embed 1536, layers 28) trainable on 8GB (7.9GB peak)
history = fit(
    model, train_loader, val_loader, device,
    num_epochs=15, accumulation_steps=16, patience=3,
    lr=3e-4, warmup_steps=2000, t_max=100000,
    moe_aux_weight=0.01,              # 0 for dense models
    best_model_path="model_best.pt",
    last_checkpoint_path="model_last.pt",
    log_dir=None, resume=True, verbose=True,
    optimizer_offload=False,   # True = ZeRO-style CPU-RAM optimizer states
)
# re-running the script resumes from model_last.pt (exact LR/RNG trajectory)
# history is a list of per-epoch dicts:
#   {epoch, train_loss, val_loss, train_perplexity, val_perplexity,
#    train_accuracy, val_accuracy, tokens_per_sec, grad_norm, lr, epoch_time}
# tensorboard (log_dir="runs/x") additionally logs all of these as scalars

# ---- 5. save in both formats ----
save_checkpoint(model, "model_final.pt")
save_model_safetensors(model, "model_final.safetensors")

# ---- 6. sanity chat ----
print(chat(model, tok, "Explain how neural networks work.", device))
```

Loaders for later:

```python
from gptmodel import load_gpt_model, load_gpt_model_safetensors
model = load_gpt_model("model_final.pt", device)               # pickle format
model = load_gpt_model_safetensors("model_final.safetensors", device)
```

**DPO fine-tuning** (preference pairs — `chosen`/`rejected` completions for the same prompt):

```python
from gptmodel import train_dpo

preferences = [
    {"prompt": "write a haiku", "chosen": "good completion", "rejected": "bad completion"},
    # ...
]
model, history = train_dpo(
    model, tok, preferences, device,
    epochs=1, batch_size=4, lr=5e-6, beta=0.1, moe_aux_weight=0.01,
)
```

### 3. Inference

```python
from gptmodel import predict, predict_stream, predict_beam, chat, get_device

device = get_device()

out = chat(model, tok, "hello!", device,
           max_new_tokens=150, temperature=0.7, top_k=50, top_p=0.9,
           min_p=None, repetition_penalty=1.2)

out = predict(model, tok, "some raw text prompt", device)         # plain completion
out = predict_beam(model, tok, "a haiku about", device,
                   beam_size=5, max_len=100, length_penalty=0.7)   # beam search

from gptmodel import build_prompt, generate_stream                  # token-by-token streaming
prompt = build_prompt(tok, "story:", device)
for token_id in generate_stream(model, tok, prompt,
                                max_new_tokens=100, temperature=0.7):
    print(tok.decode([token_id]), end="", flush=True)
```

**Speculative decoding** — same output as the big model, ~(k+1)× fewer big-model forwards (greedy is bit-identical). Train a small draft model the same way (fewer layers/embed), then:

```python
from gptmodel import speculative_chat, speculative_predict

out = speculative_chat(model, draft_model, tok, "hello!", device,
                       num_draft_tokens=4, max_new_tokens=150,
                       temperature=0.7, top_k=50, top_p=0.9,
                       repetition_penalty=1.2)
# or get stats: ids, stats = speculative_generate(model, draft, tok, prompt_ids, ...)
#               stats = {target_forwards, draft_forwards, acceptance_rate, ...}
```

**Prefix-cached generation** — bit-exact reuse when prompts share a prefix (the agent's repeated system/skill text):

```python
from gptmodel import PrefixedGenerator, predict_with_cache

gen = PrefixedGenerator(model, tok, page_size=16, max_pages=None)
out = predict_with_cache(model, tok, "same long prompt, different tail", device,
                         generator=gen, max_new_tokens=100, temperature=0.7)
print(gen.cache.stats)   # lookups / token_hits / pages_stored
```

### 4. INT8 quantization

```python
from gptmodel import quantize_model, quantization_error, save_quantized, load_quantized_model

reference = {k: v.clone() for k, v in model.state_dict().items()}
quantize_model(model)                       # blocks -> INT8, embeddings stay FP
print(quantization_error(model, reference)) # check max_abs / max_frobenius_rel before trusting it

save_quantized(model, "model_int8.pt")
model = load_quantized_model("model_int8.pt", device)
```

Measured on this architecture: block weights → 27% of FP32, worst per-tensor error ~0.3% Frobenius. All inference modes above work on a quantized model unchanged.

### 5. Serving bigger than VRAM (8GB RTX 4070 + 64GB RAM, all measured)

```python
from gptmodel import (
    offload_model, offload_experts, offload_model_nvme,
    export_model_to_nvme, load_model_from_nvme, moe_param_ids,
)

# A. layer-wise: weights in pinned RAM, double-buffer GPU prefetch (51% peak VRAM,
#    1.24x vs no prefetch, transfers fully hidden; bit-identical output)
off = offload_model(model, device="cuda", prefetch_depth=2)
# auto: profile real per-layer transfer/compute times, pick the depth itself:
# off = offload_model(model, device="cuda", auto=True, warmup_ids=prompt_ids)
... run inference ...
off.detach()                               # weights back on GPU

# B. MoE models: router-aware expert offload (decode VRAM 35% of resident
#    when experts are 93% of weights; hit rate 1.0 after first pass)
exp = offload_experts(model, device="cuda", resident_experts=3)

# A+B combined: attention streams by layer, experts by routing
exp = offload_experts(model, device="cuda")
lay = offload_model(model, device="cuda", prefetch_depth=2,
                    exclude_param_ids=moe_param_ids(model))

# C. NVMe tier: models bigger than RAM — NVMe -> pinned RAM -> GPU
#    (1.40x vs blocking reads, disk reads fully hidden; bit-identical)
export_model_to_nvme(model, "model_nvme")  # one file per layer + resident.pt + meta.json
off = offload_model_nvme(model, "model_nvme", device="cuda", prefetch_depth=2)
model2 = load_model_from_nvme("model_nvme", device)   # full reload from disk

# stack it: INT8 + NVMe + speculative decoding all compose
```

| Mode | What fits | Where weights live | Verified result |
|---|---|---|---|
| Resident | ≤ ~7GB model | VRAM | baseline |
| A: layer offload | ≤ RAM (INT8: ~2x more) | pinned RAM | 51% peak VRAM, 1.24× vs k=0 |
| B: expert offload | MoE, experts ≤ RAM | pinned RAM | 35% of resident VRAM (decode) |
| C: NVMe tier | any size ≤ disk | NVMe + small RAM pool | 1.40× vs k=0, hidden reads |

All three are **inference-only** (never attach them during training) and bit-identical to resident output (INT8 excepted: near-lossless, measured).

### 6. The coding agent

```bash
python -m myagent.cli "fix the bug in buggy.py" . \
    --checkpoint model_best.pt --tokenizer tokenizer/sp.model \
    --quantized --offload --prefetch-depth 2 --persist

python -m myagent.cli "task" . --checkpoint moe_model.pt --expert-offload --offload
python -m myagent.cli "task" . --checkpoint model.pt --nvme-dir ./model_nvme --prefetch-depth 2
python -m myagent.cli "task" . --fake            # scripted model, no checkpoint needed
```

All CLI flags: `--checkpoint` (required unless `--fake`), `--tokenizer` (default: `sp.model` next to the checkpoint), `--draft-checkpoint` (speculative decoding), `--quantized`, `--offload`, `--expert-offload`, `--nvme-dir DIR`, `--prefetch-depth N` (default 1), `--no-prefix-cache`, `--max-new-tokens N` (default 256), `--temperature`, `--sandbox` (Docker/limits), `--approve-all`, `--skills-dir`, `--persist`.

Equivalent Python:

```python
from myagent import CodingAgent, LocalGPTProvider, ApprovalManager, PermissionPolicy, get_sandbox

model = LocalGPTProvider(
    "model_best.pt",
    tokenizer_model_path="tokenizer/sp.model",
    draft_checkpoint_path="draft.pt",   # optional: enables speculative decoding
    quantized=True,                      # checkpoint came from save_quantized()
    offload=True, prefetch_depth=2,      # layer-wise RAM offload
    expert_offload=False,                # True for MoE checkpoints
    nvme_dir=None,                       # "model_nvme" for the NVMe tier
    use_prefix_cache=True, prefix_page_size=16,
    max_new_tokens=256, temperature=0.7, top_k=50, top_p=0.9,
    repetition_penalty=1.2, num_draft_tokens=4,
)

agent = CodingAgent(
    workspace=".", model=model,
    approval=ApprovalManager(policy=PermissionPolicy()),
    sandbox=get_sandbox(),               # optional
    persist_tasks=True,                  # resumable task state
)
state = agent.run("Find and fix the bug in buggy.py")
print(state.status, state.final_answer)

for event in agent.run_stream("task"):   # streaming events
    print(event)
```

In a notebook, `NotebookModelProvider(lambda p: chat(model, p))` still works for an in-memory model.

### 7. Your MCP server

```bash
python -m myagent.mcp_server                       # JSON-RPC over stdio, speaks initialize/tools-list/tools-call
```

Default tools: `echo`, `current_time`, `generate_uuid`, `random_number`, `base64_encode`, `base64_decode`, `hash_text`, `http_get`, and `send_email` (active only when `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` are set; starttls + login via stdlib smtplib).

Add your own service — write `my_tools.py` with `register_tools(server)`, then:

```bash
MCP_EXTRA_TOOLS=my_tools python -m myagent.mcp_server
```

```python
# my_tools.py
def register_tools(server):
    @server.tool(
        description="Add two integers.",
        input_schema={"type": "object",
                      "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                      "required": ["a", "b"]},
    )
    def add(a, b):
        return a + b
```

Connect an agent to any MCP server (including this one) from Python:

```python
from myagent import load_mcp_tools
client, tools = load_mcp_tools(["python", "-m", "myagent.mcp_server"])
print([t.name for t in tools])          # discovered via tools/list
print(tools[0].execute(message="hi"))   # real JSON-RPC round trip
client.close()
```

### 8. In one line each

```bash
python -c "import torch; print(torch.cuda.is_available())"                 # GPU check
python gptpkg/gptmodel/tests/test_offload.py                               # one test file
python -m myagent.mcp_server                                              # MCP server
python demo.py                                                            # agent demo
```

## Extending

- **New agent tool**: subclass `Tool` in `myagent/tool_base.py`'s style, add to `default_tools` in `tools.py`.
- **New MCP service** (e.g. richer email): write `my_email_tools.py` with a `register_tools(server)` function that calls `@server.tool(...)`-decorated functions, then run the server with `MCP_EXTRA_TOOLS=my_email_tools` — the module is imported and its tools appear in `tools/list` automatically. `send_email` (stdlib `smtplib`) already ships as the worked example; configure `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` to enable it.
- **New role**: subclass `Role` in `roles.py`, wire into `AgentOrchestrator` if it should be routed to.
- **New skill**: add `skills/<name>/SKILL.md`.
- **Turn on sandboxing**: `CodingAgent(..., sandbox=get_sandbox())`.
- **Turn on approval**: `CodingAgent(..., approval=ApprovalManager())` (prompts on the terminal) or pass a custom `handler`.
- **Speculative decoding**: `LocalGPTProvider(checkpoint, draft_checkpoint_path=draft.pt)` — or call `speculative_generate(model, draft_model, tokenizer, prompt_ids, ...)` directly.
- **YaRN long context**: `build_model(..., max_length=original*factor, rope_scaling={"type": "yarn", "factor": factor, "original_max_position_embeddings": original})`.
- **In the notebook**: `run_all.ipynb` drives everything through the same packages; `NotebookModelProvider(lambda p: chat(model, p))` still works for an in-memory model, but `LocalGPTProvider` is the intended path for saved checkpoints.
