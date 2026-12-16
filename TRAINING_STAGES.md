# Training Stages & Complete Dataset Registry

Master tracker for every training stage, checkpoint, hyperparameter configuration, trained dataset, pending Stage 3 dataset, held-out evaluation benchmark, and planned Stage 3.5 / Stage 4 dataset for the **Qwen3-4B Coding & Defensive Security Agent** (`gptmodel`).

---

## Stage Overview & Checkpoint Lineage

| Stage | Status | Base Weights | Output HF Repo | Drive Backup Dir | Context | Total Examples | GPU / Mode | Final Val Loss / PPL | Builder & Notebook |
|---|---|---|---|---|---:|---:|---|---|---|
| **Stage 0 (Transplant)** | **DONE** | `Qwen/Qwen3-4B` | Local BF16 transplant | `/content/work/base` | `4096` | — | CPU/GPU (`bf16`) | — | `python -m gptmodel.core.transplant` |
| **Stage 1 (Foundation Agent SFT)** | **DONE** | `Qwen/Qwen3-4B` (Stage 0) | `rahimi989012/qwen3-4b-coding-agent` | `/content/drive/MyDrive/gptmodel_runs/qwen3_4b_agent` | `2048` | `30,000` (`28,500` train / `1,500` val) | L4 22 GB, Full-Weight (`paged_adamw8bit`, `bs=1x16`, `lr=1.5e-5`, `848` steps, `~738 tok/s`, `16.8 GB` peak) | `0.4153` / `1.51` (best `0.4143`) | `scripts/build_agent_30k.py` · `notebooks/colab_train.ipynb` |
| **Stage 2 (Long-Horizon 4k Agent SFT)** | **DONE** | Stage 1 `best` (`rahimi989012/qwen3-4b-coding-agent`) | `rahimi989012/qwen3-4b-coding-agent-stage2` | `/content/drive/MyDrive/gptmodel_runs/qwen3_4b_agent_stage2` | `4096` | `40,000` (`38,400` train / `1,600` val, `6,312` FFD packs, `98.5%` util) | A100 40 GB, Full-Weight (`adamw8bit`, `bs=4x4`, `lr=1e-5`, `395` steps, `compile=block`, FlexAttn + Liger FLCE + fused QKV/gate-up, `~6,245 tok/s`, `29.0 GB` peak) | **`0.2202` / `1.25`** (`step 150: 0.2237`, `step 300: 0.2203`, `step 395: 0.2202`) | `scripts/build_agent_stage2.py` · `notebooks/colab_train_stage2.ipynb` |
| **Stage 3 (Deep 60k CyberSec + Elite Coding + Agentic Replay)** | **PENDING TRAINING** *(code built, tested & committed `b8f3494`)* | Stage 2 `best` (`rahimi989012/qwen3-4b-coding-agent-stage2`) | `rahimi989012/qwen3-4b-coding-agent-stage3` | `/content/drive/MyDrive/gptmodel_runs/qwen3_4b_agent_stage3` | `4096` | `60,000` Deep (`57,600` train / `2,400` val, est. `~17,000` packs) | A100 40/80 GB, Full-Weight (`bs=4x4`, `lr=7e-6`, `z_loss=1e-4`, `~1,063` steps, `~29 GB` peak, `~3h 25m` 40 GB / `~2h 10m` 80 GB) · L4 fallback: DoRA `r=128`, `lr=2.5e-5`, `bs=2x8` | *Pending* | `scripts/build_agent_stage3.py` · `notebooks/colab_train_stage3.ipynb` |
| **Stage 3.5 (Optional Specialist + Soup)** | **PLANNED** | Stage 3 `best` | TBD | TBD | `4096` | `~20,000` (Web Search + Math TIR + 25% Replay) | A100 Full-Weight / DoRA + CPU SLERP/TIES merge with Stage 3 (`scripts/merge_checkpoints.py`) | *Planned* | Backlog below |
| **Stage 4 (Verifiable RLVR)** | **PLANNED** | Stage 3 / 3.5 `best` | TBD | TBD | `4096–8192` | Verifiable prompts | DAPO / Dr.GRPO / GSPO (`src/gptmodel/training/grpo.py`) + SimPO/ORPO (`dpo.py`) | *Planned* | Backlog below |

---

## Stage 1 — Foundation Coding-Agent & Tool-Use SFT (`TRAINED`)

- **Builder:** `scripts/build_agent_30k.py` (`--total 30000 --max-seq-len 2048 --val-ratio 0.05 --think-style qwen3 --seed 42`)
- **Notebook:** `notebooks/colab_train.ipynb`
- **Format:** Qwen3 `<think>...</think>`, atomic `<tool_call>` JSON, `<|tool_response|>` masked from loss (`-100`).

| # | Source Key | Hugging Face Dataset / Origin | Config | Split(s) (Primary / Fallback) | Share | Target @ 30k | Filtering & Transformation | Status |
|---:|---|---|---|---|---:|---:|---|---|
| 1 | `nemotron_opencode` | `nvidia/Nemotron-SFT-OpenCode-v1` | `None` | `train` | `35.0%` | `10,500` | Multi-turn CLI coding workflows normalized to atomic `<tool_call>` / `<|tool_response|>` | **Trained** |
| 2 | `swe_smith` | `SWE-bench/SWE-smith-trajectories` | `None` | `tool` *(fallbacks: `train`, `xml`)* | `15.0%` | `4,500` | Drops `resolved=False`; length-filtered `<= 2048` | **Trained** |
| 3 | `xlam_60k` | `Salesforce/xlam-function-calling-60k` | `None` | `train` | `15.0%` | `4,500` | Schema-strict single & parallel tool calls with normalized JSON tool blocks | **Trained** |
| 4 | `hermes_fc` | `NousResearch/hermes-function-calling-v1` | `func_calling` *(fallbacks: `None`, `func_calling_singleturn`)* | `train` | `10.0%` | `3,000` | Inline `<tools>` extracted to canonical tool system block; `<tool_call>` tag discipline & abstention | **Trained** |
| 5 | `opencode_reasoning_2` | `nvidia/OpenCodeReasoning-2` | `None` | `python` *(fallbacks: `train`, `cpp`)* | `15.0%` | `4,500` | Python `<think>` + solution reasoning without spurious tool calls | **Trained** |
| 6 | `calibration_local` | Local synthetic (`generate_calibration_samples`) | 6 modes | In-script | `10.0%` | `3,000` | Claude/Codex/Gemini `LS`/`Bash`/`list_dir` with `<system-reminder>` distractors; Flask/FastAPI/`http.server` `Write -> Bash` (no `EnterPlanMode`); Windows `python` Exit code 49 -> `py` recovery; tool-present abstention Q&A; `Read -> Edit -> Bash` bugfixes; `Grep -> Read` code search | **Trained** |
| | **Stage 1 Total** | **5 HF Datasets + 1 Local Calibration Slice** | | | **100.0%** | **30,000** | `28,500` train / `1,500` val · SHA-1 deduplicated | **Trained** |

---

## Stage 2 — Long-Horizon Agentic SFT @ 4k Context (`TRAINED`)

- **Builder:** `scripts/build_agent_stage2.py` (`--total 40000 --max-seq-len 4096 --val-ratio 0.04 --think-style qwen3 --seed 101`, CLI default `50000`)
- **Notebook:** `notebooks/colab_train_stage2.ipynb`
- **Training Run:** `38,400` train -> `6,312` FFD packs (`98.5%` util), Full-Weight A100 40 GB, `395/395` steps, final `val_loss=0.2202` (`val_ppl=1.25`).

| # | Source Key | Hugging Face Dataset(s) / Origin | Config | Split(s) | Priority / Mode | Share | Target @ 40k | Filtering & Transformation | Status |
|---:|---|---|---|---|---|---:|---:|---|---|
| 1 | `swe_smith` | `SWE-bench/SWE-smith-trajectories` | `None` | `tool` *(fallbacks: `train`, `xml`)* | Primary | `30.0%` | `12,000` | Resolved-only multi-turn repo debugging trajectories up to `4096` tokens | **Trained** |
| 2 | `swe_gym_openhands` | `SWE-Gym/OpenHands-SFT-Trajectories` | `None` | `train` | Primary | `18.0%` | `7,200` | Drops `resolved=False` and non-success `exit_status`; normalizes OpenHands trajectories & `reasoning_content` | **Trained** |
| 2b | `swe_gym_openhands` *(fallback 1)* | `SWE-Gym/OpenHands-Sampled-Trajectories` | `None` | `train` | Fallback | *(in 18.0%)* | *(shared)* | Fallback if primary unavailable | Configured |
| 2c | `swe_gym_openhands` *(fallback 2)* | `nebius/SWE-rebench-openhands-trajectories` | `None` | `train` | Fallback | *(in 18.0%)* | *(shared)* | Fallback if primary unavailable | Configured |
| 3 | `nemotron_terminal` | `nvidia/Nemotron-Terminal-Corpus` | `None` | `train` | Primary | `18.0%` | `7,200` | Multi-turn shell/terminal trajectories (`Bash` tool + outputs + summary) | **Trained** |
| 3b | `nemotron_terminal` *(fallback 1)* | `nvidia/Nemotron-Terminal-Synthetic-Tasks` | `None` | `train` | Fallback | *(in 18.0%)* | *(shared)* | Fallback if primary unavailable | Configured |
| 3c | `nemotron_terminal` *(fallback 2)* | `nvidia/Nemotron-SFT-Agentic-v2` | `tool_calling` | `train` | Fallback | *(in 18.0%)* | *(shared)* | Fallback if primary unavailable | Configured |
| 3d | `nemotron_terminal` *(fallback 3)* | `nvidia/Nemotron-SFT-OpenCode-v1` | `None` | `train` | Fallback | *(in 18.0%)* | *(shared)* | Fallback if primary unavailable | Configured |
| 4 | `xlam_60k` | `Salesforce/xlam-function-calling-60k` | `None` | `train` | Primary | `7.0%` | `2,800` | Parallel & schema-strict function calls | **Trained** |
| 5 | `glaive_fc_v2` | `glaiveai/glaive-function-calling-v2` | `None` | `train` | Primary | `7.0%` | `2,800` | Parses `<functioncall>` / `FUNCTION RESPONSE` and tool-present abstention dialogues | **Trained** |
| 6 | `commitpackft` | `bigcode/commitpackft` | `python` *(fallbacks: `typescript`, `javascript`)* | `train` | Primary | `10.0%` | `4,000` | Extracts unambiguous minimal diff hunks -> `Read -> <think> -> Edit` trajectories | **Trained** |
| 7 | `custom_harness_traces` + `stage2_calibration` | Optional Drive `/content/drive/MyDrive/gptmodel_runs/custom_traces` + local synthetic (`generate_stage2_calibration_samples`, 5 modes) | — | Local | Local | `10.0%` | `4,000` | OS-aware Windows/Linux/macOS `Path.home() / 'Desktop'` (Claude/Codex/Gemini); multi-file parallel `Read -> Bash -> Edit -> Bash`; Windows `.venv\Scripts\python.exe -m unittest` recovery; abstention Q&A; parallel `Glob` + `Grep` | **Trained** |
| | **Stage 2 Total** | **6 HF Source Groups (13 Repo/Config Entries) + Custom Traces + Calibration** | | | | **100.0%** | **40,000** | `38,400` train / `1,600` val · SHA-1 deduplicated | **Trained** |

---

## Stage 3 — Deep (60k) Defensive Cybersecurity, Elite Coding & Agentic Replay (`PENDING FOR TRAINING`)

- **Status:** **Pending training** (scripts, A100 Colab notebook, and 6 unit tests built, verified, and committed at `b8f3494`).
- **Builder:** `scripts/build_agent_stage3.py` (`--tier deep --total 60000 --max-seq-len 4096 --val-ratio 0.04 --think-style qwen3 --seed 303`; also supports `--tier fast` = `30,000` and `--tier recommended` = `45,000`).
- **Notebook:** `notebooks/colab_train_stage3.ipynb`
- **Recommended Hyperparameters:** Init from Stage 2 `best`, `LR=7e-6` Full-Weight on A100 (`batch_size=4, grad_accum=4`, `z_loss=1e-4`, `save_every=150`, `eval_every=150`, `pack_strategy=ffd`, fused QKV/gate-up, Liger FLCE, FlexAttention) or DoRA `r=128`, `LR=2.5e-5`, `batch_size=2, grad_accum=8` on L4; optional CPU SLERP soup (`0.2` Stage 2 + `0.8` Stage 3) + standard HF export in Cell 4.
- **Bucket Balance (enforced with per-bucket backfill):**
  - **Bucket 1 — Defensive Cybersecurity, AppSec & Vulnerability Patching:** **`35.0%`** (`33.0%` HF + `2.0%` calibration = `~21,000` examples)
  - **Bucket 2 — Elite Coding, Competitive Programming & Repo-Scale Engineering:** **`45.0%`** (`44.0%` HF + `1.0%` calibration = `~27,000` examples)
  - **Bucket 3 — Stage 2 Agentic Replay:** **`20.0%`** (`18.0%` HF + `2.0%` calibration/custom traces = `~12,000` examples)

### Stage 3 — Bucket 1: Defensive Cybersecurity, AppSec & Vulnerability Patching (`35.0%` · `~21,000` @ 60k)

| # | Source Key | Hugging Face Dataset | Config | Split(s) | Stream Mode & Access | Source Share | Target @ 60k | Conversion & Hygiene | Status |
|---:|---|---|---|---|---|---:|---:|---|---|
| 1a | `cyber_reasoning` | `trendmicro-ailab/Primus-Reasoning` | `None` | `train` | Sequential priority 1 (`gated=auto`) | `16.0%` | `9,600` | Used first if `HF_TOKEN` has gated approval; normalized to defensive AppSec persona | **Pending** |
| 1b | `cyber_reasoning` | `trendmicro-ailab/Primus-Instruct` | `None` | `train` | Sequential priority 2 (`gated=auto`) | *(in 16.0%)* | *(shared)* | Used second if `HF_TOKEN` has gated approval | **Pending** |
| 1c | `cyber_reasoning` | `AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1` | `None` | `train` | Sequential priority 3 (Open, `99,870` rows) | *(in 16.0%)* | *(shared)* | Automatic open top-up/fallback; system prompt overridden to strictly defensive cybersecurity/AppSec | **Pending** |
| 2a | `secbench_vuln_patch` | `SEC-bench/SEC-bench-Pro` | `default` | `test` | Interleaved (Open, `183` rows) | `4.0%` | `2,400` | Parses `fix_patches` unified diffs -> `Read -> <think> -> Edit` security-remediation trajectories | **Pending** |
| 2b | `secbench_vuln_patch` | `SEC-bench/SEC-bench` | `default` | `cve`, `oss` (`all_splits=True`; `eval` excluded) | Interleaved (Open) | *(in 4.0%)* | *(shared)* | Includes sanitizer reports + unified diff patches -> `Read -> Edit` trajectories (`eval` split never touched) | **Pending** |
| 2c | `secbench_vuln_patch` | `CIRCL/vulnerability-cwe-patch` | `default` | `train` | Interleaved (Open, `1,568` rows) | *(in 4.0%)* | *(shared)* | Decodes base64 `patch_text_b64` unified diffs + CWE tags -> `Read -> Edit` trajectories | **Pending** |
| 3a | `primevul_paired` | `colin/PrimeVul` | `paired` | `train`, `validation` (`all_splits=True`; `test` excluded) | Sequential primary (Open, `9,408` rows = `~4,704` pairs) | `6.0%` | `3,600` | Pairs matching `commit_id` rows (`target=1` vuln vs `target=0` fixed) -> C/C++ CWE audit `Read -> Edit` trajectories | **Pending** |
| 3b | `primevul_paired` | `Code-TREAT/PrimeVul-Paired_original` | `None` | `test` | Fallback only (`fallback=True`, Open) | *(in 6.0%)* | *(shared)* | Only used if `colin/PrimeVul` is unreachable | **Pending** *(fallback)* |
| 4a | `securecode_appsec` | `scthornton/securecode-web` | `None` | `train`, `validation` (`all_splits=True`) | Interleaved (Open, `1,580` rows) | `7.0%` | `4,200` | OWASP Web Top 10 production secure-coding dialogues | **Pending** |
| 4b | `securecode_appsec` | `scthornton/securecode-aiml` | `None` | `train` | Interleaved (Open, `747` rows) | *(in 7.0%)* | *(shared)* | OWASP LLM Top 10 secure AI/ML dialogues (`security_logic_sound != False`) | **Pending** |
| 4c | `securecode_appsec` | `scthornton/securecode` | `None` | `train` | Interleaved (Open, `2,372` rows) | *(in 7.0%)* | *(shared)* | Multi-language secure coding conversations | **Pending** |
| 4d | `securecode_appsec` | `ismailtasdelen/SecureCodePairs` | `None` | `train`, `validation` (`all_splits=True`) | Interleaved (Open, `367` rows) | *(in 7.0%)* | *(shared)* | Vulnerable/secure code pairs with CWE & OWASP tags -> `Read -> Edit` trajectories | **Pending** |
| 4e | `securecode_appsec` | `CyberNative/Code_Vulnerability_Security_DPO_v2` | `None` | `train` | Interleaved (Open, `171` rows) | *(in 7.0%)* | *(shared)* | Verified CWE secure `chosen` implementations with `<think>` mitigation analysis | **Pending** |
| 4f | `securecode_appsec` | `CyberNative/Code_Vulnerability_Security_DPO` | `None` | `train` | Interleaved (Open, `4,656` rows) | *(in 7.0%)* | *(shared)* | Multi-language secure `chosen` implementations with vulnerability `<think>` reasoning | **Pending** |
| C1 | `stage3_calibration` *(cyber slice)* | Local synthetic (`generate_stage3_calibration_samples`, 40% slice) | — | Local | Local | `2.0%` | `1,200` | `CWE-89` SQLi, `CWE-918` SSRF, `CWE-120` C `strcpy -> snprintf`, `CWE-347` JWT verification `Read -> Edit -> Bash` trajectories + prompt-injection / timing-attack / Argon2id Q&A | **Pending** |

### Stage 3 — Bucket 2: Elite Coding, Competitive Programming & Repo-Scale Engineering (`45.0%` · `~27,000` @ 60k)

| # | Source Key | Hugging Face Dataset | Config | Split(s) | Stream Mode & Access | Source Share | Target @ 60k | Conversion & Hygiene | Status |
|---:|---|---|---|---|---|---:|---:|---|---|
| 5a | `rstar_coder` | `microsoft/rStar-Coder` | `synthetic_sft` | `train` | Sequential primary (Open, `398,183` rows) | `11.0%` | `6,600` | Test-verified synthetic SFT; complete intact `<think>` + verified Python code fitting `<= 4096` tokens | **Pending** |
| 5b | `rstar_coder` | `microsoft/rStar-Coder` | `seed_sft` | `train` | Sequential secondary (Open, `591,660` rows) | *(in 11.0%)* | *(shared)* | Filtered strictly to `is_passed != False` and `verified != False` | **Pending** |
| 6a | `opencode_reasoning_2` | `nvidia/OpenCodeReasoning-2` | `None` *(fallback config: `train`)* | `python`, `cpp` (`all_splits=True`) | Interleaved Python + C++ (Open, `2.57M` rows) | `11.0%` | `6,600` | Drops failed `judgement` & `pass_rate <= 0`; preserves complete non-truncated `<think>` + solution | **Pending** |
| 7a | `codeforces_cots` | `open-r1/codeforces-cots` | `solutions_py_decontaminated` | `train` | Interleaved (Open, `8,133` rows) | `8.0%` | `4,800` | Decontaminated Python olympiad CoTs; `finish_reason="stop"` and `total_tokens <= 4800` only | **Pending** |
| 7b | `codeforces_cots` | `open-r1/codeforces-cots` | `solutions_w_editorials_py_decontaminated` | `train` | Interleaved (Open, `9,796` rows) | *(in 8.0%)* | *(shared)* | Decontaminated Python CoTs with editorials; `finish_reason="stop"` only | **Pending** |
| 7c | `codeforces_cots` | `open-r1/codeforces-cots` | `solutions_decontaminated` | `train` | Interleaved (Open, `40,665` rows) | *(in 8.0%)* | *(shared)* | Decontaminated C++ olympiad CoTs; `finish_reason="stop"` only | **Pending** |
| 8a | `kodcode_r1` | `KodCode/KodCode-V1-SFT-R1` | `None` | `train` | Sequential primary (Open, `483,437` rows) | `7.0%` | `4,200` | Drops `r1_correctness=False`; clean solutions + unit-test-verified tasks | **Pending** |
| 8b | `kodcode_r1` | `KodCode/KodCode-V1-SFT-4o` | `None` | `train` | Fallback only (`fallback=True`, Open) | *(in 7.0%)* | *(shared)* | Fallback only if `KodCode-V1-SFT-R1` unavailable | **Pending** *(fallback)* |
| 9a | `swe_rebench` | `nebius/SWE-rebench-V2` | `None` | `train` | Interleaved (Open, `32,079` rows) | `7.0%` | `4,200` | Multi-language (TS, JS, Go, Rust, C++, Java, Python) GitHub issues -> multi-hunk `Read -> Edit -> Bash(test_cmd)` trajectories | **Pending** |
| 9b | `swe_rebench` | `nebius/SWE-rebench` | `None` | `filtered` | Interleaved (Open, `27,878` rows) | *(in 7.0%)* | *(shared)* | Verified filtered GitHub issues -> `Read -> Edit -> Bash` trajectories | **Pending** |
| C2 | `stage3_calibration` *(coding slice)* | Local synthetic (`generate_stage3_calibration_samples`, 20% slice) | — | Local | Local | `1.0%` | `600` | Optimal `O(n)` subarray sum, `O(V+E)` Kahn topological sort, C++ binary-search-on-answer with `<think>` complexity analysis | **Pending** |

### Stage 3 — Bucket 3: Stage 2 Agentic Replay (`20.0%` · `~12,000` @ 60k)

| # | Source Key | Hugging Face Dataset(s) | Config | Split(s) | Stream Mode & Access | Source Share | Target @ 60k | Conversion & Purpose | Status |
|---:|---|---|---|---|---|---:|---:|---|---|
| 10 | `swe_smith` | `SWE-bench/SWE-smith-trajectories` | `None` | `tool` *(fallbacks: `train`, `xml`)* | Sequential (Open) | `5.0%` | `3,000` | Preserves multi-step SWE debugging trajectories | **Pending** |
| 11a | `swe_gym_openhands` | `SWE-Gym/OpenHands-SFT-Trajectories` | `None` | `train` | Sequential priority 1 (Open) | `4.0%` | `2,400` | Preserves long-horizon OpenHands trajectories | **Pending** |
| 11b | `swe_gym_openhands` | `SWE-Gym/OpenHands-Sampled-Trajectories` | `None` | `train` | Sequential priority 2 (Open) | *(in 4.0%)* | *(shared)* | Supplemental OpenHands trajectories | **Pending** |
| 11c | `swe_gym_openhands` | `nebius/SWE-rebench-openhands-trajectories` | `None` | `train` | Sequential priority 3 (Open) | *(in 4.0%)* | *(shared)* | Supplemental multi-repo OpenHands trajectories | **Pending** |
| 12a | `nemotron_terminal` | `nvidia/Nemotron-Terminal-Corpus` | `None` | `train` | Sequential priority 1 (Open) | `4.0%` | `2,400` | Preserves CLI/Bash terminal reasoning | **Pending** |
| 12b | `nemotron_terminal` | `nvidia/Nemotron-Terminal-Synthetic-Tasks` | `None` | `train` | Sequential priority 2 (Open) | *(in 4.0%)* | *(shared)* | Supplemental terminal tasks | **Pending** |
| 12c | `nemotron_terminal` | `nvidia/Nemotron-SFT-Agentic-v2` | `tool_calling` | `train` | Sequential priority 3 (Open) | *(in 4.0%)* | *(shared)* | Supplemental agentic tool calling | **Pending** |
| 12d | `nemotron_terminal` | `nvidia/Nemotron-SFT-OpenCode-v1` | `None` | `train` | Sequential priority 4 (Open) | *(in 4.0%)* | *(shared)* | Supplemental CLI coding trajectories | **Pending** |
| 13 | `xlam_60k` | `Salesforce/xlam-function-calling-60k` | `None` | `train` | Sequential (Open) | `1.5%` | `900` | Preserves strict JSON schema & parallel function calling | **Pending** |
| 14 | `glaive_fc_v2` | `glaiveai/glaive-function-calling-v2` | `None` | `train` | Sequential (Open) | `1.5%` | `900` | Preserves tool-present abstention | **Pending** |
| 15 | `commitpackft` | `bigcode/commitpackft` | `python`, `typescript`, `javascript`, `go`, `rust` | `train` | Interleaved across all 5 languages (Open) | `2.0%` | `1,200` | Preserves exact minimal `Read -> Edit` discipline across 5 languages | **Pending** |
| C3 | `custom_harness_traces` + `stage3_calibration` *(replay slice)* | Optional Drive `/content/drive/MyDrive/gptmodel_runs/custom_traces` + `generate_stage2_calibration_samples` (40% of calibration) | — | Local | Local | `2.0%` | `1,200` | Preserves OS-aware Windows/Linux/macOS paths, Claude/Codex/Gemini schemas, `.venv` unittest recovery, parallel `Glob`+`Grep`, and abstention | **Pending** |
| | **Stage 3 Grand Total** | **15 HF Source Groups (40 Repo/Config Entries) + Custom Traces + Calibration** | | | | **100.0%** | **60,000** | **`35%` Cyber / `45%` Elite Coding / `20%` Replay** · `57,600` train / `2,400` val | **Pending** |

---

## Held-Out Evaluation-Only Benchmarks (`NEVER TRAIN ON`)

Strictly excluded from all training builders (`HELD_OUT_EVAL_REPOS` raises `ValueError` in `scripts/build_agent_stage3.py` if referenced).

| Benchmark Dataset | Domain | Protection Mechanism | Purpose |
|---|---|---|---|
| `secbench-hf/SecBench` | Cybersecurity knowledge & reasoning | Blocked in `HELD_OUT_EVAL_REPOS` | Objective pre/post Stage 3 security evaluation |
| `marktrickey/CyberMetric` | Cybersecurity standards, certs & research (MCQ) | Blocked in `HELD_OUT_EVAL_REPOS` | Objective pre/post Stage 3 security evaluation |
| `khangmacon/cybermetric-10000` | CyberMetric 10k mirror | Blocked in `HELD_OUT_EVAL_REPOS` | Objective pre/post Stage 3 security evaluation |
| `SEC-bench/SEC-bench` (`eval` split) | Real-world vulnerability patching | Only `cve` & `oss` splits used in Stage 3 | Clean split separation |
| `colin/PrimeVul` (`test` split) | C/C++ vulnerability detection/patching | Only `train` & `validation` used in Stage 3 | Clean split separation |
| `Tevatron/browsecomp-plus` | Deep Research / Web Search | Reserved for eval | Future Stage 3.5 / 4 web-search benchmark |
| `inclusionAI/ASearcher-test-data` | Multi-turn Search Agents | Reserved for eval | Future Stage 3.5 / 4 search-agent benchmark |
| `ByteDance-BandAI/ReportBench` | Long-form Research Synthesis | Reserved for eval | Future deep-research report evaluation |
| `KbsdJames/Omni-MATH` | Olympiad Mathematics (4,400+ problems) | Reserved for eval | Future Stage 3.5 / 4 math benchmark |

---

## Planned Future Stages Backlog (Stage 3.5 Specialist + Stage 4 RLVR)

Verified Hugging Face datasets reserved for post-Stage 3 expansion (to be added via a specialist branch + SLERP/TIES merge and/or RLVR via `src/gptmodel/training/grpo.py` so Stage 3 weights do not suffer SFT forgetting).

### A. Web Search & Deep Research Agents

| Dataset (HF Hub) | Access | Target Stage | Role |
|---|---|---|---|
| `cx-cmu/deepresearchgym-agentic-search-logs` | Open | Stage 3.5 SFT | Multi-turn search, query refinement, page fetch, and backtracking trajectories |
| `Alibaba-NLP/Open-DeepResearch` | Open | Stage 3.5 SFT | Multi-step deep-research trajectories with source synthesis & citations |
| `Alibaba-NLP/WebShaper` | Open | Stage 3.5 SFT / Stage 4 RL | Hard multi-hop web information-seeking & verification |
| `artillerywu/DeepResearch-9K` | Open | Stage 3.5 SFT | Compact high-signal multi-hop deep research traces |
| `inclusionAI/ASearcher-train-data` | Open | Stage 4 Search-RLVR | Multi-turn agentic search RL prompts |
| `inclusionAI/ASearcher-Local-Knowledge` | Open | Stage 4 Search-RLVR | Local-corpus search-agent RL environments |
| `PeterJinGo/nq_hotpotqa_train` | Open | Stage 4 Search-RLVR | Original Search-R1 multi-turn `<think> -> search -> answer` RL split |

### B. Mathematics & Tool-Integrated Reasoning (Python TIR)

| Dataset (HF Hub) | Access | Target Stage | Role |
|---|---|---|---|
| `nvidia/OpenMathReasoning` | Open | Stage 3.5 SFT | Competition/AoPS math with long CoT + **Python TIR** execution traces |
| `open-r1/OpenR1-Math-220k` | Open (`450k` traces) | Stage 3.5 SFT | Verified DeepSeek-R1 competition math traces |
| `AI-MO/NuminaMath-CoT` | Open | Stage 3.5 SFT | Step-by-step Olympiad/competition math CoT |
| `AI-MO/NuminaMath-TIR` | Open | Stage 3.5 SFT | Python Tool-Integrated Reasoning for exact symbolic/numeric math verification |
| `SynthLabsAI/Big-Math-RL-Verified` | `gated=auto` | Stage 4 Math-RLVR | Verifiable exact-answer math prompts calibrated for GRPO/DAPO |
| `zwhe99/DeepMath-103K` | Open | Stage 3.5 / Stage 4 RLVR | Decontaminated Level 5–9 math with multi-path traces & rule-based reward targets |
| `simplescaling/s1K-1.1` | Open (`1,000` rows) | Stage 3.5 Polish | Ultra-curated reasoning traces for test-time scaling / budget forcing |
| `GAIR/LIMO` | Open (`817` rows) | Stage 3.5 Polish | Minimal high-signal cognitive reasoning templates |

### C. Execution-Verified Cybersecurity & Repo-Scale Agentic RL

| Dataset (HF Hub) | Access | Target Stage | Role |
|---|---|---|---|
| `sunblaze-ucb/cybergym` | Open | Stage 4 Security-RLVR | Execution-verified real-world C/C++ vulnerability & patching environments |
| `sunblaze-ucb/cybergym-e2e` | `gated=auto` | Stage 4 Security-RLVR | End-to-end vulnerability reproduction & patch verification |
| `jm-rt/arvo-cybergym-2000` | Open | Stage 4 Security-RLVR | 2,000 OSS-Fuzz/ARVO vulnerability verification tasks |
| `RISys-Lab/RedSage-CFW-Full` | Open | Stage 3.5 / Cyber Expansion | Large open cybersecurity knowledge & defense corpus |
| `secmlr/SecCodePLT-Juliet` | Open | Stage 4 Security-RLVR | Unit-tested CWE secure-coding & vulnerability patching tasks |
| `fengyao1909/SecCodePLT_Plus` | Open | Stage 4 Security-RLVR | Expanded execution-verified secure code benchmark/training split |
| `Virtue-AI-HUB/SecCodePLT` | `gated=auto` | Stage 4 Security-RLVR | Secure code generation & automated security/functional test rewards |
| `kunalkushwaha/appsec-trajectories-qwen` | Open | Stage 3.5 / 4 AppSec | Multi-turn autonomous web AppSec auditing trajectories |
| `nvidia/SWE-Zero-openhands-trajectories` | Open (`318,115` rows) | Stage 4 SWE-RL / SFT | Large-scale execution-feedback OpenHands coding trajectories |
| `R2E-Gym/R2EGym-SFT-Trajectories` | Open | Stage 4 SWE-RL / Verifier | Procedural SWE trajectories paired with hybrid execution/LLM verifier training |
| `R2E-Gym/R2E-Gym-V1` & `R2E-Gym/R2E-Gym-Subset` | Open | Stage 4 SWE-RLVR | Executable commit-derived SWE environments |
| `Agent-Ark/Toucan-1.5M` | Open | Stage 3.5 / 4 Agentic | Large-scale diverse multi-turn tool-use trajectories |
| `thoughtworks/agentic-coding-trajectories` | Open | Stage 3.5 / 4 Agentic | Unified multi-turn coding-agent trajectories |

---

## Appendix — Legacy Local Prototype Builders (Pre-Qwen3-4B Colab Pipeline)

Kept in `scripts/` for reference; **not** part of the Qwen3-4B Stage 1 -> 2 -> 3 lineage above:

| Script | Datasets Referenced | Notes |
|---|---|---|
| `scripts/build_agent_coder_20k.py` | `ise-uiuc/Magicoder-OSS-Instruct-75K`, `glaiveai/glaive-function-calling-v2` | Early local 20k/25k JSONL prototype |
| `scripts/build_gold_25k.py` | `princeton-nlp/SWE-bench_Lite` (`test`), `nvidia/OpenCodeReasoning-2` (`python`), local `data/train_25k.jsonl` (Glaive), synthetic diffs/terminal tasks | Early local 25k RTX 4070 prototype superseded by `build_agent_30k.py` |
