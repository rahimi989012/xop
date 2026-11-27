# Project instructions

## Coding style

- No comments, no docstrings.
- Use compiled Rust `tokenizers` and `safetensors` for tokenization/weights, Rust `llguidance` for constrained tool-schema decoding, `fastapi`/`uvicorn`/`sse-starlette`/`openai`/`anthropic` + LiteLLM Proxy (`gptmodel-gateway`) for multi-provider serving (OpenAI, Claude, Gemini), and `json-repair`/`jiter` for tolerant tool JSON parsing.

## Test commands

- Run all tests: `.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Individual test scripts: `.venv\Scripts\python.exe tests\test_api_server.py` (and any `tests\test_*.py`)

## Architecture

- `src/gptmodel/core/`: Transformer model, MoE, sparse/linear layers, weight checkpoints, and donor transplanting.
- `src/gptmodel/tokenization/`: Rust `tokenizers` BPE backend, dedicated atomic `ControlTokens`, and legacy SentencePiece `Tokenizer`.
- `src/gptmodel/training/`: Multi-role `TextDataset`, packing, DPO, GRPO, TTT, ZeRO, and trainer.
- `src/gptmodel/inference/`: Generation (`generate`, `generate_events`), sampling, decoders, KV cache, quantization, offload, and schema FSM `AtomicToolSchemaProcessor`.
- `src/gptmodel/serving/`: `ModelEngine`, protocol translators, and FastAPI/Uvicorn 3-way server (`gptmodel-serve`) built with official `openai` and `anthropic` Pydantic schemas + `sse-starlette`.
- `scripts/`, `benchmarks/`, `tests/`, `checkpoints/`, `data/`.

## Forbidden operations

- Never run `git push --force` or `git push -f`.
- Never modify files outside the configured workspace.
- Don't add new third-party dependencies without saying so first.
