import argparse
import os
import tempfile
import threading

import uvicorn
import yaml

from .engine import ModelEngine
from .server import create_api_server

_DEFAULT_ALIASES = (
    "*",
    "claude-sonnet-4-5",
    "claude-opus-4-5",
    "claude-haiku-4-5",
    "gpt-4o",
    "gpt-5",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
)


def build_litellm_config(backend_base_url, model_id="qwen2.5-coder-1.5b-gold25k", api_key=None, aliases=None, master_key=None):
    alias_list = list(aliases or _DEFAULT_ALIASES)
    if model_id not in alias_list:
        alias_list.insert(0, model_id)
    model_list = [
        {
            "model_name": name,
            "litellm_params": {
                "model": f"openai/{model_id}",
                "api_base": backend_base_url,
                "api_key": api_key or "local-key",
            },
        }
        for name in alias_list
    ]
    general = {}
    if master_key:
        general["master_key"] = master_key
    else:
        general["dangerously_permit_weak_or_unset_master_key"] = True
    return {
        "model_list": model_list,
        "litellm_settings": {
            "drop_params": True,
            "disable_spend_logs": True,
            "turn_off_message_logging": True,
        },
        "general_settings": general,
    }


def write_litellm_config(path, backend_base_url, model_id="qwen2.5-coder-1.5b-gold25k", api_key=None, aliases=None, master_key=None):
    cfg = build_litellm_config(backend_base_url, model_id=model_id, api_key=api_key, aliases=aliases, master_key=master_key)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def serve_gateway(
    backend,
    host="127.0.0.1",
    port=8000,
    backend_port=8001,
    model_id="qwen2.5-coder-1.5b-gold25k",
    api_key=None,
    master_key=None,
    verbose=True,
):
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    if not master_key:
        os.environ["LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY"] = "true"
    backend_server = create_api_server(
        backend,
        host="127.0.0.1",
        port=backend_port,
        model_id=model_id,
        api_key=api_key,
        verbose=verbose,
        api_mode="openai",
    )
    b_host, b_port = backend_server.server_address
    backend_thread = threading.Thread(target=backend_server.serve_forever, daemon=True)
    backend_thread.start()

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
        cfg_path = tf.name
    write_litellm_config(
        cfg_path,
        f"http://{b_host}:{b_port}/v1",
        model_id=model_id,
        api_key=api_key,
        master_key=master_key,
    )
    os.environ["CONFIG_FILE_PATH"] = cfg_path

    from litellm.proxy import proxy_server
    import litellm

    litellm.use_chat_completions_url_for_anthropic_messages = True

    print(
        f"Serving LiteLLM Gateway (OpenAI, Claude, Gemini) on http://{host}:{port} -> OpenAI Engine http://{b_host}:{b_port}/v1",
        flush=True,
    )
    try:
        uvicorn.run(
            proxy_server.app,
            host=host,
            port=port,
            log_level="info" if verbose else "warning",
            access_log=verbose,
        )
    except KeyboardInterrupt:
        pass
    finally:
        backend_server.shutdown()
        backend_server.server_close()
        backend_thread.join(timeout=3)
        try:
            os.unlink(cfg_path)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(prog="gptmodel-gateway")
    parser.add_argument("--checkpoint", default="checkpoints/qwen2.5_coder_gold25k_best.pt")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--model-id", default="qwen2.5-coder-1.5b-gold25k")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--backend-port", type=int, default=8001)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--master-key", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    engine = ModelEngine(
        args.checkpoint,
        tokenizer_path=args.tokenizer,
        max_new_tokens=args.max_new_tokens,
        context_length=args.context_length,
        temperature=args.temperature,
    )
    serve_gateway(
        engine,
        host=args.host,
        port=args.port,
        backend_port=args.backend_port,
        model_id=args.model_id,
        api_key=args.api_key,
        master_key=args.master_key,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
