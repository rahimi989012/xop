import json
import sys
from pathlib import Path


class LLMProvider:
    def generate(self, prompt):
        raise NotImplementedError

    def chat(self, messages):
        raise NotImplementedError


def _ensure_gptpkg_on_path():
    gptpkg_dir = str(Path(__file__).resolve().parents[1] / "gptpkg")
    if gptpkg_dir not in sys.path:
        sys.path.insert(0, gptpkg_dir)


class LocalGPTProvider(LLMProvider):
    def __init__(
        self,
        checkpoint_path=None,
        tokenizer_model_path=None,
        draft_checkpoint_path=None,
        device=None,
        max_new_tokens=256,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        min_p=None,
        repetition_penalty=1.2,
        num_draft_tokens=4,
        quantized=False,
        offload=False,
        prefetch_depth=1,
        use_prefix_cache=True,
        prefix_page_size=16,
        expert_offload=False,
        nvme_dir=None,
        chat_format=True,
        stop_on_assistant_end=True,
        logits_processor=None,
        model=None,
        tokenizer=None,
    ):
        _ensure_gptpkg_on_path()

        from gptmodel.checkpoint import load_gpt_model, load_gpt_model_safetensors
        from gptmodel.tokenizer import Tokenizer
        from gptmodel.utils import get_device

        self.device = device or get_device()

        if model is not None:
            self.model = model.to(self.device)
            self.tokenizer = tokenizer
        else:
            if tokenizer_model_path is None:
                tokenizer_model_path = Path(checkpoint_path).parent / "sp.model"

            self.tokenizer = Tokenizer.load(str(tokenizer_model_path))

            load_device = "cpu" if (offload or nvme_dir) else self.device

            if quantized:
                from gptmodel.quantize import load_quantized_model

                self.model = load_quantized_model(str(checkpoint_path), load_device)
            elif str(checkpoint_path).endswith(".safetensors"):
                self.model = load_gpt_model_safetensors(str(checkpoint_path), load_device)
            else:
                self.model = load_gpt_model(str(checkpoint_path), load_device)

        self.draft_model = None
        if draft_checkpoint_path:
            if str(draft_checkpoint_path).endswith(".safetensors"):
                self.draft_model = load_gpt_model_safetensors(str(draft_checkpoint_path), load_device)
            else:
                self.draft_model = load_gpt_model(str(draft_checkpoint_path), load_device)

        self.expert_offloader = None
        self.layer_offloader = None
        self.nvme_offloader = None

        if nvme_dir:
            from gptmodel.nvme import export_model_to_nvme, offload_model_nvme

            export_model_to_nvme(self.model, nvme_dir)
            self.nvme_offloader = offload_model_nvme(
                self.model, nvme_dir, device=self.device, prefetch_depth=prefetch_depth
            )
        else:
            if expert_offload:
                from gptmodel.expert_offload import offload_experts

                self.expert_offloader = offload_experts(self.model, device=self.device)

            if offload:
                from gptmodel.offload import offload_model

                exclude = None
                if self.expert_offloader is not None and self.expert_offloader.active:
                    from gptmodel.expert_offload import moe_param_ids

                    exclude = moe_param_ids(self.model)

                self.layer_offloader = offload_model(
                    self.model,
                    device=self.device,
                    prefetch_depth=prefetch_depth,
                    exclude_param_ids=exclude,
                )

        self.max_new_tokens = max_new_tokens
        self.num_draft_tokens = num_draft_tokens
        self.chat_format = chat_format
        self.logits_processor = logits_processor
        self._grammar_schema = None
        self._grammar_tokenizer_key = None
        self.stop_ids = (
            [self.tokenizer.assistant_end_id] if stop_on_assistant_end else None
        )
        self.sampling_kwargs = {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
        }

        self._prefix_generator = None
        if use_prefix_cache and self.model.window_size is None and self.draft_model is None:
            from gptmodel.prefix_cache import PrefixedGenerator

            self._prefix_generator = PrefixedGenerator(
                self.model, self.tokenizer, page_size=prefix_page_size
            )

    @property
    def context_tokens(self):
        return getattr(self.model, "max_length", None)

    def install_grammar(self, schema):
        from .grammar import GrammarMask, grammar_processor

        self._grammar_schema = schema
        if schema is None:
            self.logits_processor = None
            return
        key = repr(schema)
        if getattr(self, "_grammar_key", None) != key:
            self._grammar_mask = GrammarMask(schema, self.tokenizer)
            self._grammar_key = key
        self.logits_processor = grammar_processor(self._grammar_mask)

    def install_xgrammar(self, valid_tools=None):
        from gptmodel.xgrammar import GrammarLogitsProcessor, ToolCallGrammar
        grammar = ToolCallGrammar(valid_tools=valid_tools)
        self.logits_processor = GrammarLogitsProcessor(self.tokenizer, grammar=grammar)

    def enable_ttt(self, rank=4, alpha=8.0, lr=1e-3):
        from gptmodel.ttt import PolicyOfThoughtsTrainer, TransientAdapterManager
        TransientAdapterManager.attach(self.model, rank=rank, alpha=alpha)
        self._ttt_trainer = PolicyOfThoughtsTrainer(self.model, lr=lr, tokenizer=self.tokenizer)

    def disable_ttt(self):
        from gptmodel.ttt import TransientAdapterManager
        TransientAdapterManager.detach(self.model)
        self._ttt_trainer = None

    def adapt_from_execution(self, prompt, candidate, success, steps=3):
        if getattr(self, "_ttt_trainer", None) is not None:
            return self._ttt_trainer.adapt_from_execution(prompt, candidate, success=success, steps=steps)
        return 0.0

    def _predict(self, prompt):
        from gptmodel.generation import predict, speculative_predict

        kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            stop_ids=self.stop_ids,
            **self.sampling_kwargs,
        )

        if getattr(self.model, "num_mtp_depth", 0) > 0 and self.draft_model is None:
            from gptmodel.generation import build_prompt, generate_mtp_speculative
            prompt_ids = build_prompt(self.tokenizer, prompt, self.device)
            gen = generate_mtp_speculative(self.model, self.tokenizer, prompt_ids, **kwargs)
            return self.tokenizer.decode(gen)

        if self.draft_model is not None:
            return speculative_predict(
                self.model,
                self.draft_model,
                self.tokenizer,
                prompt,
                self.device,
                num_draft_tokens=self.num_draft_tokens,
                **kwargs,
            )

        if self._prefix_generator is not None:
            from gptmodel.prefix_cache import predict_with_cache

            return predict_with_cache(
                self.model,
                self.tokenizer,
                prompt,
                self.device,
                generator=self._prefix_generator,
                logits_processor=self.logits_processor,
                **kwargs,
            )

        return predict(
            self.model,
            self.tokenizer,
            prompt,
            self.device,
            logits_processor=self.logits_processor,
            **kwargs,
        )

    def _render(self, messages):
        if not self.chat_format:
            return "\n\n".join(m.get("content", "") for m in messages)
        prompt = ""
        pending_system = []
        for m in messages:
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if role == "system":
                pending_system.append(content)
                continue
            if role == "assistant":
                prompt += f"<assistant>{content}</assistant>"
                continue
            if pending_system:
                content = "\n\n".join(pending_system + [content])
                pending_system = []
            prompt += f"<user>{content}</user>"
        if pending_system:
            prompt = "<user>" + "\n\n".join(pending_system) + "</user>" + prompt
        if not prompt.endswith("</assistant>"):
            prompt += "<assistant>"
        return prompt

    def generate(self, prompt):
        return self._predict(self._render([{"role": "user", "content": prompt}]))

    def chat(self, messages):
        return self._predict(self._render(messages))


class NotebookModelProvider(LLMProvider):
    def __init__(self, generate_fn):
        self._generate_fn = generate_fn

    def generate(self, prompt):
        return self._generate_fn(prompt)

    def chat(self, messages):
        prompt = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return self._generate_fn(prompt)


class FakeProvider(LLMProvider):
    def __init__(self, script):
        self.script = list(script)

    def generate(self, prompt):
        if self.script:
            return self.script.pop(0)
        return json.dumps({"type": "final", "content": "done"})

    def chat(self, messages):
        return self.generate(messages[-1]["content"])
