import heapq
import json
import os
import re
from collections import Counter
from pathlib import Path

from tokenizers import AddedToken
from tokenizers import Tokenizer as RustTokenizer

from .control_tokens import ControlTokens, DEFAULT_CONTROL_TOKENS

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
SEP_TOKEN = "<sep>"
BASE_SPECIALS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, SEP_TOKEN]
SPECIAL_SYMBOLS = ["<user>", "</user>", "<assistant>", "</assistant>"]
_ALL_SPECIALS = BASE_SPECIALS + SPECIAL_SYMBOLS
BYTE_OFFSET = len(_ALL_SPECIALS)
BYTE_TOKENS = [f"<0x{b:02X}>" for b in range(256)]

_SPECIAL_RE = re.compile("(" + "|".join(re.escape(s) for s in _ALL_SPECIALS) + ")")
_WORD_RE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
_QWEN_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
    r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class _NegPair:
    __slots__ = ("pair",)

    def __init__(self, pair):
        self.pair = pair

    def __lt__(self, other):
        return self.pair > other.pair

    def __eq__(self, other):
        return self.pair == other.pair


class Tokenizer:
    def __init__(self, vocab, merges):
        self.vocab = list(vocab)
        self.piece_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {pair: idx for idx, pair in enumerate(self.merges)}
        self.pad_id = self.piece_to_id[PAD_TOKEN]
        self.unk_id = self.piece_to_id[UNK_TOKEN]
        self.sos_id = self.piece_to_id[BOS_TOKEN]
        self.eos_id = self.piece_to_id[EOS_TOKEN]
        self.sep_id = self.piece_to_id.get(SEP_TOKEN, self.pad_id)
        self.user_start_id = self.piece_to_id["<user>"]
        self.user_end_id = self.piece_to_id["</user>"]
        self.assistant_start_id = self.piece_to_id["<assistant>"]
        self.assistant_end_id = self.piece_to_id["</assistant>"]
        self.special_ids = {self.piece_to_id[s] for s in _ALL_SPECIALS if s in self.piece_to_id}
        self._byte_id_map = {
            self.piece_to_id[tok]: b for b, tok in enumerate(BYTE_TOKENS) if tok in self.piece_to_id
        }
        self._word_cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    @classmethod
    def train(cls, corpus_path, model_prefix, vocab_size=8000, force=False):
        model_path = f"{model_prefix}.model"
        if not force and os.path.exists(model_path):
            return cls.load(model_path)

        with open(corpus_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        word_counts = Counter()
        for part in _SPECIAL_RE.split(raw_text):
            if not part or part in _ALL_SPECIALS:
                continue
            for m in _WORD_RE.finditer(part):
                word_counts[m.group(0)] += 1

        vocab = list(_ALL_SPECIALS) + list(BYTE_TOKENS)
        alphabet = set()
        for w in word_counts:
            alphabet.update(w)
        known = set(vocab)
        vocab.extend(ch for ch in sorted(alphabet) if ch not in known)

        symbols = [list(w) for w in word_counts]
        counts = [word_counts[w] for w in word_counts]

        pair_counts = Counter()
        pair_words = {}
        for wid, parts in enumerate(symbols):
            c = counts[wid]
            for i in range(len(parts) - 1):
                pair = (parts[i], parts[i + 1])
                pair_counts[pair] += c
                pair_words.setdefault(pair, set()).add(wid)

        heap = [(-cnt, _NegPair(pair)) for pair, cnt in pair_counts.items() if cnt >= 2]
        heapq.heapify(heap)

        merges = []
        target = max(int(vocab_size), len(vocab))

        while len(vocab) < target:
            best = None
            while heap:
                neg_cnt, wp = heapq.heappop(heap)
                cur = pair_counts.get(wp.pair, 0)
                if cur >= 2 and -neg_cnt == cur:
                    best = wp.pair
                    break
            if best is None:
                break

            a, b = best
            merged_tok = a + b
            merges.append(best)
            vocab.append(merged_tok)

            affected = list(pair_words.pop(best, ()))
            pair_counts[best] = 0
            dirty = set()

            for wid in affected:
                parts = symbols[wid]
                if len(parts) < 2:
                    continue
                c = counts[wid]
                for i in range(len(parts) - 1):
                    old_p = (parts[i], parts[i + 1])
                    pair_counts[old_p] -= c
                    if old_p != best:
                        dirty.add(old_p)
                        s = pair_words.get(old_p)
                        if s is not None:
                            s.discard(wid)

                new_parts = []
                i = 0
                while i < len(parts):
                    if i + 1 < len(parts) and parts[i] == a and parts[i + 1] == b:
                        new_parts.append(merged_tok)
                        i += 2
                    else:
                        new_parts.append(parts[i])
                        i += 1
                symbols[wid] = new_parts

                for i in range(len(new_parts) - 1):
                    np = (new_parts[i], new_parts[i + 1])
                    pair_counts[np] += c
                    pair_words.setdefault(np, set()).add(wid)
                    dirty.add(np)

            for p in dirty:
                cnt = pair_counts.get(p, 0)
                if cnt >= 2:
                    heapq.heappush(heap, (-cnt, _NegPair(p)))

        tok = cls(vocab, merges)
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        with open(model_path, "w", encoding="utf-8") as f:
            json.dump({"vocab": vocab, "merges": merges}, f)
        return tok

    @classmethod
    def load(cls, model_path):
        with open(model_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["vocab"], data["merges"])

    def _bpe(self, word_str):
        cached = self._word_cache.get(word_str)
        if cached is not None:
            return cached
        parts = list(word_str)
        while len(parts) > 1:
            best_pair = None
            best_rank = None
            for i in range(len(parts) - 1):
                pair = (parts[i], parts[i + 1])
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_parts = []
            i = 0
            while i < len(parts):
                if i + 1 < len(parts) and parts[i] == a and parts[i + 1] == b:
                    new_parts.append(merged)
                    i += 2
                else:
                    new_parts.append(parts[i])
                    i += 1
            parts = new_parts

        ids = []
        for piece in parts:
            pid = self.piece_to_id.get(piece)
            if pid is not None:
                ids.append(pid)
            else:
                for b in piece.encode("utf-8"):
                    ids.append(BYTE_OFFSET + b)
        if len(self._word_cache) < 200000:
            self._word_cache[word_str] = ids
        return ids

    def encode(self, text, add_sos_eos=False):
        ids = []
        for part in _SPECIAL_RE.split(text):
            if not part:
                continue
            if part in self.piece_to_id and part in _ALL_SPECIALS:
                ids.append(self.piece_to_id[part])
                continue
            for m in _WORD_RE.finditer(part):
                ids.extend(self._bpe(m.group(0)))
        if add_sos_eos:
            return [self.sos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_special=True):
        out_parts = []
        byte_buf = bytearray()

        def flush_bytes():
            if byte_buf:
                out_parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if tid < 0 or tid >= len(self.vocab):
                continue
            if tid in self.special_ids:
                if skip_special:
                    continue
                flush_bytes()
                out_parts.append(self.vocab[tid])
                continue
            if tid in self._byte_id_map:
                byte_buf.append(self._byte_id_map[tid])
            else:
                flush_bytes()
                out_parts.append(self.vocab[tid])
        flush_bytes()
        return "".join(out_parts)

    def convert_id_to_token(self, tid):
        if 0 <= tid < len(self.vocab):
            return self.vocab[tid]
        return UNK_TOKEN


def _compile_rust_tokenizer(rust_tok):
    return rust_tok.compile() if hasattr(rust_tok, "compile") else rust_tok


class QwenTokenizer:
    def __init__(self, rust_tokenizer, control=DEFAULT_CONTROL_TOKENS):
        self._tok = _compile_rust_tokenizer(rust_tokenizer)
        self.control = control

        self.pad_id = self._resolve_id(control.endoftext, control.pad_id)
        self.sos_id = self._resolve_id(control.im_start, control.sos_id)
        self.eos_id = self._resolve_id(control.im_end, control.eos_id)
        self.user_start_id = self.sos_id
        self.user_end_id = self.eos_id
        self.assistant_start_id = self.sos_id
        self.assistant_end_id = self.eos_id
        self.im_start_id = self.sos_id
        self.im_end_id = self.eos_id
        self.tool_call_start_id = self._resolve_id(control.tool_call_start, control.tool_call_start_id)
        self.tool_call_end_id = self._resolve_id(control.tool_call_end, control.tool_call_end_id)
        self.think_start_id = self._resolve_id(control.think_start, control.think_start_id)
        self.think_end_id = self._resolve_id(control.think_end, control.think_end_id)
        self.tool_response_start_id = self._resolve_id(control.tool_response_start, control.tool_response_start_id)
        self.tool_response_end_id = self._resolve_id(control.tool_response_end, control.tool_response_end_id)

        self.added_tokens = {
            tok_str: tid
            for tid, tok_obj in self._tok.get_added_tokens_decoder().items()
            for tok_str in [tok_obj.content]
        }
        self.vocab = self._tok.get_vocab(with_added_tokens=True)
        self.inv_vocab = {idx: tok for tok, idx in self.vocab.items()}
        self.special_token_ids = {
            tid
            for tid, tok_obj in self._tok.get_added_tokens_decoder().items()
            if tok_obj.content.startswith("<|") and tok_obj.content.endswith("|>")
        }
        self._tool_tag_ids = {self.tool_call_start_id, self.tool_call_end_id}

    def _resolve_id(self, token_str, fallback):
        tid = self._tok.token_to_id(token_str)
        return fallback if tid is None else int(tid)

    @property
    def vocab_size(self):
        return self._tok.get_vocab_size(with_added_tokens=True)

    @classmethod
    def _ensure_control_tokens(cls, rust_tok, control, register_atomic=True):
        compiled = _compile_rust_tokenizer(rust_tok)
        existing_added = {t.content for t in compiled.get_added_tokens_decoder().values()}
        vocab = compiled.get_vocab(with_added_tokens=True)
        core_specials = [
            control.endoftext,
            control.im_start,
            control.im_end,
            control.tool_call_start,
            control.tool_call_end,
        ]
        if register_atomic:
            core_specials.extend([
                control.think_start,
                control.think_end,
                control.tool_response_start,
                control.tool_response_end,
            ])
        to_add = []
        for s in core_specials:
            if s not in existing_added and s not in vocab:
                to_add.append(AddedToken(s, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True))
        if to_add and hasattr(rust_tok, "add_special_tokens"):
            rust_tok.add_special_tokens(to_add)
            return _compile_rust_tokenizer(rust_tok)
        return compiled

    @classmethod
    def load(cls, dir_or_file, control=DEFAULT_CONTROL_TOKENS, register_atomic=True):
        p = Path(dir_or_file)
        if p.is_dir():
            vocab_p = p / "vocab.json"
            merges_p = p / "merges.txt"
            tok_p = p / "tokenizer.json"
        else:
            vocab_p = p.parent / "vocab.json"
            merges_p = p.parent / "merges.txt"
            tok_p = p if p.name == "tokenizer.json" else p.parent / "tokenizer.json"

        rust_tok = None
        if tok_p.exists():
            with open(tok_p, "r", encoding="utf-8") as f:
                t_data = json.load(f)
            if isinstance(t_data, dict) and isinstance(t_data.get("model"), dict):
                rust_tok = RustTokenizer.from_file(str(tok_p))

        if rust_tok is None:
            from tokenizers.decoders import ByteLevel as ByteLevelDecoder
            from tokenizers.models import BPE
            from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
            from tokenizers.pre_tokenizers import Sequence as PreTokenizerSequence
            from tokenizers.pre_tokenizers import Split

            bpe_model = BPE.from_file(str(vocab_p), str(merges_p))
            rust_tok = RustTokenizer(bpe_model)
            rust_tok.pre_tokenizer = PreTokenizerSequence([
                Split(_QWEN_SPLIT_REGEX, behavior="isolated", invert=False),
                ByteLevelPreTokenizer(add_prefix_space=False, use_regex=False),
            ])
            rust_tok.decoder = ByteLevelDecoder()
            if tok_p.exists():
                with open(tok_p, "r", encoding="utf-8") as f:
                    t_data = json.load(f)
                added_objs = []
                for a in sorted(t_data.get("added_tokens", []), key=lambda x: x.get("id", 0)):
                    content = a["content"]
                    is_sp = bool(a.get("special")) or (content.startswith("<|") and content.endswith("|>"))
                    added_objs.append(
                        AddedToken(content, single_word=False, lstrip=False, rstrip=False, normalized=False, special=is_sp)
                    )
                if added_objs:
                    rust_tok.add_tokens(added_objs)

        rust_tok = cls._ensure_control_tokens(rust_tok, control, register_atomic=register_atomic)
        return cls(rust_tok, control=control)

    def encode(self, text, add_sos_eos=False):
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_sos_eos:
            return [self.sos_id] + list(ids) + [self.eos_id]
        return list(ids)

    def decode(self, ids, skip_special=True):
        clean_ids = [int(i) for i in ids]
        if not skip_special:
            return self._tok.decode(clean_ids, skip_special_tokens=False)
        filtered = [i for i in clean_ids if i not in self.special_token_ids]
        return self._tok.decode(filtered, skip_special_tokens=False)

    def convert_id_to_token(self, tid):
        return self._tok.id_to_token(int(tid)) or ""

    def format_messages(self, messages, add_generation_prompt=True):
        ids = []
        for m in messages:
            role = (m.get("role") or "user").strip()
            content = (m.get("content") or "").strip()
            ids.append(self.im_start_id)
            ids.extend(self.encode(f"{role}\n", add_sos_eos=False))
            if content:
                ids.extend(self.encode(content, add_sos_eos=False))
            ids.append(self.im_end_id)
            ids.extend(self.encode("\n", add_sos_eos=False))
        if add_generation_prompt:
            ids.append(self.im_start_id)
            ids.extend(self.encode("assistant\n", add_sos_eos=False))
        return ids


def format_chat(messages):
    lines = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "").strip()
        prefix = "User" if role == "user" else "Assistant"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def write_corpus_from_ultrachat(dataset, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in dataset:
            for msg in item["messages"]:
                role = msg["role"]
                content = msg["content"].strip()
                tag = "user" if role == "user" else "assistant"
                f.write(f"<{tag}>{content}</{tag}>")
            f.write("\n")
