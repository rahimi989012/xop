import heapq
import json
import os
import re
from collections import Counter

SPECIAL_SYMBOLS = ["<sep>", "<user>", "</user>", "<assistant>", "</assistant>"]

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"

BASE_SPECIALS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN] + SPECIAL_SYMBOLS

BYTE_OFFSET = len(BASE_SPECIALS)

BYTE_TOKENS = [f"<0x{i:02X}>" for i in range(256)]

_SPECIAL_RE = re.compile(
    "(" + "|".join(re.escape(s) for s in sorted(BASE_SPECIALS, key=len, reverse=True)) + ")"
)

_WORD_RE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


class Tokenizer:
    def __init__(self, vocab, merges):
        self.vocab = list(vocab)
        self.merges = [tuple(m) for m in merges]

        self.piece_to_id = {p: i for i, p in enumerate(self.vocab)}
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}

        self.byte_to_id = {i: BYTE_OFFSET + i for i in range(256)}
        self.id_to_byte = {BYTE_OFFSET + i: i for i in range(256)}

        self.pad_id = self.piece_to_id[PAD_TOKEN]
        self.unk_id = self.piece_to_id[UNK_TOKEN]
        self.sos_id = self.piece_to_id[BOS_TOKEN]
        self.eos_id = self.piece_to_id[EOS_TOKEN]
        self.sep_id = self.piece_to_id["<sep>"]
        self.user_start_id = self.piece_to_id["<user>"]
        self.user_end_id = self.piece_to_id["</user>"]
        self.assistant_start_id = self.piece_to_id["<assistant>"]
        self.assistant_end_id = self.piece_to_id["</assistant>"]

        self.special_ids = (
            self.pad_id, self.sos_id, self.eos_id, self.sep_id,
            self.user_start_id, self.user_end_id,
            self.assistant_start_id, self.assistant_end_id,
        )

        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    @classmethod
    def load(cls, model_path):
        with open(model_path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["vocab"], data["merges"])

    @classmethod
    def train(
        cls,
        corpus_path,
        model_prefix,
        vocab_size=32000,
        force=False,
        byte_fallback=True,
    ):
        model_path = model_prefix + ".model"

        if force or not os.path.exists(model_path):
            with open(corpus_path, encoding="utf-8") as f:
                text = f.read()

            word_counts = Counter()
            for segment in _SPECIAL_RE.split(text):
                if not segment:
                    continue
                if _SPECIAL_RE.fullmatch(segment):
                    continue
                for word in _WORD_RE.findall(segment):
                    word_counts[word] += 1

            vocab = list(BASE_SPECIALS)
            if byte_fallback:
                vocab = vocab + BYTE_TOKENS

            alphabet = set()
            for word in word_counts:
                alphabet.update(word)
            vocab_set = set(vocab)
            vocab.extend(ch for ch in sorted(alphabet) if ch not in vocab_set)

            merges = []
            symbols = {word: list(word) for word in word_counts}

            pair_counts = Counter()
            pair_to_words = {}

            for word, freq in word_counts.items():
                parts = symbols[word]
                for i in range(len(parts) - 1):
                    pair = (parts[i], parts[i + 1])
                    pair_counts[pair] += freq
                    pair_to_words.setdefault(pair, set()).add(word)

            def _rev_key(pair):
                def inv(s):
                    return tuple(-ord(c) for c in s) + (1,)

                return (inv(pair[0]), inv(pair[1]))

            rev_to_pair = {}

            def push(pair, count):
                key = _rev_key(pair)
                rev_to_pair[key] = pair
                heapq.heappush(heap, (-count, key))

            heap = []
            for pair, count in pair_counts.items():
                if count >= 2:
                    push(pair, count)

            target = max(vocab_size, len(vocab))

            def merge_word(word, pair):
                parts = symbols[word]
                merged = []
                i = 0
                n = len(parts)
                while i < n:
                    if i < n - 1 and parts[i] == pair[0] and parts[i + 1] == pair[1]:
                        merged.append(pair[0] + pair[1])
                        i += 2
                    else:
                        merged.append(parts[i])
                        i += 1
                symbols[word] = merged

            def reindex_word(word, freq, old_pairs, new_pairs):
                for p in old_pairs:
                    pair_counts[p] -= freq
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    words = pair_to_words.get(p)
                    if words is not None:
                        words.discard(word)
                for p in new_pairs:
                    pair_counts[p] += freq
                    pair_to_words.setdefault(p, set()).add(word)
                    if pair_counts[p] >= 2:
                        push(p, pair_counts[p])

            while len(vocab) < target:
                if not pair_counts:
                    break

                best = None
                while heap:
                    neg_count, key = heapq.heappop(heap)
                    pair = rev_to_pair.get(key)
                    if pair is None:
                        continue
                    count = pair_counts.get(pair)
                    if count is None or count < 2:
                        rev_to_pair.pop(key, None)
                        continue
                    if count == -neg_count:
                        best = pair
                        break
                    push(pair, count)
                if best is None:
                    break

                merges.append(best)
                vocab.append(best[0] + best[1])

                for word in list(pair_to_words[best]):
                    freq = word_counts[word]
                    parts = symbols[word]
                    old_pairs = [
                        (parts[i], parts[i + 1]) for i in range(len(parts) - 1)
                    ]

                    merge_word(word, best)

                    parts = symbols[word]
                    new_pairs = [
                        (parts[i], parts[i + 1]) for i in range(len(parts) - 1)
                    ]

                    reindex_word(word, freq, old_pairs, new_pairs)

                pair_counts.pop(best, None)
                pair_to_words.pop(best, None)

            with open(model_path, "w", encoding="utf-8") as f:
                json.dump({"vocab": vocab, "merges": [list(m) for m in merges]}, f, ensure_ascii=False)

        return cls.load(model_path)

    def _encode_word(self, word):
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        symbols = []
        for ch in word:
            if ch in self.piece_to_id:
                symbols.append(ch)
            else:
                for b in ch.encode("utf-8"):
                    symbols.append(BYTE_TOKENS[b])

        while len(symbols) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(symbols) - 1):
                rank = self.merge_ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_idx < 0:
                break
            symbols = (
                symbols[:best_idx]
                + [symbols[best_idx] + symbols[best_idx + 1]]
                + symbols[best_idx + 2:]
            )

        ids = [self.piece_to_id[s] for s in symbols]
        if len(self._cache) < 100000:
            self._cache[word] = ids
        return ids

    def encode(self, text, add_sos_eos=True):
        ids = []
        for segment in _SPECIAL_RE.split(text):
            if not segment:
                continue
            if _SPECIAL_RE.fullmatch(segment):
                ids.append(self.piece_to_id[segment])
                continue
            for word in _WORD_RE.findall(segment):
                ids.extend(self._encode_word(word))

        if add_sos_eos:
            return [self.sos_id] + ids + [self.eos_id]

        return ids

    def decode(self, ids, skip_special=True):
        chunks = []
        for i in ids:
            if i in self.id_to_byte:
                chunks.append(bytes([self.id_to_byte[i]]))
                continue
            piece = self.vocab[i] if 0 <= i < len(self.vocab) else ""
            if skip_special and i in self.special_ids:
                continue
            if i == self.unk_id:
                continue
            chunks.append(piece.encode("utf-8"))
        return b"".join(chunks).decode("utf-8", errors="replace")


def format_chat(messages):
    text = ""

    for message in messages:
        role = message["role"]
        content = message["content"]

        if role == "user":
            text += "User: " + content.strip() + "\n"
        elif role == "assistant":
            text += "Assistant: " + content.strip() + "\n"

    return text.strip()


def write_corpus_from_ultrachat(train_data, path):
    with open(path, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(format_chat(item["messages"]) + "\n")
