import functools
import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler


class BucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, bucket_size=100, shuffle=True):
        self.lengths = lengths
        self.batch_size = batch_size
        self.bucket_size = bucket_size
        self.shuffle = shuffle

    def __iter__(self):
        indices = list(range(len(self.lengths)))

        if self.shuffle:
            random.shuffle(indices)

        batches = []

        for i in range(0, len(indices), self.bucket_size):
            bucket = indices[i:i + self.bucket_size]
            bucket.sort(key=lambda x: self.lengths[x])

            for j in range(0, len(bucket), self.batch_size):
                batches.append(bucket[j:j + self.batch_size])

        if self.shuffle:
            random.shuffle(batches)

        yield from batches

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class TextDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, max_seq_len):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        self.examples = []
        self.lengths = []

        for item in hf_dataset:
            x, y = self._process(item["messages"])
            self.examples.append((x, y))
            self.lengths.append(len(x))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

    def _process(self, messages):
        tok = self.tokenizer
        if hasattr(tok, "format_messages"):
            ids = []
            labels = []
            nl_ids = tok.encode("\n", add_sos_eos=False)
            for message in messages:
                role = (message.get("role") or "user").strip()
                content = (message.get("content") or "").strip()
                header_ids = [tok.im_start_id] + tok.encode(f"{role}\n", add_sos_eos=False)
                body_ids = tok.encode(content, add_sos_eos=False) + [tok.im_end_id] + nl_ids
                msg_ids = header_ids + body_ids
                ids.extend(msg_ids)
                if role == "assistant":
                    labels.extend([-100] * len(header_ids) + body_ids)
                else:
                    labels.extend([-100] * len(msg_ids))
            if len(ids) > self.max_seq_len:
                ids = ids[:self.max_seq_len - 1] + [tok.eos_id]
                labels = labels[:self.max_seq_len - 1] + [tok.eos_id]
            return torch.tensor(ids[:-1]), torch.tensor(labels[1:])

        ids = [tok.sos_id]
        labels = [-100]

        for message in messages:
            role = message["role"]
            content = message["content"].strip()

            if role == "user":
                msg_ids = (
                    [tok.user_start_id]
                    + tok.encode(content, add_sos_eos=False)
                    + [tok.user_end_id]
                )
            else:
                msg_ids = (
                    [tok.assistant_start_id]
                    + tok.encode(content, add_sos_eos=False)
                    + [tok.assistant_end_id]
                )

            ids.extend(msg_ids)

            if role == "assistant":
                labels.extend(msg_ids)
            else:
                labels.extend([-100] * len(msg_ids))

        ids.append(tok.eos_id)
        labels.append(tok.eos_id)

        if len(ids) > self.max_seq_len:
            ids = ids[:self.max_seq_len - 1] + [tok.eos_id]
            labels = labels[:self.max_seq_len - 1] + [tok.eos_id]

        return torch.tensor(ids[:-1]), torch.tensor(labels[1:])


def collate_fn(batch, pad_id):
    inputs, labels = zip(*batch, strict=True)

    inputs = pad_sequence(inputs, padding_value=pad_id, batch_first=True)
    labels = pad_sequence(labels, padding_value=-100, batch_first=True)

    return inputs, labels


def build_packed_dataloaders(
    train_data,
    test_data,
    tokenizer,
    max_seq_len,
    batch_size=8,
    val_fraction=0.05,
):
    from .packing import PackedDataset, packed_collate_fn

    total = len(train_data)
    train_size = int((1 - val_fraction) * total)

    train_split = train_data.select(range(train_size))
    val_split = train_data.select(range(train_size, total))

    train_text_dataset = TextDataset(train_split, tokenizer, max_seq_len)
    val_text_dataset = TextDataset(val_split, tokenizer, max_seq_len)
    test_text_dataset = TextDataset(test_data, tokenizer, max_seq_len)

    train_packed = PackedDataset(train_text_dataset.examples, max_seq_len, tokenizer.pad_id)
    val_packed = PackedDataset(val_text_dataset.examples, max_seq_len, tokenizer.pad_id)
    test_packed = PackedDataset(test_text_dataset.examples, max_seq_len, tokenizer.pad_id)

    train_loader = DataLoader(train_packed, batch_size=batch_size, shuffle=True, collate_fn=packed_collate_fn)
    val_loader = DataLoader(val_packed, batch_size=batch_size, shuffle=False, collate_fn=packed_collate_fn)
    test_loader = DataLoader(test_packed, batch_size=batch_size, collate_fn=packed_collate_fn)

    return train_loader, val_loader, test_loader


def build_dataloaders(
    train_data,
    test_data,
    tokenizer,
    max_seq_len,
    batch_size=8,
    val_fraction=0.05,
    bucket_size=100,
):
    total = len(train_data)
    train_size = int((1 - val_fraction) * total)

    train_split = train_data.select(range(train_size))
    val_split = train_data.select(range(train_size, total))

    train_dataset = TextDataset(train_split, tokenizer, max_seq_len)
    val_dataset = TextDataset(val_split, tokenizer, max_seq_len)
    test_dataset = TextDataset(test_data, tokenizer, max_seq_len)

    collate = functools.partial(collate_fn, pad_id=tokenizer.pad_id)

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=BucketBatchSampler(train_dataset.lengths, batch_size, bucket_size, shuffle=True),
        collate_fn=collate,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_sampler=BucketBatchSampler(val_dataset.lengths, batch_size, bucket_size, shuffle=False),
        collate_fn=collate,
    )

    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate)

    return train_loader, val_loader, test_loader
