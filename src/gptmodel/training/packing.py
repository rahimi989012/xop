import torch
from torch.utils.data import Dataset


def _finalize_pack(ids, labels, doc_ids, pos_ids, max_seq_len, pad_id):
    pad_amount = max_seq_len - len(ids)

    ids = ids + [pad_id] * pad_amount
    labels = labels + [-100] * pad_amount
    doc_ids = doc_ids + [-1] * pad_amount
    pos_ids = pos_ids + [0] * pad_amount

    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(pos_ids, dtype=torch.long),
        torch.tensor(doc_ids, dtype=torch.long),
    )


def _pack_greedy(items, max_seq_len, pad_id):
    packs = []
    current_ids, current_labels, current_doc_ids, current_pos_ids = [], [], [], []
    doc_counter = 0

    for ids, labels in items:
        length = len(ids)
        if len(current_ids) + length > max_seq_len:
            packs.append(_finalize_pack(
                current_ids, current_labels, current_doc_ids, current_pos_ids, max_seq_len, pad_id,
            ))
            current_ids, current_labels, current_doc_ids, current_pos_ids = [], [], [], []
            doc_counter = 0

        current_ids.extend(ids)
        current_labels.extend(labels)
        current_doc_ids.extend([doc_counter] * length)
        current_pos_ids.extend(range(length))
        doc_counter += 1

    if current_ids:
        packs.append(_finalize_pack(current_ids, current_labels, current_doc_ids, current_pos_ids, max_seq_len, pad_id))

    return packs


def _pack_bfd(items, max_seq_len, pad_id):
    sorted_items = sorted(items, key=lambda pair: len(pair[0]), reverse=True)
    bins = []
    buckets = [[] for _ in range(max_seq_len + 1)]
    occupied_mask = 0

    for ids, labels in sorted_items:
        length = len(ids)
        masked = occupied_mask >> length
        if masked:
            rem = length + (masked & -masked).bit_length() - 1
            bin_idx = buckets[rem].pop()
            if not buckets[rem]:
                occupied_mask &= ~(1 << rem)
            b_ids, b_labels, b_doc_ids, b_pos_ids, doc_counter = bins[bin_idx]
            b_ids.extend(ids)
            b_labels.extend(labels)
            b_doc_ids.extend([doc_counter] * length)
            b_pos_ids.extend(range(length))
            bins[bin_idx] = (b_ids, b_labels, b_doc_ids, b_pos_ids, doc_counter + 1)
            new_rem = rem - length
            if new_rem > 0:
                buckets[new_rem].append(bin_idx)
                occupied_mask |= 1 << new_rem
        else:
            bin_idx = len(bins)
            bins.append((
                list(ids),
                list(labels),
                [0] * length,
                list(range(length)),
                1,
            ))
            new_rem = max_seq_len - length
            if new_rem > 0:
                buckets[new_rem].append(bin_idx)
                occupied_mask |= 1 << new_rem

    return [
        _finalize_pack(b_ids, b_labels, b_doc_ids, b_pos_ids, max_seq_len, pad_id)
        for b_ids, b_labels, b_doc_ids, b_pos_ids, _ in bins
    ]


def pack_sequences(examples, max_seq_len, pad_id, strategy="ffd"):
    items = []
    for ids, labels in examples:
        ids = ids.tolist() if torch.is_tensor(ids) else list(ids)
        labels = labels.tolist() if torch.is_tensor(labels) else list(labels)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            labels = labels[:max_seq_len]
        if ids:
            items.append((ids, labels))

    if not items:
        return []
    if strategy == "greedy":
        return _pack_greedy(items, max_seq_len, pad_id)
    return _pack_bfd(items, max_seq_len, pad_id)


class PackedDataset(Dataset):
    def __init__(self, examples, max_seq_len, pad_id, strategy="ffd"):
        self.packs = pack_sequences(examples, max_seq_len, pad_id, strategy=strategy)

    def __len__(self):
        return len(self.packs)

    def __getitem__(self, idx):
        return self.packs[idx]


def packed_collate_fn(batch):
    input_ids = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    position_ids = torch.stack([b[2] for b in batch])
    document_ids = torch.stack([b[3] for b in batch])

    return input_ids, labels, position_ids, document_ids


def packing_stats(examples, max_seq_len, strategy="ffd"):
    total_real_tokens = sum(min(len(ids), max_seq_len) for ids, _ in examples)
    n_packs = len(pack_sequences(examples, max_seq_len, pad_id=0, strategy=strategy))
    packed_capacity = n_packs * max_seq_len

    unpacked_capacity = len(examples) * max_seq_len

    return {
        "real_tokens": total_real_tokens,
        "n_examples": len(examples),
        "n_packs": n_packs,
        "packed_capacity": packed_capacity,
        "packed_utilization": total_real_tokens / packed_capacity if packed_capacity else 0.0,
        "unpacked_capacity": unpacked_capacity,
        "unpacked_utilization": total_real_tokens / unpacked_capacity if unpacked_capacity else 0.0,
    }
