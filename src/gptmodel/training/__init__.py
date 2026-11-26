from .data import BucketBatchSampler, TextDataset, build_dataloaders, build_packed_dataloaders, collate_fn
from .data_sources import (
    load_coding_agent_mixture,
    load_magicoder,
    load_ultrachat,
    load_xlam,
    magicoder_to_conversations,
    synthetic_tool_conversations,
    write_corpus_from_messages,
    xlam_to_conversations,
)
from .diffusion import MaskedDiffusionScheduler
from .dpo import PreferenceDataset, build_dpo_example, compute_sequence_logprobs, dpo_loss, train_dpo
from .grpo import GRPOTrainer, compute_group_advantages, grpo_loss, rule_based_json_reward, rule_based_syntax_reward
from .packing import PackedDataset, pack_sequences, packed_collate_fn, packing_stats
from .trainer import (
    build_optimizer_and_scheduler,
    compute_loss,
    evaluate,
    fit,
    resolve_amp,
    train_epoch,
)
from .ttt import PolicyOfThoughtsTrainer, TransientAdapterManager
from .zero import OffloadAdamW, build_offload_optimizer
