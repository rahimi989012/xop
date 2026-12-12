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
from .dpo import (
    PreferenceDataset,
    build_dpo_example,
    compute_sequence_logprobs,
    dpo_loss,
    orpo_loss,
    simpo_loss,
    train_dpo,
    train_preference,
)
from .grpo import (
    GRPOTrainer,
    compute_dr_grpo_advantages,
    compute_group_advantages,
    dapo_loss,
    grpo_loss,
    gspo_loss,
    has_reward_variance,
    rule_based_json_reward,
    rule_based_syntax_reward,
    rule_based_tool_call_reward,
)
from .optimizers import AdamMini, ApolloMini, MuonHybrid
from .packing import PackedDataset, pack_sequences, packed_collate_fn, packing_stats
from .peft import (
    DEFAULT_PEFT_TARGETS,
    LoRALinear,
    apply_peft,
    build_peft_param_groups,
    export_merged_state_dict,
    has_peft_adapters,
    load_peft_adapter_state_dict,
    merge_peft_weights,
    peft_adapter_state_dict,
)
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
