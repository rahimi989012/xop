from .checkpoint import (
    load_gpt_model,
    load_gpt_model_safetensors,
    model_config_dict,
    save_checkpoint,
    save_model_safetensors,
)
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
from .dpo import (
    PreferenceDataset,
    build_dpo_example,
    compute_sequence_logprobs,
    dpo_loss,
    train_dpo,
)
from .expert_offload import ExpertOffloader, moe_param_ids, offload_experts
from .fp8 import (
    FP8Linear,
    fp8_quantization_error,
    load_fp8_model,
    quantize_model_fp8,
    save_fp8_model,
)
from .generation import (
    Beam,
    beam_search,
    build_prompt,
    chat,
    generate,
    generate_stream,
    predict,
    predict_beam,
    predict_stream,
    speculative_chat,
    speculative_generate,
    speculative_predict,
)
from .grpo import (
    GRPOTrainer,
    compute_group_advantages,
    grpo_loss,
    rule_based_json_reward,
    rule_based_syntax_reward,
)
from .medusa import MedusaHead, MedusaModel, medusa_generate
from .batching import ContinuousBatchEngine, SequenceState
from .model import (
    GPT,
    GPTBlock,
    Mamba2Block,
    MultiHeadLatentAttention,
    MultiHeadSelfAttention,
    RotaryEmbedding,
    SwiGLU,
    build_model,
    initialize_weights,
)
from .moe import DeepSeekMoE, MoEFeedForward
from .nvme import (
    NvmeTieredOffloader,
    export_model_to_nvme,
    load_model_from_nvme,
    offload_model_nvme,
)
from .offload import LayerwiseOffloader, offload_model, plan_prefetch
from .packing import PackedDataset, pack_sequences, packed_collate_fn, packing_stats
from .prefix_cache import PagedPrefixCache, PrefixedGenerator, predict_with_cache
from .quantize import (
    QuantizedLinear,
    dequantize_model,
    load_quantized_model,
    quantization_error,
    quantize_model,
    save_quantized,
)
from .sampling import (
    apply_repetition_penalty,
    apply_sampling,
    min_p_filtering,
    top_k_filtering,
    top_p_filtering,
)
from .tokenizer import QwenTokenizer, Tokenizer, format_chat, write_corpus_from_ultrachat
from .train import (
    build_optimizer_and_scheduler,
    compute_loss,
    evaluate,
    fit,
    resolve_amp,
    train_epoch,
)
from .utils import get_device, set_seed
from .zero import OffloadAdamW, build_offload_optimizer
from .nsa import NativeSparseAttention, InfiniAttention
from .layer_arch import CrossLayerAttention, CrossLayerAttentionManager, YoCoDecoderStack, YoCoCrossAttention
from .kv_compression import PyramidKVCacheManager, KIVIQuantizedKVCache, SnapKVEvictor
from .mxfp4 import quantize_to_mxfp4, dequantize_mxfp4, MXFP4Linear, quantize_model_mxfp4, HybridPrecisionPipeline
from .speculative_tree import Eagle2DraftHead, DynamicTreeDraftEngine, generate_eagle2_speculative, Eagle3DraftHead, generate_eagle3_speculative
from .flash_decode import flash_decode_chunked, ChunkedPrefillScheduler, generate_chunked_prefill
from .architectures_2026 import (
    DeepGEMMMoEAdapter,
    DeepSeekSparseAttention,
    EngramMemoryLayer,
    GatedDeltaNetBlock,
    LightningIndexer,
    MixtureOfRecursionsBlock,
    TitansNeuralMemory,
    TokenMergeLayer,
    attn_kernel_forward,
    mla_absorbed_forward,
)
from .kv_ultra_2026 import (
    DMCAccumulator,
    ExpectedAttentionEvictor,
    FlexPrefillAttention,
    LMCacheTieredStore,
    MInferencePrefill,
    MiniCacheManager,
    PagedEvictionManager,
    QuestPageSelector,
    RingAttentionContext,
    ShadowKVCacheManager,
)
from .quant_rotation import QuaRotLinear, SpinQuantCalibrator, fwht, quantize_model_quarot
from .fused_kernels import LigerFusedCrossEntropy, chunked_linear_cross_entropy, fused_rms_norm, fused_swiglu
from .decoders_2026 import (
    CUDAGraphDecoder,
    StaticKVCache,
    generate_jacobi,
    generate_lookahead,
    generate_magicdec,
    jacobi_forcing_loss,
)
