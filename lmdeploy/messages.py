# Copyright (c) OpenMMLab. All rights reserved.
import enum
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from pydantic.dataclasses import dataclass as pydantic_dataclass

from lmdeploy.pytorch.disagg.config import EngineRole, MigrationBackend
from lmdeploy.pytorch.disagg.conn.protocol import MigrationRequest

from .tokenizer import Tokenizer
from .trace import PrefillMetrics
from .utils import get_logger

logger = get_logger('lmdeploy')


class QuantPolicy(enum.IntEnum):
    """Quantization policy constants for KV cache."""
    NONE = 0
    INT4 = 4  # 4-bit KV cache
    INT8 = 8  # 8-bit KV cache
    FP8 = 16  # FP8 KV cache (float8_e4m3fn, per-tensor scale. DSA uses the fp8_ds_mla layout)
    FP8_E5M2 = 17  # FP8 KV cache (float8_e5m2, per-tensor scale)
    TURBO_QUANT = 42  # TurboQuant: K=4bit QJL4 + V=2bit MSE


KVTransferRole = Literal['kv_producer', 'kv_consumer', 'kv_both']


@dataclass
class KVTransferConfig:
    """Configuration for an external KV-cache connector."""

    kv_connector: str | None = None
    kv_role: KVTransferRole | None = None
    kv_connector_extra_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate connector configuration."""
        supported_roles = ('kv_producer', 'kv_consumer', 'kv_both')
        if self.kv_connector is None and self.kv_role is not None:
            raise ValueError('kv_connector must be specified when kv_role is set')
        if self.kv_connector is not None:
            if not isinstance(self.kv_connector, str) or not self.kv_connector.strip():
                raise ValueError('kv_connector must be a non-empty string')
            if self.kv_role is None:
                raise ValueError('kv_role must be specified when kv_connector is set')
        if self.kv_role is not None and self.kv_role not in supported_roles:
            raise ValueError(f'unsupported kv_role: {self.kv_role}; supported roles are {supported_roles}')
        if not isinstance(self.kv_connector_extra_config, dict):
            raise TypeError('kv_connector_extra_config must be a dict')

    @property
    def is_kv_transfer_instance(self) -> bool:
        """Return whether a connector is enabled for this engine."""
        return self.kv_connector is not None and self.kv_role is not None

    @property
    def is_kv_producer(self) -> bool:
        """Return whether this engine saves KV cache through the connector."""
        return self.kv_connector is not None and self.kv_role in ('kv_producer', 'kv_both')

    @property
    def is_kv_consumer(self) -> bool:
        """Return whether this engine loads KV cache through the connector."""
        return self.kv_connector is not None and self.kv_role in ('kv_consumer', 'kv_both')


LogitsProcessor = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""LogitsProcessor is a function that takes a tensor of input_ids, the logits
tensor for the next token, and returns a modified tensor of logits to sample
from."""


@dataclass
class GenerationConfig:
    """Generation parameters used by inference engines.

    Args:
        n: Define how many chat completion choices to generate for each
            input message. **Only 1** is supported now.
        max_new_tokens: The maximum number of tokens that can be
            generated in the chat completion
        do_sample:  Whether or not to use sampling, use greedy
            decoding otherwise. Default to be False.
        top_p: An alternative to sampling with temperature, called
            nucleus sampling, where the model considers the results of the
            tokens with top_p probability mass
        top_k: An alternative to sampling with temperature, where
            the model considers the top_k tokens with the highest probability.
            Defaults to 0, which disables top-k filtering.
            Set to 0 or -1 to disable top-k filtering; -1 is normalized to 0.
        min_p: Minimum token probability, which will be scaled by the
            probability of the most likely token. It must be a value between
            0 and 1. Typical values are in the 0.01-0.2 range, comparably
            selective as setting `top_p` in the 0.99-0.8 range (use the
            opposite of normal `top_p` values)
        temperature: Sampling temperature. Defaults to 1.0, which leaves
            the logits unscaled. Set to 0.8 to retain the previous default.
        repetition_penalty: Penalty to prevent the model from
            generating repeated words or phrases. A value larger than
            1 discourages repetition
        ignore_eos: Indicator to ignore the eos_token_id or not
        random_seed: Seed used when sampling a token
        stop_words: Words that stop generating further tokens
        bad_words: Words that the engine will never generate
        stop_token_ids: list of tokens that stop the generation
            when they are generated. The returned output will not contain
            the stop tokens.
        bad_token_ids: list of tokens that the engine will never
            generate.
        min_new_tokens: The minimum numbers of tokens to generate,
            ignoring the number of tokens in the prompt.
        skip_special_tokens: Whether or not to remove special tokens
            in the decoding. Default to be True.
        spaces_between_special_tokens: Whether or not to add spaces
            around special tokens. The behavior of Fast tokenizers is to have
            this to False. This is setup to True in slow tokenizers.
        logprobs: Number of log probabilities to return per output token.
        logprob_start_len: Source-token boundary in the current
            model-processed input after multimodal expansion. Rows are returned
            for tokens after this boundary. ``-1`` disables input logprobs
            while preserving generated-token logprobs.
        logprob_extra_token_ids: Extra token ids whose logprobs are returned in
            every input-logprob row, in addition to the target and top-k
            entries. Requires ``logprob_start_len >= 0``. Useful for scoring a
            fixed candidate set (e.g. answer symbols) at prompt positions.
            PyTorch engine only.
        response_format: Generate responses according to given formatting.
            Examples:

            .. code-block:: json

                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "test",
                        "schema": {
                        "properties": {
                            "name": {
                            "type": "string"
                            }
                        },
                        "required": ["name"],
                        "type": "object"
                        }
                    }
                }


            or,

            .. code-block:: json

                {
                    "type": "regex_schema",
                    "regex_schema": "call me [A-Za-z]{1,10}"
                }

            or, an XGrammar structural tag:

            .. code-block:: json

                {
                    "type": "structural_tag",
                    "format": {
                        "type": "tag",
                        "begin": "<answer>",
                        "content": {
                            "type": "regex",
                            "pattern": "[0-9]{1,3}"
                        },
                        "end": "</answer>"
                    }
                }

        return_routed_experts: Whether to return MoE routed expert indices.
            Requires routed-expert collection in the PyTorch backend.
        routed_experts_start_len: Absolute, zero-based start position of returned
            routing rows in the current processed prompt. Defaults to 0 (full
            history). Must be a non-negative integer no greater than the prompt
            length. Only slices returned rows; does not limit prefix-cache
            matching or internal routed-expert storage.
        logits_processors: Custom logit processors.
        repetition_ngram_size: The size of n-grams to consider for repetition early stop.
            Must be non-negative; values below 0 are treated as 0.
        repetition_ngram_threshold: The number of times an n-gram must be repeated to trigger early stop.
            Must be non-negative; values below 0 are treated as 0.
    """

    n: int = 1
    max_new_tokens: int = 512
    do_sample: bool = False
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    temperature: float = 1.0
    repetition_penalty: float = 1.0
    ignore_eos: bool = False
    random_seed: int = None
    stop_words: list[str] = None
    bad_words: list[str] = None
    stop_token_ids: list[int] = None
    bad_token_ids: list[int] = None
    min_new_tokens: int = None
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    logprobs: int = None
    logprob_start_len: int = -1
    logprob_extra_token_ids: list[int] | None = None
    response_format: dict | None = None
    logits_processors: list[LogitsProcessor] | None = None
    output_logits: Literal['all', 'generation'] = None
    output_last_hidden_state: Literal['all', 'generation'] = None
    include_stop_str_in_output: bool = False

    # return the perplexity (mean cross-entropy loss) of the input prompt,
    return_ppl: bool = False

    # for disaggregation
    with_cache: bool = False
    preserve_cache: bool = False
    pd_prefill: bool = False
    migration_request: MigrationRequest | None = None

    # router replay
    return_routed_experts: bool = False
    # Returned routing rows cover [start_len, prompt_tokens + output_tokens - 1).
    # This does not limit prefix-cache matching or routed-expert storage.
    routed_experts_start_len: int = 0

    # ngram, generation would stop if latest [size] tokens are repeated for [threshold] times
    repetition_ngram_size: int = 0
    repetition_ngram_threshold: int = 0

    def convert_stop_bad_words_to_ids(self, tokenizer: Tokenizer):
        """Convert stop_words/bad_sords to ids and append the ids to
        stop_token_ids/bad_token_ids."""

        def special_word_token_ids(words):
            if words is not None:
                assert isinstance(words, list) and \
                    all(isinstance(elem, str) for elem in words), \
                    f'stop_words must be a list of str but got {type(words)}'
                indexes = []
                for word in words:
                    indexes += tokenizer.indexes_containing_token(word)
                return indexes
            return None

        stop_token_ids = special_word_token_ids(self.stop_words) or []
        bad_token_ids = special_word_token_ids(self.bad_words) or []
        stop_token_ids.extend(self.stop_token_ids or [])
        bad_token_ids.extend(self.bad_token_ids or [])
        self.stop_token_ids = list(set(stop_token_ids)) or None
        self.bad_token_ids = list(set(bad_token_ids)) or None

    def update_from_hf_gen_cfg(self, generation_config, tokenizer_eos_token_id):
        """Update the stop_token_ids."""
        stop_token_ids = set(self.stop_token_ids or [])

        # add tokenizer's eos_token_id
        if tokenizer_eos_token_id is not None:
            stop_token_ids.add(tokenizer_eos_token_id)

        # add eos_token_id from the model's generation config, if any.
        eos_token_id = generation_config.get('eos_token_id')
        if eos_token_id is not None:
            if isinstance(eos_token_id, int):
                stop_token_ids.add(eos_token_id)
            else:
                stop_token_ids.update(eos_token_id)

        self.stop_token_ids = list(stop_token_ids)

    def __post_init__(self):
        """Check input validation."""
        assert type(self.n) is int and self.n > 0, 'n is not a positive integer'
        assert self.top_p >= 0 and self.top_p <= 1  # [0, 1]
        assert self.top_k >= -1, 'top_k must be -1, 0, or a positive integer'
        if self.top_k == -1:
            self.top_k = 0
        assert self.temperature >= 0 and self.temperature <= 2  # [0,2]
        assert 0 <= self.min_p <= 1, \
            f'min_p should be in range [0, 1], but found {self.min_p}'
        if type(self.routed_experts_start_len) is not int or self.routed_experts_start_len < 0:
            raise ValueError('routed_experts_start_len must be a non-negative integer')
        if self.logprob_start_len < -1:
            raise ValueError('logprob_start_len must be greater than or equal to -1')
        if self.logprob_start_len >= 0 and (self.logprobs is None or self.logprobs < 0):
            raise ValueError('logprobs must be non-negative when logprob_start_len is non-negative')
        if self.logprob_extra_token_ids is not None:
            if self.logprob_start_len < 0:
                raise ValueError('logprob_extra_token_ids requires logprob_start_len >= 0')
            if not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in self.logprob_extra_token_ids):
                raise ValueError('logprob_extra_token_ids must be a list of non-negative ints')
        if self.repetition_ngram_size <= 0 or self.repetition_ngram_threshold <= 0:
            self.repetition_ngram_size = 0
            self.repetition_ngram_threshold = 0


@pydantic_dataclass
class TurbomindEngineConfig:
    """TurboMind Engine config.

    Args:
        dtype: data type for model weights and activations. It can be
            one of the following values, ['auto', 'float16', 'bfloat16']
            The `auto` option will use FP16 precision for FP32 and FP16
            models, and BF16 precision for BF16 models.
        gemm_input_dtype: preferred GEMM input dtype. It can be None,
            'float16', 'bfloat16', or 'float8_e4m3'. This reorders eligible
            kernel families without changing the model dtype contract.
        model_format: the layout of the deployed model. It can be one
            of the following values [hf, awq, gptq, compressed-tensors,
            fp8, mxfp4]. `hf` means a Hugging Face model (.bin,
            .safetensors), `awq` and `gptq` mean grouped 4-bit
            weight-only checkpoints, `compressed-tensors` means
            pack-quantized grouped int4 checkpoints and is usually
            auto-detected from the input model config, `fp8` means
            blocked fp8 checkpoints, and `mxfp4` means MXFP4 expert
            weights. If it is not specified, i.e. None, it will be
            extracted from the input model
        tp: the number of GPU cards used in tensor parallelism,
            default to 1
        session_len: the max session length of a sequence, default to
            None
        max_batch_size: the max batch size during inference. If it is
            not specified, the engine will automatically set it according to
            the device
        cache_max_entry_count: the percentage of gpu memory occupied
            by the k/v cache.
            For versions of lmdeploy between `v0.2.0` and `v0.2.1`, it
            defaults to 0.5, depicting the percentage of TOTAL GPU memory to
            be allocated to the k/v cache.
            For lmdeploy versions greater than `v0.2.1`, it defaults to 0.8,
            signifying the percentage of FREE GPU memory to be reserved for
            the k/v cache.
            When it's an integer > 0, it represents the total number of k/v
            blocks.
        cache_chunk_size: The policy to apply for KV block from
            the block manager, default to -1.
        cache_block_seq_len: the length of the token sequence in
            a k/v block, default to 64
        enable_prefix_caching: enable cache prompts for block reuse,
            default to False
        cache_checkpoint_interval: minimum token gap between reusable
            recurrent-state checkpoints (CacheRegistry checkpoint_min_interval).
            Must be > 0. Default 4096.
        cache_prompt: partial prompt-boundary publication mode, one of
            'all' | 'auto'. 'all' publishes the reusable partial fork_to node at
            B = prompt_len - cache_prompt_boundary_skip whenever B is mid-block
            (and arms a recurrent-state checkpoint clamp when B is block-aligned),
            so a duplicate prompt skips prefill (costs one extra prefill forward +
            a partial block). 'auto' (default) does that only when the partial
            block holds image tokens (reusing vision-encoded KV) and is inert for
            text-only prompts. Requires enable_prefix_caching.
        cache_prompt_boundary_skip: number of trailing prompt tokens treated as
            the volatile generation-prompt suffix (e.g. a chat template's
            `<think>\n`) and excluded from the reusable prompt-boundary node, so
            the node ends at prompt_len - cache_prompt_boundary_skip. Default 1
            (exclude only the last token). Applies when cache_prompt is 'all' or
            'auto'.
        cache_generation: generated-block caching mode, one of
            'all' | 'auto' | 'none'. 'all' indexes full generated blocks and the
            terminal partial block, and adopts the terminal recurrent frontier
            checkpoint (exact multi-turn resume, costs a partial block). 'auto'
            (default) indexes full generated blocks only. 'none' indexes no
            generated blocks at all. Requires enable_prefix_caching.
        quant_policy: default to 0. For TurboMind, when k/v is quantized
            into int4 or int8, set it to 4 or 8, respectively
        rope_scaling_factor: scaling factor used for dynamic ntk,
            default to 0. TurboMind follows the implementation of transformer
            LlamaAttention
        use_logn_attn: whether or not to use log attn: default to False
        download_dir: Directory to download and load the weights,
            default to the default cache directory of huggingface.
        revision: The specific model version to use. It can be a branch
            name, a tag name, or a commit id. If unspecified, will use the
            default version.
        max_prefill_token_num: the number of tokens each iteration during
            prefill, default to 8192
        num_tokens_per_iter: the number of tokens processed in each
            forward pass. Working with `max_prefill_iters` enables the
            "Dynamic SplitFuse"-like scheduling
        max_prefill_iters: the max number of forward pass during prefill
            stage
        async_: enable async execution, default to 1 (enabled)
        devices: the used devices
        empty_init: Whether to load the model weights, you should set
            it to True if you want to update weights after create the pipeline
        language_model_only: Whether to run as text-only LLM without loading
            vision/multimodal encoder modules.
        communicator: collective communicator, It can be one of the following values,
            ['nccl', 'cuda-ipc']. The `cuda-ipc` option only supports single-node
            multi-gpu communication.
        moe_a2a_backend: the backend of moe a2a communication, It can be one of the
            following values, ['auto', 'default', 'deepep'].
        hf_overrides: Huggingface overrides for the model.
            It can be used to override the default config of the model
        enable_metrics: enable metrics system
    """

    dtype: str = 'auto'
    gemm_input_dtype: str | None = None
    model_format: str | None = None
    tp: int = 1
    dp: int = 1
    cp: int = 1
    ep: int = 1
    device_num: int = None
    attn_tp_size: int = None
    attn_cp_size: int = None
    attn_dp_size: int = None
    mlp_tp_size: int = None
    mlp_dp_size: int = None
    outer_dp_size: int = None
    nnodes: int = 1
    node_rank: int = 0
    dist_init_addr: str | None = None
    devices: list[int] = None
    session_len: int | None = None
    max_batch_size: int = None
    cache_max_entry_count: float = 0.8
    cache_chunk_size: int = -1
    cache_block_seq_len: int = 64
    enable_prefix_caching: bool = False
    cache_checkpoint_interval: int = 4096
    cache_prompt: str = 'auto'
    cache_prompt_boundary_skip: int = 1
    cache_generation: str = 'auto'
    quant_policy: int = 0
    rope_scaling_factor: float = 0.0
    use_logn_attn: bool = False
    download_dir: str | None = None
    revision: str | None = None
    max_prefill_token_num: int = 8192
    num_tokens_per_iter: int = 0
    max_prefill_iters: int = 1
    async_: int = 1
    devices: list[int] | None = None
    empty_init: bool = False
    language_model_only: bool = False
    communicator: str = 'nccl'
    moe_a2a_backend: str = 'auto'
    hf_overrides: dict[str, Any] | None = None
    enable_metrics: bool = True

    def __post_init__(self):
        """Check input validation."""
        assert self.dtype in ['auto', 'float16', 'bfloat16']
        assert self.gemm_input_dtype in (None, 'float16', 'bfloat16', 'float8_e4m3')
        assert self.tp >= 1, 'tp must be a positive integer'
        assert self.ep >= 1, 'ep must be a positive integer'
        assert self.cache_max_entry_count > 0, 'invalid cache_max_entry_count'
        try:
            self.quant_policy = QuantPolicy(self.quant_policy)
        except ValueError as e:
            raise ValueError(f'invalid quant_policy: {self.quant_policy}') from e
        assert self.quant_policy not in (
            QuantPolicy.FP8,
            QuantPolicy.FP8_E5M2,
        ), 'invalid quant_policy for TurboMind, FP8 quantization is not supported'
        assert self.rope_scaling_factor >= 0, 'invalid rope_scaling_factor'
        assert self.max_prefill_token_num >= 0, \
            'invalid max_prefill_token_num'
        assert self.num_tokens_per_iter >= 0, 'invalid num_tokens_per_iter'
        assert self.cache_prompt in ('all', 'auto'), 'invalid cache_prompt'
        assert self.cache_generation in ('all', 'auto', 'none'), 'invalid cache_generation'
        assert self.cache_checkpoint_interval > 0, 'invalid cache_checkpoint_interval'
        assert self.cache_prompt_boundary_skip >= 1, 'invalid cache_prompt_boundary_skip'
        assert self.async_ in (0, 1), 'async_ must be 0 (disabled) or 1 (enabled)'
        assert self.moe_a2a_backend in ('auto', 'default', 'deepep'), \
            'invalid moe_a2a_backend'


def validate_sm90_mega_moe_topology(dp: int, ep: int, tp: int, device_type: str | None, *,
                                    moe_tp_size: int | None) -> None:
    """Validate the requested or resolved SM90 MegaMoE topology."""
    if device_type != 'cuda' or (dp, ep, tp) not in ((4, 4, 1), (8, 8, 1), (4, 8, 2)):
        raise ValueError('SM90 MegaMoE requires CUDA and either DP4 + EP4 + TP1 or DP8 + EP8 + TP1 '
                         'or DP4 + EP8 + TP2.')
    # EP partitions whole routed experts. Their FP8 scales cannot be TP-sharded.
    if moe_tp_size not in (None, 1):
        raise ValueError('SM90 MegaMoE requires moe_tp_size=1 for unsharded routed experts.')


class _UnsetInt(int):
    """Integer default sentinel equal to its base int until resolved."""


_TRACKED_CACHE_DEFAULTS: dict[str, Any] = {
    'prefix_cache_state_budget': 0,
    'prefill_save_alignment': 1024,
    'prefill_save_last_only': False,
}


@dataclass
class PytorchEngineConfig:
    """PyTorch Engine Config.

    Args:
        dtype: data type for model weights and activations. It can be
            one of the following values, ['auto', 'float16', 'bfloat16']
            The `auto` option will use FP16 precision for FP32 and FP16
            models, and BF16 precision for BF16 models.
        tp: Tensor Parallelism. default 1.
        dcp: Decode context parallelism size. It reuses ranks inside
            each attention tensor-parallel group. Default 1.
        dp: Data Parallelism. default 1.
        dp_rank: rank of dp.
        ep: Expert Parallelism. default 1.
        session_len: Max session length. Default None.
        max_batch_size: Max batch size. If it is not specified,
            the engine will automatically set it according to the device
        attn_tp_size: tp size for attention, only works for dp>1
        mlp_tp_size: tp size for mlp, only works for dp>1
        moe_tp_size: tp size for moe, only works for dp>1
        cache_max_entry_count: the percentage of gpu memory occupied
            by the k/v cache. For lmdeploy versions greater than `v0.2.1`,
            it defaults to 0.8, signifying the percentage of FREE GPU memory
            to be reserved for the k/v cache
        prefill_interval: Interval to perform prefill,
            Default 16.
        enable_prefill_delayer: Coordinate prefill admission across hybrid
            data-parallel engines while decode work is runnable.
        prefill_delayer_max_delay_passes: Decode passes before requesting a
            shared prefill, including the pass that may be prefetched.
        prefill_delayer_token_usage_low_watermark: Request early prefill
            below this fraction of occupied KV blocks. None disables it.
        prefill_delayer_min_trigger_ranks: Number of waiting DP engines
            needed for early prefill. Overrides prefill_delayer_queue_min_ratio.
        prefill_delayer_queue_min_ratio: Fraction of DP engines needed for
            early prefill, rounded up. Defaults to all engines.
        block_size: paging cache block size, default 64.
        num_cpu_blocks: Num cpu blocks. If num is 0, cache
            would be allocate according to current environment.
        num_gpu_blocks: Num gpu blocks. If num is 0, cache
            would be allocate according to current environment.
        adapters: The path configs to lora adapters.
        max_prefill_token_num: tokens per iteration.
        piecewise_cudagraph_max_tokens: Enable piecewise CUDA graph and set its
            maximum captured prefill token bucket. If not specified, piecewise
            CUDA graph is disabled.
        cudagraph_capture_batch_sizes: Batch sizes to capture CUDA graphs for.
            If not specified, the engine will infer them from max_batch_size.
            max_batch_size is always captured.
        thread_safe: thread safe engine instance.
        enable_prefix_caching: Enable token match and sharing caches.
        prefix_cache_state_budget: Extra SSM state-cache slots budgeted for
            prefix-cache checkpoints. 0 adds no extra slots, but SSM
            checkpoints may still borrow idle runtime state slots.
        prefix_cache_decode_state_interval: Token interval for SSM decode
            checkpoints. With prefix_cache_decode_save_first, count from the
            last successfully saved decode checkpoint; otherwise use absolute token positions.
            0 disables periodic saves. Positive values must be multiples of the
            actual cache block size, but need not be multiples of prefill_save_alignment.
            Applies to local prefix caching and Mooncake Store.
        prefix_cache_decode_save_first: Save at the first safe
            prefill_save_alignment boundary at or after each prompt, once the
            accepted decode history satisfies its dependencies. Defaults to
            False. With interval 0, save only this first decode checkpoint.
        prefix_cache_decode_store_last_only: Keep decode checkpoints local
            during generation. On normal completion, try to save the latest
            checkpoint and matching blocks through its boundary to Mooncake Store.
            Requires the compact state layout.
        prefill_save_alignment: Token alignment for prefill state checkpoints,
            also used for the first decode checkpoint with prefix_cache_decode_save_first.
            Shared by local prefix caching and Mooncake Store. Defaults to
            1024 and must be a positive multiple of block_size. Only applies
            to models with linear-attention state caches; full-attention-only
            models ignore it. Intermediate aligned positions may be skipped.
        prefill_save_last_only: Save local prefix checkpoints and Mooncake
            caches only at the last safe aligned boundary before the end of
            each prefill. Leaves at least one input token for prefix reuse.
            Defaults to False. Only applies to linear-attention state caches.
        mooncake_state_save_slots: Number of temporary hybrid state snapshots
            reserved for asynchronous Mooncake saves. Defaults to 8. A full
            snapshot pool skips the save without blocking inference.
        enable_replayssm: Enable ReplaySSM for supported PyTorch CUDA Gated
            DeltaNet and GLM-5.3 KDA models. Default False.
        replayssm_buffer_len: ReplaySSM ring length. Supported values are 8,
            16, and 32. Default 16.
        device_type: The inference device type, options ['cuda']
        eager_mode: Enable "eager" mode or not
        custom_module_map: nn module map customized by users. Once
            provided, the original nn modules of the model will be
            substituted by the mapping ones
        download_dir: Directory to download and load the weights,
            default to the default cache directory of huggingface.
        model_loader_extra_config: Run:ai S3 loader options (distributed,
            concurrency, memory_limit). distributed=true shares reads across GPU ranks.
        revision: The specific model version to use.
            It can be a branch name, a tag name, or a commit id.
            If unspecified, will use the default version.
        quant_policy: default to 0. When k/v is quantized into int4,
            int8, fp8, or fp8_e5m2, set it to 4, 8, 16, or 17,
            respectively. For DSA models, fp8 selects the fp8_ds_mla layout.
        distributed_executor_backend: backend of distributed backend,
            options: ['uni', 'mp', 'ray']
        empty_init: Whether to load the model weights, you should set
            it to True if you want to update weights after create the pipeline
        enable_microbatch: enable microbatch for specified model
        enable_eplb: enable eplb for specified model
        moe_backend: Routed MoE backend for GLM-5.3-Flash on SM90.
            DeepGEMM MegaMoE supports DP4 + EP4 + TP1, DP8 + EP8 + TP1,
            or DP4 + EP8 + TP2 on one node.
            Keep moe_tp_size unset or set it to 1. All participating GPUs need
            mutual CUDA peer access. DP4 was tested on four H200 GPUs (141 GB each).
            It places 72 routed experts per GPU, twice as many as DP8. Size the KV
            cache for the available memory.
        enable_metrics: enable metrics system
        role: role of engin, options: ['Hybrid', 'Prefill',
            'Decode']. Default to `EngineRole.Hybrid`.
        migration_backend: migration backend. options: ['DLSlime'].
            Default to `MigrationBackend.DLSlime`.
        enable_mp_engine: run engine in multi-process mode.
        mp_engine_backend: backend of mp engine, options:
            ['mp', 'ray']. Default to `mp`.
        model_format: weight quantization policy, options: ['fp8'].
        hf_overrides: Huggingface overrides for the model.
            It can be used to override the default config of the model,
        language_model_only: Whether to run as text-only LLM without loading
            vision/multimodal encoder modules. Default to False.
        logprobs_mode: The mode of logprob, options: ['raw_logits', 'raw_logprobs', 'processed_logprobs']
        dllm_block_length: Block size of block diffusion model.
        dllm_unmasking_strategy: Dllm unmasking strategy, options:
            ['low_confidence_dynamic', 'low_confidence_static', 'sequential'].
        dllm_denoising_steps: Dllm denoising steps.
        dllm_confidence_threshold: dllm unmasking threshold for
            dynamic unmasking.
        communication_backend: ``nccl`` (default) uses native process-group collectives
            unless a legacy communication optimization is explicitly enabled.
            ``auto`` opts into eligible communication optimizations.
        kv_transfer_config: External KV-cache connector configuration. This is
            supported only by the PyTorch engine. ``None`` disables external
            KV-cache transfer.
    """
    dtype: str = 'auto'
    tp: int = 1
    dcp: int = 1
    dp: int = 1
    dp_rank: int = 0
    ep: int = 1
    session_len: int = None
    max_batch_size: int = None
    attn_tp_size: int = None
    mlp_tp_size: int = None
    moe_tp_size: int = None
    cache_max_entry_count: float = 0.8
    prefill_interval: int = 16
    block_size: int = 64
    kernel_block_size: int = -1
    num_cpu_blocks: int = 0
    num_gpu_blocks: int = 0
    adapters: dict[str, str] = None
    max_prefill_token_num: int = 8192
    cudagraph_capture_batch_sizes: list[int] | None = None
    thread_safe: bool = False
    enable_prefix_caching: bool = False
    prefix_cache_state_budget: int = _UnsetInt(0)
    prefix_cache_decode_state_interval: int = 0
    prefix_cache_decode_save_first: bool = False
    prefix_cache_decode_store_last_only: bool = field(default=False, kw_only=True)
    prefill_save_alignment: int = _UnsetInt(1024)
    prefill_save_last_only: bool | None = None
    mooncake_state_save_slots: int = 8
    enable_replayssm: bool = False
    replayssm_buffer_len: int = 16
    device_type: str = 'cuda'
    eager_mode: bool = False
    custom_module_map: dict[str, str] = None
    download_dir: str = None
    model_loader_extra_config: dict[str, Any] | None = field(default=None, kw_only=True)
    revision: str = None
    quant_policy: QuantPolicy = QuantPolicy.NONE
    distributed_executor_backend: str = None
    empty_init: bool = False
    enable_microbatch: bool = False
    enable_eplb: bool = False
    enable_mp_engine: bool = False
    mp_engine_backend: str = 'mp'
    model_format: str = None
    enable_metrics: bool = True
    hf_overrides: dict[str, Any] | None = None
    language_model_only: bool = False
    logprobs_mode: str = None
    # router replay
    enable_return_routed_experts: bool = False
    enable_transfer_obj_ref: bool = False

    # dllm
    dllm_block_length: int = None
    dllm_unmasking_strategy: str = 'low_confidence_dynamic'
    dllm_denoising_steps: int = None
    dllm_confidence_threshold: float = 0.85

    role: EngineRole = EngineRole.Hybrid
    migration_backend: MigrationBackend = MigrationBackend.DLSlime
    kv_transfer_config: KVTransferConfig | dict[str, Any] | None = None
    piecewise_cudagraph_max_tokens: int | None = None
    communication_backend: Literal['nccl', 'auto'] = 'nccl'
    moe_backend: Literal['default', 'deepgemm_mega_moe'] = 'default'
    enable_prefill_delayer: bool = False
    prefill_delayer_max_delay_passes: int = 6
    prefill_delayer_token_usage_low_watermark: float | None = None
    prefill_delayer_min_trigger_ranks: int | None = None
    prefill_delayer_queue_min_ratio: float | None = None
    swa_recovery_policy: Literal['hot_swa_plus_bounded_replay', 'always_bounded_replay', 'exact'] | None = None
    encoder_swa_bounded_replay: Literal['off', 'mask', 'compact'] | None = None
    decoder_swa_bounded_replay: Literal['off', 'mask', 'compact'] | None = None
    hot_swa_pool_backend: Literal['host', 'hbm'] | None = None
    hot_swa_pool_slots: int | None = None
    hot_swa_ttl_sec: float | None = None
    enable_deterministic: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _TRACKED_CACHE_DEFAULTS:
            unset = self.__dict__.get('_unset_cache_fields')
            if unset is None:
                unset = set()
                object.__setattr__(self, '_unset_cache_fields', unset)
            if isinstance(value, _UnsetInt) or value is None:
                unset.add(name)
                value = _TRACKED_CACHE_DEFAULTS[name]
            else:
                unset.discard(name)
        object.__setattr__(self, name, value)

    def _validate_prefill_delayer(self):
        if not isinstance(self.enable_prefill_delayer, bool):
            raise ValueError('enable_prefill_delayer must be a bool')
        passes = self.prefill_delayer_max_delay_passes
        if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
            raise ValueError('prefill_delayer_max_delay_passes must be a positive integer')
        ranks = self.prefill_delayer_min_trigger_ranks
        if ranks is not None and (isinstance(ranks, bool) or not isinstance(ranks, int) or ranks < 1):
            raise ValueError('prefill_delayer_min_trigger_ranks must be a positive integer or None')
        low = self.prefill_delayer_token_usage_low_watermark
        if low is not None and (isinstance(low, bool) or not isinstance(low, (int, float)) or not 0 <= low <= 1):
            raise ValueError('prefill_delayer_token_usage_low_watermark must be in [0, 1] or None')
        ratio = self.prefill_delayer_queue_min_ratio
        if ratio is not None and (isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < ratio <= 1):
            raise ValueError('prefill_delayer_queue_min_ratio must be in (0, 1] or None')

    def __post_init__(self):
        """Check input validation."""
        self._validate_prefill_delayer()
        if self.moe_backend not in ('default', 'deepgemm_mega_moe'):
            raise ValueError(f'Unsupported PyTorch MoE backend: {self.moe_backend!r}.')
        if self.moe_backend != 'default':
            validate_sm90_mega_moe_topology(self.dp, self.ep, self.tp, self.device_type,
                                            moe_tp_size=self.moe_tp_size)
        if self.kernel_block_size == -1:
            self.kernel_block_size = self.block_size
        assert self.dtype in ['auto', 'float16', 'bfloat16']
        assert self.tp >= 1, 'invalid tp'
        assert self.dcp >= 1, 'invalid dcp'
        # DistConfig checks DCP divisibility once the attention TP size is known.
        if self.dcp > 1:
            assert self.device_type == 'cuda', 'DCP requires CUDA'
            assert self.kv_transfer_config is None, 'DCP does not support KV-cache connectors'
        assert self.dp >= 1, 'invalid dp'
        assert self.ep >= 1, 'invalid ep'
        assert 0 < self.cache_max_entry_count < 1, \
            'invalid cache_max_entry_count'
        assert self.num_cpu_blocks >= 0, 'invalid num_cpu_blocks'
        assert self.max_prefill_token_num >= 0, \
            'invalid max_prefill_token_num'
        assert (self.piecewise_cudagraph_max_tokens is None
                or self.piecewise_cudagraph_max_tokens > 0), 'invalid piecewise_cudagraph_max_tokens'
        assert self.num_gpu_blocks >= 0, 'invalid num_gpu_blocks'
        assert self.prefix_cache_state_budget >= 0, 'invalid prefix_cache_state_budget'
        assert self.prefix_cache_decode_state_interval >= 0, 'invalid prefix_cache_decode_state_interval'
        assert self.prefill_save_alignment > 0, 'invalid prefill_save_alignment'
        assert self.mooncake_state_save_slots > 0, 'invalid mooncake_state_save_slots'
        assert self.replayssm_buffer_len in (8, 16, 32), \
            'replayssm_buffer_len must be one of 8, 16, or 32'
        if self.enable_replayssm:
            assert self.device_type == 'cuda', 'ReplaySSM is supported only on CUDA'
        try:
            self.quant_policy = QuantPolicy(self.quant_policy)
        except ValueError as e:
            raise ValueError(f'invalid quant_policy: {self.quant_policy}') from e
        assert self.device_type in ['cuda', 'ascend', 'maca', 'camb'], (f'invalid device_type: {self.device_type}')
        assert self.kernel_block_size >= 16 and \
               (self.kernel_block_size & (self.kernel_block_size - 1)) == 0, \
               f'kernel_block_size must be >= 16 and a power of 2, but got {self.kernel_block_size}'
        assert self.block_size >= self.kernel_block_size and \
               self.block_size % self.kernel_block_size == 0, \
               (f'block_size must be >= kernel_block_size and an integer multiple '
                f'of kernel_block_size, but got block_size {self.block_size} '
                f'and kernel_block_size {self.kernel_block_size}')
        if self.prefix_cache_decode_state_interval > 0:
            assert self.prefix_cache_decode_state_interval % self.block_size == 0, (
                'prefix_cache_decode_state_interval must be a multiple of block_size')
        if self.quant_policy > 0 and self.device_type not in ['cuda', 'ascend']:
            assert False, \
                   'kv cache quantization only works for CUDA and ASCEND.'
        if self.device_type == 'camb' and self.block_size != 16:
            self.block_size = 16
            self.kernel_block_size = 16
            logger.warning('Currently, camb device requires block_size and kernel_block_size to be 16, '
                           'setting both to 16.')
        if isinstance(self.kv_transfer_config, dict):
            self.kv_transfer_config = KVTransferConfig(**self.kv_transfer_config)
        elif self.kv_transfer_config is not None and not isinstance(self.kv_transfer_config, KVTransferConfig):
            raise TypeError('kv_transfer_config must be a KVTransferConfig, dict, or None')
        if self.communication_backend not in ('nccl', 'auto'):
            raise ValueError('communication_backend must be nccl or auto')

class ResponseType(enum.Enum):
    """Response type."""

    SUCCESS = enum.auto()
    FINISH = enum.auto()
    ENGINE_STOP_ERROR = enum.auto()
    SESSION_REPEAT = enum.auto()
    SESSION_NOT_EXIST = enum.auto()
    HANDLER_NOT_EXIST = enum.auto()
    INPUT_LENGTH_ERROR = enum.auto()
    INTERNAL_ENGINE_ERROR = enum.auto()
    CANCEL = enum.auto()
    PREFIX_CACHE_CONFLICT = enum.auto()
    NO_QUEUE = enum.auto()
    NOT_SUPPORTED = enum.auto()
    OUT_OF_MEMORY = enum.auto()


@dataclass
class Response:
    """Pack all response information together.

    Args:
        text: the response text from the server. If the output text is
            an empty str and the finish_reason is length, it means the session
            length is reached.
        generate_token_len: the response token length.
        input_token_len: the input prompt token length. Note that it may
            contains chat template part.
        finish_reason: the reason the model stopped
            generating tokens. This will be 'stop' if the model hit a natural
            stop point or a provided stop sequence, 'length' if the maximum
            number of tokens specified in the request was reached.
        token_ids: the output token ids.
        logprobs: the top logprobs for each output position. For a scoring-only
            input-logprob request, this field carries the complete ordered
            input-token rows on the terminal response.
        index: it refers to the position index of the input request batch.
    """
    text: str
    generate_token_len: int
    input_token_len: int
    finish_reason: Literal['stop', 'length', 'error', 'abort'] | None = None
    token_ids: list[int] = field(default_factory=list)
    logprobs: list[dict[int, float]] = None
    logits: torch.Tensor = None
    last_hidden_state: torch.Tensor = None
    index: int = 0
    routed_experts: Any = None
    cached_tokens: int = 0
    error_code: str | None = None
    error_message: str | None = None

    def __str__(self):
        return f'text={self.text}\n{self._format_none_text_fields()}'

    def __repr__(self):
        return f'text={self.text!r}\n{self._format_none_text_fields()}'

    def _format_none_text_fields(self):
        fields = []
        fields.append(f'input_token_len={self.input_token_len}')
        fields.append(f'generate_token_len={self.generate_token_len}')
        fields.append(f'finish_reason="{self.finish_reason}"')
        fields.append(f'token_ids={self.token_ids}')
        fields.append(f'logprobs={self.logprobs}')

        # Helper function to format tensor information
        def _format_tensor(name: str, tensor: torch.Tensor | None) -> list[str]:
            if tensor is None:
                return [f'{name}=None']
            try:
                return [f'{name}.shape={tensor.shape}', f'{name}={tensor}']
            except:  # noqa
                # in case tensor is not torch.Tensor or has no shape
                return [f'{name}={tensor}']

        # Format tensor fields
        fields.extend(_format_tensor('logits', self.logits))
        fields.extend(_format_tensor('last_hidden_state', self.last_hidden_state))
        fields.extend(_format_tensor('routed_experts', self.routed_experts))
        return '\n'.join(fields)

    def extend(self, other: 'Response') -> 'Response':
        """Extend this response with another response.

        This method merges the content of another Response into this one,
        similar to list.extend(). The text, token_ids, and logprobs are
        concatenated, while other fields are updated from the other response.

        Args:
            other: Another Response to append to this one.

        Returns:
            Self (for method chaining).
        """
        self.text += other.text
        self.generate_token_len = other.generate_token_len
        self.input_token_len = other.input_token_len
        self.finish_reason = other.finish_reason
        self.index = other.index
        if other.token_ids:
            self.token_ids += other.token_ids
        if other.logprobs is not None:
            self.logprobs = self.logprobs or []
            self.logprobs += other.logprobs
        self.routed_experts = other.routed_experts
        self.error_code = other.error_code
        self.error_message = other.error_message
        return self


# modified from https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/__init__.py
class EventType(enum.IntEnum):
    """The type of request event.

    QUEUED - when the request was enqued by the engine
    SCHEDULED - when the request was first scheduled for execution
    PREEMPTED - the request has been put back in the waiting queue in order to make room for other requests to complete.
                It will be re-scheduled in future and re-start its prefill phase
    """
    QUEUED = 1
    SCHEDULED = 2
    PREEMPTED = 3  # FIXME, currently ignored for simplicity
    KV_LOAD_STARTED = 4
    KV_LOAD_FINISHED = 5
    KV_LOAD_FAILED = 6
    KV_LOOKUP_STARTED = 7
    KV_LOOKUP_FINISHED = 8
    KV_LOAD_CANCELLED = 9
    KV_LOOKUP_CANCELLED = 10


# modified from https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/__init__.py
@dataclass
class EngineEvent:
    """A timestamped engine event associated with a request.

    Attributes:
        type: the type of an event associated with a request during its life cycle
        timestamp: the WALL-CLOCK time when the event happens.
    """
    type: EventType
    timestamp: float
    value: int | None = None

    @classmethod
    def new_event(cls, event_type: EventType, timestamp: float | None = None,
                  value: int | None = None) -> 'EngineEvent':
        # Timestamps MUST use wall-clock time (time.time()) to maintain consistency
        # between csrc(std::chrono::system_clock) and python
        timestamp = time.time() if timestamp is None else timestamp
        return cls(event_type, timestamp, value)


@dataclass
class SchedulerPressure:
    """PyTorch scheduler snapshot in logical GPU blocks and seconds."""

    capacity: int
    allocated: int
    used: int
    preemptions: int
    oldest_waiting_seconds: float
    scheduler_id: str | None = None


@dataclass
class ScheduleMetrics:
    active_seqs: int = 0
    waiting_seqs: int = 0
    cache_usage: float = 0.0
    prefix_cache_hit_rate: float = 0
    scheduler_tick: int = 0
    # None means external prefix caching is disabled. Counts are cumulative
    # snapshots; polling metrics must not consume them.
    external_prefix_cache_hit_rate: float | None = None
    external_prefix_cache_queries: int = 0
    external_prefix_cache_hits: int = 0
    # Cumulative number of prefix-cache blocks evicted so far (monotonic total).
    num_evicted_blocks: int = 0
    external_prefix_cache_loaded_tokens: int = 0
    external_prefix_cache_load_failures: int = 0
    external_prefix_cache_save_failures: int = 0

    # PD receive states are subsets of waiting_seqs, not additional requests.
    pd_queued_seqs: int = 0
    pd_receiving_seqs: int = 0
    pd_ready_seqs: int = 0
    pressure: SchedulerPressure | None = None


@dataclass
class RequestMetrics:
    """Basic metrics for a request.

    Attributes:
        token_timestamp: A wall-clock time when a token is generated.
        engine_events: list of engine events during inference.
        first_token_timestamp: First native output time, preserved across output coalescing.
    """
    token_timestamp: float = 0.0
    engine_events: list[EngineEvent] = field(default_factory=list)
    spec_info: dict[str, Any] | None = None
    cached_tokens: int = 0
    first_token_timestamp: float = 0.0
    # Keep absent summaries out of per-token pickle payloads. The first API
    # read after an accepted prefill attaches the summary only once.
    prefill: PrefillMetrics | None = field(default=None, init=False)


@dataclass
class EngineOutput:
    """Engine output from turbomind/pytorch engine.

    Args:
        status: the response type.
        token_ids: the newly generated token ids in each iteration.
        logprobs: the top logprobs for each output position. For a scoring-only
            input-logprob request, this internal field carries the complete
            ordered input-token rows on its terminal output.
        cache_block_ids: send cache blocks back for migration in
            Disaggregated LLM Serving when Prefill Engine is Done.
        req_metrics: request metrics information
        ce_loss: the summed, unnormalized cross-entropy (NLL) of the input
            prompt, available when ``GenerationConfig.return_ppl`` is set.
    """
    status: ResponseType
    token_ids: list[int]
    logprobs: list[dict[int, float]] = None
    logits: torch.Tensor = None
    last_hidden_state: torch.Tensor = None
    cache_block_ids: list[int] | None = None
    pd_handoff: dict | None = None
    req_metrics: RequestMetrics | None = None
    routed_experts: torch.Tensor = None
    ce_loss: float = None
    # Internal request to materialize a PD prompt for this sequence before recomputation.
    input_multimodals_request: int | None = None
    # Original engine error detail, retained for server-side diagnostics.
    error_msg: str = ''


@dataclass
class VisionConfig:
    """Vision model configs.

    Args:
        max_batch_size: the max image size passed to the model, since
            some models will use image patch, the actual running batch could
            be larger than this value.
        thread_safe: Specifies whether the engine instance is
            thread-safe. Please set it to True when using the pipeline
            in a multi-threaded environment.
        image_cache_max_bytes: Per-frontend-process budget for supported image
            preprocessing caches. Zero disables reuse. Currently used by GLM-5.
            None uses ``LMDEPLOY_IMAGE_CACHE_MAX_BYTES`` set before startup,
            which defaults to 4 GiB. Explicit values override the environment.
            This limits retained cache entries, not in-flight request memory.
            Cached images are also limited to 256 entries or one quarter of
            the process FD soft limit, whichever is smaller.
    """
    max_batch_size: int = 1
    thread_safe: bool = False
    image_cache_max_bytes: int | None = None

    def __post_init__(self):
        if self.image_cache_max_bytes is not None and self.image_cache_max_bytes < 0:
            raise ValueError('image_cache_max_bytes must be non-negative')


@dataclass
class SpeculativeConfig:
    """Speculative decoding config.

    Args:
        method: the speculative decoding method.
        model: the path of speculative model.
        num_speculative_tokens: number of generated token of draft model per step
        enable_adaptive_verification: Select a prefix of each fixed-width DFlash2
            proposal for verification on the PyTorch backend.
        dflash_block_size: DFlash query/verify window length. When set, this
            DFlash-specific value overrides ``num_speculative_tokens`` using
            ``num_speculative_tokens = dflash_block_size - 1``.
    """
    method: str
    model: str = ''
    num_speculative_tokens: int = 1
    dflash_block_size: int | None = None
    enable_adaptive_verification: bool = False
    draft_sample_method: str | None = None
    confidence_threshold: float | None = None

    def __post_init__(self):
        """Validate method-specific options and resolve the draft window."""
        supported_sample_methods = ('deepseek_mtp', 'qwen3_5_mtp', 'hy3_mtp', 'dspark', 'dflash')
        if self.draft_sample_method is not None:
            if self.method not in supported_sample_methods:
                raise ValueError(
                    'draft_sample_method is supported only for MTP, dspark, and dflash speculative methods.'
                )
            if self.draft_sample_method not in ('greedy', 'probabilistic'):
                raise ValueError(
                    f'Unsupported draft_sample_method={self.draft_sample_method!r}; '
                    'expected "greedy" or "probabilistic".'
                )
        if self.confidence_threshold is not None and self.method != 'dspark':
            raise ValueError('confidence_threshold is supported only when method="dspark".')
        if self.confidence_threshold is not None and not (0.0 <= float(self.confidence_threshold) <= 1.0):
            raise ValueError(f'confidence_threshold must be in [0, 1], got {self.confidence_threshold!r}.')
        if self.dflash_block_size is not None:
            if self.method != 'dflash':
                raise ValueError('dflash_block_size is supported only when method="dflash".')
            if self.dflash_block_size < 2:
                raise ValueError('dflash_block_size must be an integer greater than or equal to 2.')
            # DFlash's complete query contains the current/next target token in
            # slot zero followed by the newly proposed draft tokens.
            self.num_speculative_tokens = self.dflash_block_size - 1
        if self.enable_adaptive_verification:
            if self.method not in ('dflash', 'dspark'):
                raise ValueError(
                    'enable_adaptive_verification requires the dflash or dspark method.')
            if type(self.num_speculative_tokens) is not int or self.num_speculative_tokens < 1:
                raise ValueError('Adaptive verification requires a positive integer num_speculative_tokens.')
