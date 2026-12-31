# Copyright (c) OpenMMLab. All rights reserved.
import contextlib
import os

# Ordered node-local devices passed from the DP launcher to its child frontend.
CUDA_PEER_DEVICES_ENV = 'LMDEPLOY_EP_CUDA_VISIBLE_DEVICES'


def env_to_bool(
    env_var: str,
    default: bool = False,
    *,
    true_values: set | list = {'true', '1', 'yes', 'on'},
    false_values: set | list = {'false', '0', 'no', 'off'},
):
    """Env to bool."""
    value = os.getenv(env_var)
    if value is None:
        return default
    value = value.lower().strip()
    if value in true_values:
        return True
    elif value in false_values:
        return False
    else:
        raise ValueError(f"Cannot convert environment variable '{env_var}={value}' to boolean. "
                         f'Allowed true values: {true_values}, false values: {false_values}')


def env_to_int(
    env_var: str,
    default: int = 0,
):
    """Env to int."""
    value = os.getenv(env_var)
    if value is None:
        return default
    try:
        value = int(value)
    except Exception:
        value = default
    return value


def env_to_list_int(
    env_var: str,
    default: list[int] = None,
):
    """Env to list of int."""
    default_ = default if default is not None else []
    value = os.getenv(env_var)
    if value is None:
        return default_
    try:
        value = [int(x) for x in value.split(',')]
    except Exception:
        value = default_
    return value


def env_to_float(
    env_var: str,
    default: float = 0,
):
    """Env to float."""
    value = os.getenv(env_var)
    if value is None:
        return default
    try:
        value = float(value)
    except Exception:
        value = default
    return value


def env_to_choice(
    env_var: str,
    default: str,
    choices: set | list,
):
    """Env to selected string."""
    value = os.getenv(env_var)
    if value is None:
        return default
    value = value.lower().strip()
    if value not in choices:
        raise ValueError(f"Invalid environment variable '{env_var}={value}'. Allowed values: {choices}")
    return value


_ENVS = dict()


@contextlib.contextmanager
def set_envs():
    _origin_get_env = os.getenv

    def _patched_get_env(
        env_var: str,
        default: str | None = None,
    ):
        """Patched get_env."""
        if env_var in os.environ:
            _ENVS[env_var] = os.environ[env_var]

        return _origin_get_env(env_var, default)

    os.getenv = _patched_get_env
    try:
        yield
    finally:
        os.getenv = _origin_get_env


with set_envs():
    # Bound remote Prefill holds while Decode waits for execution capacity.
    pd_max_pending_receives = env_to_int('LMDEPLOY_PD_MAX_PENDING_RECEIVES', 1024)
    pd_queue_timeout = env_to_float('LMDEPLOY_PD_QUEUE_TIMEOUT', 14400.0)

    # loader
    random_load_weight = env_to_bool('LMDEPLOY_RANDOM_LOAD_WEIGHT', True)

    # R3 transport (requires upgraded consumers and a live producer).
    r3_direct_transfer = env_to_bool('LMDEPLOY_R3_DIRECT_TRANSFER', False)

    # profile
    ray_nsys_enable = env_to_bool('LMDEPLOY_RAY_NSYS_ENABLE', False)
    ray_nsys_output_prefix = os.getenv('LMDEPLOY_RAY_NSYS_OUT_PREFIX', None)

    # ascend
    ascend_set_rt_visable_devices_by_ray = env_to_bool('ASCEND_SET_RT_VISIBLE_DEVICES_BY_RAY', False)

    # dp
    dp_master_addr = os.getenv('LMDEPLOY_DP_MASTER_ADDR', None)
    dp_master_port = os.getenv('LMDEPLOY_DP_MASTER_PORT', None)

    # executor
    executor_backend = os.getenv('LMDEPLOY_EXECUTOR_BACKEND', None)

    # PD transfer - passed to Ray workers
    os.getenv('LMDEPLOY_PD_TRANSFER_THREADS', None)
    # Mooncake's fabric whitelist applies to both PD and Store engines.
    os.getenv('MC_TE_FILTERS', None)
    mooncake_store_selective_lease = env_to_bool('LMDEPLOY_MOONCAKE_STORE_SELECTIVE_LEASE', True)
    mooncake_store_strict_state_publication = env_to_bool('LMDEPLOY_MOONCAKE_STORE_STRICT_STATE_PUBLICATION')

    # torch profiler
    torch_profile_cpu = env_to_bool('LMDEPLOY_PROFILE_CPU', False)
    torch_profile_cuda = env_to_bool('LMDEPLOY_PROFILE_CUDA', False)
    torch_profile_delay = env_to_int('LMDEPLOY_PROFILE_DELAY', 0)
    torch_profile_duration = env_to_int('LMDEPLOY_PROFILE_DURATION', -1)
    torch_profile_output_prefix = os.getenv('LMDEPLOY_PROFILE_OUT_PREFIX', 'lmdeploy_profile_')
    torch_profile_use_gzip = env_to_bool('LMDEPLOY_PROFILE_USE_GZIP', True)

    # ray timeline
    ray_timeline_enable = env_to_bool('LMDEPLOY_RAY_TIMELINE_ENABLE', False)
    ray_timeline_output_path = os.getenv('LMDEPLOY_RAY_TIMELINE_OUT_PATH', 'ray_timeline.json')

    # ray external placement group bundles
    # only used when lmdeploy is initialized inside a Ray Actor with pg allocated
    ray_external_pg_bundles = env_to_list_int('LMDEPLOY_RAY_EXTERNAL_PG_BUNDLES', [])

    # enable ray zero-copy tensors
    os.getenv('RAY_ENABLE_ZERO_COPY_TORCH_TENSORS', '1')

    # dist
    dist_master_addr = os.getenv('LMDEPLOY_DIST_MASTER_ADDR', None)
    dist_master_port = os.getenv('LMDEPLOY_DIST_MASTER_PORT', None)

    # logging
    log_file = os.getenv('LMDEPLOY_LOG_FILE', None)
    os.getenv('LMDEPLOY_LOG_PID', '0')
    enable_request_cache_usage_metric = env_to_bool('LMDEPLOY_ENABLE_REQUEST_CACHE_USAGE_METRIC', True)

    # check env
    enable_check_env = env_to_bool('LMDEPLOY_ENABLE_CHECK_ENV', True)

    # hccl / ascend - passed to ray workers
    os.getenv('HCCL_BUFFSIZE', None)
    os.getenv('HCCL_CONNECT_TIMEOUT', None)
    os.getenv('HCCL_OP_EXPANSION_MODE', None)
    os.getenv('HCCL_IF_IP', None)

    # deepep
    os.getenv('DEEPEP_ENABLE_MNNVL', None)
    os.getenv('DEEPEP_MODE', 'auto')
    deep_ep_buffer_num_sms = env_to_int('DEEPEP_BUFFER_NUM_SMS', 20)

    # eplb
    eplb_num_groups = env_to_int('LMDEPLOY_EPLB_NUM_GROUPS', 4)
    eplb_experts_statistic_file = os.getenv('LMDEPLOY_EPLB_EXPERTS_STATISTIC_FILE', None)
    eplb_ranks_per_node = env_to_int('LMDEPLOY_EPLB_RANKS_PER_NODE', 8)
    eplb_num_redundant_experts = env_to_int('LMDEPLOY_EPLB_NUM_REDUNDANT_EXPERTS', 32)

    # deepgemm
    os.getenv('DG_JIT_DEBUG', '0')
    os.getenv('DG_JIT_PRINT_COMPILER_COMMAND', '0')

    # blocked FP8 GEMM
    blocked_fp8_gemm_backend = env_to_choice('LMDEPLOY_BLOCKED_FP8_GEMM_BACKEND', 'auto',
                                             {'auto', 'deepgemm', 'gluon', 'triton'})

    # W4A16 GEMM
    w4a16_gemm_backend = env_to_choice('LMDEPLOY_W4A16_GEMM_BACKEND', 'auto',
                                       {'auto', 'triton', 'turbomind'})

    # model agent
    skip_warmup = env_to_bool('LMDEPLOY_SKIP_WARMUP', False)
    adaptive_verification_profile_context_len = env_to_int(
        'LMDEPLOY_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN', 8192)

    # kernel optimizations
    fused_mhc_decode = env_to_bool('LMDEPLOY_FUSED_MHC_DECODE', False)
    router_single_group_fused = env_to_bool(
        'LMDEPLOY_ROUTER_SINGLE_GROUP_FUSED',
        False,
    )
    static_fp8_use_scaled_mm = env_to_bool(
        'LMDEPLOY_STATIC_FP8_USE_SCALED_MM',
        False,
    )
    static_fp8_use_compiled_quant = env_to_bool(
        'LMDEPLOY_STATIC_FP8_USE_COMPILED_QUANT',
        False,
    )
    static_fp8_compiled_quant_token_counts = env_to_list_int(
        'LMDEPLOY_STATIC_FP8_COMPILED_QUANT_TOKEN_COUNTS',
        [1],
    )
    moe_static_fp8_use_compiled_quant = env_to_bool(
        'LMDEPLOY_MOE_STATIC_FP8_USE_COMPILED_QUANT',
        False,
    )

    # Hy3
    hy3_shared_expert_overlap = env_to_bool(
        'LMDEPLOY_HY3_SHARED_EXPERT_OVERLAP',
        False,
    )

    # multimodal memory
    image_cache_max_bytes = env_to_int('LMDEPLOY_IMAGE_CACHE_MAX_BYTES', 4 * 1024**3)
    multimodal_session_trim_count = env_to_int('LMDEPLOY_MULTIMODAL_SESSION_TRIM_COUNT', 128)

    # model format
    scale_fmt = os.getenv('LMDEPLOY_SCALE_FMT', None)
    fp8_moe_only = env_to_bool('LMDEPLOY_FP8_MOE_ONLY', False)

    # repetition check
    repetition_window_size = env_to_int('LMDEPLOY_REPETITION_WINDOW_SIZE', 1024)

    # qwen3.5 recurrent_state dtype
    fp32_mamba_ssm_dtype = env_to_bool('LMDEPLOY_FP32_MAMBA_SSM_DTYPE', False)

    # DSA indexer fusion
    disable_dsa_indexer_fusion = env_to_bool('LMDEPLOY_DISABLE_DSA_INDEXER_FUSION', False)

    # DSA indexer score memory
    dsa_indexer_max_logits_mb = max(1, env_to_int('LMDEPLOY_DSA_INDEXER_MAX_LOGITS_MB', 512))

    # sparse MLA attention
    sparse_mla_backend = env_to_choice('LMDEPLOY_SPARSE_MLA_BACKEND', 'flashmla',
                                       {'flashmla', 'tilelang', 'flashinfer'})

    # Disable dense prefill for sparse MLA; set before startup.
    mla_disable_dense_prefill = env_to_bool('LMDEPLOY_MLA_DISABLE_DENSE_PREFILL', False)

    # Set before startup: use unrotated BF16 KPool queries/cache instead of FP8.
    glm53_kpool_bf16 = env_to_bool('LMDEPLOY_GLM53_KPOOL_BF16', False)
    fla_flash_kda = os.getenv('FLA_FLASH_KDA') == '1' and os.getenv('FLA_DISABLE_BACKEND_DISPATCH') != '1'
    # Preserve the opt-in and path override used by earlier FlashKDA images.
    flash_kda_lib_path = os.getenv('LMDEPLOY_FLASH_KDA_LIB_PATH', os.getenv('LMDEPLOY_GLM53_FLASHKDA_LIBRARY', ''))
    if 'LMDEPLOY_FLASH_KDA_LIB' in os.environ:
        flash_kda_lib = env_to_bool('LMDEPLOY_FLASH_KDA_LIB')
    else:
        flash_kda_lib = env_to_bool('LMDEPLOY_GLM53_FLASHKDA', bool(flash_kda_lib_path))

    # cudagraph
    # fake capture flag for debug cudagraph padding behavior
    fake_capture = env_to_bool('LMDEPLOY_FAKE_CUDA_GRAPH_CAPTURE', False)
    piecewise_graph_trace = env_to_bool('LMDEPLOY_PIECEWISE_GRAPH_TRACE', False)
    enable_decode_torch_compile = env_to_bool('LMDEPLOY_ENABLE_DECODE_TORCH_COMPILE', False)

    # cuda communicator
    enable_flashinfer_allreduce = env_to_bool('LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE', False)
    enable_symm_mem_allreduce = env_to_bool('LMDEPLOY_ENABLE_SYMM_MEM_ALLREDUCE', False)
    # NCCL remains the default; launch and small-token policies are internal.
    enable_symm_mem_lmhead = env_to_bool('LMDEPLOY_ENABLE_SYMM_MEM_LMHEAD', False)
    symm_mem_lmhead_max_mb = max(1, env_to_int('LMDEPLOY_SYMM_MEM_LMHEAD_MAX_MB', 64))

    store_checkpoint_interval = env_to_int('LMDEPLOY_STORE_CHECKPOINT_INTERVAL', 0)
    store_checkpoint_keep = env_to_int('LMDEPLOY_STORE_CHECKPOINT_KEEP', 2)

    # Hybrid-engine latency control: bound prefill service while decode is runnable.
    interleaved_prefill_tokens = env_to_int('LMDEPLOY_INTERLEAVED_PREFILL_TOKENS', 0)
    dp_prefill_period = env_to_int('LMDEPLOY_DP_PREFILL_PERIOD', 0)
    # Negotiated once across all ranks of each DP CPU group.
    dp_shm_gather = env_to_bool('LMDEPLOY_DP_SHM_GATHER', True)

    # opt-ttft
    opt_ttft_policy = env_to_choice('LMDEPLOY_PT_TTFT_POLICY', 'size', {'fifo', 'size'})
    opt_ttft_short_turns = max(1, env_to_int('LMDEPLOY_PT_TTFT_SHORT_TURNS', 3))
    opt_ttft_aging_sec = env_to_float('LMDEPLOY_PT_TTFT_AGING_SEC', 2.0)

    # DeepSeek-V4.1 MXFP4 MoE
    v41_moe_backend = env_to_choice(
        'LMDEPLOY_V41_MOE_BACKEND',
        'auto',
        {
            'auto',
            'deepgemm_mega_moe',
            'flashinfer_humming',
            'flashinfer_w4a16',
            'humming',
            'humming_indexed',
            'mega_moe',
            'triton',
        },
    )
    v41_moe_autotune = env_to_bool('LMDEPLOY_V41_MOE_AUTOTUNE', False)
    v41_moe_autotune_cache = os.getenv('LMDEPLOY_V41_MOE_AUTOTUNE_CACHE', None)
    # DeepSeek-V4.1 decoder SWA bounded 128-token tail replay at the last KV-source layer (cut=20).
    # Default-ON for serving throughput (matching vLLM #59894 and SGLang #44403). Note that 20 stacked
    # SWA layers have a theoretical receptive field of 1 + 20 * 127 = 2541 tokens; callers requiring
    # strict multi-layer receptive-field prefill equivalence (e.g., RL logprob evaluation) should set
    # LMDEPLOY_V41_DECODER_REPLAY=0 or enable_deterministic=True.
    v41_swa_recovery_policy = os.getenv('LMDEPLOY_V41_SWA_RECOVERY_POLICY')
    v41_encoder_swa_bounded_replay = os.getenv('LMDEPLOY_V41_ENCODER_SWA_BOUNDED_REPLAY')
    v41_decoder_swa_bounded_replay = os.getenv('LMDEPLOY_V41_DECODER_SWA_BOUNDED_REPLAY')
    v41_hot_swa_pool_backend = os.getenv('LMDEPLOY_V41_HOT_SWA_POOL_BACKEND')
    v41_hot_swa_pool_slots = env_to_int('LMDEPLOY_V41_HOT_SWA_POOL_SLOTS', None)
    v41_hot_swa_ttl_sec = env_to_float('LMDEPLOY_V41_HOT_SWA_TTL_SEC', 180.0)
    v41_allow_approx_replay_in_exact = env_to_bool('LMDEPLOY_V41_ALLOW_APPROX_REPLAY_IN_EXACT', False)
    v41_decoder_replay = env_to_bool('LMDEPLOY_V41_DECODER_REPLAY', True)
    v41_decoder_replay_min_dropped = max(0, env_to_int('LMDEPLOY_V41_DECODER_REPLAY_MIN_DROPPED', 64))
    v41_decoder_replay_cudagraph = env_to_bool('LMDEPLOY_V41_DECODER_REPLAY_CUDAGRAPH', True)
    # DeepSeek-V4.1 GEMV / LM-head / Engram / Prefix-cache / CUDA-graph controls.
    v41_fp8_b32_gemv = env_to_bool('LMDEPLOY_V41_FP8_B32_GEMV', True)
    v41_engram_frozen = env_to_bool('LMDEPLOY_V41_ENGRAM_FROZEN', True)
    v41_mtp_frozen = env_to_bool('LMDEPLOY_V41_MTP_FROZEN', True)
    v41_prefix_cache_state_budget = max(0, env_to_int('LMDEPLOY_V41_PREFIX_CACHE_STATE_BUDGET', 1024))
    v41_prefill_save_last_only = env_to_bool('LMDEPLOY_V41_PREFILL_SAVE_LAST_ONLY', True)
    v41_prefill_save_alignment = max(0, env_to_int('LMDEPLOY_V41_PREFILL_SAVE_ALIGNMENT', 128))
    v41_cudagraph_warmup_max_len = max(0, env_to_int('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', 262144))
    engram_placement = env_to_choice('LMDEPLOY_ENGRAM_PLACEMENT', 'auto', {'auto', 'cpu', 'gpu'})
    engram_gpu_peer = env_to_bool('LMDEPLOY_ENGRAM_GPU_PEER', True)
    engram_cpu_uva = env_to_bool('LMDEPLOY_ENGRAM_CPU_UVA', True)
    engram_chunk_mb = env_to_int('LMDEPLOY_ENGRAM_CHUNK_MB', None)
    engram_reload_on_wakeup = env_to_bool('LMDEPLOY_ENGRAM_RELOAD_ON_WAKEUP', True)
    engram_load_on_empty_init = env_to_bool('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', True)


def is_v41_mtp_frozen() -> bool:
    """Resolve the actor's MTP policy at the weight lifecycle boundary."""
    return env_to_bool('LMDEPLOY_V41_MTP_FROZEN', v41_mtp_frozen)


def get_all_envs():
    """Get all environment variables."""
    return _ENVS
