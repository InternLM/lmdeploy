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
    # loader
    random_load_weight = env_to_bool('LMDEPLOY_RANDOM_LOAD_WEIGHT', True)

    # profile
    ray_nsys_enable = env_to_bool('LMDEPLOY_RAY_NSYS_ENABLE', False)
    ray_nsys_output_prefix = os.getenv('LMDEPLOY_RAY_NSYS_OUT_PREFIX', None)

    # ascend
    ascend_set_rt_visable_devices_by_ray = env_to_bool('ASCEND_SET_RT_VISIBLE_DEVICES_BY_RAY', False)

    # ncp (ascend execution knobs)
    ncp_gdn_chunk_prefill = env_to_bool('NCP_GDN_CHUNK_PREFILL', True)
    ncp_mla_prefill_vect = env_to_bool('NCP_MLA_PREFILL_VECT', True)
    ncp_graph_window = env_to_int('NCP_GRAPH_WINDOW', 2048)
    # Cross-step MLA record-index cache: disabled by default until request
    # identity and page-table consistency can be validated (Predictor rows
    # may switch active requests while per-row totals still grow by one).
    ncp_idx_cache_disable = env_to_bool('NCP_IDX_CACHE_DISABLE', True)
    ncp_idx_cache_verify = env_to_bool('NCP_IDX_CACHE_VERIFY', False)
    ncp_idx_min_window = env_to_int('NCP_IDX_MIN_WINDOW', 0)
    ncp_graph_debug = env_to_bool('NCP_GRAPH_DEBUG', False)
    # Convergence execution knobs (defaults preserved from the Ascend branch).
    ncp_prefill_piecewise = env_to_bool('NCP_PREFILL_PIECEWISE', True)
    ncp_prefill_stages = env_to_choice('NCP_PREFILL_STAGES', 'all', {'encoder', 'all'})
    ncp_prefill_graph_buckets = os.getenv('NCP_PREFILL_GRAPH_BUCKETS', None)
    ncp_prefill_gdn_graph = env_to_bool('NCP_PREFILL_GDN_GRAPH', False)
    ncp_prefill_mla_split = env_to_bool('NCP_PREFILL_MLA_SPLIT', False)
    ncp_concept_f32_cache = env_to_bool('NCP_CONCEPT_F32_CACHE', False)
    ncp_concept_bmm = env_to_bool('NCP_CONCEPT_BMM', True)
    ncp_conceptstate_triton = env_to_bool('NCP_CONCEPTSTATE_TRITON', True)
    ncp_gdn_state_triton = env_to_bool('NCP_GDN_STATE_TRITON', True)
    ncp_gdn_recurrent_math_triton = env_to_bool('NCP_GDN_RECURRENT_MATH_TRITON', True)
    ncp_gdn_decode_small_op = env_to_bool('NCP_GDN_DECODE_SMALL_OP', False)
    ncp_gdn_batched_state_kernel = env_to_bool('NCP_GDN_BATCHED_STATE_KERNEL', True)
    ncp_gdn_chunk_batched = env_to_bool('NCP_GDN_CHUNK_BATCHED', True)
    ncp_gdn_fla_npu = env_to_bool('NCP_GDN_FLA_NPU', True)
    ncp_gdn_cast_cache = env_to_bool('NCP_GDN_CAST_CACHE', False)
    ncp_bundled_tail = env_to_bool('NCP_BUNDLED_TAIL', True)
    ncp_inplacecopy_fusion = env_to_bool('NCP_INPLACECOPY_FUSION', True)
    ncp_attendprep_hostcut = env_to_choice('NCP_ATTENDPREP_HOSTCUT', '0', {'0', '1', '2'})
    ncp_mla_batch_pagewrite = env_to_choice('NCP_MLA_BATCH_PAGEWRITE', '2', {'0', '1', '2'})
    ncp_mla_contig_weights = env_to_bool('NCP_MLA_CONTIG_WEIGHTS', False)
    ncp_mla_fused_a = env_to_bool('NCP_MLA_FUSED_A', False)
    ncp_mla_fused_sk = env_to_bool('NCP_MLA_FUSED_SK', False)
    ncp_mla_headinner = env_to_int('NCP_MLA_HEADINNER', 3)
    ncp_mla_idx_fuse = env_to_bool('NCP_MLA_IDX_FUSE', True)
    # Dynamic-length decode graph: MLA decode kernels read device kv_seqlens
    # and page tables at replay time (sequence length no longer in graph key).
    ncp_mla_dyn_window = env_to_bool('NCP_MLA_DYN_WINDOW', True)
    # 8 splits (not 16): precision gate on 4-card DeepSeek-LeetCode gives
    # 38/180 (21.11%) at 8 vs 34/180 (-1.11pp, fail) at 16; static+skew-fix
    # path gives 35/180. Wall time is unchanged (~74s). Override with
    # NCP_MLA_DYN_SPLITS=16 for the original tuning.
    ncp_mla_dyn_splits = env_to_int('NCP_MLA_DYN_SPLITS', 8)
    ncp_mla_dyn_block_n = env_to_int('NCP_MLA_DYN_BLOCK_N', 16)
    ncp_mla_prefill_vect_cells = env_to_int('NCP_MLA_PREFILL_VECT_CELLS', 1 << 18)
    ncp_mla_triton = env_to_bool('NCP_MLA_TRITON', True)
    ncp_wide_rms_fused = env_to_bool('NCP_WIDE_RMS_FUSED', True)
    ncp_mudd_const_f32 = env_to_bool('NCP_MUDD_CONST_F32', False)
    ncp_mudd_epilogue_triton = env_to_bool('NCP_MUDD_EPILOGUE_TRITON', True)
    ncp_mudd_hostcut = env_to_bool('NCP_MUDD_HOSTCUT', True)
    ncp_mudd_npu_gelu = env_to_bool('NCP_MUDD_NPU_GELU', True)
    ncp_mudd_npu_rstd = env_to_bool('NCP_MUDD_NPU_RSTD', True)
    ncp_mudd_triton = env_to_bool('NCP_MUDD_TRITON', True)
    ncp_norm_npu_fast = env_to_bool('NCP_NORM_NPU_FAST', True)

    # dp
    dp_master_addr = os.getenv('LMDEPLOY_DP_MASTER_ADDR', None)
    dp_master_port = os.getenv('LMDEPLOY_DP_MASTER_PORT', None)

    # executor
    executor_backend = os.getenv('LMDEPLOY_EXECUTOR_BACKEND', None)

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

    # An explicit override applies to both models. Only NCP defaults to FP32.
    fp32_mamba_ssm_dtype = env_to_bool('LMDEPLOY_FP32_MAMBA_SSM_DTYPE', False)
    ncp_fp32_gdn_state = env_to_bool('LMDEPLOY_FP32_MAMBA_SSM_DTYPE', True)
    fused_gdn_prefill = env_to_bool('LMDEPLOY_FUSED_GDN_PREFILL', True)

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
    enable_decode_torch_compile = env_to_bool('LMDEPLOY_ENABLE_DECODE_TORCH_COMPILE', False)

    # cuda communicator
    enable_flashinfer_allreduce = env_to_bool('LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE', False)
    enable_symm_mem_allreduce = env_to_bool('LMDEPLOY_ENABLE_SYMM_MEM_ALLREDUCE', False)
    # NCCL remains the default; launch and small-token policies are internal.
    enable_symm_mem_lmhead = env_to_bool('LMDEPLOY_ENABLE_SYMM_MEM_LMHEAD', False)
    symm_mem_lmhead_max_mb = max(1, env_to_int('LMDEPLOY_SYMM_MEM_LMHEAD_MAX_MB', 64))

    # opt-ttft
    opt_ttft_policy = env_to_choice('LMDEPLOY_PT_TTFT_POLICY', 'size', {'fifo', 'size'})
    opt_ttft_short_turns = max(1, env_to_int('LMDEPLOY_PT_TTFT_SHORT_TURNS', 3))
    opt_ttft_aging_sec = env_to_float('LMDEPLOY_PT_TTFT_AGING_SEC', 2.0)


def get_all_envs():
    """Get all environment variables."""
    return _ENVS
