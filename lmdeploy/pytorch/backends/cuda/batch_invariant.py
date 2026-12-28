# Copyright (c) OpenMMLab. All rights reserved.
"""Batch-invariant CUDA math policy helpers."""

import os
from threading import RLock

import torch

from lmdeploy.pytorch.config import BackendConfig
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

_CUBLAS_WORKSPACE_CONFIG = ':16:8'
_CUBLASLT_WORKSPACE_SIZE = '1'
_BATCH_INVARIANT_POLICY_ENABLED = False
_cuda_engine_mode: bool | None = None
_policy_lock = RLock()


def prepare_cuda_engine_mode(enabled: bool, *, claim: bool = True):
    """CUDA math settings are process-wide.

    Never change a live engine's mode.
    """
    global _cuda_engine_mode
    with _policy_lock:
        if _cuda_engine_mode is not None and enabled != _cuda_engine_mode:
            raise RuntimeError('Cannot mix batch-invariant ON and OFF CUDA engines in one process; '
                               'start a separate process for the other mode.')
        if enabled:
            _set_env_before_cuda_init('CUBLAS_WORKSPACE_CONFIG', _CUBLAS_WORKSPACE_CONFIG)
            _set_env_before_cuda_init('CUBLASLT_WORKSPACE_SIZE', _CUBLASLT_WORKSPACE_SIZE)
        if claim:
            _cuda_engine_mode = enabled


def is_batch_invariant_policy_enabled() -> bool:
    """Return whether the CUDA batch-invariant policy has been applied."""
    return _BATCH_INVARIANT_POLICY_ENABLED


def allow_dense_dsa_prefill() -> bool:
    """Allow the dense prefill shortcut only when the sparse arithmetic path is
    not required."""
    from lmdeploy.pytorch import envs
    return not is_batch_invariant_policy_enabled() and not envs.mla_disable_dense_prefill


def get_fa3_decode_num_splits() -> int:
    """Get FA3 decode split policy."""
    return 1 if is_batch_invariant_policy_enabled() else 0


def _cuda_initialized() -> bool:
    """Return whether CUDA is already initialized without initializing it."""
    try:
        return torch.cuda.is_initialized()
    except Exception:
        return False


def _set_env_before_cuda_init(name: str, value: str):
    """Set an env var that must take effect before CUDA/cuBLAS init."""
    current = os.environ.get(name)
    if current == value:
        return
    if _cuda_initialized():
        found = current if current is not None else '<unset>'
        raise RuntimeError(
            f'enable_batch_invariant requires {name}={value}, but found {name}={found} '
            'after CUDA was already initialized. Set the environment before importing/running LMDeploy, '
            'or create the engine before any CUDA work in this process.')
    if current is not None:
        logger.warning(f'Override {name}={current} with {name}={value} for enable_batch_invariant.')
    os.environ[name] = value


def _set_torch_precision_policy():
    """Disable CUDA matmul precision shortcuts that can change reductions."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')

    if hasattr(torch.backends.cuda.matmul, 'fp32_precision'):
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
    cudnn_conv = getattr(torch.backends.cudnn, 'conv', None)
    if cudnn_conv is not None and hasattr(cudnn_conv, 'fp32_precision'):
        cudnn_conv.fp32_precision = 'ieee'
    cudnn_rnn = getattr(torch.backends.cudnn, 'rnn', None)
    if cudnn_rnn is not None and hasattr(cudnn_rnn, 'fp32_precision'):
        cudnn_rnn.fp32_precision = 'ieee'

    preferred_blas_library = getattr(torch.backends.cuda, 'preferred_blas_library', None)
    if preferred_blas_library is not None:
        preferred_blas_library(backend='cublaslt')

    matmul_backend = torch.backends.cuda.matmul
    for dtype_name in ('fp16', 'bf16'):
        attr_name = f'allow_{dtype_name}_reduced_precision_reduction'
        if hasattr(matmul_backend, attr_name):
            try:
                setattr(matmul_backend, attr_name, (False, False))
            except (TypeError, RuntimeError):
                setattr(matmul_backend, attr_name, False)
        split_k_attr_name = f'{attr_name}_split_k'
        if hasattr(matmul_backend, split_k_attr_name):
            try:
                setattr(matmul_backend, split_k_attr_name, False)
            except AttributeError:
                pass


def validate_batch_invariant_device(device: int | torch.device | None = None):
    """Validate that the current CUDA device is in the initial support
    scope."""
    if not torch.cuda.is_available():
        raise RuntimeError('enable_batch_invariant currently requires a CUDA Hopper GPU.')

    major, minor = torch.cuda.get_device_capability(device)
    if major != 9:
        device_name = torch.cuda.get_device_name(device)
        raise RuntimeError(
            'enable_batch_invariant currently supports Hopper CUDA GPUs only, '
            f'but detected {device_name} with SM{major}.{minor}.')


def apply_batch_invariant_policy(config: BackendConfig,
                                 *,
                                 validate_device: bool = False):
    """Apply the opt-in Hopper batch-invariant policy.

    The environment settings must be applied before CUDA/cuBLAS/cuBLASLt choose algorithms. Call this once in the parent
    process before any CUDA query, and again in worker processes before they build models or initialize CUDA-heavy
    runtime state.
    """
    global _BATCH_INVARIANT_POLICY_ENABLED

    if not config.enable_batch_invariant:
        if validate_device:  # real executor initialization, not a dry config probe
            prepare_cuda_engine_mode(False)
        return

    if config.device_type != 'cuda':
        raise ValueError('enable_batch_invariant is currently supported only for CUDA backend.')

    prepare_cuda_engine_mode(True)
    _set_torch_precision_policy()

    if validate_device:
        validate_batch_invariant_device()

    _BATCH_INVARIANT_POLICY_ENABLED = True


def _is_qwen35_fp8(model_config, tp_size, dp_size, ep_size):
    hf = model_config.hf_config
    if getattr(hf, 'model_type', None) != 'qwen3_5_moe':
        return False
    # Identify the validated 35B-A3B architecture, not the checkpoint directory name.
    text = hf.text_config
    if (text.num_hidden_layers, text.hidden_size, text.num_experts, text.num_experts_per_tok) != (40, 2048, 256, 8):
        return False
    scope = model_config.quant_config.fp8_quant_scope
    if (getattr(hf, 'quantization_config', None) or {}).get('lmdeploy_patched'):
        return tp_size == 4 and scope == 'moe_only' and model_config.fp32_lm_head
    return scope is None  # Prequantized checkpoint; no online conversion or FP32 head required.


def validate_batch_invariant_quantization(model_config, *, ep_size: int = 1, tp_size: int = 1, dp_size: int = 1):
    """Limit quantized BI to validated model, topology and FP8 recipes."""
    quant = model_config.quant_config
    if quant.quant_method is None:
        if ep_size > 1 and not (
            getattr(getattr(model_config, 'hf_config', None), 'model_type', None) in ('glm5_next', 'qwen3_5_moe')
            and getattr(model_config, 'dtype', None) == torch.bfloat16
            and ep_size in (4, 8)
        ):
            raise ValueError('enable_batch_invariant BF16 EP requires GLM-5.3 or Qwen3.5 MoE BF16 and EP4/EP8.')
        return
    supported = (
        (getattr(model_config.hf_config, 'model_type', None) == 'glm5_next'
         or _is_qwen35_fp8(model_config, tp_size, dp_size, ep_size))
        and model_config.dtype == torch.bfloat16
        and quant.quant_method == 'fp8'
        and quant.quant_dtype == torch.float8_e4m3fn
        and quant.activation_scheme == 'dynamic'
        and tuple(quant.weight_block_size or ()) == (128, 128)
        and quant.scale_fmt is None
    )
    if not supported:
        raise ValueError('enable_batch_invariant supports quantized model weights only for GLM-5.3 '
                         'or Qwen3.5-35B-A3B FP8 (DP1/EP1; prequantized, or online MoE-only with TP4 and FP32 head); '
                         'both require dynamic E4M3 FP8, 128x128 blocks, float scales and BF16 activations.')
