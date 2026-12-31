# Copyright (c) OpenMMLab. All rights reserved.
import importlib.util
import os
from typing import Any, Literal

import torch

from lmdeploy.pytorch import envs

_V41_MODEL_TYPES = frozenset({'deepseek_v41', 'deepseek_v41_text'})


def _is_deepseek_v41_config(dist_config: Any, model_config: Any = None) -> bool:
    """Return whether ``dist_config`` or ``model_config`` represents
    DeepSeek-V4.1."""
    if getattr(dist_config, '_is_deepseek_v41', False) or getattr(dist_config, '_v41_auto_flashinfer_allreduce', False):
        return True
    if model_config is None:
        return False
    hf_cfg = getattr(model_config, 'hf_config', model_config)
    text_cfg = getattr(hf_cfg, 'text_config', hf_cfg)
    for cfg in (hf_cfg, text_cfg):
        model_type = str(getattr(cfg, 'model_type', '') or '').strip().lower()
        if model_type in _V41_MODEL_TYPES:
            return True
        archs = getattr(cfg, 'architectures', None) or ()
        if any('deepseekv41' in str(a).lower() for a in archs):
            return True
        if getattr(cfg, 'engram_vocab_size', None):
            return True
    return False


def _is_sm90_mega_moe_available() -> bool:
    """Return whether SM90 CUDA and ``deep_gemm_mega`` are available for auto
    MegaMoE."""
    if importlib.util.find_spec('deep_gemm_mega') is None:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability() == (9, 0)
    except Exception:
        return False


def get_cuda_communication_policy(dist_config, group_name: Literal['tp', 'dcp'] = 'tp'):
    """Resolve opt-ins shared by Ray device binding and communicator admission.

    Return FlashInfer reduction, explicit symmetric reduction and symmetric gather flags, or None for an unsupported
    distribution. Provider conflicts are checked collectively by the communicator before allocating any workspace.
    """
    if getattr(dist_config, 'enable_deterministic', False):
        return None
    replicated_tp_ep = (
        dist_config.ep > 1
        and dist_config.attn_tp == dist_config.ep
        and getattr(dist_config, 'moe_tp', None) == 1
    )
    if dist_config.dp != 1 or (dist_config.ep != 1 and not replicated_tp_ep) or dist_config.enable_microbatch:
        return None
    is_tp = group_name == 'tp'
    enable_gather = (
        (is_tp and envs.enable_symm_mem_lmhead)
        if replicated_tp_ep
        else (dist_config.communication_backend == 'auto' or (is_tp and envs.enable_symm_mem_lmhead))
    )
    auto_flashinfer = (
        bool(getattr(dist_config, '_v41_auto_flashinfer_allreduce', False))
        and 'LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE' not in os.environ
        and not envs.enable_symm_mem_allreduce
    )
    return (is_tp and (envs.enable_flashinfer_allreduce or auto_flashinfer),
            is_tp and envs.enable_symm_mem_allreduce,
            enable_gather)


def requires_cuda_peer_visibility(dist_config, moe_backend: str, model_config: Any = None) -> bool:
    """Whether workers need to see peer GPUs for node-local communication."""
    if moe_backend == 'deepgemm_mega_moe':
        return True
    dp = int(getattr(dist_config, 'dp', 1) or 1)
    ep = int(getattr(dist_config, 'ep', 1) or 1)
    attn_tp = int(getattr(dist_config, 'attn_tp', 1) or 1)
    moe_tp = int(getattr(dist_config, 'moe_tp', 1) or 1)
    world_size = int(getattr(dist_config, 'world_size', dp * attn_tp) or (dp * attn_tp))
    is_v41 = _is_deepseek_v41_config(dist_config, model_config)
    if not getattr(dist_config, 'enable_deterministic', False):
        v41_moe = str(os.environ.get('LMDEPLOY_V41_MOE_BACKEND', envs.v41_moe_backend)).strip().lower()
        if v41_moe in ('mega_moe', 'deepgemm_mega_moe') and ep > 1 and moe_tp == 1:
            return True
        if (v41_moe == 'auto'
                and ep > 1
                and moe_tp == 1
                and dp * attn_tp == ep == world_size
                and (dp > 1 or is_v41)
                and _is_sm90_mega_moe_available()):
            return True
    engram_place = str(os.environ.get('LMDEPLOY_ENGRAM_PLACEMENT', envs.engram_placement)).strip().lower()
    engram_peer = str(os.environ.get('LMDEPLOY_ENGRAM_GPU_PEER', '1' if envs.engram_gpu_peer else '0')).strip().lower()
    if engram_peer not in ('0', 'false', 'off', 'no'):
        if engram_place == 'gpu' and world_size > 1:
            return True
        if engram_place == 'auto' and is_v41 and world_size >= 8:
            return True
    for group_name, size in (('tp', dist_config.attn_tp), ('dcp', dist_config.dcp)):
        policy = get_cuda_communication_policy(dist_config, group_name)
        if size > 1 and policy is not None and any(policy):
            return True
    return False


def requires_ep_device_binding(dist_config, moe_backend: str, model_config: Any = None) -> bool:
    """Return whether ``ep_gpu_group`` must bind to the current CUDA device."""
    if int(getattr(dist_config, 'ep', 1) or 1) <= 1:
        return False
    if moe_backend == 'deepgemm_mega_moe':
        return True
    if model_config is None and not _is_deepseek_v41_config(dist_config, None):
        v41_moe = str(os.environ.get('LMDEPLOY_V41_MOE_BACKEND', envs.v41_moe_backend)).strip().lower()
        return (v41_moe in ('mega_moe', 'deepgemm_mega_moe')
                and not getattr(dist_config, 'enable_deterministic', False))
    return requires_cuda_peer_visibility(dist_config, moe_backend, model_config=model_config)
