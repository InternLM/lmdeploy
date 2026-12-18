# Copyright (c) OpenMMLab. All rights reserved.
"""Resolve speculative model configuration and distributed capabilities."""
import copy
import os

from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
from lmdeploy.pytorch.config import CacheConfig, DistConfig, SpecDecodeConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.transformers import config_from_pretrained
from lmdeploy.utils import get_model

_EAGLE3_DEEPSEEK_ARCH = 'Eagle3DeepseekV2ForCausalLM'


def build_specdecode_config(target_model,
                            speculative_config: SpeculativeConfig,
                            engine_config: PytorchEngineConfig,
                            cache_config: CacheConfig,
                            dist_config: DistConfig,
                            trust_remote_code: bool = False,
                            ):
    """Build spec decode config."""
    def _build_draft_dist_ctx(dist_config, draft_arch):
        # TODO support tp > 1, ep > 1 for other methods
        if speculative_config.method in ('deepseek_mtp', 'qwen3_5_mtp', 'hy3_mtp'):
            draft_dist_config = dist_config
        elif speculative_config.method in ('dflash', 'dspark'):
            from lmdeploy.pytorch.spec_decode.dflash_utils import validate_block_draft_dist_config
            validate_block_draft_dist_config(dist_config, speculative_config.method)
            draft_dist_config = copy.deepcopy(dist_config)
        elif speculative_config.method == 'eagle3' and draft_arch == _EAGLE3_DEEPSEEK_ARCH:
            draft_dist_config = dist_config
        else:
            draft_dist_config = DistConfig()
        return draft_dist_config

    specdecode_config = None
    if speculative_config is not None:
        if speculative_config.enable_adaptive_verification:
            from .dflash_utils import supports_distributed_dflash2_av
            distributed = dist_config.dp != 1 or dist_config.ep != 1
            if (engine_config.device_type != 'cuda' or dist_config.dcp != 1
                    or (distributed and not supports_distributed_dflash2_av(dist_config))
                    or engine_config.enable_microbatch or engine_config.enable_return_routed_experts
                    or engine_config.enable_replayssm or cache_config.kv_transfer_config is not None
                    or cache_config.role != EngineRole.Hybrid):
                raise ValueError('DFlash2 adaptive verification requires CUDA, DCP=1, replica-local dense MLP TP '
                                 'and a single EP group for distributed inference. Microbatch, routed-expert '
                                 'output, ReplaySSM and KV transfer are unsupported.')
        if speculative_config.method == 'dspark':
            if engine_config.empty_init:
                raise ValueError('DSpark requires checkpoint-loaded draft weights; empty_init is not supported.')
            if cache_config.role != EngineRole.Hybrid:
                raise ValueError('DSpark does not support P/D disaggregation: migration omits draft KV.')
        draft_model = speculative_config.model
        if draft_model and not os.path.exists(speculative_config.model):
            draft_model = get_model(draft_model, engine_config.download_dir, engine_config.revision)
        draft_arch = None
        if speculative_config.method == 'eagle3' and draft_model is not None:
            draft_hf_config = config_from_pretrained(
                draft_model, trust_remote_code=trust_remote_code)
            draft_architectures = getattr(draft_hf_config, 'architectures', None) or []
            if draft_architectures:
                draft_arch = draft_architectures[0]
        draft_dist_config = _build_draft_dist_ctx(dist_config, draft_arch)
        if dist_config.dcp > 1 and draft_dist_config.dcp != dist_config.dcp:
            raise ValueError(
                f'DCP with speculative method={speculative_config.method}, draft_arch={draft_arch} '
                f'cannot share the target KV page table: target dcp={dist_config.dcp}, '
                f'draft dcp={draft_dist_config.dcp}. Use dcp=1.')
        draft_model_format = (
            None if draft_arch == _EAGLE3_DEEPSEEK_ARCH else engine_config.model_format)

        specdecode_config = SpecDecodeConfig.from_config(
            method=speculative_config.method,
            num_speculative_tokens=speculative_config.num_speculative_tokens,
            model=draft_model,
            target_model=target_model,
            target_cache_cfg=cache_config,
            dtype=engine_config.dtype,
            trust_remote_code=trust_remote_code,
            model_format=draft_model_format,
            hf_overrides=engine_config.hf_overrides,
            dist_config=draft_dist_config,
        )
    if specdecode_config is not None and speculative_config.method in ('dflash', 'dspark'):
        if dist_config.dp > 1 or dist_config.ep > 1:
            if engine_config.enable_microbatch:
                raise ValueError('DFlash-family DP/EP does not support microbatch overlap.')
            transfer = cache_config.kv_transfer_config
            from lmdeploy.pytorch.spec_decode.dflash_utils import is_dflash2
            paired_store = (cache_config.use_mooncake_store
                            and (speculative_config.method == 'dspark'
                                 or is_dflash2(specdecode_config.model_config.hf_config)))
            if (transfer is not None and transfer.is_kv_transfer_instance and not paired_store
                    or cache_config.role != EngineRole.Hybrid):
                raise ValueError('DFlash-family DP/EP does not support KV transfer or PD.')
    if specdecode_config is not None and speculative_config.method == 'dflash':
        from lmdeploy.pytorch.spec_decode.dflash_utils import is_dflash2
        draft_hf = specdecode_config.model_config.hf_config
        adaptive = speculative_config.enable_adaptive_verification
        if adaptive and not is_dflash2(draft_hf):
            raise ValueError('Adaptive verification requires a DFlash2DraftModel checkpoint.')
        if is_dflash2(draft_hf):
            specdecode_config.enable_adaptive_verification = adaptive
            draft_hf.adaptive_verification = adaptive
            if engine_config.empty_init:
                raise ValueError('DFlash2 does not support empty_init: live weight loading is not supported.')
            from lmdeploy.pytorch.backends.cuda.attention import _enable_fa3
            head_dim = specdecode_config.model_config.hf_config.head_dim
            if not _enable_fa3(False, False, 1, head_dim):
                raise ValueError('DFlash2 requires verified draft FA3; target DSA is independent.')
            transfer = cache_config.kv_transfer_config
            if (transfer is not None and transfer.is_kv_transfer_instance and not cache_config.use_mooncake_store
                    or cache_config.role != EngineRole.Hybrid):
                raise ValueError('DFlash2 PD disaggregation is not supported.')
            if (dist_config.dp > 1 or dist_config.ep > 1
                    or cache_config.enable_prefix_caching or cache_config.use_mooncake_store):
                # Model/topology compatibility was checked with the resolved
                # target in from_config. These are serving-mode constraints.
                if engine_config.piecewise_cudagraph_max_tokens is not None:
                    raise ValueError('DFlash2 DP/EP or prefix/Store does not support piecewise CUDA Graph.')
                if engine_config.enable_microbatch:
                    raise ValueError('DFlash2 DP/EP or prefix/Store does not support microbatch overlap.')
                if engine_config.enable_replayssm or cache_config.num_cpu_blocks:
                    raise ValueError('DFlash2 DP/EP does not support ReplaySSM or CPU KV paging.')
    return specdecode_config
