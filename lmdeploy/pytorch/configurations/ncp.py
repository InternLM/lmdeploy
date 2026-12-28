# Copyright (c) OpenMMLab. All rights reserved.
import math
from copy import copy
from functools import partial

from lmdeploy.hf_configs.configuration_ncp import NCP_CONFIG_CLASSES, NCPQwen35V4Config

from .builder import AutoModelConfigBuilder
from .default import DefaultModelConfigBuilder


def get_ncp_rotary_config(config):
    """Resolve the rotary settings for the MLA positional sub-head."""
    scaling = getattr(config, 'rope_scaling', None)
    parameters = getattr(config, 'rope_parameters', None)
    if parameters and scaling and parameters != scaling:
        raise ValueError('NCP rope_parameters and rope_scaling disagree.')
    params = parameters or scaling or {}
    if not isinstance(params, dict):
        raise ValueError('NCP rotary parameters must be a dictionary.')
    rope_type = params.get('rope_type', params.get('type', 'default'))
    if rope_type == 'yarn':
        fixed = dict(rope_type='yarn', original_max_position_embeddings=8192, factor=32.0,
                     beta_fast=32.0, beta_slow=1.0, truncate=True, mscale=1.0, mscale_all_dim=0.0)
        if (any(params.get(k) != v for k, v in fixed.items()) or config.max_position_embeddings != 262144
                or not math.isclose(params.get('attention_factor', 0.0), 1.0 + 0.1 * math.log(32), rel_tol=1e-12)):
            raise ValueError('Unsupported NCP YaRN scaling parameters or position window.')
        return config

    allowed = {'rope_type', 'type', 'rope_theta', 'partial_rotary_factor'}
    if rope_type != 'default' or params.get('type', 'default') != 'default' or params.keys() - allowed:
        raise ValueError('Unsupported NCP RoPE scaling parameters.')
    if config.model_type == NCPQwen35V4Config.model_type:
        raise ValueError('NCP V4 requires explicit YaRN scaling parameters.')
    if config.max_position_embeddings != 8192:
        raise ValueError('NCP default RoPE requires an 8192-token window. Extended windows require YaRN.')

    # Older configs can omit both HF fields. Express MLA's positional width
    # relative to the full head without changing the shared checkpoint config.
    rotary = copy(config)
    rotary.rope_parameters = dict(params)
    theta = getattr(config, 'rope_theta', None)
    rotary.rope_parameters.setdefault('rope_theta', config.rotary_base if theta is None else theta)
    width = config.qk_pos_emb_head_dim * config.mla_rotary_percent
    rotary.rope_parameters.setdefault('partial_rotary_factor', width / config.head_dim)
    return rotary


def validate_ncp_rotary(config):
    from lmdeploy.pytorch.nn.rotary_embedding import build_rotary_params, get_rope_theta
    config = get_ncp_rotary_config(config)
    base = get_rope_theta(config)
    if not isinstance(base, (int, float)) or not math.isfinite(base) or base <= 1:
        raise ValueError('NCP rope_theta (rotary_base) must be finite and greater than one.')
    width = config.qk_pos_emb_head_dim * config.mla_rotary_percent
    fraction = build_rotary_params(config).get('partial_rotary_factor', 1.0)
    if base != config.rotary_base or config.head_dim * fraction != width or width != 64:
        raise ValueError('Unsupported NCP rotary width or frequency scale.')


def validate_ncp_config(config):
    """Validate the supported raw-logit NCP checkpoint architecture."""
    if getattr(config, 'model_type', None) not in NCP_CONFIG_CLASSES:
        raise ValueError('Unsupported NCP model_type.')
    expected = dict(concept_merge_mode='raw_logits', chunk_size=4, shift_tokens=3, tie_word_embeddings=False,
                    branch_output_rmsnorm=True, attention_output_gate=False)
    for name, value in expected.items():
        if getattr(config, name, None) != value:
            raise ValueError(f'NCP requires {name}={value!r}.')
    if getattr(config, 'quantization_config', None):
        raise ValueError('NCP quantized weights are not supported.')
    validate_ncp_rotary(config)
    if config.self_mudd_block_size != 4 or config.cross_mudd_block_size != 4:
        raise ValueError('NCP self and cross depth sources currently require blocks of four layers.')
    for stage in ('encoder', 'predictor', 'decoder'):
        depth = getattr(config, f'{stage}_layers')
        if depth % 4 or depth > 16:
            raise ValueError(f'NCP {stage} depth must be a multiple of four, at most sixteen layers.')
    positive_fields = (
        'hidden_size', 'intermediate_size', 'vocab_size', 'encoder_layers', 'predictor_layers',
        'decoder_layers', 'self_mudd_block_size', 'cross_mudd_block_size', 'num_codebooks',
        'codebook_size', 'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
        'linear_value_head_dim', 'linear_conv_kernel_dim', 'q_lora_rank', 'kv_lora_rank',
        'num_attention_heads', 'qk_head_dim', 'qk_pos_emb_head_dim', 'v_head_dim',
    )
    for name in positive_fields:
        value = getattr(config, name, None)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f'NCP {name} must be a positive integer.')
    if config.hidden_size % config.num_codebooks:
        raise ValueError('NCP hidden_size must be divisible by num_codebooks.')
    if config.linear_num_value_heads % config.linear_num_key_heads:
        raise ValueError('NCP value heads must be divisible by key heads.')
    if config.num_key_value_heads != config.num_attention_heads:
        raise ValueError('NCP expanded MLA requires equal query and KV head counts.')
    if config.num_hidden_layers != sum(getattr(config, f'{stage}_layers')
                                       for stage in ('encoder', 'predictor', 'decoder')):
        raise ValueError('NCP num_hidden_layers must equal the sum of the three stage depths.')
    for stage in ('encoder', 'predictor'):
        depth = getattr(config, f'{stage}_layers')
        count = 1 + (depth + config.cross_mudd_block_size - 1) // config.cross_mudd_block_size
        if getattr(config, f'{stage}_cross_num_sources') != count:
            raise ValueError(f'NCP {stage} cross source count must be {count}.')


def validate_ncp_geometry(config):
    """Reject unsupported executable shapes before allocating model weights.

    Small CPU/meta models remain useful for loader tests; CUDA execution uses the kernel geometry validated for this
    checkpoint family.
    """
    expected = dict(hidden_size=4096, linear_conv_kernel_dim=4, linear_key_head_dim=128,
                    linear_value_head_dim=128, linear_num_key_heads=16, linear_num_value_heads=32,
                    num_attention_heads=24, qk_head_dim=192, qk_pos_emb_head_dim=64,
                    v_head_dim=256, q_lora_rank=1536, kv_lora_rank=512,
                    layernorm_epsilon=1e-6, mudd_epsilon=1e-6, cross_mudd_epsilon=1e-6,
                    encoder_layers=8, predictor_layers=16, decoder_layers=8, concept_route_epsilon=1e-5)
    for name, value in expected.items():
        if getattr(config, name, None) != value:
            raise ValueError(f'NCP execution requires {name}={value!r}.')
    rotary_width = config.qk_pos_emb_head_dim * getattr(config, 'mla_rotary_percent', 1.0)
    if (not math.isfinite(rotary_width) or rotary_width != int(rotary_width) or rotary_width <= 0
            or rotary_width > config.qk_pos_emb_head_dim or int(rotary_width) % 2):
        raise ValueError('NCP MLA rotary width must be an even integer within the positional head width.')
    if not math.isfinite(config.rotary_base) or config.rotary_base <= 0:
        raise ValueError('NCP rotary_base must be finite and positive.')


def _has_module_spec(name: str) -> bool:
    """Return True when ``name`` and its parent packages are importable.

    Installed packages have a module origin; PEP-420 namespace directories do not.
    """
    from importlib.util import find_spec
    prefix = ''
    for part in name.split('.'):
        prefix = f'{prefix}.{part}' if prefix else part
        try:
            spec = find_spec(prefix)
        except ModuleNotFoundError:
            return False
        if spec is None:
            return False
        if prefix == name and getattr(spec, 'origin', '') is None:
            # PEP-420 namespace directories (``origin is None``) are not
            # installed packages; in particular a local ``dlinfer/`` directory
            # must not trigger the Ascend runtime rejection.
            return False
    return True


_WARNED_OPTIONAL_DEPS: set[str] = set()


def warn_missing_optional_dep(key: str, message: str, *args, always: bool = False) -> None:
    """Log an optional Hopper dependency fallback without repeating it at
    backend init."""
    if not always and key in _WARNED_OPTIONAL_DEPS:
        return
    from lmdeploy.utils import get_logger
    _WARNED_OPTIONAL_DEPS.add(key)
    get_logger('lmdeploy').warning(message, *args)


def _check_cuda_ncp_runtime(device):
    """Check CUDA dependencies used by NCP's explicit operator paths."""
    for package in ('fla', 'flash_attn_interface'):
        if not _has_module_spec(package):
            raise ImportError(f'NCP execution requires {package}.')
    from lmdeploy.pytorch.kernels.cuda.utils import is_hopper
    if is_hopper(device):
        if not _has_module_spec('ncp_flash_mla'):
            warn_missing_optional_dep(
                'ncp_flash_mla',
                'Optional package ncp_flash_mla is not installed on Hopper; '
                'compact MLA KV cache is disabled (falling back to expanded FA3 KV cache, ~20x KV memory).',
                always=True,
            )
        missing_cute = [pkg for pkg in ('cutlass.cute', 'cuda.bindings') if not _has_module_spec(pkg)]
        if missing_cute:
            warn_missing_optional_dep(
                'hopper_self_mudd',
                'Optional Hopper Self-MUDD dependencies (%s) are not installed; '
                'falling back to ordered Triton Self-MUDD kernels.',
                ', '.join(missing_cute),
                always=True,
            )


def _check_ascend_ncp_runtime(device):
    """Check dependencies used by NCP's native Ascend execution path."""
    if not _has_module_spec('torch_npu'):
        raise ImportError('NCP Ascend execution requires torch_npu.')
    if _has_module_spec('dlinfer'):
        raise ImportError('NCP Ascend execution uses the native backend and does not support dlinfer.')


_DEVICE_RUNTIME_CHECKS = {
    'cuda': _check_cuda_ncp_runtime,
    'ascend': _check_ascend_ncp_runtime,
}


def check_ncp_runtime(device, config=None):
    """Validate NCP geometry and backend-specific runtime dependencies."""
    device_type = str(device).split(':', 1)[0]
    check_device = _DEVICE_RUNTIME_CHECKS.get(device_type)
    if check_device is None:
        supported = ', '.join(sorted(_DEVICE_RUNTIME_CHECKS)).upper()
        raise ValueError(
            f'NCP execution on device {device_type!r} is not supported yet; currently requires {supported}.')
    if config is not None:
        validate_ncp_geometry(config)
    check_device(device)


class NCPModelConfigBuilder(AutoModelConfigBuilder):
    """Build NCP metadata without treating GDN layers as KV-cache layers."""

    @classmethod
    def condition(cls, hf_config):
        return hf_config.model_type in NCP_CONFIG_CLASSES

    @classmethod
    def build(cls, hf_config, model_path=None, tp=1, **kwargs):
        validate_ncp_config(hf_config)
        if kwargs.get('spec_method') is not None or kwargs.get('is_draft_model') or kwargs.get('num_spec_tokens', 0):
            raise ValueError('NCP host sequence metadata currently supports ordinary AR execution only.')
        if tp != 1 or kwargs.get('ep', 1) != 1:
            raise ValueError('NCP currently requires one model replica per device (TP=EP=1).')
        cfg = DefaultModelConfigBuilder.build(hf_config, model_path, tp=tp, **kwargs)
        cfg.num_layers = sum(getattr(hf_config, f'{stage}_layers') // 4
                             for stage in ('encoder', 'predictor', 'decoder'))
        cfg.head_dim = hf_config.qk_head_dim + hf_config.qk_pos_emb_head_dim
        cfg.k_head_dim = cfg.head_dim
        cfg.v_head_dim = hf_config.v_head_dim
        from lmdeploy.pytorch.models.ncp.cache import build_state_specs, validate_cache_config
        cfg.state_cache_specs = build_state_specs(hf_config)
        cfg.states_shapes = [((len(spec.layer_ids), *spec.shape) if spec.layer_ids is not None else spec.shape,
                              spec.dtype) for spec in cfg.state_cache_specs]
        cfg.state_cache_is_indexed = False
        cfg.max_supported_session_len = hf_config.max_position_embeddings
        from lmdeploy.pytorch.models.ncp.sampling import NCPLogitsProcessor
        cfg.logits_processor_cls = NCPLogitsProcessor
        cfg.decode_phase_period = hf_config.chunk_size
        cfg.requires_sequence_info = True
        cfg.supports_mixed_prefill = True
        cfg.state_cache_reset_on_start = True
        cfg.use_standard_kv_cache = False
        cfg.update_cache_config_func = validate_cache_config
        cfg.check_env_func = partial(check_ncp_runtime, config=hf_config)
        return cfg
