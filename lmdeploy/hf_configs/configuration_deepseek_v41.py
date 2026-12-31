# Copyright (c) OpenMMLab. All rights reserved.
"""Local Transformers configuration for DeepSeek-V4.1-Flash.

Transformers releases that predate DeepSeek-V4.1 do not know the
``deepseek_v41`` model type. Keeping the configuration local lets LMDeploy
read official checkpoints without executing remote modeling code.
"""

from __future__ import annotations

import os
from typing import Any

from transformers.configuration_utils import PretrainedConfig

_DEEPSEEK_V41_TOP_LEVEL_CONFIG_KEYS = (
    'architectures',
    'vocab_size',
    'hidden_size',
    'moe_intermediate_size',
    'num_hidden_layers',
    'num_attention_heads',
    'num_key_value_heads',
    'head_dim',
    'qk_rope_head_dim',
    'q_lora_rank',
    'o_lora_rank',
    'o_groups',
    'hidden_act',
    'swiglu_limit',
    'rms_norm_eps',
    'attention_bias',
    'attention_dropout',
    'initializer_range',
    'use_cache',
    'tie_word_embeddings',
    'max_position_embeddings',
    'rope_theta',
    'rope_scaling',
    'rope_parameters',
    'n_routed_experts',
    'n_shared_experts',
    'num_experts_per_tok',
    'scoring_func',
    'topk_method',
    'norm_topk_prob',
    'routed_scaling_factor',
    'sliding_window',
    'compress_ratios',
    'compress_rope_theta',
    'kv_source_layer_ids',
    'index_source_layer_ids',
    'index_n_heads',
    'index_head_dim',
    'index_topk',
    'candidate_source_layer_id',
    'candidate_topk_blocks',
    'candidate_block_size',
    'hc_mult',
    'hc_sinkhorn_iters',
    'hc_eps',
    'engram_layer_ids',
    'engram_num_embeddings',
    'engram_max_ngram_size',
    'engram_vocab_size',
    'engram_n_heads',
    'engram_head_dim',
    'engram_pad_token_id',
    'engram_compressed_vocab_size',
    'num_nextn_predict_layers',
    'dspark_block_size',
    'dspark_noise_token_id',
    'dspark_target_layer_ids',
    'dspark_markov_rank',
    'dspark_n_routed_experts',
    'dspark_num_experts_per_tok',
    'pad_token_id',
    'bos_token_id',
    'eos_token_id',
    'quantization_config',
)

_DEEPSEEK_V41_OUTER_ONLY_CONFIG_KEYS = frozenset({
    'architectures',
    'quantization_config',
})

_DEFAULT_COMPRESS_RATIOS = [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
_DEFAULT_KV_SOURCE_LAYER_IDS = [2, 8, 14, 20]
_DEFAULT_INDEX_SOURCE_LAYER_IDS = [2, 8, 14, 20, 24, 28, 32, 36]
_DEFAULT_ENGRAM_LAYER_IDS = [1, 14]
_DEFAULT_ENGRAM_NUM_EMBEDDINGS = [384006168, 384016682]
_DEFAULT_DSPARK_TARGET_LAYER_IDS = [37, 38, 39]
_DEFAULT_ROPE_SCALING = {
    'rope_type': 'yarn',
    'factor': 16,
    'beta_fast': 32,
    'beta_slow': 1,
    'original_max_position_embeddings': 65536,
}


def _normalize_model_path(pretrained_model_name_or_path: str | os.PathLike[str] | None) -> str | None:
    """Resolve a config path to its containing directory when given a file."""
    if pretrained_model_name_or_path is None:
        return None
    path_str = os.fspath(pretrained_model_name_or_path)
    if not path_str:
        return None
    if os.path.isfile(path_str):
        return os.path.dirname(os.path.abspath(path_str))
    return path_str


class DeepseekV41TextConfig(PretrainedConfig):
    """Configuration of the DeepSeek-V4.1 text backbone."""

    model_type = 'deepseek_v41_text'
    base_config_key = 'text_config'
    keys_to_ignore_at_inference = ['past_key_values']

    def __init__(
        self,
        vocab_size: int = 129280,
        hidden_size: int = 5120,
        moe_intermediate_size: int = 2304,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 1,
        head_dim: int = 512,
        qk_rope_head_dim: int = 64,
        q_lora_rank: int = 1280,
        o_lora_rank: int = 1024,
        o_groups: int = 8,
        hidden_act: str = 'silu',
        swiglu_limit: float = 10.0,
        rms_norm_eps: float = 1e-20,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        max_position_embeddings: int = 1048576,
        rope_theta: float = 10000.0,
        rope_scaling: dict[str, Any] | None = None,
        rope_parameters: dict[str, Any] | None = None,
        n_routed_experts: int = 384,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 6,
        scoring_func: str = 'sqrtsoftplus',
        topk_method: str = 'noaux_tc',
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.5,
        sliding_window: int = 128,
        compress_ratios: list[int] | None = None,
        compress_rope_theta: float = 160000.0,
        kv_source_layer_ids: list[int] | None = None,
        index_source_layer_ids: list[int] | None = None,
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        index_topk: int = 512,
        candidate_source_layer_id: int = 20,
        candidate_topk_blocks: int = 2048,
        candidate_block_size: int = 8,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        engram_layer_ids: list[int] | None = None,
        engram_num_embeddings: list[int] | None = None,
        engram_max_ngram_size: int = 4,
        engram_vocab_size: int = 16000000,
        engram_n_heads: int = 8,
        engram_head_dim: int = 256,
        engram_pad_token_id: int = 2,
        engram_compressed_vocab_size: int = 99092,
        num_nextn_predict_layers: int = 3,
        dspark_block_size: int = 5,
        dspark_noise_token_id: int = 128799,
        dspark_target_layer_ids: list[int] | None = None,
        dspark_markov_rank: int = 256,
        dspark_n_routed_experts: int = 128,
        dspark_num_experts_per_tok: int = 3,
        pad_token_id: int | None = 2,
        bos_token_id: int | None = 0,
        eos_token_id: int | list[int] | None = 1,
        **kwargs,
    ):
        if rope_scaling is None and rope_parameters is not None:
            rope_scaling = dict(rope_parameters)
        elif rope_scaling is None:
            rope_scaling = dict(_DEFAULT_ROPE_SCALING)
        else:
            rope_scaling = dict(rope_scaling)

        if compress_ratios is None:
            compress_ratios = list(_DEFAULT_COMPRESS_RATIOS)
        else:
            compress_ratios = list(compress_ratios)

        if kv_source_layer_ids is None:
            kv_source_layer_ids = list(_DEFAULT_KV_SOURCE_LAYER_IDS)
        else:
            kv_source_layer_ids = list(kv_source_layer_ids)

        if index_source_layer_ids is None:
            index_source_layer_ids = list(_DEFAULT_INDEX_SOURCE_LAYER_IDS)
        else:
            index_source_layer_ids = list(index_source_layer_ids)

        if engram_layer_ids is None:
            engram_layer_ids = list(_DEFAULT_ENGRAM_LAYER_IDS)
        else:
            engram_layer_ids = list(engram_layer_ids)

        if engram_num_embeddings is None:
            engram_num_embeddings = list(_DEFAULT_ENGRAM_NUM_EMBEDDINGS) if engram_layer_ids else []
        else:
            engram_num_embeddings = list(engram_num_embeddings)

        if dspark_target_layer_ids is None:
            dspark_target_layer_ids = list(_DEFAULT_DSPARK_TARGET_LAYER_IDS)
        else:
            dspark_target_layer_ids = list(dspark_target_layer_ids)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.q_lora_rank = q_lora_rank
        self.o_lora_rank = o_lora_rank
        self.o_groups = o_groups
        self.hidden_act = hidden_act
        self.swiglu_limit = swiglu_limit
        self.rms_norm_eps = rms_norm_eps
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.scoring_func = scoring_func
        self.topk_method = topk_method
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.sliding_window = sliding_window
        self.compress_ratios = compress_ratios
        self.compress_rope_theta = compress_rope_theta
        self.kv_source_layer_ids = kv_source_layer_ids
        self.index_source_layer_ids = index_source_layer_ids
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.candidate_source_layer_id = candidate_source_layer_id
        self.candidate_topk_blocks = candidate_topk_blocks
        self.candidate_block_size = candidate_block_size
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps
        self.engram_layer_ids = engram_layer_ids
        self.engram_num_embeddings = engram_num_embeddings
        self.engram_max_ngram_size = engram_max_ngram_size
        self.engram_vocab_size = engram_vocab_size
        self.engram_n_heads = engram_n_heads
        self.engram_head_dim = engram_head_dim
        self.engram_pad_token_id = engram_pad_token_id
        self.engram_compressed_vocab_size = engram_compressed_vocab_size
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.dspark_block_size = dspark_block_size
        self.dspark_noise_token_id = dspark_noise_token_id
        self.dspark_target_layer_ids = dspark_target_layer_ids
        self.dspark_markov_rank = dspark_markov_rank
        self.dspark_n_routed_experts = dspark_n_routed_experts
        self.dspark_num_experts_per_tok = dspark_num_experts_per_tok

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        # Preserve rope_scaling explicitly across Transformers versions that normalize it.
        self.rope_scaling = rope_scaling
        self.rope_parameters = dict(rope_parameters) if rope_parameters is not None else dict(rope_scaling)


class DeepseekV41VisionConfig(PretrainedConfig):
    """Configuration of the DeepSeek-V4.1 vision encoder."""

    model_type = 'deepseek_v41_vision'
    base_config_key = 'vision_config'

    def __init__(
        self,
        num_hidden_layers: int = 32,
        hidden_size: int = 1024,
        num_attention_heads: int = 16,
        intermediate_size: int = 2816,
        patch_size: int = 14,
        rope_theta: float = 10000.0,
        downsample_ratio: int = 3,
        max_image_tokens: int = 1024,
        min_pixels: int = 295936,
        max_wh_ratio: int | float | None = None,
        **kwargs,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.patch_size = patch_size
        self.rope_theta = rope_theta
        self.downsample_ratio = downsample_ratio
        self.max_image_tokens = max_image_tokens
        self.min_pixels = min_pixels
        self.max_wh_ratio = max_wh_ratio
        super().__init__(**kwargs)


class DeepseekV41Config(PretrainedConfig):
    """Top-level DeepSeek-V4.1 configuration with mirrored text fields."""

    model_type = 'deepseek_v41'
    sub_configs = {
        'vision_config': DeepseekV41VisionConfig,
        'text_config': DeepseekV41TextConfig,
    }
    keys_to_ignore_at_inference = ['past_key_values']

    def __init__(
        self,
        text_config: dict[str, Any] | PretrainedConfig | None = None,
        vision_config: dict[str, Any] | PretrainedConfig | None = None,
        quantization_config: dict[str, Any] | None = None,
        bos_token_id: int | None = 0,
        eos_token_id: int | list[int] | None = 1,
        pad_token_id: int | None = 2,
        image_token_id: int = 129264,
        expert_dtype: str | None = None,
        _model_path: str | None = None,
        **kwargs,
    ):
        top_level_text_config = {
            key: kwargs[key]
            for key in _DEEPSEEK_V41_TOP_LEVEL_CONFIG_KEYS
            if key in kwargs and key not in _DEEPSEEK_V41_OUTER_ONLY_CONFIG_KEYS
        }
        top_level_text_config.setdefault('bos_token_id', bos_token_id)
        top_level_text_config.setdefault('eos_token_id', eos_token_id)
        top_level_text_config.setdefault('pad_token_id', pad_token_id)

        if isinstance(text_config, dict):
            merged_text_config = {**top_level_text_config, **text_config}
            text_config = DeepseekV41TextConfig(**merged_text_config)
        elif text_config is None:
            text_config = DeepseekV41TextConfig(**top_level_text_config)
        self.text_config = text_config

        if isinstance(vision_config, dict):
            vision_config = DeepseekV41VisionConfig(**vision_config)
        self.vision_config = vision_config

        if quantization_config is None:
            quantization_config = getattr(self.text_config, 'quantization_config', None)
        if isinstance(quantization_config, dict):
            quantization_config = dict(quantization_config)
        self.quantization_config = quantization_config

        self.image_token_id = image_token_id
        if expert_dtype is None and isinstance(self.quantization_config, dict):
            expert_dtype = self.quantization_config.get('expert_dtype')
        self.expert_dtype = expert_dtype

        resolved_model_path = _normalize_model_path(_model_path or kwargs.get('_name_or_path'))

        kwargs.pop('tie_word_embeddings', None)
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=getattr(self.text_config, 'tie_word_embeddings', False),
            **kwargs,
        )

        # Mirror text fields onto the top-level config without overwriting
        # top-level selection or quantization metadata.
        for key in _DEEPSEEK_V41_TOP_LEVEL_CONFIG_KEYS:
            if key not in _DEEPSEEK_V41_OUTER_ONLY_CONFIG_KEYS and hasattr(self.text_config, key):
                setattr(self, key, getattr(self.text_config, key))

        self.quantization_config = quantization_config
        self.expert_dtype = expert_dtype
        self._model_path = resolved_model_path

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs):
        """Instantiate from a dict (used by ``AutoConfig.from_pretrained``)
        preserving ``_model_path``."""
        result = super().from_dict(config_dict, **kwargs)
        candidate = (
            kwargs.get('_model_path')
            or kwargs.get('_name_or_path')
            or config_dict.get('_model_path')
            or config_dict.get('_name_or_path')
        )
        config = result[0] if isinstance(result, tuple) else result
        if not getattr(config, '_model_path', None):
            config._model_path = _normalize_model_path(candidate or getattr(config, '_name_or_path', None))
        return result

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | os.PathLike[str], **kwargs):
        """Load config and retain ``_model_path`` for local metadata assets."""
        result = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        model_path = _normalize_model_path(pretrained_model_name_or_path)
        config = result[0] if isinstance(result, tuple) else result
        if not getattr(config, '_model_path', None):
            config._model_path = model_path
        return result

    def to_dict(self) -> dict[str, Any]:
        """Serialize the DeepSeek-V4.1 config to a dictionary without local
        path metadata."""
        output = super().to_dict()
        output.pop('_model_path', None)
        return output

    def to_diff_dict(self) -> dict[str, Any]:
        # Older Transformers recursively diff every sub_config, including None.
        """Serialize config differences while keeping vision_config defaults
        consistent."""
        if self.vision_config is None:
            return self.to_dict()
        return super().to_diff_dict()
