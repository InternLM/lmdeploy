# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Ignore-rule construction across threaded models.

A compressed-tensors group-128 checkpoint carrying ``ignore`` rules must
construct every model whose quantized builders now receive canonical module
prefixes. Each parametrized case builds a tiny dense model with
``ignore=['lm_head']`` and asserts construction succeeds with attention
quantized. deepseek_v2 is the audited empty-prefix repro.
"""

import pytest
import torch
from transformers import PretrainedConfig

from lmdeploy.pytorch.config import QuantizationConfig
from lmdeploy.pytorch.model_inputs import BuildModelContext, StepContextManager
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.nn.linear import BaseLinear
from tests.pytorch.tm_4bit_utils import skip_on_hopper

cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def _ct_quant_config(ignore: list[str]) -> QuantizationConfig:
    """Group-128 pack-quantized compressed-tensors config with ignore rules."""
    hf_config = type('HF', (), {
        'quantization_config': {
            'quant_method': 'compressed-tensors',
            'format': 'pack-quantized',
            'quantization_status': 'compressed',
            'config_groups': {
                'group_0': {
                    'targets': ['Linear'],
                    'input_activations': None,
                    'output_activations': None,
                    'weights': {
                        'num_bits': 4,
                        'group_size': 128,
                        'strategy': 'group',
                        'symmetric': True,
                        'dynamic': False,
                        'type': 'int',
                    },
                },
            },
            'ignore': ignore,
        }
    })()
    return QuantizationConfig.from_config(hf_config)


def _tiny_qwen2_config() -> PretrainedConfig:
    from transformers.models.qwen2 import Qwen2Config
    return Qwen2Config(hidden_size=128,
                       intermediate_size=256,
                       num_attention_heads=4,
                       num_key_value_heads=2,
                       num_hidden_layers=1,
                       vocab_size=96,
                       pad_token_id=None, max_position_embeddings=4096)


def _tiny_glm4_config() -> PretrainedConfig:
    from transformers.models.glm4 import Glm4Config
    return Glm4Config(hidden_size=128,
                      intermediate_size=256,
                      num_attention_heads=4,
                      num_key_value_heads=2,
                      num_hidden_layers=1,
                      vocab_size=96,
                       pad_token_id=None, max_position_embeddings=4096)


def _tiny_phi3_config() -> PretrainedConfig:
    from transformers.models.phi3 import Phi3Config
    return Phi3Config(hidden_size=128,
                      intermediate_size=256,
                      num_attention_heads=4,
                      num_key_value_heads=2,
                      num_hidden_layers=1,
                      vocab_size=96,
                       pad_token_id=None, max_position_embeddings=4096)


def _tiny_internlm2_config() -> PretrainedConfig:
    return PretrainedConfig(bias=False,
                            hidden_size=128,
                            intermediate_size=256,
                            num_attention_heads=4,
                            num_key_value_heads=2,
                            num_hidden_layers=1,
                            vocab_size=96,
                            rms_norm_eps=1e-5,
                            pad_token_id=None, max_position_embeddings=4096)


def _tiny_deepseek_v2_config() -> PretrainedConfig:
    from transformers.models.deepseek_v2 import DeepseekV2Config
    return DeepseekV2Config(hidden_size=128,
                            intermediate_size=256,
                            moe_intermediate_size=128,
                            num_attention_heads=2,
                            num_key_value_heads=2,
                            num_hidden_layers=1,
                            vocab_size=96,
                            q_lora_rank=128,
                            kv_lora_rank=128,
                            qk_rope_head_dim=64,
                            qk_nope_head_dim=64,
                            v_head_dim=64,
                            n_routed_experts=4,
                            n_shared_experts=1,
                            num_experts_per_tok=2,
                            first_k_dense_replace=1,
                            moe_layer_freq=1,
                            attention_bias=False,
                            scoring_func='sigmoid',
                            topk_method='noaux_tc',
                            n_group=1,
                            topk_group=1,
                            routed_scaling_factor=1.0)


def _tiny_cogvlm_config() -> PretrainedConfig:
    return PretrainedConfig(hidden_size=128,
                            intermediate_size=256,
                            num_attention_heads=4,
                            num_key_value_heads=2,
                            num_hidden_layers=1,
                            vocab_size=96,
                            rms_norm_eps=1e-5,
                            hidden_act='silu',
                            tie_word_embeddings=False,
                            pad_token_id=None,
                            vision_config={
                                'hidden_size': 128,
                                'num_heads': 4,
                                'num_hidden_layers': 1,
                                'intermediate_size': 256,
                                'layer_norm_eps': 1e-5,
                                'hidden_act': 'gelu',
                                'num_positions': 100,
                                'in_channels': 3,
                                'patch_size': 8,
                                'image_size': 64,
                            })


def _tiny_minicpmv26_config() -> PretrainedConfig:
    return PretrainedConfig(hidden_size=128,
                            intermediate_size=256,
                            num_attention_heads=4,
                            num_key_value_heads=2,
                            num_hidden_layers=1,
                            vocab_size=96,
                            rms_norm_eps=1e-5,
                            sliding_window=None,
                            max_position_embeddings=4096,
                            tie_word_embeddings=False,
                            pad_token_id=None)


def _tiny_llama_eagle3_config() -> PretrainedConfig:
    from transformers.models.llama import LlamaConfig
    return LlamaConfig(hidden_size=128,
                       intermediate_size=256,
                       num_attention_heads=4,
                       num_key_value_heads=2,
                       num_hidden_layers=1,
                       vocab_size=96,
                       draft_vocab_size=96,
                       target_hidden_size=128,
                       tie_word_embeddings=False,
                       pad_token_id=None,
                       max_position_embeddings=4096)


def _tiny_internvl_chat_config() -> PretrainedConfig:
    from transformers.models.qwen2 import Qwen2Config
    vision_config = PretrainedConfig(hidden_size=128,
                                     intermediate_size=256,
                                     num_attention_heads=4,
                                     num_hidden_layers=1,
                                     layer_norm_eps=1e-5,
                                     hidden_act='gelu',
                                     qkv_bias=False,
                                     qk_normalization=False,
                                     norm_type='layer_norm',
                                     image_size=64,
                                     patch_size=8)
    llm_config = Qwen2Config(hidden_size=128,
                             intermediate_size=256,
                             num_attention_heads=4,
                             num_key_value_heads=2,
                             num_hidden_layers=1,
                             vocab_size=96,
                             pad_token_id=None,
                             max_position_embeddings=4096)
    llm_config.architectures = ['Qwen2ForCausalLM']
    return PretrainedConfig(vision_config=vision_config,
                            llm_config=llm_config,
                            select_layer=-1,
                            downsample_ratio=0.5,
                            pad_token_id=None)


def _tiny_internvl3_hf_config() -> PretrainedConfig:
    from transformers.models.qwen2 import Qwen2Config
    vision_config = PretrainedConfig(hidden_size=128,
                                     intermediate_size=256,
                                     num_attention_heads=4,
                                     num_hidden_layers=1,
                                     layer_norm_eps=1e-5,
                                     hidden_act='gelu',
                                     attention_bias=False,
                                     use_qk_norm=False,
                                     use_mean_pooling=False,
                                     use_mask_token=False,
                                     use_absolute_position_embeddings=False,
                                     num_channels=3,
                                     norm_type='layer_norm',
                                     image_size=[64, 64],
                                     patch_size=[8, 8])
    text_config = Qwen2Config(hidden_size=128,
                              intermediate_size=256,
                              num_attention_heads=4,
                              num_key_value_heads=2,
                              num_hidden_layers=1,
                              vocab_size=96,
                              pad_token_id=None,
                              max_position_embeddings=4096)
    text_config.architectures = ['Qwen2ForCausalLM']
    return PretrainedConfig(vision_config=vision_config,
                            text_config=text_config,
                            projector_hidden_act='gelu',
                            downsample_ratio=0.5,
                            vision_feature_layer=-1,
                            vision_feature_select_strategy='default',
                            pad_token_id=None)


_MODELS = {
    'qwen2': ('lmdeploy.pytorch.models.qwen2', 'Qwen2ForCausalLM', _tiny_qwen2_config, 'qkv_proj'),
    'glm4': ('lmdeploy.pytorch.models.glm4', 'Glm4ForCausalLM', _tiny_glm4_config, 'qkv_proj'),
    'phi3': ('lmdeploy.pytorch.models.phi3', 'Phi3ForCausalLM', _tiny_phi3_config, 'qkv_proj'),
    'internlm2': ('lmdeploy.pytorch.models.internlm2', 'InternLM2ForCausalLM', _tiny_internlm2_config, 'wqkv'),
    'deepseek_v2':
    ('lmdeploy.pytorch.models.deepseek_v2', 'DeepseekV2ForCausalLM', _tiny_deepseek_v2_config, 'kv_b_proj'),
    'cogvlm':
    ('lmdeploy.pytorch.models.cogvlm', 'CogVLMForCausalLM', _tiny_cogvlm_config, 'language_expert_query_key_value'),
    'minicpmv26':
    ('lmdeploy.pytorch.models.minicpmv26', 'MiniCPMVForCausalLM', _tiny_minicpmv26_config, 'qkv_proj'),
}


@cuda_required
@pytest.mark.parametrize('model_name', list(_MODELS))
def test_model_with_ignore_list_constructs(model_name):
    """Full construction with ignore rules; attention stays quantized."""
    import importlib
    module_path, class_name, config_fn, attn_probe = _MODELS[model_name]
    model_cls = getattr(importlib.import_module(module_path), class_name)
    ignore = ['lm_head']
    config = config_fn()
    config.quantization_config = _ct_quant_config(ignore).hf_quant_config
    quant_config = _ct_quant_config(ignore)
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        model = model_cls(config, StepContextManager(), dtype=torch.float16, device=torch.device('cuda'))
    layer = model.model.layers[0]
    attn = getattr(layer, 'self_attn', None) or layer.attention
    assert not isinstance(getattr(attn, attn_probe), BaseLinear), f'{model_name} attention must be quantized'


@cuda_required
def test_phi3_physical_fusions_ignore_only_checkpoint_names():
    """Synthetic q/gate source names must not affect fused Phi-3 tensors."""
    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.phi3 import Phi3ForCausalLM

    ignore = ['re:.*q_proj$', 're:.*gate_proj$']
    config = _tiny_phi3_config()
    quant_config = _ct_quant_config(ignore)
    config.quantization_config = quant_config.hf_quant_config
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        model = Phi3ForCausalLM(config, StepContextManager(), dtype=torch.float16,
                               device=torch.device('cuda'))

    layer = model.model.layers[0]
    assert not isinstance(layer.self_attn.qkv_proj, BaseLinear)
    assert not isinstance(layer.mlp.gate_up_proj, BaseLinear)


@cuda_required
def test_mixtral_attention_with_ignore_list_constructs():
    """Mixtral's fused MoE backend rejects group-128 ct; verify its attention
    module constructs with ignore rules instead of the full stack."""
    from transformers.models.mixtral import MixtralConfig

    from lmdeploy.pytorch.models.mixtral import MixtralAttention
    config = MixtralConfig(hidden_size=128,
                           intermediate_size=256,
                           num_attention_heads=4,
                           num_key_value_heads=2,
                           num_hidden_layers=1,
                           vocab_size=96,
                           pad_token_id=None, max_position_embeddings=4096)
    config.quantization_config = _ct_quant_config(['lm_head']).hf_quant_config
    quant_config = _ct_quant_config(['lm_head'])
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        attn = MixtralAttention(config, prefix='model.layers.0.self_attn', device=torch.device('cuda'))
    assert not isinstance(attn.qkv_proj, BaseLinear)


@cuda_required
def test_internvl_with_ignore_list_constructs():
    """InternVL's vision tower threads checkpoint-canonical prefixes."""
    from lmdeploy.pytorch.models.internvl import InternVLChatModel
    config = _tiny_internvl_chat_config()
    quant_config = _ct_quant_config(['lm_head'])
    config.quantization_config = quant_config.hf_quant_config
    config.llm_config.quantization_config = quant_config.hf_quant_config
    config.vision_config.quantization_config = quant_config.hf_quant_config
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        model = InternVLChatModel(config, StepContextManager(), dtype=torch.float16, device=torch.device('cuda'))
    attn = model.vision_model.encoder.layers[0].attn
    assert not isinstance(attn.qkv, BaseLinear)
    assert not isinstance(attn.proj, BaseLinear)
    assert not isinstance(model.vision_model.encoder.layers[0].mlp.fc1, BaseLinear)


@cuda_required
def test_internvl3_hf_with_ignore_list_constructs():
    """InternVL3-hf matches ignore rules in source-checkpoint namespace."""
    from lmdeploy.pytorch.models.internvl3_hf import InternVLForConditionalGeneration
    ignore = ['model.multi_modal_projector.linear_1']
    config = _tiny_internvl3_hf_config()
    quant_config = _ct_quant_config(ignore)
    config.quantization_config = quant_config.hf_quant_config
    config.text_config.quantization_config = quant_config.hf_quant_config
    config.vision_config.quantization_config = quant_config.hf_quant_config
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        model = InternVLForConditionalGeneration(config, StepContextManager(),
                                                 dtype=torch.float16, device=torch.device('cuda'))
    attn = model.vision_tower.encoder.layer[0].attention
    assert not isinstance(attn.qkv_proj, BaseLinear)
    assert isinstance(model.multi_modal_projector.linear_1, BaseLinear)


@cuda_required
def test_whisper_encoder_layer_with_ignore_list_constructs():
    """The whisper encoder layer (audio tower) routes under ignore rules."""
    from lmdeploy.pytorch.models.whisper import WhisperEncoderLayer
    config = PretrainedConfig(d_model=128,
                              encoder_attention_heads=4,
                              encoder_ffn_dim=256,
                              activation_function='gelu')
    quant_config = _ct_quant_config(['lm_head'])
    config.quantization_config = quant_config.hf_quant_config
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        layer = WhisperEncoderLayer(config,
                                    dtype=torch.float16,
                                    device=torch.device('cuda'),
                                    prefix='time_series.encoder.layers.0')
    assert not isinstance(layer.self_attn.qkv_proj, BaseLinear)
    assert not isinstance(layer.fc1, BaseLinear)
    assert not isinstance(layer.fc2, BaseLinear)


@cuda_required
def test_siglip_vision_model_with_ignore_list_constructs():
    """SiglipVisionModel threads vision-tower canonical prefixes."""
    from transformers.models.siglip import SiglipVisionConfig

    from lmdeploy.pytorch.models.siglip import SiglipVisionModel
    config = SiglipVisionConfig(hidden_size=128,
                                intermediate_size=256,
                                num_attention_heads=4,
                                num_hidden_layers=1,
                                image_size=64,
                                patch_size=8)
    quant_config = _ct_quant_config(['lm_head'])
    config.quantization_config = quant_config.hf_quant_config
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        vision = SiglipVisionModel(config,
                                   StepContextManager(),
                                   dtype=torch.float16,
                                   device=torch.device('cuda'),
                                   prefix='vision_tower')
    attn = vision.vision_model.encoder.layers[0].self_attn
    assert not isinstance(attn.qkv_proj, BaseLinear)
    assert not isinstance(attn.out_proj, BaseLinear)
    assert not isinstance(vision.vision_model.encoder.layers[0].mlp.fc1, BaseLinear)
    assert not isinstance(vision.vision_model.head.mlp.fc1, BaseLinear)


@cuda_required
def test_llama_eagle3_with_ignore_list_constructs():
    """The eagle3 draft threads its midlayer/fc/lm_head checkpoint keys."""
    from lmdeploy.pytorch.models.llama_eagle3 import Eagle3LlamaForCausalLM
    config = _tiny_llama_eagle3_config()
    quant_config = _ct_quant_config(['lm_head'])
    config.quantization_config = quant_config.hf_quant_config
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        model = Eagle3LlamaForCausalLM(config, StepContextManager(), dtype=torch.float16,
                                       device=torch.device('cuda'))
    from lmdeploy.pytorch.nn.linear import MergedBaseLinear
    assert not isinstance(model.model.midlayer.self_attn.qkv_proj, BaseLinear)
    assert not isinstance(model.model.midlayer.mlp.gate_up_proj, MergedBaseLinear)
    assert isinstance(model.lm_head, BaseLinear), 'lm_head must be excluded'


def _gptq_quant_config(ignore: list[str]) -> 'QuantizationConfig':
    """4-bit group-16 GPTQ config with modules_to_not_convert rules."""
    hf_config = type('HF', (), {
        'quantization_config': {
            'quant_method': 'gptq',
            'bits': 4,
            'group_size': 16,
            'modules_to_not_convert': ignore,
        }
    })()
    return QuantizationConfig.from_config(hf_config)


def _tiny_deepseek_v32_attention_config(ignore: list[str]) -> PretrainedConfig:
    from transformers import PretrainedConfig as HFConfig
    config = HFConfig(hidden_size=64,
                      q_lora_rank=64,
                      kv_lora_rank=96,
                      qk_rope_head_dim=32,
                      qk_nope_head_dim=32,
                      v_head_dim=32,
                      num_attention_heads=4,
                      num_key_value_heads=2,
                      attention_bias=False,
                      index_n_heads=4,
                      index_head_dim=32,
                      index_topk=64,
                      num_hidden_layers=1,
                      rope_theta=10000)
    config.quantization_config = _gptq_quant_config(ignore).hf_quant_config
    return config


@cuda_required
def test_deepseek_v32_fused_qkv_a_all_sources_ignored_builds_dense():
    """Excluding every source of fused_qkv_a_proj must build the dense
    merger."""
    from lmdeploy.pytorch.models.deepseek_v32 import DeepseekV32Attention
    from lmdeploy.pytorch.nn.linear import MergedBaseLinear
    ignore = [
        'model.layers.0.self_attn.q_a_proj',
        'model.layers.0.self_attn.kv_a_proj_with_mqa',
    ]
    config = _tiny_deepseek_v32_attention_config(ignore)
    with build_model_context(BuildModelContext(quant_config=_gptq_quant_config(ignore))):
        attn = DeepseekV32Attention(config, layer_idx=0, dtype=torch.float16, device=torch.device('cuda'),
                                    prefix='model.layers.0.self_attn')
    assert isinstance(attn.fused_qkv_a_proj, MergedBaseLinear), 'all-ignored fused projection must be dense'
    assert not isinstance(attn.q_b_proj, BaseLinear), 'sibling projections stay quantized'


@cuda_required
def test_deepseek_v32_fused_qkv_a_mixed_sources_raise():
    """A mixed rule set over one fused projection is rejected, not silently
    split."""
    from lmdeploy.pytorch.models.deepseek_v32 import DeepseekV32Attention
    ignore = ['model.layers.0.self_attn.q_a_proj']
    config = _tiny_deepseek_v32_attention_config(ignore)
    with build_model_context(BuildModelContext(quant_config=_gptq_quant_config(ignore))):
        with pytest.raises(ValueError, match='mixes excluded and quantized'):
            DeepseekV32Attention(config, layer_idx=0, dtype=torch.float16, device=torch.device('cuda'),
                                 prefix='model.layers.0.self_attn')


@cuda_required
def test_deepseek_v32_kv_b_projection_stays_on_execution_device(monkeypatch):
    """Inherited MLA absorption must not feed a CPU identity to CUDA GEMM."""
    import lmdeploy.pytorch.models.deepseek_v32 as deepseek_v32
    import lmdeploy.pytorch.nn.linear as linear_module

    monkeypatch.setattr(linear_module, '_prefer_tm_gemm', lambda: True)

    ignore = []
    config = _tiny_deepseek_v32_attention_config(ignore)
    with build_model_context(BuildModelContext(quant_config=_gptq_quant_config(ignore))):
        attn = deepseek_v32.DeepseekV32Attention(config, layer_idx=0, dtype=torch.float16,
                                    device=torch.device('cuda'),
                                    prefix='model.layers.0.self_attn')

    assert attn.kv_b_proj.cpu_resident is False
    assert all(param.device.type == 'cuda' for param in attn.kv_b_proj.parameters())


def _tiny_sdar_moe_config() -> PretrainedConfig:
    return PretrainedConfig(hidden_size=128,
                            intermediate_size=256,
                            moe_intermediate_size=128,
                            num_attention_heads=4,
                            num_key_value_heads=2,
                            num_hidden_layers=1,
                            vocab_size=96,
                            rms_norm_eps=1e-5,
                            attention_bias=False,
                            head_dim=32,
                            sliding_window=None,
                            max_position_embeddings=4096,
                            num_experts=4,
                            num_experts_per_tok=2,
                            norm_topk_prob=True,
                            mlp_only_layers=[],
                            decoder_sparse_step=1,
                            pad_token_id=None)


def _tiny_clip_vision_config() -> PretrainedConfig:
    return PretrainedConfig(hidden_size=128,
                            intermediate_size=256,
                            num_attention_heads=4,
                            num_hidden_layers=1,
                            layer_norm_eps=1e-5,
                            hidden_act='gelu',
                            image_size=64,
                            patch_size=8,
                            num_channels=3,
                            model_type='clip_vision_model')


def _tiny_qwen3_omni_audio_config() -> PretrainedConfig:
    return PretrainedConfig(d_model=128,
                            encoder_attention_heads=4,
                            encoder_ffn_dim=256,
                            encoder_layers=1,
                            activation_function='gelu',
                            scale_embedding=False,
                            n_window=4,
                            n_window_infer=4,
                            max_source_positions=200,
                            num_mel_bins=32,
                            downsample_hidden_size=16,
                            output_dim=128,
                            conv_chunksize=1)


@skip_on_hopper
@cuda_required
def test_sdar_moe_with_ignore_list_constructs():
    """SDAR-MoE threads canonical layer prefixes to every quantized builder."""
    from lmdeploy.pytorch.config import DLLMConfig
    from lmdeploy.pytorch.models.sdar_moe import SDARMoeForCausalLM
    from lmdeploy.pytorch.nn.moe.default import FusedMoE
    config = _tiny_sdar_moe_config()
    quant_config = _ct_quant_config(['lm_head'])
    config.quantization_config = quant_config.hf_quant_config
    ctx = BuildModelContext(quant_config=quant_config, dllm_config=DLLMConfig())
    with build_model_context(ctx):
        model = SDARMoeForCausalLM(config, StepContextManager(ctx), dtype=torch.float16, device=torch.device('cuda'))
    layer = model.model.layers[0]
    assert not isinstance(layer.self_attn.qkv_proj, BaseLinear)
    assert not isinstance(layer.self_attn.o_proj, BaseLinear)
    assert not isinstance(layer.mlp.experts, FusedMoE), 'routed experts must stay quantized'
    assert isinstance(model.lm_head, BaseLinear), 'lm_head must be excluded'


@cuda_required
def test_llava_vision_tower_with_ignore_list_constructs():
    """The CLIP vision tower includes its physical vision_model root."""
    from lmdeploy.pytorch.models.llava import CLIPVisionModel
    prefix = 'vision_tower.vision_model.encoder.layers.0.self_attn'
    ignore = [f'{prefix}.{projection}' for projection in ('q_proj', 'k_proj', 'v_proj')]
    config = _tiny_clip_vision_config()
    quant_config = _ct_quant_config(ignore)
    config.quantization_config = quant_config.hf_quant_config
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        vision = CLIPVisionModel(config, dtype=torch.float16, device=torch.device('cuda'), prefix='vision_tower')
    attn = vision.vision_model.encoder.layers[0].self_attn
    assert isinstance(attn.qkv_proj, BaseLinear)
    assert not isinstance(attn.out_proj, BaseLinear)


@cuda_required
def test_qwen3_omni_audio_tower_with_ignore_list_constructs():
    """The omni audio tower matches checkpoint rules below thinker."""
    from lmdeploy.pytorch.models.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder
    prefix = 'thinker.audio_tower.layers.0.self_attn'
    ignore = [f'{prefix}.{projection}' for projection in ('q_proj', 'k_proj', 'v_proj')]
    config = _tiny_qwen3_omni_audio_config()
    quant_config = _ct_quant_config(ignore)
    config.quantization_config = quant_config.hf_quant_config
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        tower = Qwen3OmniMoeAudioEncoder(config,
                                         dtype=torch.float16,
                                         device=torch.device('cuda'),
                                         prefix='thinker.audio_tower')
    layer = tower.layers[0]
    assert isinstance(layer.self_attn.qkv_proj, BaseLinear)
    assert not isinstance(layer.self_attn.out_proj, BaseLinear)


def _tiny_llama4_config() -> PretrainedConfig:
    from transformers.models.llama4 import Llama4Config, Llama4TextConfig, Llama4VisionConfig
    return Llama4Config(
        text_config=Llama4TextConfig(hidden_size=128,
                                     intermediate_size=256,
                                     num_attention_heads=4,
                                     num_key_value_heads=2,
                                     num_hidden_layers=1,
                                     vocab_size=96,
                                     pad_token_id=None,
                                     max_position_embeddings=4096),
        vision_config=Llama4VisionConfig(hidden_size=128,
                                         intermediate_size=256,
                                         num_attention_heads=4,
                                         num_hidden_layers=1,
                                         image_size=64,
                                         patch_size=16,
                                         num_channels=3,
                                         vision_output_dim=128))


@skip_on_hopper
@cuda_required
def test_llama4_with_ignore_list_constructs():
    """Llama4 towers root at their checkpoint FQNs, so checkpoint-spelled text-
    tower rules match and both towers route independently."""
    from lmdeploy.pytorch.models.llama4 import Llama4ForConditionalGeneration
    ignore = ['language_model.model.layers.0.self_attn.qkv_proj']
    config = _tiny_llama4_config()
    quant_config = _ct_quant_config(ignore)
    config.quantization_config = quant_config.hf_quant_config
    config.text_config.quantization_config = quant_config.hf_quant_config
    config.vision_config.quantization_config = quant_config.hf_quant_config
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        model = Llama4ForConditionalGeneration(config, StepContextManager(),
                                               dtype=torch.float16, device=torch.device('cuda'))
    # Checkpoint-spelled rule -> the excluded text attn builds dense (plain
    # .weight), while the unexcluded o_proj goes to the packed lane.
    text_attn = model.language_model.model.layers[0].self_attn
    assert not hasattr(text_attn.qkv_proj, 'qweight')
    assert hasattr(model.language_model.model.layers[0].self_attn.o_proj, 'qweight')
    # The vision tower is dense-only in this stack; param names still carry
    # the checkpoint roots (pins the threading).
    names = dict(model.named_parameters())
    assert any(name.startswith('language_model.model.layers.') for name in names)
    assert any(name.startswith('vision_model.model.layers.') for name in names)
    assert any(name.startswith('language_model.lm_head') for name in names)
