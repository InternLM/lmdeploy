import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, DistConfig, ModelConfig, SpecDecodeConfig
from lmdeploy.pytorch.model_inputs import BuildModelContext


class TestHFOverrides:

    @pytest.fixture
    def hf_config(self):
        from transformers.models.llava import LlavaConfig
        yield LlavaConfig()

    def test_hf_overrides(self, hf_config):
        from lmdeploy.pytorch.config import override_hf_config

        # update root
        assert hf_config.model_type == 'llava'
        overrides_dict = dict(model_type='llava_custom', )
        override_hf_config(hf_config, overrides_dict)
        assert hf_config.model_type == 'llava_custom'

        # update rope_parameters (renamed from rope_scaling in newer transformers)
        assert hf_config.text_config.model_type == 'llama'
        assert hf_config.text_config.rope_parameters['rope_type'] == 'default'
        overrides_dict = dict(text_config=dict(rope_parameters=dict(rope_type='yarn', )))
        override_hf_config(hf_config, overrides_dict)
        assert hf_config.text_config.model_type == 'llama'
        assert hf_config.text_config.rope_parameters['rope_type'] == 'yarn'

        # update both
        overrides_dict = dict(model_type='llava_custom2', text_config=dict(rope_parameters=dict(rope_type='yarn2', )))
        override_hf_config(hf_config, overrides_dict)
        assert hf_config.model_type == 'llava_custom2'
        assert hf_config.text_config.model_type == 'llama'
        assert hf_config.text_config.rope_parameters['rope_type'] == 'yarn2'


def test_fp32_lm_head_hf_override_survives_mtp_draft_config(monkeypatch):
    from transformers import PretrainedConfig

    from lmdeploy.pytorch import transformers as pytorch_transformers
    from lmdeploy.pytorch.configurations import AutoModelConfigBuilder

    def fake_config_from_pretrained(pretrained_model_name_or_path, **kwargs):
        return PretrainedConfig(model_type='fake', torch_dtype='float16', tie_word_embeddings=False)

    # Registered builders may implement the existing keyword interface without **kwargs.
    def fake_build(cls, hf_config, model_path=None, *, tp, dcp, is_draft_model, spec_method, num_spec_tokens,
                   enable_replayssm, replayssm_buffer_len, device_type):
        return ModelConfig(hidden_size=16,
                           num_layers=1,
                           num_attention_heads=2,
                           num_key_value_heads=2,
                           bos_token_id=1,
                           eos_token_id=[2],
                           head_dim=8,
                           dtype=torch.float16,
                           vocab_size=32,
                           hf_config=hf_config,
                           llm_config=hf_config)

    monkeypatch.setattr(pytorch_transformers, 'config_from_pretrained', fake_config_from_pretrained)
    monkeypatch.setattr(AutoModelConfigBuilder, 'build', classmethod(fake_build))

    hf_overrides = {'fp32_lm_head': True}
    target_cache_cfg = CacheConfig(max_batches=1,
                                   block_size=64,
                                   num_cpu_blocks=0,
                                   num_gpu_blocks=0)

    specdecode_config = SpecDecodeConfig.from_config(method='qwen3_5_mtp',
                                                     num_speculative_tokens=1,
                                                     model=None,
                                                     target_model='fake-model',
                                                     target_cache_cfg=target_cache_cfg,
                                                     hf_overrides=hf_overrides,
                                                     dist_config=DistConfig())
    main_model_config = ModelConfig.from_pretrained('fake-model',
                                                   hf_overrides=hf_overrides,
                                                   spec_method=specdecode_config.method,
                                                   num_spec_tokens=specdecode_config.num_speculative_tokens)

    assert specdecode_config.model_config.fp32_lm_head
    assert main_model_config.fp32_lm_head
    assert BuildModelContext(fp32_lm_head=specdecode_config.model_config.fp32_lm_head).fp32_lm_head
    assert BuildModelContext(fp32_lm_head=main_model_config.fp32_lm_head).fp32_lm_head
    assert hf_overrides['fp32_lm_head']


@pytest.fixture
def glm5_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.configurations.deepseek_v2.flash_mla_available', lambda: True)
    (tmp_path / 'config.json').write_text(
        '{"model_type":"glm5_next","text_config":{"num_hidden_layers":4,"index_kpool":4,"index_topk":2048,'
        '"num_nextn_predict_layers":1}}')
    return tmp_path


def test_kpool_fields_preserve_model_config_positional_arguments():
    from inspect import Parameter, signature

    params = signature(ModelConfig).parameters
    for name in ('kpool_topk', 'dcp_interleave'):
        assert params[name].kind is Parameter.KEYWORD_ONLY


@pytest.mark.parametrize('dcp', [1, 2])
@pytest.mark.parametrize('draft', [False, True])
def test_glm5_kpool_hf_overrides(glm5_checkpoint, draft, dcp):
    # A different budget exposes a stale checkpoint value in cached prefill.
    overrides = dict(text_config=dict(index_topk=8192, rms_norm_eps=0.0001), fp32_lm_head=True)
    config = ModelConfig.from_pretrained(glm5_checkpoint, dist_config=DistConfig(tp=2, dcp=dcp), dtype='bfloat16',
                                         hf_overrides=overrides, is_draft_model=draft, spec_method='deepseek_mtp',
                                         num_spec_tokens=2)
    assert config.kpool_topk == config.llm_config.index_topk == 8192
    assert config.dcp_interleave == config.llm_config.index_kpool == 4
    assert config.llm_config.rms_norm_eps == 0.0001
    assert config.fp32_lm_head
    assert overrides == dict(text_config=dict(index_topk=8192, rms_norm_eps=0.0001), fp32_lm_head=True)


@pytest.mark.parametrize(('field', 'value'), [('index_kpool', 2), ('index_topk', 8193), ('index_topk', 0)])
def test_glm5_rejects_unsupported_kpool_overrides(glm5_checkpoint, field, value):
    with pytest.raises(ValueError, match=field):
        ModelConfig.from_pretrained(glm5_checkpoint, dist_config=DistConfig(tp=2, dcp=2), dtype='bfloat16',
                                    hf_overrides={'text_config': {field: value}})


def test_glm5_text_config_replacement(glm5_checkpoint):
    from unittest.mock import Mock

    from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager
    from lmdeploy.pytorch.models.glm5_next import Glm5NextSparseAttention
    from lmdeploy.pytorch.transformers import config_from_pretrained

    text_config = config_from_pretrained(glm5_checkpoint).text_config
    expected_eos = text_config.eos_token_id
    text_config.eos_token_id = [123]
    text_config.index_topk = 8192
    overrides = {'text_config': text_config}
    dist = DistConfig(tp=2, dcp=2)
    config = ModelConfig.from_pretrained(glm5_checkpoint, dtype='bfloat16', dist_config=dist, hf_overrides=overrides)
    assert config.hf_config.text_config is text_config
    assert config.kpool_topk == config.hf_config.text_config.index_topk == config.llm_config.index_topk == 8192
    assert config.eos_token_id == config.llm_config.eos_token_id == expected_eos
    assert text_config.eos_token_id == [123]
    assert text_config.num_key_value_heads == text_config.num_replicate_key_value_heads == 2
    assert text_config.use_flash_mla
    # Meta construction does not need the collective buffers allocated by a live DCP group.
    context = DistContext(dist_config=dist, tp_group=DistGroup(), attn_tp_group=DistGroup(),
                          dcp_group=DistGroup(), dcp_manager=Mock())
    with get_dist_manager().context(context):
        attn = Glm5NextSparseAttention(text_config, layer_idx=3, dtype=torch.bfloat16, device=torch.device('meta'))
    assert attn.index_topk == config.kpool_topk

    text_config.kv_lora_rank *= 2
    with pytest.raises(ValueError, match='attention cache layout'):
        ModelConfig.from_pretrained(glm5_checkpoint, dtype='bfloat16', dist_config=dist, hf_overrides=overrides)


def test_glm5_preflight_allows_correcting_index_topk(glm5_checkpoint):
    import json

    from lmdeploy.pytorch.transformers import config_from_pretrained

    path = glm5_checkpoint / 'config.json'
    raw = json.loads(path.read_text())
    raw['text_config']['index_topk'] = 4096
    path.write_text(json.dumps(raw))
    # The dtype preflight sees the raw checkpoint without the engine's HF overrides.
    ModelConfig.from_hf_config(config_from_pretrained(glm5_checkpoint), device_type='cuda', dtype='bfloat16')
    cfg = ModelConfig.from_pretrained(glm5_checkpoint, dtype='bfloat16',
                                      hf_overrides={'text_config': {'index_topk': 2048}})
    assert cfg.kpool_topk == cfg.hf_config.text_config.index_topk == 2048


def test_config_builder_qwen35_mtp_reuses_main_dist_config(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.messages import SpeculativeConfig
    from lmdeploy.pytorch.engine import config_builder as config_builder_mod

    dist_config = DistConfig(dp=2, ep=2)
    cache_config = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=0)
    speculative_config = SpeculativeConfig(method='qwen3_5_mtp', num_speculative_tokens=3)
    engine_config = SimpleNamespace(dtype='auto', model_format=None, hf_overrides=None)
    captured = {}
    expected = object()

    def fake_from_config(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(SpecDecodeConfig, 'from_config', staticmethod(fake_from_config))

    result = config_builder_mod.ConfigBuilder.build_specdecode_config(
        target_model='target-model',
        speculative_config=speculative_config,
        engine_config=engine_config,
        cache_config=cache_config,
        dist_config=dist_config,
    )

    assert result is expected
    assert captured['dist_config'] is dist_config
