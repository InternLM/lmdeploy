# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.models.glm_moe_dsa import GlmMoeDsaForCausalLM, GlmMoeDsaModel


class Block(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, hidden_states, residual, **kwargs):
        if residual is None:
            residual = hidden_states.clone()
        else:
            residual.add_(hidden_states)  # emulate later fused in-place add
        return hidden_states * (self.index + 1) + 0.1, residual


class Norm(nn.Module):
    def forward(self, hidden, residual):
        residual.add_(hidden)
        return residual / 3, residual


def fixture_model(layers):
    model = GlmMoeDsaModel.__new__(GlmMoeDsaModel)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList([Block(i) for i in range(6)])
    model.norm = Norm()
    model.rotary_emb = lambda h, p: (torch.zeros_like(h), torch.zeros_like(h))
    model.topk_indices_buffer = None
    model.target_aux_hidden_state_layers = layers
    return model


def test_post_block_export_immutable_and_final_unchanged():
    x = torch.randn(1, 7, 8)
    kwargs = dict(inputs_embeds=x, position_ids=torch.arange(7)[None], past_key_values=[None] * 6)
    captured = fixture_model((0, 2, 4)).forward(**kwargs)
    ordinary = fixture_model(()).forward(**kwargs)
    torch.testing.assert_close(captured['hidden_states'], ordinary, rtol=0, atol=0)
    # Independent unfused, HF-style post-block state recurrence.
    residual = x.clone()
    branch = x
    expected = []
    for i in range(6):
        if i:
            residual = residual + branch
        branch = branch * (i + 1) + 0.1
        if i in (0, 2, 4):
            expected.append(residual + branch)
    torch.testing.assert_close(captured['aux_hidden_states'], torch.cat(expected, -1), rtol=1e-5, atol=1e-6)
    chunked = [fixture_model((0, 2, 4)).forward(**dict(kwargs, inputs_embeds=c))['aux_hidden_states']
               for c in x.split(3, dim=1)]
    torch.testing.assert_close(captured['aux_hidden_states'], torch.cat(chunked, 1))


@pytest.mark.parametrize('microbatch', [False, True])
def test_routed_experts_coexist_and_graph_output_slicing(monkeypatch, microbatch):
    import lmdeploy.pytorch.models.glm_moe_dsa as module
    monkeypatch.setattr(module, 'get_step_ctx_manager',
                        lambda: SimpleNamespace(current_context=lambda: SimpleNamespace(enable_microbatch=microbatch)))
    model = GlmMoeDsaForCausalLM.__new__(GlmMoeDsaForCausalLM)
    nn.Module.__init__(model)
    model.model = fixture_model((0, 2, 4))
    model.config = SimpleNamespace(num_hidden_layers=6, num_experts_per_tok=2)
    model.enable_return_routed_experts = True
    outputs = model(torch.zeros(1, 7, dtype=torch.long), torch.arange(7)[None], [None] * 6,
                    inputs_embeds=torch.randn(1, 7, 8))
    assert outputs['hidden_states'].shape == (1, 7, 8)
    assert outputs['aux_hidden_states'].shape == (1, 7, 24)
    sliced = model.get_outputs_cudagraph(outputs, torch.zeros(1, 3, dtype=torch.long))
    assert sliced['aux_hidden_states'].shape == (1, 3, 24)
    assert sliced['all_routed_experts'].shape == (3, 6, 2)


@pytest.mark.parametrize('method,is_draft,expected_layers,expected_arch', [
    ('dflash', False, 6, 'GlmMoeDsaForCausalLM'),
    (None, False, 6, 'GlmMoeDsaForCausalLM'),
    ('deepseek_mtp', True, 1, 'GlmMoeDsaMTPModel'),
])
def test_glm_config_accepts_external_draft_without_native_mtp_rewrite(
        monkeypatch, method, is_draft, expected_layers, expected_arch):
    from lmdeploy.pytorch.configurations.glm_moe_dsa import GlmMoeDsaModelConfigBuilder
    monkeypatch.setattr('lmdeploy.pytorch.configurations.deepseek_v2.flash_mla_available', lambda: True)
    cfg = SimpleNamespace(model_type='glm_moe_dsa', architectures=['GlmMoeDsaForCausalLM'],
                          hidden_size=8, num_hidden_layers=6, num_nextn_predict_layers=1,
                          num_attention_heads=2, kv_lora_rank=4, qk_head_dim=4,
                          qk_nope_head_dim=2, qk_rope_head_dim=2, vocab_size=5, eos_token_id=4, index_topk=2)
    model = GlmMoeDsaModelConfigBuilder.build(cfg, is_draft_model=is_draft, spec_method=method)
    assert model.num_layers == expected_layers
    assert cfg.architectures == [expected_arch]
    assert model.model_paradigm == ('ar' if method is None else 'ar_spec')


@pytest.mark.parametrize('width', [3, 8])
def test_flash_external_config_keeps_text_depth_and_cache_geometry(monkeypatch, width):
    from lmdeploy.hf_configs.configuration_glm5_next import Glm5NextConfig
    from lmdeploy.pytorch.configurations.glm5_next import Glm5NextModelConfigBuilder

    monkeypatch.setattr('lmdeploy.pytorch.configurations.deepseek_v2.flash_mla_available', lambda: True)
    hf = Glm5NextConfig()
    target = Glm5NextModelConfigBuilder.build(hf, spec_method='dflash', num_spec_tokens=width - 1, tp=2)
    assert target.model_paradigm == 'ar_spec'
    assert target.llm_config.num_hidden_layers == 45
    assert target.num_layers == 11
    assert hf.architectures != ['Glm5NextMTPModel']
    assert target.state_cache_is_indexed
    assert target.state_cache_specs[0].shape == (34, 3 * 32 * 128, 3)
    # KPool tail remains request-private, never a checkpoint payload.
    assert all(not s.prefix_checkpoint and not s.store_cacheable for s in target.state_cache_specs[2:])


class FlashBlock(nn.Module):
    is_linear_attention = True

    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, hidden_states, **kwargs):
        # Mutate the next block's input, catching taps that alias live mHC.
        hidden_states.add_(self.index + 1)
        return hidden_states, None


def flash_fixture(taps):
    from lmdeploy.pytorch.models.glm5_next import Glm5NextModel

    model = Glm5NextModel.__new__(Glm5NextModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hc_mult=4, linear_conv_kernel_dim=3)
    model.gated_delta_meta_builder = lambda *a: None
    model.layers = nn.ModuleList([FlashBlock(i) for i in range(45)])
    model.aux_hidden_state_layers = taps
    model.norm = lambda h: h / 3
    return model


def test_flash_post_block_mhc_taps_are_immutable_and_before_norm():
    taps = (5, 14, 24, 33, 42)
    x = torch.randn(1, 7, 8)
    kwargs = dict(input_ids=torch.zeros(1, 7, dtype=torch.long), position_ids=None,
                  inputs_embeds=x, past_key_values=[None] * 45, state_ids=torch.tensor([0]), attn_metadata=None)
    captured = flash_fixture(taps)(**kwargs)
    ordinary = flash_fixture(())(**kwargs)
    torch.testing.assert_close(captured['hidden_states'], ordinary, rtol=0, atol=0)
    expected = torch.cat([x + (i + 1) * (i + 2) / 2 for i in taps], -1)
    torch.testing.assert_close(captured['aux_hidden_states'], expected)
    chunked = [flash_fixture(taps)(**dict(kwargs, inputs_embeds=c))['aux_hidden_states']
               for c in x.split(3, dim=1)]
    torch.testing.assert_close(captured['aux_hidden_states'], torch.cat(chunked, 1))


def test_flash_taps_materialize_deferred_post_exactly_once():
    """Exercise the main layer-level materialization contract without GPU
    dispatch."""
    class DeferredBlock(nn.Module):
        is_linear_attention = True

        def __init__(self, index):
            super().__init__()
            self.index = index
            self.posts = 0
            self.hc_prepost = SimpleNamespace(post=self.post)

        def post(self, x, residual, post, comb):
            self.posts += 1
            return residual * comb + x.unsqueeze(2) * post, None

        def forward(self, hidden_states, hc_state=None, materialize_ffn_post=False, **kwargs):
            if isinstance(hc_state, tuple):
                # Upstream normally fuses this pending Post into the next Pre.
                residual, post, comb = hc_state
                hidden_states = residual * comb + hidden_states.unsqueeze(2) * post
            raw = hidden_states.mean(2) + self.index + 1
            pending = (hidden_states, .5, .5)
            if materialize_ffn_post or self.index == 44:
                return self.post(raw, *pending)
            return raw, pending

    taps = (5, 14, 24, 33, 42)
    x = torch.randn(1, 7, 8)
    model = flash_fixture(taps)
    model.layers = nn.ModuleList([DeferredBlock(i) for i in range(45)])
    kwargs = dict(input_ids=torch.zeros(1, 7, dtype=torch.long), position_ids=None,
                  inputs_embeds=x, past_key_values=[None] * 45, state_ids=torch.tensor([0]), attn_metadata=None)
    captured = model(**kwargs)
    expected, hidden = [], x.unsqueeze(2).expand(-1, -1, 4, -1)
    for i in range(45):
        hidden = .5 * hidden + .5 * (hidden.mean(2) + i + 1).unsqueeze(2)
        if i in taps:
            expected.append(hidden.mean(2))
    torch.testing.assert_close(captured['aux_hidden_states'], torch.cat(expected, -1), rtol=0, atol=0)
    torch.testing.assert_close(captured['hidden_states'], hidden.mean(2) / 3, rtol=0, atol=0)
    assert [layer.posts for layer in model.layers] == [int(i in taps or i == 44) for i in range(45)]
    model.aux_hidden_state_layers = ()
    torch.testing.assert_close(model(**kwargs), captured['hidden_states'], rtol=0, atol=0)


@pytest.mark.parametrize('aux', [False, True])
@pytest.mark.parametrize('routed', [False, True])
def test_flash_aux_graph_slice_preserves_ar_embeddings_and_routes(aux, routed):
    from lmdeploy.pytorch.models.glm5_next import Glm5NextForConditionalGeneration

    model = Glm5NextForConditionalGeneration.__new__(Glm5NextForConditionalGeneration)
    nn.Module.__init__(model)
    model.model = flash_fixture((5, 14, 24, 33, 42) if aux else ())
    model.config = SimpleNamespace(num_hidden_layers=45, num_experts_per_tok=2)
    model.enable_return_routed_experts = routed
    x = torch.randn(1, 7, 8)
    outputs = model(torch.zeros(1, 7, dtype=torch.long), None, [None] * 45, None,
                    inputs_embeds=x, state_ids=torch.tensor([0]), return_input_embeds=True)
    assert outputs['target_inputs_embeds'] is x
    sliced = model.get_outputs_cudagraph(outputs, torch.zeros(1, 3, dtype=torch.long))
    assert sliced['hidden_states'].shape == (1, 3, 8)
    assert sliced['target_inputs_embeds'].shape == (1, 3, 8)
    if aux:
        assert sliced['aux_hidden_states'].shape == (1, 3, 40)
    if routed:
        assert sliced['all_routed_experts'].shape == (3, 45, 2)
