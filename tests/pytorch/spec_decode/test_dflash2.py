# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.config import CacheConfig, ModelConfig, SpecDecodeConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.models.qwen3_dflash import _resolve_dflash_layer_attention
from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector, DFlashGroupedConv
from lmdeploy.pytorch.spec_decode.dflash_utils import parse_dflash_config
from lmdeploy.pytorch.spec_decode.proposal import CandidateProposal
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs


def config(**kwargs):
    values = dict(architectures=['DFlash2DraftModel'], hidden_size=8, vocab_size=5,
                  num_hidden_layers=2, num_target_layers=4, is_causal=False,
                  use_sliding_window=True, sliding_window=3,
                  layer_types=['sliding_attention'] * 2,
                  dflash_config=dict(block_size=8, mask_token_id=4, conv_kernel_size=2,
                                     conv_group_size=2, selector_rank=3, selector_top_k=3,
                                     target_layer_ids=[0, 2]))
    values.update(kwargs)
    return SimpleNamespace(**values)


@pytest.mark.parametrize('length', [2, 3, 4, 8])
def test_convolution_independent_reference_and_block_isolation(length):
    torch.manual_seed(41)
    conv = DFlashGroupedConv(8, 2, 2, dtype=torch.float32)
    for p in conv.parameters():
        nn.init.normal_(p, std=0.1)
    x = torch.randn(3, length, 8)
    x[1] += 100  # sentinel: impossible to hide a cross-request shift
    dynamic = conv.kernel_projection(x).reshape(3, length, 2, 2, 4)

    def reference(value, which):
        y = torch.zeros_like(value)
        for b in range(3):
            for t in range(length):
                for h in range(8):
                    for tap in range(min(2, t + 1)):
                        y[b, t, h] += ((conv.base_kernel[which, tap, h] + dynamic[b, t, which, tap, h // 2])
                                       * value[b, t - tap, h])
        return y

    prepared, output_kernel = conv.prepare(x)
    torch.testing.assert_close(prepared, reference(x, 0), rtol=1e-5, atol=1e-6)
    sublayer = prepared * 0.7
    torch.testing.assert_close(conv.finish(sublayer, output_kernel), reference(sublayer, 1), rtol=1e-5, atol=1e-6)
    for b in range(3):
        single, single_kernel = conv.prepare(x[b:b + 1])
        torch.testing.assert_close(single, prepared[b:b + 1])
        torch.testing.assert_close(single_kernel, output_kernel[b:b + 1])


def test_selector_conditional_scores_q_and_anchor():
    torch.manual_seed(17)
    selector = CandidateSelector(config(), dtype=torch.float32)
    for p in selector.parameters():
        nn.init.normal_(p)
    hidden = torch.randn(4, 3, 8)
    logits = torch.randn(4, 3, 5)
    anchors = torch.tensor([0, 1, 2, 3])
    temperature = torch.tensor([1.0, 0.8, 1.3, 1.0])
    greedy = torch.tensor([True, False, False, True])
    path, ids, q = selector.select(hidden, logits, anchors, temperature, greedy)
    pred = anchors
    projected = selector.hidden_projection(hidden)
    for t in range(3):
        scores = logits[:, t].gather(1, ids[:, t])
        for b in range(4):
            for k in range(3):
                scores[b, k] += sum(selector.predecessor_codebook[pred[b], r] * projected[b, t, r]
                                     * selector.successor_codebook[ids[b, t, k], r] for r in range(3))
        expected = (scores / temperature[:, None]).softmax(-1)
        expected[greedy] = nn.functional.one_hot(scores[greedy].argmax(-1), 3).float()
        torch.testing.assert_close(q[:, t], expected, rtol=1e-5, atol=1e-6)
        assert (q[:, t].gather(1, (ids[:, t] == path[:, t, None]).int().argmax(-1)[:, None]) > 0).all()
        pred = path[:, t]
    torch.testing.assert_close(q.sum(-1), torch.ones(4, 3))


def test_payload_clone_merge_permute_dense_reuse_and_stale():
    ids = torch.tensor([[[0, 2], [1, 3]], [[3, 4], [2, 4]]])
    probs = torch.tensor([[[.4, .6], [.3, .7]], [[.8, .2], [.1, .9]]])
    proposal = CandidateProposal(ids, probs, ids[:, :, 0].clone(), torch.tensor([1, 2]),
                                 torch.tensor([5, 9]), torch.ones(2, dtype=torch.bool))
    extra = ARSpecExtraInputs(proposal=proposal, output_draft_token_ids=proposal.selected_ids,
                              num_rejected_tokens=torch.zeros(2, dtype=torch.long))
    clone = extra.clone()
    assert clone.proposal.candidate_probs.data_ptr() != probs.data_ptr()
    rows = torch.tensor([1, 0])
    reordered = clone.update(SimpleNamespace(indices=rows))
    reordered.proposal.validate(reordered.output_draft_token_ids,
                               torch.tensor([[2, 3, 2], [1, 0, 1]]), torch.tensor([9, 5]))
    merged = reordered.merge(extra)
    assert merged.proposal.candidate_ids.shape == (4, 2, 2)
    scratch = torch.ones(4, 2, 5)
    dense = merged.proposal.dense(5, scratch)
    assert dense.is_contiguous()
    torch.testing.assert_close(dense.sum(-1), torch.ones(4, 2))
    assert dense[0, 0, 0] == 0
    with pytest.raises(RuntimeError, match='position/generation'):
        proposal.validate(proposal.selected_ids, torch.tensor([[1], [2]]), torch.tensor([6, 9]))


def test_config_and_attention_boundaries():
    cfg = config()
    assert parse_dflash_config(cfg, 7, 4) == ((0, 2), 4)
    assert _resolve_dflash_layer_attention(cfg, 0) == ((2, 2), False)
    positions = torch.arange(12)
    q = positions[:, None]
    k = positions[None, :]
    oracle = (k - q).abs() < cfg.sliding_window
    left, right = _resolve_dflash_layer_attention(cfg, 0)[0]
    assert torch.equal(oracle, (k >= q - left) & (k <= q + right))
    cfg.causal = True
    with pytest.raises(ValueError, match='conflicting'):
        parse_dflash_config(cfg, 7, 4)


@pytest.mark.parametrize('field,value', [('conv_group_size', 3), ('selector_rank', 0), ('selector_top_k', 6),
                                        ('mask_token_id', 5), ('block_size', True)])
def test_invalid_v2_contract(field, value):
    cfg = config()
    cfg.dflash_config[field] = value
    with pytest.raises(ValueError):
        parse_dflash_config(cfg, 7, 4)


@pytest.mark.parametrize('model_format', [None, 'fp8'])
def test_target_fp8_overrides_do_not_pollute_bf16_draft(monkeypatch, model_format):
    calls = []
    draft = config()
    target = SimpleNamespace(num_layers=4, llm_config=SimpleNamespace(num_hidden_layers=4, hidden_size=8, vocab_size=5))

    def load(model, **kwargs):
        calls.append((model, kwargs))
        return SimpleNamespace(hf_config=draft) if model == 'draft' else target

    monkeypatch.setattr(ModelConfig, 'from_pretrained', load)
    cache = CacheConfig(1, 64, 0, 1, role=EngineRole.Prefill)
    spec = SpecDecodeConfig.from_config('dflash', 7, 'draft', cache, target_model='target',
                                        model_format=model_format, hf_overrides={'rope_theta': 8000000})
    assert spec.cache_config.role == EngineRole.Prefill
    assert calls[0][1]['model_format'] is None
    assert calls[0][1]['hf_overrides'] is None
    assert calls[1][1]['model_format'] == model_format
    assert calls[1][1]['hf_overrides'] == {'rope_theta': 8000000}


def test_selector_is_conditional_greedy_not_viterbi():
    cfg = config(hidden_size=1, vocab_size=3, dflash_config={'selector_rank': 1, 'selector_top_k': 3})
    selector = CandidateSelector(cfg, dtype=torch.float32)
    with torch.no_grad():
        selector.hidden_projection.weight.fill_(1)
        selector.predecessor_codebook.copy_(torch.tensor([[0.], [0.], [10.]]))
        selector.successor_codebook.copy_(torch.tensor([[10.], [0.], [0.]]))
    hidden = torch.ones(1, 2, 1)
    logits = torch.tensor([[[-5., 5., 4.], [0., 1., -1.]]])
    ids, _, _ = selector.select(hidden, logits, torch.tensor([0]), torch.ones(1), torch.ones(1, dtype=torch.bool))
    assert ids.tolist() == [[1, 1]]  # global path (2, 0) scores 104, but is NOT our policy
    ids, _, _ = selector.select(hidden, logits, torch.tensor([2]), torch.ones(1), torch.ones(1, dtype=torch.bool))
    assert ids[0, 0] == 0


@pytest.mark.parametrize('sharded', [False, True])
def test_v2_loader_aliases_missing_and_malformed_weights(tmp_path, sharded):
    import json

    from safetensors.torch import save_file

    from lmdeploy.pytorch.models.qwen3_dflash2 import DFlash2DraftModel
    from lmdeploy.pytorch.weight_loader.model_weight_loader import load_model_weights

    model = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(model)
    model.candidate_selector = CandidateSelector(config(), dtype=torch.float32)
    model.attention_conv = DFlashGroupedConv(8, 2, 2)
    # Include packed-projection names: each q/k/v and gate/up must be present,
    # even if they are distributed across different checkpoint shards.
    model.layers = nn.ModuleList([nn.Module()])
    layer = model.layers[0]
    layer.qkv_proj = nn.Linear(8, 24, bias=False)
    layer.gate_up_proj = nn.Linear(8, 16, bias=False)

    def load_packed(param, value, shard_id):
        index = {'q': 0, 'k': 1, 'v': 2}.get(shard_id, shard_id)
        param.data[index * 8:(index + 1) * 8].copy_(value)

    layer.qkv_proj.weight.weight_loader = load_packed
    layer.gate_up_proj.weight.weight_loader = load_packed
    weights = {}
    for name, param in model.named_parameters():
        if '.qkv_proj.' in name or '.gate_up_proj.' in name:
            packed = 'qkv' if '.qkv_proj.' in name else 'gate_up'
            parts = ('q', 'k', 'v') if packed == 'qkv' else ('gate', 'up')
            for index, part in enumerate(parts):
                weights[name.replace(packed, part)] = torch.full((8, 8), index + 1.)
        else:
            weights[name] = torch.ones_like(param)
    aliases = {'model.' + name + ('.weight' if name.endswith('_codebook') else ''): value
               for name, value in weights.items()}

    def save_and_load(values):
        if sharded:
            keys = list(values)
            weight_map = {}
            for i in range(2):
                filename = f'model-{i + 1:05d}-of-00002.safetensors'
                shard = {k: values[k] for k in keys[i::2]}
                save_file(shard, tmp_path / filename)
                weight_map.update({k: filename for k in shard})
            (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))
        else:
            save_file(values, tmp_path / 'model.safetensors')
        # Production wrapper exercises ModelWeightLoader's per-shard iteration
        # AND the post-load hook, rather than manually calling load_weights.
        load_model_weights(model, str(tmp_path))

    save_and_load(aliases)
    for name, param in model.named_parameters():
        if '.qkv_proj.' in name or '.gate_up_proj.' in name:
            for index, chunk in enumerate(param.split(8)):
                torch.testing.assert_close(chunk, torch.full_like(chunk, index + 1.))
        else:
            torch.testing.assert_close(param, torch.ones_like(param))
    # Completeness must be checked anew even on the same model object.
    missing = dict(aliases)
    missing.pop('model.layers.0.k_proj.weight')
    with pytest.raises(ValueError, match=r'missing required.*layers.0.k_proj.weight'):
        save_and_load(missing)
    malformed = dict(aliases)
    malformed['model.candidate_selector.predecessor_codebook.weight'] = torch.zeros(1)
    with pytest.raises(ValueError, match='shape mismatch'):
        save_and_load(malformed)


def test_decoder_residual_and_conv_order():
    from lmdeploy.pytorch.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer
    torch.manual_seed(67)
    layer = DFlash2Qwen3DecoderLayer.__new__(DFlash2Qwen3DecoderLayer)
    nn.Module.__init__(layer)

    class Norm(nn.Module):
        def forward(self, hidden, residual=None):
            combined = hidden if residual is None else hidden + residual
            norm = combined * (combined.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
            return norm if residual is None else (norm, combined)

    class Attention(nn.Module):
        def forward(self, hidden_states, **kwargs):
            return hidden_states * 0.3

    layer.input_layernorm = Norm()
    layer.post_attention_layernorm = Norm()
    layer.self_attn = Attention()
    layer.mlp = nn.Linear(8, 8, bias=False)
    layer.attention_conv = DFlashGroupedConv(8, 2, 2)
    layer.mlp_conv = DFlashGroupedConv(8, 2, 2)
    for p in layer.parameters():
        nn.init.normal_(p, std=.1)
    x, residual = torch.randn(1, 6, 8), torch.randn(1, 6, 8)
    actual, actual_residual = layer(x, None, None, SimpleNamespace(max_q_seqlen=3), residual)
    total = (x + residual).reshape(2, 3, 8)
    prepared, kernel = layer.attention_conv.prepare(layer.input_layernorm(total))
    total = total + layer.attention_conv.finish(prepared * .3, kernel)
    prepared, kernel = layer.mlp_conv.prepare(layer.post_attention_layernorm(total))
    expected = total + layer.mlp_conv.finish(layer.mlp(prepared), kernel)
    torch.testing.assert_close(actual + actual_residual, expected.reshape_as(x), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('width,group', [(64, 4), (6144, 16)])
@pytest.mark.parametrize('length', [2, 3, 8])
@torch.inference_mode()
def test_bf16_convolution_error_budget_against_fp32(width, group, length):
    # Fixed per-operator budget, not a post-hoc whole-model tolerance. The
    # reference starts from the same representable BF16 inputs and weights.
    import copy
    torch.manual_seed(831)
    conv = DFlashGroupedConv(width, 2, group, dtype=torch.bfloat16)
    for p in conv.parameters():
        p.normal_(std=0.1 / width**0.25)
    reference = copy.deepcopy(conv).float()
    x = torch.randn(2, length, width, dtype=torch.bfloat16)
    actual, dynamic = conv.prepare(x)
    expected, dynamic_ref = reference.prepare(x.float())
    outputs = [(actual, expected), (dynamic, dynamic_ref)]
    outputs.append((conv.finish(actual, dynamic), reference.finish(expected, dynamic_ref)))
    for value, oracle in outputs:
        error = value.float() - oracle
        nrms = error.square().mean().sqrt() / oracle.square().mean().sqrt().clamp_min(1e-8)
        assert nrms < 0.012, f'normalized RMS={nrms.item()}'
        assert error.abs().max() < 0.03 * oracle.abs().max() + 1e-5


@pytest.mark.parametrize('policy', [dict(response_format={'type': 'json_object'}),
                                    dict(repetition_penalty=1.1), dict(repetition_ngram_size=2),
                                    dict(min_new_tokens=1), dict(logits_processors=[object()])])
def test_unsupported_policy_is_error_not_successful_cancellation(policy):
    from lmdeploy.messages import ResponseType
    from lmdeploy.pytorch.engine.engine import Engine
    engine = Engine.__new__(Engine)
    engine.specdecode_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config()))
    calls = []
    engine._response = lambda resp, status, **kwargs: calls.append((status, kwargs))
    engine.scheduler = None
    # Must exit before any scheduler or model mutation.
    engine._add_message = lambda *args, **kwargs: pytest.fail('unsupported request reached scheduler')
    req = SimpleNamespace(data={'sampling_param': SimpleNamespace(**policy)}, resp=object())
    engine._on_add_message([req])
    assert calls[0][0] == ResponseType.NOT_SUPPORTED
    assert 'DFlash2' in calls[0][1]['err_msg']


def test_request_generation_reuse_is_rejected_even_with_same_tokens_and_position():
    ids = torch.tensor([[[0, 1]]])
    q = CandidateProposal(ids, torch.tensor([[[1., 0.]]]), torch.tensor([[0]]),
                           torch.tensor([1]), torch.tensor([7]), torch.tensor([True]),
                           sequence_ids=torch.tensor([100]))
    q.validate(torch.tensor([[0]]), torch.tensor([[1]]), torch.tensor([7]), torch.tensor([100]))
    with pytest.raises(RuntimeError, match='sequence/generation'):
        q.validate(torch.tensor([[0]]), torch.tensor([[1]]), torch.tensor([7]), torch.tensor([101]))
    moved = q.clone().merge(q).select(torch.tensor([1, 0]))
    assert moved.sequence_ids.tolist() == [100, 100]


@pytest.mark.parametrize('field', [
    'conv_kernel_size', 'conv_group_size', 'selector_rank', 'selector_top_k', 'block_size', 'mask_token_id',
])
def test_top_level_config_is_normalized_for_consumers(field):
    cfg = config()
    expected = cfg.dflash_config.copy()
    setattr(cfg, field, cfg.dflash_config.pop(field))
    assert parse_dflash_config(cfg, 7, 4) == ((0, 2), 4)
    assert cfg.dflash_config == expected
    # These consumers index the normalized dictionary rather than HF attributes.
    selector = CandidateSelector(cfg, dtype=torch.float32)
    conv = DFlashGroupedConv(cfg.hidden_size, cfg.dflash_config['conv_kernel_size'],
                            cfg.dflash_config['conv_group_size'])
    assert selector.top_k == 3
    assert conv.group_size == 2


@pytest.mark.parametrize('field', [
    'conv_kernel_size', 'conv_group_size', 'selector_rank', 'selector_top_k', 'block_size', 'mask_token_id',
])
def test_nested_config_retains_precedence_over_top_level(field):
    cfg = config()
    setattr(cfg, field, -1)
    assert parse_dflash_config(cfg, 7, 4) == ((0, 2), 4)


@pytest.mark.parametrize('field,value', [
    ('conv_kernel_size', 0), ('conv_group_size', 3), ('selector_rank', True),
    ('selector_top_k', 6), ('block_size', 2), ('mask_token_id', 5), ('mask_token_id', True),
])
def test_invalid_top_level_config_is_rejected(field, value):
    cfg = config()
    cfg.dflash_config.pop(field)
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        parse_dflash_config(cfg, 7, 4)


@pytest.mark.parametrize('response_format', [None, {}, {'type': 'text'}, {'type': 'json_object'}])
def test_python_response_format_admission(response_format):
    from unittest.mock import Mock

    from lmdeploy.messages import GenerationConfig, ResponseType
    from lmdeploy.pytorch.engine.engine import Engine
    from lmdeploy.pytorch.messages import SamplingParam

    engine = Engine.__new__(Engine)
    engine.specdecode_config = SimpleNamespace(method='dflash', model_config=SimpleNamespace(hf_config=config()))
    engine.scheduler = None
    engine._response = Mock()
    engine._add_message = Mock()
    param = SamplingParam.from_gen_config(GenerationConfig(response_format=response_format))
    req = SimpleNamespace(data={'sampling_param': param, 'session_id': 1}, resp=object())
    engine._on_add_message([req])
    if response_format and response_format['type'] != 'text':
        engine._response.assert_called_once()
        assert engine._response.call_args.args[1] == ResponseType.NOT_SUPPORTED
        engine._add_message.assert_not_called()
    else:
        engine._response.assert_not_called()
        engine._add_message.assert_called_once()


@pytest.mark.parametrize('method,architecture', [
    ('dflash', 'DFlash2DraftModel'),
    ('dflash', 'DFlashDraftModel'),
    ('dspark', 'DSparkDraftModel'),
    ('qwen3_5_mtp', 'Qwen3_5MTP'),
    (None, None),
])
@pytest.mark.parametrize('start,prompt_len', [(0, 4), (1024, 1100)])
def test_python_input_scoring_admission(method, architecture, start, prompt_len):
    from unittest.mock import Mock, call

    from lmdeploy.messages import GenerationConfig, ResponseType
    from lmdeploy.pytorch.engine.engine import Engine
    from lmdeploy.pytorch.messages import SamplingParam

    engine = Engine.__new__(Engine)
    engine.specdecode_config = None if method is None else SimpleNamespace(
        method=method, model_config=SimpleNamespace(hf_config=config(architectures=[architecture])))
    engine.scheduler = Mock()
    engine._response = Mock()
    engine._add_message = Mock()

    def request(session_id, gen_config):
        return SimpleNamespace(data=dict(session_id=session_id,
                                         token_ids=[1] * prompt_len,
                                         sampling_param=SamplingParam.from_gen_config(gen_config)),
                               resp=object())

    scoring = request(1, GenerationConfig(max_new_tokens=0, logprobs=0, logprob_start_len=start))
    generation = request(2, GenerationConfig(max_new_tokens=1, logprobs=1))
    engine._on_add_message([scoring, generation])

    if method is not None:
        # Even the first chunk of the long scoring prompt must not reach the
        # scheduler: those target-only pages could outlive cancellation.
        engine._response.assert_called_once_with(
            scoring.resp, ResponseType.NOT_SUPPORTED,
            err_msg='logprob_start_len is not supported with speculative decoding.')
        engine.scheduler.get_session.assert_called_once_with(2)
        engine._add_message.assert_called_once_with([generation])
    else:
        engine._response.assert_not_called()
        assert engine.scheduler.get_session.call_args_list == [call(1), call(2)]
        engine._add_message.assert_called_once_with([scoring, generation])
