# Copyright (c) OpenMMLab. All rights reserved.
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.engine.cache_engine.layout import PackedStateCacheLayout
from lmdeploy.pytorch.engine.cache_engine.schema import build_state_cache_tensor_specs
from lmdeploy.pytorch.engine.cache_engine.view import NamedCacheView
from lmdeploy.pytorch.models.qwen4_hc import Qwen4GatedResidual
from lmdeploy.pytorch.models.qwen4_ple import PLE_CONV_STATE, PLE_TOKEN_STATE, Qwen4PLE, ple_state_cache_specs

_TABLE_PREFIX = 'ple_embedding.ngram_embedding'


def _config(**kwargs):
    config = dict(num_hidden_layers=3, ple_layer_ids=[2], hidden_size=4, hc_count=2, hc_lowrank=3, rms_norm_eps=1e-6,
                  vocab_size=64, eos_token_id=9, ngram_size=3, heads_per_ngram=2, ple_embed_dim=8,
                  ngram_vocab_size_base=17, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=3,
                  ple_conv_kernel_size=4)
    return SimpleNamespace(**(config | kwargs))


def _checkpoint(model, *, scale=0.125):
    rng = torch.Generator().manual_seed(4)
    weights = []
    for name, weight in model.state_dict().items():
        if name.endswith('.weight_scale'):
            weights.append((name, torch.tensor([scale], dtype=torch.bfloat16)))
        elif name == f'{_TABLE_PREFIX}.weight':
            table = (torch.randn(weight.shape, generator=rng) * 0.4).to(weight.dtype)
            shard_size = (table.shape[0] + model.num_shards - 1) // model.num_shards
            for i, shard in enumerate(table.split(shard_size)):
                weights.append((f'{_TABLE_PREFIX}.shard_{i}.weight', shard))
        elif weight.dtype == torch.long:
            weights.append((name, weight.clone()))
        else:
            weights.append((name, (torch.randn(weight.shape, generator=rng) * 0.2).to(weight.dtype)))
    # LMDeploy streams the checkpoint by file, so hash buffers and shards can arrive in any order.
    return list(reversed(weights))


def _new_cache(config, dtype):
    specs = build_state_cache_tensor_specs((), state_specs=ple_state_cache_specs(config, dtype))
    allocation = PackedStateCacheLayout(specs).allocate(13, 'cpu')
    return NamedCacheView(specs, allocation.tensor_views)


def _run(model, caches, ids, hidden, lengths, histories, source_ids, output_ids, *, checkpoint=None, legacy=False):
    lengths_tensor = torch.tensor(lengths)
    inputs = torch.tensor(source_ids)
    outputs = torch.tensor(output_ids)[:, None]
    state = None if legacy else SSMStateMetadata(outputs, inputs, outputs)
    prefill = None
    if checkpoint is not None:
        ids_at_boundary, offsets = checkpoint
        prefill = SSMPrefillMetadata.from_lengths(lengths, histories, checkpoint_ids=ids_at_boundary,
                                                  checkpoint_offsets=offsets)
    context = SimpleNamespace(q_start_loc=lengths_tensor.cumsum(0) - lengths_tensor,
                              q_seqlens=lengths_tensor, kv_seqlens=lengths_tensor + torch.tensor(histories),
                              state_offsets=inputs, ssm_state_meta=state, ssm_prefill_meta=prefill,
                              named_state_caches=caches, is_decoding=False)
    return model(hidden, ids, context)


def _reference_rows(ids, embedding):
    eos = embedding.eos_token_id
    multipliers = embedding.layer_multipliers.tolist()
    sizes = embedding.ngram_heads_vocab_sizes.tolist()
    offsets = embedding.ngram_heads_offsets.tolist()
    prefixes = [eos] * (len(multipliers) - 1) + ids.tolist()
    rows = []
    for pos in range(len(multipliers) - 1, len(prefixes)):
        mixed = prefixes[pos] * multipliers[0]
        row = []
        crossed_eos = False
        for lag in range(1, len(multipliers)):
            previous = eos if crossed_eos else prefixes[pos - lag]
            crossed_eos = crossed_eos or previous == eos
            mixed ^= previous * multipliers[lag]
            start = (lag - 1) * embedding.heads_per_ngram
            for head in range(start, start + embedding.heads_per_ngram):
                row.append(mixed % sizes[head] + offsets[head])
        rows.append(row)
    return torch.tensor(rows)


def _reference_norm(values, weights, hidden_size, eps):
    streams = values.split(hidden_size, dim=-1)
    scales = weights.split(hidden_size)
    normalized = [x.float() / (x.float().square().mean(dim=-1, keepdim=True) + eps).sqrt() * (1 + w.float())
                  for x, w in zip(streams, scales)]
    return torch.stack(normalized, dim=-2).to(values.dtype)


def _reference_ple(ple, ids, hidden):
    ngram = ple.ple_embedding
    table = ngram.ngram_embedding.weight.to(hidden.dtype)
    if hasattr(ngram.ngram_embedding, 'weight_scale'):
        table = table * ngram.ngram_embedding.weight_scale.to(hidden.dtype)
    embeddings = table[_reference_rows(ids, ngram)].flatten(1)
    key = F.linear(embeddings, ple.key_proj.weight)
    query = hidden
    key = _reference_norm(key, ple.norm_key.weight, ple.hidden_size, ple.norm_key.eps)
    query = _reference_norm(query, ple.norm_query.weight, ple.hidden_size, ple.norm_query.eps)
    gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
    gate = torch.sigmoid(gate.abs().clamp_min(1e-6).sqrt() * gate.sign())
    gated = (gate * F.linear(embeddings, ple.value_proj.weight).unsqueeze(-2)).flatten(-2)
    conv_in = _reference_norm(gated, ple.norm_conv.weight, ple.hidden_size, ple.norm_conv.eps).flatten(-2)
    conv = F.conv1d(conv_in.T.unsqueeze(0), ple.conv1d.weight, padding=ple.conv_history_size,
                    dilation=ple.dilation, groups=hidden.shape[-1])[0, :, :len(ids)].T
    return hidden + (gated + F.silu(conv))


@pytest.mark.parametrize('table_dtype', [torch.bfloat16, torch.float8_e4m3fn])
@torch.inference_mode()
def test_ple_batched_prefill_and_decode_match_independent_sequences(table_dtype):
    config = _config()
    dtype = torch.bfloat16
    ple = Qwen4PLE(config, 1, dtype, embedding_dtype=table_dtype)
    for name, weight in _checkpoint(ple):
        ple.load_weight(name, weight)
    ple.process_weights_after_loading()
    assert ple.ple_embedding.ngram_embedding.weight.dtype == table_dtype
    caches = _new_cache(config, dtype)
    token_cache = caches.layer(PLE_TOKEN_STATE, 1)
    conv_cache = caches.layer(PLE_CONV_STATE, 1)
    token_cache.fill_(34)
    conv_cache.fill_(10)

    a_ids = torch.tensor([5, 11, 15, config.eos_token_id, 14, 16, 20, 32, 3, 1, 4, 11, 20, 32, 13])
    b_ids = torch.tensor([2, config.eos_token_id, 31, 14, 12, 7, 24, 17, 11, 15, 13, 3])
    rng = torch.Generator().manual_seed(6)
    a_hidden = torch.randn(len(a_ids), config.hidden_size * config.hc_count, generator=rng).to(dtype)
    b_hidden = torch.randn(len(b_ids), config.hidden_size * config.hc_count, generator=rng).to(dtype)

    expected_a = _reference_ple(ple, a_ids, a_hidden)
    expected_b = _reference_ple(ple, b_ids, b_hidden)
    first = _run(ple, caches, torch.cat((a_ids[:4], b_ids[:2]))[None],
                 torch.cat((a_hidden[:4], b_hidden[:2]))[None], [4, 2], [0, 0], [0, 0], [1, 3])[0]
    continued = _run(ple, caches, torch.cat((b_ids[2:11], a_ids[4:14])),
                     torch.cat((b_hidden[2:11], a_hidden[4:14])), [9, 10], [2, 4], [3, 1], [3, 7])
    # An inactive third row has a physical padding token but no writable state.
    decode = _run(ple, caches, torch.cat((a_ids[-1:], b_ids[-1:], a_ids[:1])),
                  torch.cat((a_hidden[-1:], b_hidden[-1:], a_hidden[:1])),
                  [1, 1, 0], [14, 11, 0], [7, 3, -1], [7, 3, -1])

    torch.testing.assert_close(torch.cat((first[:4], continued[9:], decode[:1])), expected_a)
    torch.testing.assert_close(torch.cat((first[4:], continued[:9], decode[1:2])), expected_b)
    torch.testing.assert_close(decode[2:], a_hidden[:1], rtol=0, atol=0)
    torch.testing.assert_close(token_cache[7], a_ids[-2:])
    torch.testing.assert_close(token_cache[3], b_ids[-2:])
    assert torch.all(token_cache[0] == 34) and torch.all(conv_cache[0] == 10)

    # Recycle a legacy request slot. New requests ignore all of its stale history.
    recycled = _run(ple, caches, a_ids[:3], a_hidden[:3], [3], [0], [3], [3], legacy=True)
    torch.testing.assert_close(recycled, expected_a[:3])


@torch.inference_mode()
def test_ple_exports_interior_checkpoint_before_reusing_input_slot():
    config = _config()
    ple = Qwen4PLE(config, 1, torch.float32)
    for name, weight in _checkpoint(ple):
        ple.load_weight(name, weight)
    ple.validate_weights_loaded()
    caches = _new_cache(config, torch.float32)
    ids = torch.arange(83).remainder(config.vocab_size)
    hidden = torch.randn(83, config.hidden_size * config.hc_count, generator=torch.Generator().manual_seed(19))
    expected = _reference_ple(ple, ids, hidden)
    _run(ple, caches, ids[:5], hidden[:5], [5], [0], [0], [4])
    _run(ple, caches, ids[5:75], hidden[5:75], [70], [5], [4], [4], checkpoint=([8], [64]))
    token_cache = caches.layer(PLE_TOKEN_STATE, 1)
    conv_cache = caches.layer(PLE_CONV_STATE, 1)
    torch.testing.assert_close(token_cache[8], ids[67:69])
    saved_conv = conv_cache[8].clone()

    restored = _run(ple, caches, ids[69:], hidden[69:], [14], [69], [8], [12])
    torch.testing.assert_close(restored, expected[69:])
    torch.testing.assert_close(conv_cache[8], saved_conv, rtol=0, atol=0)


def test_ple_official_geometry_and_shard_validation():
    actual = _config(ngram_vocab_size_base=10_000_000, vocab_size=248320, eos_token_id=248044, heads_per_ngram=8,
                     ple_embed_dim=2048, split_ngram_parts=128, make_ngram_vocab_size_divisible_by=512,
                     hidden_size=2048, hc_count=4)
    meta_model = Qwen4PLE(actual, 1, torch.bfloat16, 'meta', embedding_dtype=torch.float8_e4m3fn)
    assert meta_model.ple_embedding.ngram_embedding.weight.shape == (160003584, 128)
    specs = ple_state_cache_specs(actual, torch.bfloat16)
    assert [(s.name, s.shape, s.dtype, s.layer_ids) for s in specs] == [
        (PLE_TOKEN_STATE, (2, ), torch.int64, [1]),
        (PLE_CONV_STATE, (9, 8192), torch.bfloat16, [1]),
    ]

    fp8 = torch.float8_e4m3fn
    model = Qwen4PLE(_config(), 1, torch.bfloat16, embedding_dtype=fp8)
    with pytest.raises(ValueError, match='Missing Qwen4 PLE weights'):
        model.validate_weights_loaded()
    with pytest.raises(ValueError, match='key_proj.weight has unsupported dtype'):
        model.load_weight('key_proj.weight', torch.empty_like(model.key_proj.weight, dtype=fp8))
    with pytest.raises(ValueError, match='expected torch.float8'):
        model.load_weight(f'{_TABLE_PREFIX}.shard_0.weight', torch.empty(30, 2, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match='shape'):
        model.load_weight(f'{_TABLE_PREFIX}.shard_2.weight', torch.empty(30, 2, dtype=fp8))
    with pytest.raises(ValueError, match='Invalid or duplicate'):
        model.load_weight(f'{_TABLE_PREFIX}.shard_3.weight', torch.empty(30, 2, dtype=fp8))
    for name, weight in _checkpoint(model, scale=0):
        model.load_weight(name, weight)
    with pytest.raises(ValueError, match='positive finite scale'):
        model.validate_weights_loaded()


@pytest.mark.parametrize('table_dtype', [torch.bfloat16, torch.float8_e4m3fn])
@torch.inference_mode()
def test_ple_weight_tracking_restarts_after_a_complete_update(table_dtype):
    ple = Qwen4PLE(_config(), 1, torch.bfloat16, embedding_dtype=table_dtype)
    for name, weight in _checkpoint(ple):
        ple.load_weight(name, weight)
    ple.process_weights_after_loading()

    second_round = dict(_checkpoint(ple, scale=0.25))
    shard_name = f'{_TABLE_PREFIX}.shard_0.weight'
    shard = second_round.pop(shard_name)
    key_name = 'key_proj.weight'
    key_weight = -second_round.pop(key_name)
    ple.load_weight(shard_name, shard)
    ple.load_weight(key_name, key_weight)
    with pytest.raises(ValueError, match='duplicate Qwen4 PLE embedding shard'):
        ple.load_weight(shard_name, shard)
    with pytest.raises(ValueError, match='duplicate Qwen4 PLE weight'):
        ple.load_weight(key_name, key_weight)
    with pytest.raises(ValueError, match='Missing Qwen4 PLE weights'):
        ple.process_weights_after_loading()

    for name, weight in second_round.items():
        ple.load_weight(name, weight)
    ple.process_weights_after_loading()
    torch.testing.assert_close(ple.key_proj.weight, key_weight)
    if table_dtype == torch.float8_e4m3fn:
        torch.testing.assert_close(ple.ple_embedding.ngram_embedding.weight_scale, torch.tensor([0.25]))


@pytest.mark.parametrize('use_combine', [True, False])
@torch.inference_mode()
def test_gated_residual_matches_nvidia_eager_arithmetic(use_combine):
    config = _config(hc_count=4)
    hc = Qwen4GatedResidual(config, torch.bfloat16, use_combine=use_combine)
    rng = torch.Generator().manual_seed(51)
    for weight in hc.parameters():
        weight.copy_((torch.randn(weight.shape, generator=rng) * 0.2).to(weight.dtype))
    residual = torch.randn(1, 5, config.hc_count * config.hidden_size, generator=rng).to(torch.bfloat16)
    block = torch.randn(1, 5, config.hidden_size, generator=rng).to(residual.dtype)
    expected_normed = _reference_norm(residual, hc.hc_norm.weight, config.hidden_size, config.rms_norm_eps)
    down = F.linear(expected_normed.flatten(-2), hc.input_mix_weight_down.weight)
    up = F.linear(F.silu(down.float() / config.hc_count).to(down.dtype), hc.input_mix_weight_up.weight)
    weights = up.float().unflatten(-1, (config.hc_count, config.hidden_size)).sigmoid()
    expected_mix = (expected_normed.float() * weights).mean(dim=-2).to(residual.dtype)

    mixed, logits = hc.mix(residual)
    torch.testing.assert_close(mixed, expected_mix)
    if use_combine:
        expected_logits = F.linear(expected_normed.flatten(-2), hc.block_inject_weight.weight)
        injection_weights = 2 * torch.sigmoid(expected_logits.float() / config.hc_count)
        expected = residual.float().unflatten(-1, (config.hc_count, config.hidden_size))
        expected = (expected + block.float().unsqueeze(-2) * injection_weights.unsqueeze(-1)).flatten(-2)
        torch.testing.assert_close(logits, expected_logits)
        torch.testing.assert_close(hc.combine(residual, block, logits), expected.to(residual.dtype))
    else:
        assert logits is None
        assert 'block_inject_weight.weight' not in hc.state_dict()
        with pytest.raises(ValueError, match='injection logits'):
            hc.combine(residual, block, logits)


def test_hc_incomplete_optional_runtime_uses_fallback(monkeypatch):
    import builtins

    from lmdeploy.pytorch.kernels.cuda import qwen4_hc as kernels
    get_kernel = kernels._get_hc_up_gate_mix_small_m
    get_kernel.cache_clear()
    kernels.has_sm90_hc_cute.cache_clear()
    monkeypatch.setattr(torch.version, 'cuda', '13.0')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (9, 0))
    monkeypatch.setattr(kernels, 'package_version', lambda name: '4.8.0')
    monkeypatch.setattr(kernels, 'find_spec', lambda name: object())
    original = builtins.__import__

    def incomplete(name, *args, **kwargs):
        if name.endswith('qwen4_hc_small_m'):
            raise RuntimeError('cu13 install is incomplete: missing libcute_dsl_runtime.so')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', incomplete)
    try:
        assert get_kernel(torch.device('cuda:0')) is None
    finally:
        get_kernel.cache_clear()
        kernels.has_sm90_hc_cute.cache_clear()


@pytest.mark.parametrize('num_tokens', [1, 4, 8, 9, 12])
@torch.inference_mode()
def test_ple_short_single_request_prefill_does_not_oob_on_save(num_tokens):
    """Single-request prefills shorter than conv_history_size (9) must save
    full history without IndexError."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = _config()
    ple = Qwen4PLE(config, 1, torch.bfloat16, device=device)
    gen = torch.Generator(device=device).manual_seed(17 + num_tokens)
    for param in ple.parameters():
        param.uniform_(-0.1, 0.1, generator=gen)
    specs = build_state_cache_tensor_specs((), state_specs=ple_state_cache_specs(config, torch.bfloat16))
    allocation = PackedStateCacheLayout(specs).allocate(4, device)
    caches = NamedCacheView(specs, allocation.tensor_views)

    ids = torch.arange(1, num_tokens + 1, device=device, dtype=torch.long).unsqueeze(0)
    hidden = torch.randn((1, num_tokens, config.hc_count * config.hidden_size),
                         dtype=torch.bfloat16, device=device, generator=gen)
    lengths = torch.tensor([num_tokens], device=device)
    prefill = SSMPrefillMetadata.from_lengths([num_tokens], [0]).to_device(device)
    inputs = torch.tensor([0], device=device)
    outputs = torch.tensor([[1]], device=device)
    state = SSMStateMetadata(outputs, inputs, outputs)
    context = SimpleNamespace(q_start_loc=torch.tensor([0], device=device), q_seqlens=lengths,
                              kv_seqlens=lengths, state_offsets=inputs, ssm_state_meta=state,
                              ssm_prefill_meta=prefill, named_state_caches=caches,
                              is_decoding=False, is_dummy=False, max_q_seqlen=num_tokens)
    out = ple(hidden, ids, context)
    assert out.shape == hidden.shape and torch.isfinite(out).all()
