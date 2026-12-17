# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""CPU tests for the GPTQ W4A16 to AutoAWQ conversion library.

Covers the pack geometry traps the GPTQ format is known for:

- pack axis: GPTQ packs along K, AWQ packs along N.
- nibble order: GPTQ sequential vs the AWQ [0, 4, 1, 5, 2, 6, 3, 7] shuffle.
- zero-point offset: GPTQ stores ``zero_point - 1``.
- group-size geometry beyond the g128 default (g64 here).
"""

import pytest
import torch

from lmdeploy import turbomind
from lmdeploy.turbomind import gptq_repack
from lmdeploy.turbomind.ct_repack import AWQ_NIBBLE_ORDER, awq_dequant


def _make_weight(n, k, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, generator=generator)


def _tm_dequant(gptq_format, qweight, scales, qzeros):
    """Dequant through the TM GPTQFormat normalize path, [N, K] out."""
    w = gptq_format.normalize(qweight, 'weight')
    s = gptq_format.normalize(scales, 'scales')
    z = gptq_format.normalize(qzeros, 'zeros')
    g, n = w.shape
    group = w.shape[0] // s.shape[0]
    grouped = w.float().unflatten(0, (s.shape[0], group))
    return ((grouped - z.float()[:, None]) * s.float()[:, None]).flatten(0, 1).t()


@pytest.mark.parametrize('sym', [True, False], ids=['sym', 'asym'])
@pytest.mark.parametrize('group', [128, 64], ids=['g128', 'g64'])
def test_quantize_roundtrip(sym, group):
    """The synthesized checkpoint dequants back near the source weight."""
    n, k = 64, 256
    w = _make_weight(n, k)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, group=group, sym=sym)
    assert qweight.shape == (k // 8, n)
    assert scales.shape == (k // group, n)
    assert qzeros.shape == (k // group, n // 8)
    deq = gptq_repack.gptq_dequant(qweight, scales, qzeros)
    rel = (deq - w).abs().max() / w.abs().max()
    assert rel < 0.15, f'rel err {rel:.4f}'
    if sym:
        # Symmetric GPTQ stores the constant 7 (= zero point 8 minus one).
        assert bool((gptq_repack.unpack_u4_lsb(qzeros) == 7).all())


@pytest.mark.parametrize('sym', [True, False], ids=['sym', 'asym'])
def test_gptq_to_awq_matches_gptq_dequant(sym):
    """The converted AWQ tensors dequant to the GPTQ reference values."""
    n, k = 64, 256
    w = _make_weight(n, k, seed=1)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, group=128, sym=sym)
    awq_qw, awq_sc, awq_qz = gptq_repack.gptq_to_awq(qweight, scales, qzeros)
    assert awq_qw.shape == (k, n // 8)
    assert awq_sc.shape == (k // 128, n)
    err = (awq_dequant(awq_qw, awq_sc, awq_qz) - gptq_repack.gptq_dequant(qweight, scales, qzeros)).abs().max()
    assert err == 0.0, f'max abs err {err:.3e}'


def test_gptq_to_awq_synthesizes_symmetric_zeros():
    """A missing qzeros produces the AWQ symmetric pad word."""
    w = _make_weight(64, 256, seed=2)
    qweight, scales, _ = gptq_repack.quantize_gptq(w, sym=True)
    _, _, qz = gptq_repack.gptq_to_awq(qweight, scales)
    from lmdeploy.turbomind.ct_repack import AWQ_SYMMETRIC_QZEROS_WORD
    assert bool((qz == AWQ_SYMMETRIC_QZEROS_WORD).all())


def test_gptq_to_awq_rejects_missing_asymmetric_zeros():
    """Asymmetric GPTQ cannot infer per-group zero points."""
    weight = _make_weight(64, 256, seed=7)
    qweight, scales, _ = gptq_repack.quantize_gptq(weight, sym=False)

    with pytest.raises(ValueError, match='asymmetric.*qzeros'):
        gptq_repack.gptq_to_awq(qweight, scales, sym=False)


def test_gptq_to_awq_verify_accepts_synthesized_symmetric_zeros():
    """Verify=True must not reject the synthesized symmetric zero words.

    The synthesized pad has shape (g, n//8) — int32 words, matching real qzeros geometry — so the internal dequant
    verification passes instead of crashing on a (g, n) tensor.
    """
    w = _make_weight(64, 256, seed=2)
    qweight, scales, _ = gptq_repack.quantize_gptq(w, sym=True)
    awq_qw, awq_sc, awq_qz = gptq_repack.gptq_to_awq(qweight, scales, verify=True)
    assert awq_qw.shape == (256, 64 // 8)
    from lmdeploy.turbomind.ct_repack import AWQ_SYMMETRIC_QZEROS_WORD
    assert bool((awq_qz == AWQ_SYMMETRIC_QZEROS_WORD).all())


def test_gptq_v2_sym_verify_accepts_omitted_qzeros():
    """The v2 verify reference must read the synthesized v2 zero word.

    Symmetric v2 with codes 8 and unit scales dequantizes to zero only when the synthesized qzeros are the stored zero
    8; nibble 7 reads literally under v2 and yields max error 1.0.
    """
    qweight = torch.full((16, 8), V2_WORD, dtype=torch.int32)
    scales = torch.ones(1, 8)
    gptq_repack.gptq_to_awq(qweight, scales, verify=True, checkpoint_format='gptq_v2')
    _, err = gptq_repack.convert_shard({'qweight': qweight, 'scales': scales},
                                       verify=True,
                                       checkpoint_format='gptq_v2')
    assert err == 0.0, f'max abs err {err:.3e}'


def test_gptq_v1_sym_verify_synthesis_unchanged():
    """v1 keeps the zero_point - 1 synthesis (stored 7)."""
    w = _make_weight(64, 256, seed=8)
    qweight, scales, _ = gptq_repack.quantize_gptq(w, sym=True)
    gptq_repack.gptq_to_awq(qweight, scales, verify=True, checkpoint_format='gptq')
    _, err = gptq_repack.convert_shard({'qweight': qweight, 'scales': scales},
                                       verify=True,
                                       checkpoint_format='gptq')
    assert err == 0.0, f'max abs err {err:.3e}'


def test_tm_normalize_matches_gptq_dequant():
    """The TurboMind GPTQFormat normalize path agrees with this library."""
    if not turbomind.is_available():
        pytest.skip('TurboMind is not built')
    from lmdeploy.turbomind.weight_format import GPTQFormat

    w = _make_weight(64, 256, seed=3)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, group=64, sym=False)
    ref = gptq_repack.gptq_dequant(qweight, scales, qzeros)
    got = _tm_dequant(GPTQFormat(block_in=64), qweight, scales, qzeros)
    assert torch.allclose(got, ref, atol=1e-2), (got - ref).abs().max()


def test_pack_order_trap():
    """Weights packed in the AWQ nibble order must not read as GPTQ.

    The two orders differ, so a converter that skips the shuffle produces a silently permuted weight matrix. The trap
    asserts a readable error margin, not a near-miss.
    """
    n, k = 64, 256
    w = _make_weight(n, k, seed=4)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, sym=True)
    codes = gptq_repack.unpack_u4_lsb(qweight)  # [K//8, N, 8] sequential
    # Re-pack nibble seq_j at position AWQ_NIBBLE_ORDER[seq_j]: the shuffle
    # a naive converter forgets.
    shuffled = torch.zeros_like(qweight)
    for seq_j in range(8):
        shuffled |= codes[..., seq_j].to(torch.int32) << (4 * AWQ_NIBBLE_ORDER[seq_j])
    ref = gptq_repack.gptq_dequant(qweight, scales, qzeros)
    wrong = gptq_repack.gptq_dequant(shuffled, scales, qzeros)
    assert (ref - wrong).abs().max() > 1.0


def test_zero_offset_trap():
    """Qzeros stored without the -1 offset shift every group by one scale."""
    n, k = 64, 256
    w = _make_weight(n, k, seed=5)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, sym=True)
    ref = gptq_repack.gptq_dequant(qweight, scales, qzeros)
    # Store zero_point instead of zero_point - 1: nibbles 7 -> 8.
    codes = gptq_repack.unpack_u4_lsb(qzeros).to(torch.int32) + 1
    packed = torch.zeros_like(qzeros)
    for j in range(8):
        packed |= codes[..., j] << (4 * j)
    wrong = gptq_repack.gptq_dequant(qweight, scales, packed)
    assert (ref - wrong).abs().max() > 0.5 * scales.float().abs().max()


def test_geometry_rejections():
    """Broken shapes raise with the geometry rule in the message."""
    w = _make_weight(64, 256, seed=6)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, group=64)
    with pytest.raises(ValueError, match='not a multiple of 8'):
        gptq_repack.gptq_to_awq(qweight[:, :57].contiguous(), scales[:, :57].contiguous(), None)
    with pytest.raises(ValueError, match='multiple of the group count'):
        gptq_repack.gptq_to_awq(qweight, torch.randn(3, 64), qzeros)


def test_zero_overflow_rejected():
    """A stored zero of 15 (+1 = 16) has no AWQ nibble; reject loudly."""
    qweight = torch.zeros(32, 64, dtype=torch.int32)
    scales = torch.ones(4, 64)
    codes = torch.full((4, 8, 8), 15, dtype=torch.int32)
    qzeros = torch.zeros(4, 8, dtype=torch.int32)
    for j in range(8):
        qzeros |= codes[..., j] << (4 * j)
    with pytest.raises(ValueError, match='exceeds 15'):
        gptq_repack.gptq_to_awq(qweight, scales, qzeros)


# ---------------------------------------------------------------------------
# gptq_v2: the stored zero is the symmetric zero itself, no -1 offset.
# ---------------------------------------------------------------------------


def _pack_u4_words(vals):
    """Pack the 8 nibbles of ``vals[..., j]`` LSB-first into int32 words."""
    out = torch.zeros(vals.shape[:-1], dtype=torch.int64)
    for j in range(8):
        out |= vals[..., j].to(torch.int64) << (4 * j)
    return out.to(torch.int32)


def _gptq_v2_fixture_zero_codes():
    """The reviewer's case: 4-bit symmetric K=128, N=8, every code and stored
    zero is 8, unit scales.

    v2 dequant is zero everywhere.
    """
    eights = torch.full((8, ), 8, dtype=torch.int32)
    qweight = _pack_u4_words(eights.expand(128 // 8, 8, 8))
    scales = torch.ones(1, 8)
    qzeros = _pack_u4_words(eights.expand(1, 1, 8))
    return qweight, scales, qzeros


def test_gptq_v2_normalize_path_dequants_to_zero():
    """V2 zeros pass the full load-time normalize path unshifted."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    qweight, scales, qzeros = _gptq_v2_fixture_zero_codes()
    shard = [('layers.0.qweight', qweight), ('layers.0.scales', scales), ('layers.0.qzeros', qzeros)]
    out = dict(normalize_gptq_weights(iter(shard), checkpoint_format='gptq_v2'))
    deq = awq_dequant(out['layers.0.qweight'], out['layers.0.scales'], out['layers.0.qzeros'])
    assert bool((deq == 0).all()), f'expected zeros, got {deq.abs().max().item()}'


def test_gptq_v2_matches_first_principles_dequant():
    """Converted v2 tensors equal the (code - stored_zero) * scale reference."""
    n, k = 64, 256
    w = _make_weight(n, k, seed=9)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, sym=False)
    # Build v2 qzeros from the v1 fixture: v2 stores zero_point, v1 stores
    # zero_point - 1, so every stored nibble shifts up by one.
    codes = gptq_repack.unpack_u4_lsb(qzeros).to(torch.int32) + 1
    v2_qzeros = torch.zeros_like(qzeros)
    for j in range(8):
        v2_qzeros |= codes[..., j] << (4 * j)
    awq_qw, awq_sc, awq_qz = gptq_repack.gptq_to_awq(qweight, scales, v2_qzeros, checkpoint_format='gptq_v2')
    got = awq_dequant(awq_qw, awq_sc, awq_qz)
    # First-principles v2 reference, written against the stored tensors.
    g, _ = scales.shape
    group = k // g
    ref_codes = gptq_repack.unpack_u4_lsb(qweight).permute(1, 0, 2).reshape(n, k).float()
    ref_zero = gptq_repack.unpack_u4_lsb(v2_qzeros).reshape(g, n).float()
    ref_zero = ref_zero.t().repeat_interleave(group, dim=1)
    ref_scale = scales.float().t().repeat_interleave(group, dim=1)
    ref = (ref_codes - ref_zero) * ref_scale
    assert bool(((got - ref).abs() == 0).all())


def test_gptq_v1_offset_unchanged():
    """The v1 default still applies the +1 offset."""
    w = _make_weight(64, 256, seed=10)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, sym=False)
    ref = gptq_repack.gptq_dequant(qweight, scales, qzeros)
    awq_qw, awq_sc, awq_qz = gptq_repack.gptq_to_awq(qweight, scales, qzeros)
    err = (awq_dequant(awq_qw, awq_sc, awq_qz) - ref).abs().max()
    assert err == 0.0, f'max abs err {err:.3e}'


def test_gptq_v2_config_format_reaches_loader():
    """checkpoint_format='gptq_v2' parses and survives to the loader hop."""
    from lmdeploy.pytorch.config import QuantizationConfig

    config = QuantizationConfig.from_config(
        type('Cfg', (), {'quantization_config': {
            'quant_method': 'gptq', 'bits': 4, 'group_size': 128, 'checkpoint_format': 'gptq_v2'
        }})())
    assert config.get('checkpoint_format') == 'gptq_v2'
    assert config.load_normalize()
    with pytest.raises(ValueError, match='checkpoint_format'):
        QuantizationConfig.from_config(
            type('Cfg', (), {'quantization_config': {
                'quant_method': 'gptq', 'bits': 4, 'checkpoint_format': 'gptq_v3'
            }})())


V2_WORD = -2004318072  # 0x88888888 as a signed int32


def _gptq_raw_cfg(**extra):
    return type('Cfg', (), {'quantization_config': {
        'quant_method': 'gptq', 'bits': 4, 'group_size': 128, **extra
    }})()


def test_gptq_transformers_format_field_resolves_v2():
    """The Transformers `format` spelling resolves like `checkpoint_format`."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    cfg = QuantizationConfig.from_config(_gptq_raw_cfg(format='gptq_v2'))
    assert cfg.checkpoint_format == 'gptq_v2'
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.model_config = SimpleNamespace(quant_config=cfg)
    assert agent._gptq_checkpoint_format() == 'gptq_v2'
    # The explicit checkpoint_format wins when both spellings are present.
    both = QuantizationConfig.from_config(_gptq_raw_cfg(format='gptq', checkpoint_format='gptq_v2'))
    assert both.checkpoint_format == 'gptq_v2'
    with pytest.raises(ValueError, match='checkpoint_format'):
        QuantizationConfig.from_config(_gptq_raw_cfg(format='gptq_v3'))


def test_gptq_format_field_v2_normalizes_to_zero():
    """The reviewer's [128, 8] case dequantizes to zero under the resolved v2.

    Codes 8, stored zeros 8 and unit scales give exactly zero with the v2 offset; the v1 offset reads stored zeros as 7
    (+1) and lands on -1.
    """
    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights
    from lmdeploy.turbomind.ct_repack import awq_dequant

    cfg = QuantizationConfig.from_config(_gptq_raw_cfg(format='gptq_v2'))
    fmt = cfg.checkpoint_format
    word = V2_WORD
    shard = [
        ('blk.h.qweight', torch.full((16, 8), word, dtype=torch.int32)),
        ('blk.h.scales', torch.ones(1, 8)),
        ('blk.h.qzeros', torch.full((1, 1), word, dtype=torch.int32)),
    ]
    out = dict(normalize_gptq_weights(iter(shard), checkpoint_format=fmt))
    w = awq_dequant(out['blk.h.qweight'], out['blk.h.scales'], out['blk.h.qzeros'])
    assert float(w.abs().max()) == 0.0, f'max abs err {float(w.abs().max()):.3e}'


def test_convert_checkpoint_reads_transformers_format(tmp_path):
    """The offline converter resolves the `format` spelling from
    config.json."""
    import json
    import os

    from safetensors.torch import load_file, save_file

    qweight = torch.full((16, 8), V2_WORD, dtype=torch.int32)
    scales = torch.ones(1, 8)
    qzeros = torch.full((1, 1), V2_WORD, dtype=torch.int32)
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    os.makedirs(src)
    save_file({
        'blk.h.qweight': qweight,
        'blk.h.scales': scales,
        'blk.h.qzeros': qzeros,
    }, str(src / 'model.safetensors'))
    (src / 'config.json').write_text(json.dumps({
        'quantization_config': {'quant_method': 'gptq', 'bits': 4, 'format': 'gptq_v2'}}))

    _, err = gptq_repack.convert_checkpoint(str(src), str(dst), verify=True)
    assert err == 0.0, f'max abs err {err:.3e}'
    expected = gptq_repack.gptq_to_awq(qweight, scales, qzeros, checkpoint_format='gptq_v2')
    converted = load_file(str(dst / 'model.safetensors'))
    for name, tensor in zip(('blk.h.qweight', 'blk.h.scales', 'blk.h.qzeros'), expected):
        assert torch.equal(converted[name], tensor)


# ---------------------------------------------------------------------------
# normalize_gptq_weights: load-time classification and staging.
# ---------------------------------------------------------------------------


def _gptq_shard(prefix, seed=0):
    w = _make_weight(64, 256, seed=seed)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, sym=True)
    return [(f'{prefix}qweight', qweight), (f'{prefix}scales', scales), (f'{prefix}qzeros', qzeros)]


def _awq_shard(prefix, seed=0):
    w = _make_weight(64, 256, seed=seed)
    qweight, scales, qzeros = gptq_repack.quantize_gptq(w, sym=True)
    qw, sc, qz = gptq_repack.gptq_to_awq(qweight, scales, qzeros)
    return [(f'{prefix}qweight', qw), (f'{prefix}scales', sc), (f'{prefix}qzeros', qz)]


def test_normalizer_converts_gptq_and_passes_awq():
    """Mixed streams: GPTQ modules convert, AWQ modules pass unchanged."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    awq = _awq_shard('layers.0.mlp.', seed=0)
    gptq = _gptq_shard('layers.1.mlp.', seed=1)
    out = dict(normalize_gptq_weights(iter(awq + gptq)))
    for name, tensor in awq:
        assert out[name] is tensor, name
    # The GPTQ qweight repacks from [K//8, N] to [K, N//8]; scales keep
    # their [G, N] orientation.
    assert out['layers.1.mlp.qweight'].shape == (256, 8) and gptq[0][1].shape == (32, 64)
    assert out['layers.1.mlp.qzeros'].shape == (2, 8)


def test_normalizer_synthesizes_missing_qzeros():
    """A GPTQ module without qzeros flushes with the symmetric pad."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    shard = [(n, t) for n, t in _gptq_shard('a.', seed=7) if not n.endswith('qzeros')]
    extra = [('b.weight', torch.zeros(1))]
    out = dict(normalize_gptq_weights(iter(shard + extra)))
    assert out['a.qweight'].shape == (256, 8)
    from lmdeploy.turbomind.ct_repack import AWQ_SYMMETRIC_QZEROS_WORD
    assert bool((out['a.qzeros'] == AWQ_SYMMETRIC_QZEROS_WORD).all())


def test_normalizer_rejects_missing_asymmetric_zeros():
    """End-of-stream synthesis is valid only for symmetric GPTQ."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    shard = [(name, tensor) for name, tensor in _gptq_shard('a.', seed=9)
             if not name.endswith('qzeros')]

    with pytest.raises(ValueError, match='asymmetric.*qzeros'):
        list(normalize_gptq_weights(iter(shard), sym=False))


def test_normalizer_rejects_unknown_geometry():
    """Shapes matching neither geometry raise with both rules named."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    shard = [('a.qweight', torch.zeros(4, 8, dtype=torch.int32)), ('a.scales', torch.zeros(3, 9)),
             ('a.qzeros', torch.zeros(3, 1, dtype=torch.int32))]
    with pytest.raises(ValueError, match='neither the GPTQ nor the AWQ'):
        list(normalize_gptq_weights(iter(shard)))


def test_normalizer_rejects_stray_qweight():
    """A qweight without scales means a corrupt stream and raises."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    with pytest.raises(ValueError, match='missing scales'):
        list(normalize_gptq_weights(iter([('a.qweight', torch.zeros(4, 8, dtype=torch.int32))])))


def test_normalizer_rejects_reordered_g_idx():
    """A reordered group mapping is real act-order and must raise."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    reordered = torch.tensor([1, 0, 3, 2], dtype=torch.int64)
    with pytest.raises(ValueError, match='desc_act'):
        list(normalize_gptq_weights(iter([('layers.0.g_idx', reordered)])))


def test_normalizer_consumes_sequential_g_idx():
    """AutoGPTQ ships identity group indices without act-order; consume them.

    Rejecting every g_idx would reject standard exports produced by this repository's own GPTQ exporter.
    """
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    shard = _gptq_shard('a.', seed=8)
    # Channel-sized identity mapping, as AutoGPTQ writes it: K=256 channels
    # in group_size-128 runs (arange(K) // group_size).
    identity = torch.arange(256) // 128
    out = dict(normalize_gptq_weights(iter(shard + [('a.g_idx', identity)])))
    assert set(out) == {'a.qweight', 'a.scales', 'a.qzeros'}


def test_normalizer_keeps_split_module_staged_without_early_synthesis():
    """A module whose tensors interleave with another's stays staged.

    The old flush-on-next-prefix synthesized a symmetric pad for 'a' when 'b' opened; with asymmetric zeros still to
    come that pad was wrong. The stream below must convert both modules exactly, no early synthesis.
    """
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    a = _gptq_shard('a.', seed=11)
    b = _gptq_shard('b.', seed=12)
    interleaved = [a[0], b[0], b[1], b[2], a[1], a[2]]  # a splits around b
    reference = dict(normalize_gptq_weights(iter(a + b)))
    out = dict(normalize_gptq_weights(iter(interleaved)))
    assert set(out) == set(reference)
    for name, tensor in reference.items():
        assert torch.equal(out[name], tensor), name


def test_shared_state_carries_module_across_streams():
    """A module split across shard files still stages and converts exactly.

    The loader normalizes every shard with one shared state, so a shard boundary between a module's tensors must not end
    up flushing a synthesized pad early and then rejecting the real tensor in the next shard.
    """
    from lmdeploy.pytorch.weight_loader.model_weight_loader import (
        finalize_gptq_weights,
        new_gptq_normalize_state,
        normalize_gptq_weights,
    )

    full = dict(_gptq_shard('layers.0.mlp.', seed=3))
    reference = dict(normalize_gptq_weights(iter(_gptq_shard('layers.0.mlp.', seed=3))))
    state = new_gptq_normalize_state()

    shard_a = list(normalize_gptq_weights(iter([
        ('layers.0.mlp.qweight', full['layers.0.mlp.qweight']),
        ('layers.0.mlp.qzeros', full['layers.0.mlp.qzeros']),
        ('lm_head.weight', torch.zeros(1)),
    ]), state))
    # Nothing complete yet: the passthrough key flows, the quant pair stays
    # staged (an early flush would synthesize a wrong asymmetric pad).
    assert [name for name, _ in shard_a] == ['lm_head.weight']

    shard_b = dict(normalize_gptq_weights(iter([
        ('layers.0.mlp.scales', full['layers.0.mlp.scales']),
    ]), state))
    assert set(shard_b) == {
        'layers.0.mlp.qweight', 'layers.0.mlp.scales', 'layers.0.mlp.qzeros'
    }
    for name in ('layers.0.mlp.qweight', 'layers.0.mlp.scales', 'layers.0.mlp.qzeros'):
        assert torch.equal(shard_b[name], reference[name]), name
    assert list(finalize_gptq_weights(state)) == []


def test_update_path_clones_staged_tensors_against_buffer_reuse():
    """The update path (shared state) must clone staged tensors.

    Update buckets deliver views into a reused IPC buffer: when a module's
    scales arrive in a later bucket than its weights, the conversion would
    otherwise run on the buffer's current (corrupted) contents instead of
    the tensors as loaded.
    """
    from lmdeploy.pytorch.weight_loader.model_weight_loader import (
        finalize_gptq_weights,
        new_gptq_normalize_state,
        normalize_gptq_weights,
    )

    full = dict(_gptq_shard('layers.0.mlp.', seed=3))
    reference = dict(normalize_gptq_weights(iter(_gptq_shard('layers.0.mlp.', seed=3))))
    state = new_gptq_normalize_state()

    buf = full['layers.0.mlp.qweight']
    shard_a = list(normalize_gptq_weights(iter([
        ('layers.0.mlp.qweight', buf),
        ('layers.0.mlp.qzeros', full['layers.0.mlp.qzeros']),
    ]), state))
    assert shard_a == []

    # The IPC buffer is reused for the next bucket: corrupt it in place.
    buf.copy_(torch.zeros_like(buf))

    shard_b = dict(normalize_gptq_weights(iter([
        ('layers.0.mlp.scales', full['layers.0.mlp.scales']),
    ]), state))
    assert set(shard_b) == {
        'layers.0.mlp.qweight', 'layers.0.mlp.scales', 'layers.0.mlp.qzeros'
    }
    for name in ('layers.0.mlp.qweight', 'layers.0.mlp.scales', 'layers.0.mlp.qzeros'):
        assert torch.equal(shard_b[name], reference[name]), name
    assert list(finalize_gptq_weights(state)) == []


def test_finalize_flushes_missing_qzeros_and_rejects_strays():
    """Finalize mirrors end-of-stream: synthesize pads, reject scales-less strays."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import (
        finalize_gptq_weights,
        new_gptq_normalize_state,
        normalize_gptq_weights,
    )
    from lmdeploy.turbomind.ct_repack import AWQ_SYMMETRIC_QZEROS_WORD

    # A module that never ships qzeros flushes with the symmetric pad.
    state = new_gptq_normalize_state()
    shard = [(n, t) for n, t in _gptq_shard('a.', seed=7) if not n.endswith('qzeros')]
    list(normalize_gptq_weights(iter(shard), state))
    out = dict(finalize_gptq_weights(state))
    assert set(out) == {'a.qweight', 'a.scales', 'a.qzeros'}
    assert bool((out['a.qzeros'] == AWQ_SYMMETRIC_QZEROS_WORD).all())

    # A qweight without scales anywhere is a corrupt sequence: raise.
    state = new_gptq_normalize_state()
    list(normalize_gptq_weights(iter([('b.qweight', torch.zeros(4, 8, dtype=torch.int32))]), state))
    with pytest.raises(ValueError, match='missing scales'):
        list(finalize_gptq_weights(state))


def test_gptq_quant_method_routes_through_awq_family():
    """GPTQ dense linears report the AWQ quant method; norms opt out."""
    from lmdeploy.pytorch.config import QuantizationConfig

    config = QuantizationConfig.from_config(
        type('Cfg', (), {'quantization_config': {
            'quant_method': 'gptq', 'bits': 4, 'group_size': 128
        }})())
    assert config.bits == 4
    assert config.group_size == 128
    assert config.get_quant_method('model.layers.0.mlp.gate_proj', module_kind='linear') == 'awq'
    assert config.get_quant_method('model.layers.0.input_layernorm', module_kind='norm') is None
    # GPTQ expert tensors normalize through the same suffix filter, so MoE
    # rides the AWQ family exactly like ct group-128 does.
    assert config.get_quant_method('model.layers.0.mlp.experts', module_kind='moe') == 'awq'
    # An ignore list without canonical prefixes cannot be honored — refuse
    # instead of silently quantizing ignored modules.
    config.ignored_layers = ['lm_head']
    with pytest.raises(ValueError, match='non-empty canonical module'):
        config.get_quant_method(module_kind='linear')
    assert config.get_quant_method('lm_head', module_kind='linear') is None


def test_gptq_config_rejects_desc_act():
    """desc_act fails at config parse with a clear message."""
    from lmdeploy.pytorch.config import QuantizationConfig

    with pytest.raises(ValueError, match='desc_act'):
        QuantizationConfig.from_config(
            type('Cfg', (), {'quantization_config': {
                'quant_method': 'gptq', 'bits': 4, 'group_size': 128, 'desc_act': True
            }})())


def test_convert_checkpoint_gathers_shards_and_rewrites_metadata(tmp_path, monkeypatch):
    """The offline converter crosses shards, drops identity g_idx, and rewrites
    the config to AWQ."""
    if not turbomind.is_available():
        pytest.skip('TurboMind is not built')
    import json
    import os

    from safetensors.torch import load_file, save_file

    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    src = tmp_path / 'src'
    dst = tmp_path / 'dst'
    os.makedirs(src)
    a = _gptq_shard('layers.0.mlp.down_proj.', seed=13)
    save_file({a[0][0]: a[0][1], 'lm_head.weight': torch.zeros(2)},
              str(src / 'model-00001.safetensors'))
    # scales/qzeros of the same module live in the second shard; the
    # channel-sized identity g_idx ships alongside, as AutoGPTQ writes it
    # (arange(K) // group_size for the K=256, group_size=128 shard).
    save_file({a[1][0]: a[1][1], a[2][0]: a[2][1],
               'layers.0.mlp.down_proj.g_idx': torch.arange(256) // 128},
              str(src / 'model-00002.safetensors'))
    (src / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {}}))
    (src / 'config.json').write_text(json.dumps({
        'quantization_config': {
            'quant_method': 'gptq',
            'bits': 4,
            'group_size': 128,
            'desc_act': False,
            'format': 'gptq_v2',
            'checkpoint_format': 'gptq_v2',
        }
    }))
    # Only the exact basename is rewritten; sibling configs pass through
    # byte for byte.
    (src / 'tokenizer_config.json').write_text('{"do_sample": true}')
    (src / 'generation_config.json').write_text('{"max_length": 20}')

    num_modules, err = gptq_repack.convert_checkpoint(str(src), str(dst), verify=True)
    assert num_modules == 1 and err == 0.0
    assert (dst / 'tokenizer_config.json').read_text() == '{"do_sample": true}'
    assert (dst / 'generation_config.json').read_text() == '{"max_length": 20}'

    index = json.loads((dst / 'model.safetensors.index.json').read_text())
    assert index['metadata']['total_size'] > 0
    assert len(set(index['weight_map'].values())) == 2
    converted = {}
    for shard_name in sorted(set(index['weight_map'].values())):
        converted.update(load_file(str(dst / shard_name)))
    assert set(converted) == set(index['weight_map'])
    assert 'lm_head.weight' in converted
    assert not any(name.endswith('g_idx') for name in converted)
    reference = dict(normalize_gptq_weights(iter(a), checkpoint_format='gptq_v2'))
    for suffix in ('qweight', 'scales', 'qzeros'):
        assert torch.equal(converted[f'layers.0.mlp.down_proj.{suffix}'], reference[f'layers.0.mlp.down_proj.{suffix}'])
    config = json.loads((dst / 'config.json').read_text())
    assert config['quantization_config']['quant_method'] == 'awq'
    assert config['quantization_config']['version'] == 'gemm'
    assert config['quantization_config']['zero_point'] is True
    assert 'format' not in config['quantization_config']
    assert 'checkpoint_format' not in config['quantization_config']

    from types import SimpleNamespace

    from lmdeploy.messages import TurbomindEngineConfig
    from lmdeploy.turbomind import converter

    hf_config = SimpleNamespace(to_dict=lambda: config)
    monkeypatch.setattr(converter, 'get_model_arch', lambda *_args, **_kwargs: ('Stub', hf_config))
    monkeypatch.setattr(converter, '_build_quantized_formats', lambda *_args, **_kwargs: [])
    monkeypatch.setattr(converter, '_get_executable_dtypes', lambda *_args: ['float16'])
    monkeypatch.setattr(converter, '_torch_dtype_to_cpp', lambda _dtype: 'float16')
    monkeypatch.setattr(converter, '_get_and_verify_max_len', lambda *_args: 2048)
    monkeypatch.setattr(converter, 'TrivialFormat', lambda **_kwargs: object())
    monkeypatch.setattr(converter, 'WeightFormatResolver', lambda **_kwargs: object())
    monkeypatch.setattr(converter, 'source_model_config', lambda _config: object())
    monkeypatch.setattr(converter, 'get_registered_name', lambda *_args, **_kwargs: 'stub')
    monkeypatch.setattr(converter, 'INPUT_MODELS', {'stub': lambda _config, **_kwargs: object()})
    engine_config = TurbomindEngineConfig(dtype='float16', devices=[0], language_model_only=True)
    converter.get_tm_config(str(dst), engine_config)


def test_convert_checkpoint_uses_nested_gptq_metadata(tmp_path):
    import json

    from safetensors.torch import load_file, save_file

    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    src = tmp_path / 'src'
    dst = tmp_path / 'dst'
    src.mkdir()
    weights = _gptq_shard('model.layers.0.mlp.', seed=21)
    save_file(dict(weights), str(src / 'model.safetensors'))
    nested_quant = {
        'quant_method': 'gptq',
        'bits': 4,
        'group_size': 128,
        'format': 'gptq_v2',
        'sym': False,
    }
    (src / 'config.json').write_text(json.dumps({'text_config': {
        'quantization_config': nested_quant
    }}))

    gptq_repack.convert_checkpoint(str(src), str(dst))

    converted = load_file(str(dst / 'model.safetensors'))
    reference = dict(normalize_gptq_weights(iter(weights), checkpoint_format='gptq_v2', sym=False))
    assert all(torch.equal(converted[name], tensor) for name, tensor in reference.items())
    rewritten = json.loads((dst / 'config.json').read_text())['text_config']['quantization_config']
    assert rewritten['quant_method'] == 'awq'
    assert rewritten['version'] == 'gemm'
    assert 'format' not in rewritten


def test_convert_checkpoint_rejects_nested_asymmetric_module_without_zeros(tmp_path):
    import json

    from safetensors.torch import save_file

    src = tmp_path / 'src'
    dst = tmp_path / 'dst'
    src.mkdir()
    weights = {name: tensor for name, tensor in _gptq_shard('model.layers.0.mlp.', seed=22)
               if not name.endswith('qzeros')}
    save_file(weights, str(src / 'model.safetensors'))
    (src / 'config.json').write_text(json.dumps({'llm_config': {
        'quantization_config': {
            'quant_method': 'gptq',
            'bits': 4,
            'group_size': 128,
            'checkpoint_format': 'gptq_v2',
            'sym': False,
        }
    }}))

    with pytest.raises(ValueError, match='asymmetric.*qzeros'):
        gptq_repack.convert_checkpoint(str(src), str(dst))


def test_loader_flushes_leftover_through_rename_pipeline():
    """The post-loop flushed tail reaches load_weights renamed, like every
    shard tensor.

    A symmetric GPTQ export drops the tail module's qzeros, so it converts only at finalize — after all shards. Its
    tensors must go through the same rename (and dummy filter) as the in-loop stream, not bypass it.
    """
    from types import SimpleNamespace

    from lmdeploy.pytorch.weight_loader.model_weight_loader import (
        ModelWeightLoader,
        normalize_gptq_weights,
    )

    gptq = _gptq_shard('layers.0.mlp.', seed=5)
    symmetric = [(n, t) for n, t in gptq if not n.endswith('qzeros')]
    shards = {
        'shard_a': symmetric,  # tail module: converts only at finalize
        'shard_b': [('lm_head.weight', torch.zeros(1))],
    }
    loaded = []
    model = SimpleNamespace(
        rename_weight=lambda n: 'renamed.' + n,
        load_weights=lambda weights: loaded.extend(weights),
        named_modules=lambda: iter([]),
    )

    loader = ModelWeightLoader.__new__(ModelWeightLoader)
    loader._shard_paths = ['shard_b', 'shard_a']
    loader._weight_type = 'safetensors'
    loader._prefix = None
    loader._runai_uri = None
    loader._get_weights_iterator = lambda path: iter(shards[path])

    loader.load_model_weights(model, normalize_quant=True)

    names = [name for name, _ in loaded]
    # The flushed tail arrives renamed; nothing bypasses the pipeline.
    assert names == ['renamed.lm_head.weight', 'renamed.layers.0.mlp.qweight',
                     'renamed.layers.0.mlp.scales', 'renamed.layers.0.mlp.qzeros']
    by_name = dict(loaded)
    reference = dict(normalize_gptq_weights(iter(gptq)))
    for name in ('layers.0.mlp.qweight', 'layers.0.mlp.scales', 'layers.0.mlp.qzeros'):
        assert torch.equal(by_name[f'renamed.{name}'], reference[name]), name


def _g_idx(num_groups, run_len):
    return torch.arange(num_groups * run_len, dtype=torch.int64) // run_len


def _mismatch_shard():
    """K=256 with two 128-wide scale rows: only a run of 128 is consistent."""
    n, k = 64, 256
    return [
        ('m.qweight', torch.zeros((k // 8, n), dtype=torch.int32)),
        ('m.scales', torch.ones((2, n))),
        ('m.qzeros', torch.zeros((2, n // 8), dtype=torch.int32)),
    ]


def test_normalizer_rejects_g_idx_run_length_mismatch():
    """A sequential g_idx whose runs disagree with the scale rows must not
    repack under the scale-row grouping — silent numeric corruption."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    stream = [('m.g_idx', _g_idx(4, 64))] + _mismatch_shard()
    with pytest.raises(ValueError, match='g_idx run length 64'):
        list(normalize_gptq_weights(iter(stream)))


def test_normalizer_rejects_late_g_idx_run_length_mismatch():
    """Same check when g_idx trails the quant tensors across stream calls."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import (
        new_gptq_normalize_state,
        normalize_gptq_weights,
    )

    state = new_gptq_normalize_state()
    list(normalize_gptq_weights(iter(_mismatch_shard()), state=state))

    late = [('m.g_idx', _g_idx(4, 64))]
    with pytest.raises(ValueError, match='grouping is inconsistent'):
        list(normalize_gptq_weights(iter(late), state=state))


def test_normalizer_accepts_consistent_g_idx_run_length():
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    stream = [('m.g_idx', _g_idx(2, 128))] + _mismatch_shard()
    out = dict(normalize_gptq_weights(iter(stream)))
    assert 'm.qweight' in out


def test_finalize_leftover_applies_v2_offset():
    """The finalize leftover flush must apply the resolved checkpoint_format.

    A dropped v2 symmetric W whose qzeros arrive in a later bucket finalizes through the shared state; the leftover
    flush must convert with v2 semantics (stored zero is the symmetric zero itself, no -1 offset), so the reviewer's
    all-eights case dequantizes to exactly zero.
    """
    from lmdeploy.pytorch.weight_loader.model_weight_loader import (
        finalize_gptq_weights,
        new_gptq_normalize_state,
        normalize_gptq_weights,
    )

    qweight, scales, qzeros = _gptq_v2_fixture_zero_codes()
    state = new_gptq_normalize_state()

    first = list(normalize_gptq_weights(iter([
        ('layers.0.qweight', qweight),
        ('layers.0.scales', scales),
    ]), state))
    assert first == []  # incomplete triple stays staged across buckets

    leftover = dict(finalize_gptq_weights(state, checkpoint_format='gptq_v2'))
    assert set(leftover) == {'layers.0.qweight', 'layers.0.scales', 'layers.0.qzeros'}
    deq = awq_dequant(leftover['layers.0.qweight'], leftover['layers.0.scales'], leftover['layers.0.qzeros'])
    assert bool((deq == 0).all()), f'expected zeros, got {deq.abs().max().item()}'


def test_gptq_to_awq_direct_int32_matches_reference_all_nibbles():
    """Direct int32 packing matches naive unpack+permute on full-range int32."""
    k8, n = 16, 40
    k = k8 * 8
    gen = torch.Generator().manual_seed(123)
    raw = torch.randint(-2**31, 2**31 - 1, (k8, n + 8), dtype=torch.int32, generator=gen)
    raw[0, :8] = torch.tensor(
        [0, 1, 0x01234567, 0x76543210, -1, V2_WORD, -2147483648, 0x7FFFFFFF],
        dtype=torch.int32,
    )
    # Use a non-contiguous slice to ensure reshape works without mutating input.
    qweight = raw[:, :n]
    before = qweight.clone()
    scales = torch.ones(2, n, dtype=torch.float16)

    got_qw, got_sc, _ = gptq_repack.gptq_to_awq(qweight, scales)
    assert torch.equal(qweight, before)
    assert got_qw.is_contiguous()
    assert got_sc.is_contiguous()

    codes = gptq_repack.unpack_u4_lsb(qweight).permute(0, 2, 1).contiguous().view(k, n // 8, 8)
    ref_qw = torch.zeros(k, n // 8, dtype=torch.int32)
    for seq_j, nibble_pos in enumerate(AWQ_NIBBLE_ORDER):
        ref_qw |= codes[..., seq_j].to(torch.int32) << (4 * nibble_pos)
    assert torch.equal(got_qw, ref_qw)


def test_multi_shard_sym_gptq_without_qzeros_flushes_early_and_streams(tmp_path, monkeypatch):
    """Multi-shard symmetric GPTQ without qzeros keeps staged peak <= 1, skips
    cloning on disk loads, and streams finalize without list materialization."""
    import json
    from collections.abc import Iterator
    from types import SimpleNamespace

    from safetensors.torch import save_file

    import lmdeploy.pytorch.weight_loader.model_weight_loader as mwl

    weight_map = {}
    num_shards = 4
    modules_per_shard = 3
    for s in range(num_shards):
        shard_name = f'model-{s + 1:05d}-of-{num_shards:05d}.safetensors'
        tensors = {}
        for m in range(modules_per_shard):
            idx = s * modules_per_shard + m
            prefix = f'layers.{idx:02d}.mlp.'
            for name, tensor in _gptq_shard(prefix, seed=idx):
                if not name.endswith('.qzeros'):
                    tensors[name] = tensor
                    weight_map[name] = shard_name
        save_file(tensors, str(tmp_path / shard_name))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))

    peak_staged = 0
    clone_flags = []
    orig_normalize = mwl.normalize_gptq_weights

    def tracking_normalize(iterator, state=None, *args, clone_staged=None, **kwargs):
        nonlocal peak_staged
        clone_flags.append(clone_staged)
        for item in orig_normalize(iterator, state, *args, clone_staged=clone_staged, **kwargs):
            peak_staged = max(peak_staged, len(state['staged']))
            yield item
        peak_staged = max(peak_staged, len(state['staged']))

    monkeypatch.setattr(mwl, 'normalize_gptq_weights', tracking_normalize)

    loaded = []
    seen_types = []

    def load_weights(weights):
        seen_types.append(isinstance(weights, Iterator))
        for item in weights:
            loaded.append(item)

    model = SimpleNamespace(rename_weight=lambda n: n, load_weights=load_weights, named_modules=lambda: iter(()))
    mwl.ModelWeightLoader(str(tmp_path)).load_model_weights(model, normalize_quant=True, sym=True)

    assert peak_staged <= 1, f'expected staged peak <= 1, got {peak_staged}'
    assert clone_flags == [False] * num_shards
    assert all(seen_types)
    assert len(loaded) == num_shards * modules_per_shard * 3

    # Also verify clone_staged=False does not clone staged tensors directly.
    state = mwl.new_gptq_normalize_state()
    qw = _gptq_shard('x.', seed=0)[0][1]
    list(orig_normalize(iter([('x.qweight', qw)]), state, clone_staged=False))
    assert state['staged']['x.']['qweight'] is qw

    # When known_qzeros_prefixes is None, finalize streams via an iterator (no list()).
    leftover_events = []
    orig_finalize = mwl.finalize_gptq_weights

    def tracking_finalize(state, checkpoint_format='gptq', sym=True):
        for item in orig_finalize(state, checkpoint_format=checkpoint_format, sym=sym):
            leftover_events.append(('yield', item[0]))
            yield item

    monkeypatch.setattr(mwl, 'finalize_gptq_weights', tracking_finalize)
    monkeypatch.setattr(mwl, 'normalize_gptq_weights', orig_normalize)

    m0 = [(n, t) for n, t in _gptq_shard('m0.', seed=1) if not n.endswith('.qzeros')]
    m1 = [(n, t) for n, t in _gptq_shard('m1.', seed=2) if not n.endswith('.qzeros')]
    fake_shards = {'s0': m0 + m1}

    def load_tracking(weights):
        assert isinstance(weights, Iterator)
        for name, _ in weights:
            leftover_events.append(('consume', name))

    loader = mwl.ModelWeightLoader.__new__(mwl.ModelWeightLoader)
    loader._shard_paths = ['s0']
    loader._weight_type = 'safetensors'
    loader._prefix = None
    loader._runai_uri = None
    loader._get_weights_iterator = lambda p: iter(fake_shards[p])
    loader.load_model_weights(
        SimpleNamespace(rename_weight=lambda n: n, load_weights=load_tracking, named_modules=lambda: iter(())),
        normalize_quant=True,
    )
    # Yield and consume strictly interleave (not all yields buffered before first consume).
    assert [tag for tag, _ in leftover_events] == ['yield', 'consume'] * 6


def test_normalizer_known_qzeros_present_late_and_asymmetric():
    """Modules listed in known_qzeros_prefixes wait for all 3; unlisted symmetric
    modules flush early and validate a single late symmetric qzeros."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import (
        finalize_gptq_weights,
        new_gptq_normalize_state,
        normalize_gptq_weights,
    )

    # Present in known_qzeros_prefixes -> waits until qzeros arrives.
    full = _gptq_shard('a.', seed=4)
    state = new_gptq_normalize_state()
    assert list(normalize_gptq_weights(iter(full[:2]), state, known_qzeros_prefixes=frozenset({'a.'}))) == []
    assert 'a.' in state['staged']
    out = dict(normalize_gptq_weights(iter([full[2]]), state, known_qzeros_prefixes=frozenset({'a.'})))
    assert set(out) == {'a.qweight', 'a.scales', 'a.qzeros'}
    assert list(finalize_gptq_weights(state)) == []

    # sym=False waits even when known_qzeros_prefixes is empty, and rejects missing qzeros.
    w = _make_weight(64, 256, seed=5)
    asym_qw, asym_sc, asym_qz = gptq_repack.quantize_gptq(w, sym=False)
    asym_state = new_gptq_normalize_state()
    assert list(normalize_gptq_weights(
        iter([('b.qweight', asym_qw), ('b.scales', asym_sc)]),
        asym_state,
        sym=False,
        known_qzeros_prefixes=frozenset(),
    )) == []
    asym_out = dict(normalize_gptq_weights(
        iter([('b.qzeros', asym_qz)]), asym_state, sym=False, known_qzeros_prefixes=frozenset()))
    assert set(asym_out) == {'b.qweight', 'b.scales', 'b.qzeros'}

    # Unlisted symmetric module flushes at 2 and accepts one late symmetric qzeros.
    for fmt, word in (('gptq', 0x77777777), ('gptq_v2', V2_WORD)):
        s = new_gptq_normalize_state()
        flushed = dict(normalize_gptq_weights(
            iter(full[:2]), s, checkpoint_format=fmt, sym=True, known_qzeros_prefixes=frozenset()))
        assert set(flushed) == {'a.qweight', 'a.scales', 'a.qzeros'}
        late_sym = torch.full((2, 8), word, dtype=torch.int32)
        assert list(normalize_gptq_weights(
            iter([('a.qzeros', late_sym)]), s, checkpoint_format=fmt, sym=True,
            known_qzeros_prefixes=frozenset())) == []
        # A second late qzeros is a duplicate and must raise.
        with pytest.raises(ValueError, match='Duplicate quant key'):
            list(normalize_gptq_weights(
                iter([('a.qzeros', late_sym)]), s, checkpoint_format=fmt, sym=True,
                known_qzeros_prefixes=frozenset()))

    # Late asymmetric qzeros after early symmetric flush is rejected.
    s_bad = new_gptq_normalize_state()
    list(normalize_gptq_weights(iter(full[:2]), s_bad, sym=True, known_qzeros_prefixes=frozenset()))
    with pytest.raises(ValueError, match='Duplicate quant key'):
        list(normalize_gptq_weights(iter([('a.qzeros', asym_qz)]), s_bad, sym=True, known_qzeros_prefixes=frozenset()))


def test_normalizer_duplicate_qzeros_after_full_triple_raises():
    """A duplicate qzeros after all 3 parts were collected raises explicitly."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    full = _gptq_shard('a.', seed=6)
    with pytest.raises(ValueError, match='Duplicate quant key'):
        list(normalize_gptq_weights(iter(full + [full[2]])))


def test_normalizer_suffix_matching_requires_dot_boundary():
    """Non-dot-boundary suffixes like k_scales/input_scales pass through untouched."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import normalize_gptq_weights

    extras = [
        ('layers.0.self_attn.k_scales', torch.ones(4)),
        ('layers.0.self_attn.v_scales', torch.ones(4)),
        ('layers.0.mlp.input_scales', torch.ones(4)),
        ('layers.0.mlp.expert_scales', torch.ones(4)),
        ('layers.0.mlp.aux_qweight', torch.zeros(4, dtype=torch.int32)),
        ('layers.0.mlp.aux_qzeros', torch.zeros(4, dtype=torch.int32)),
        ('layers.0.mlp.aux_g_idx', torch.tensor([3, 1, 0, 2])),
    ]
    out = list(normalize_gptq_weights(iter(extras)))
    assert len(out) == len(extras)
    for (gn, gt), (en, et) in zip(out, extras):
        assert gn == en and gt is et


def test_normalizer_rejects_g_idx_wrong_numel_and_non_divisible_run_len():
    """g_idx validation checks numel == k and exact k == g * run_len."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import (
        new_gptq_normalize_state,
        normalize_gptq_weights,
    )

    # numel=128 != k=256 even though run_len=128 matches k // g = 128.
    short_g_idx = _g_idx(1, 128)
    with pytest.raises(ValueError, match='g_idx length 128 does not match in_features 256'):
        list(normalize_gptq_weights(iter([('m.g_idx', short_g_idx)] + _mismatch_shard())))

    # Same check when g_idx arrives after conversion.
    state = new_gptq_normalize_state()
    list(normalize_gptq_weights(iter(_mismatch_shard()), state=state))
    with pytest.raises(ValueError, match='g_idx length 128 does not match in_features 256'):
        list(normalize_gptq_weights(iter([('m.g_idx', short_g_idx)]), state=state))

    # Floor division 256 // 100 == 2, but 256 != 2 * 100 must still be rejected.
    with pytest.raises(ValueError, match='g_idx run length 100'):
        gptq_repack.validate_g_idx_grouping('m.', g_idx_run=100, g_idx_numel=None, k=256, g=2)


def test_loader_dispatches_ct_and_gptq_exclusively(monkeypatch):
    """normalize_ct runs only CT (even with normalize_quant=True); normalize_quant alone runs only GPTQ."""
    from types import SimpleNamespace

    import lmdeploy.pytorch.weight_loader.model_weight_loader as mwl

    calls = []

    def fake_ct(it, state=None, clone_staged=None):
        calls.append(('ct', clone_staged))
        yield from it

    def fake_gptq(it, state=None, *args, clone_staged=None, **kwargs):
        calls.append(('gptq', clone_staged))
        yield from it

    monkeypatch.setattr(mwl, 'normalize_ct_weights', fake_ct)
    monkeypatch.setattr(mwl, 'normalize_gptq_weights', fake_gptq)

    def run(normalize_ct, normalize_quant):
        calls.clear()
        loader = mwl.ModelWeightLoader.__new__(mwl.ModelWeightLoader)
        loader._shard_paths = ['s0']
        loader._weight_type = 'safetensors'
        loader._prefix = None
        loader._runai_uri = None
        loader._get_weights_iterator = lambda _p: iter([('w', torch.zeros(1))])
        model = SimpleNamespace(
            rename_weight=lambda n: n,
            load_weights=lambda it: list(it),
            named_modules=lambda: iter(()),
        )
        loader.load_model_weights(model, normalize_ct=normalize_ct, normalize_quant=normalize_quant)
        return list(calls)

    assert run(normalize_ct=True, normalize_quant=False) == [('ct', False)]
    assert run(normalize_ct=True, normalize_quant=True) == [('ct', False)]
    assert run(normalize_ct=False, normalize_quant=True) == [('gptq', False)]
    assert run(normalize_ct=False, normalize_quant=False) == []


def test_convert_shard_verify_raises_on_mismatch(monkeypatch):
    """convert_shard(verify=True) explicitly raises when error exceeds 1e-3."""
    qw, sc, qz = gptq_repack.quantize_gptq(_make_weight(64, 128, seed=15), sym=True)
    orig = gptq_repack.gptq_to_awq

    def corrupt(*args, **kwargs):
        aqw, asc, aqz = orig(*args, **kwargs)
        return aqw ^ 1, asc, aqz

    monkeypatch.setattr(gptq_repack, 'gptq_to_awq', corrupt)
    with pytest.raises(ValueError, match='verification failed'):
        gptq_repack.convert_shard({'qweight': qw, 'scales': sc, 'qzeros': qz}, verify=True)


def test_convert_checkpoint_streaming_and_hardening(tmp_path, monkeypatch):
    """Offline converter skips dirs, validates bits/desc_act, rewrites all
    quantization_config dicts with zero_point=True, uses dot-boundary suffixes,
    and streams shards instead of writing the whole model in one save_file."""
    import json

    import safetensors.torch as st

    src = tmp_path / 'src'
    dst = tmp_path / 'dst'
    src.mkdir()
    # Subdirectories (including one named like a shard) must be skipped.
    (src / 'nested_dir').mkdir()
    (src / 'fake.safetensors').mkdir()
    (src / 'nested_dir' / 'ignored.txt').write_text('x')

    m0 = [(n, t) for n, t in _gptq_shard('layers.0.', seed=31) if not n.endswith('.qzeros')]
    m1 = _gptq_shard('layers.1.', seed=32)
    # Use a filename sorting before 'config.json' to ensure config loads first.
    st.save_file(dict(m0 + [('layers.0.k_scales', torch.ones(4))]), str(src / 'a-00001.safetensors'))
    st.save_file(dict(m1), str(src / 'a-00002.safetensors'))
    (src / 'config.json').write_text(json.dumps({
        'quantization_config': {'quant_method': 'gptq', 'bits': 4, 'group_size': 128, 'desc_act': False, 'sym': True},
        'text_config': {
            'quantization_config': {'quant_method': 'gptq', 'bits': 4, 'group_size': 128, 'format': 'gptq'},
        },
        'vision_config': {'quantization_config': {'quant_method': 'fp8'}},
    }))
    (src / 'tokenizer.json').write_text('{}')

    saved_batches = []
    orig_save = st.save_file

    def tracking_save(tensors, filename, *args, **kwargs):
        saved_batches.append(sorted(tensors.keys()))
        return orig_save(tensors, filename, *args, **kwargs)

    monkeypatch.setattr(st, 'save_file', tracking_save)
    num_modules, err = gptq_repack.convert_checkpoint(str(src), str(dst), verify=True)

    assert num_modules == 2 and err == 0.0
    assert len(saved_batches) == 2
    assert not (dst / 'nested_dir').exists()
    assert not (dst / 'fake.safetensors').exists()
    assert (dst / 'tokenizer.json').read_text() == '{}'

    # Both GPTQ quantization_config blocks rewritten with zero_point=True; fp8 untouched.
    out_cfg = json.loads((dst / 'config.json').read_text())
    for qc in (out_cfg['quantization_config'], out_cfg['text_config']['quantization_config']):
        assert qc['quant_method'] == 'awq'
        assert qc['version'] == 'gemm'
        assert qc['zero_point'] is True
        assert 'desc_act' not in qc and 'format' not in qc
    assert out_cfg['vision_config']['quantization_config'] == {'quant_method': 'fp8'}

    # Index references both shards and preserves non-GPTQ k_scales.
    index = json.loads((dst / 'model.safetensors.index.json').read_text())
    assert 'layers.0.k_scales' in index['weight_map']
    assert 'layers.0.qzeros' in index['weight_map']
    assert len(set(index['weight_map'].values())) == 2

    # Reject bits != 4 and desc_act=True (including nested) without leaving output temp files.
    for bad_cfg, match in (
        ({'quantization_config': {'quant_method': 'gptq', 'bits': 8}}, 'bits'),
        ({'text_config': {'quantization_config': {'quant_method': 'gptq', 'bits': 4, 'desc_act': True}}}, 'desc_act'),
    ):
        bad_src = tmp_path / f'bad_{match}'
        bad_dst = tmp_path / f'bad_{match}_out'
        bad_src.mkdir()
        (bad_src / 'config.json').write_text(json.dumps(bad_cfg))
        with pytest.raises(ValueError, match=match):
            gptq_repack.convert_checkpoint(str(bad_src), str(bad_dst))
        assert not bad_dst.exists()
