# Copyright (c) Shanghai AI Laboratory. All rights reserved.

import tempfile

import pytest
import torch

from lmdeploy.pytorch.weight_loader.model_weight_loader import (
    finalize_ct_weights,
    new_ct_normalize_state,
    normalize_ct_weights,
)
from lmdeploy.turbomind import ct_repack
from tests.turbomind.tiny_ct import gen_tiny_ct, load_shard, shard_key


def test_passthrough_without_ct_keys():
    """Checkpoints with canonical names pass through byte for byte."""
    tensors = [
        ('model.layers.0.self_attn.q_proj.qweight', torch.zeros(4, 2, dtype=torch.int32)),
        ('model.layers.0.self_attn.q_proj.scales', torch.ones(1, 32)),
        ('lm_head.weight', torch.randn(8, 4)),
    ]
    out = list(normalize_ct_weights(iter(tensors)))
    assert out == tensors


def test_ct_module_maps_to_canonical_awq_names():
    """One ct module converts and keeps the module prefix."""
    n, k = 64, 256
    packed, scale, zero = ct_repack.quantize_ct(torch.randn(n, k))
    tensors = [
        ('model.layers.3.mlp.gate_proj.weight_scale', scale),
        ('model.layers.3.mlp.gate_proj.weight_packed', packed),
        ('model.layers.3.mlp.gate_proj.weight_zero_point', zero),
        ('model.layers.3.mlp.gate_proj.bias', torch.randn(n)),
    ]
    out = dict(normalize_ct_weights(iter(tensors)))
    assert set(out) == {
        'model.layers.3.mlp.gate_proj.qweight',
        'model.layers.3.mlp.gate_proj.scales',
        'model.layers.3.mlp.gate_proj.qzeros',
        'model.layers.3.mlp.gate_proj.bias',
    }
    expected_qweight, expected_scales, expected_qzeros = ct_repack.ct_to_awq(packed, scale, zero)
    assert torch.equal(out['model.layers.3.mlp.gate_proj.qweight'], expected_qweight)
    assert torch.equal(out['model.layers.3.mlp.gate_proj.scales'], expected_scales)
    assert torch.equal(out['model.layers.3.mlp.gate_proj.qzeros'], expected_qzeros)


def test_ct_shard_tolerates_staging_order_and_missing_zero_point():
    """The staged pair may arrive in any order; symmetric checkpoints may omit
    zero points."""
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    orders = [
        [('x.weight_packed', packed), ('x.weight_scale', scale)],
        [('x.weight_scale', scale), ('x.weight_packed', packed)],
    ]
    for tensors in orders:
        out = dict(normalize_ct_weights(iter(tensors)))
        assert set(out) == {'x.qweight', 'x.scales', 'x.qzeros'}
        assert out['x.qzeros'].dtype == torch.int32


def test_incomplete_ct_shard_raises():
    """A missing scale leaves the staging incomplete and must raise."""
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    with pytest.raises(ValueError, match='Incomplete compressed-tensors'):
        list(normalize_ct_weights(iter([('x.weight_packed', packed)])))
    with pytest.raises(ValueError, match='Incomplete compressed-tensors'):
        list(normalize_ct_weights(iter([('x.weight_scale', scale)])))


def test_shared_state_carries_module_across_streams():
    """A module split across shard files (or buckets) still converts exactly.

    Each stream is normalized with the same state, as the shard loop and the per-bucket update path do; the pair
    completing in the second stream must produce the identical conversion a single stream would.
    """
    n, k = 64, 256
    packed, scale, zero = ct_repack.quantize_ct(torch.randn(n, k))
    state = new_ct_normalize_state()

    shard_a = list(normalize_ct_weights(iter([
        ('model.layers.0.self_attn.q_proj.weight_packed', packed),
        ('lm_head.weight', torch.randn(8, 4)),
    ]), state))
    # The lone packed tensor stays staged; passthrough keys flow immediately.
    assert [name for name, _ in shard_a] == ['lm_head.weight']

    shard_b = dict(normalize_ct_weights(iter([
        ('model.layers.0.self_attn.q_proj.weight_scale', scale),
        ('model.layers.0.self_attn.q_proj.weight_zero_point', zero),
    ]), state))
    assert set(shard_b) == {
        'model.layers.0.self_attn.q_proj.qweight',
        'model.layers.0.self_attn.q_proj.scales',
        'model.layers.0.self_attn.q_proj.qzeros',
    }
    expected_qweight, expected_scales, expected_qzeros = ct_repack.ct_to_awq(packed, scale, zero)
    assert torch.equal(shard_b['model.layers.0.self_attn.q_proj.qweight'], expected_qweight)
    assert torch.equal(shard_b['model.layers.0.self_attn.q_proj.scales'], expected_scales)
    assert torch.equal(shard_b['model.layers.0.self_attn.q_proj.qzeros'], expected_qzeros)

    # Consumed entirely: finalize is silent.
    finalize_ct_weights(state)


def test_finalize_rejects_leftover_staged_module():
    """Finalize raises when a stream sequence ends with an incomplete
    module."""
    packed, _, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    state = new_ct_normalize_state()
    list(normalize_ct_weights(iter([('x.weight_packed', packed)]), state))
    with pytest.raises(ValueError, match='Incomplete compressed-tensors'):
        finalize_ct_weights(state)


def test_shared_state_stays_authoritative_on_duplicate_across_streams():
    """A second conversion of the same module across streams is rejected."""
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    state = new_ct_normalize_state()
    list(normalize_ct_weights(iter([
        ('x.weight_packed', packed), ('x.weight_scale', scale),
    ]), state))
    with pytest.raises(ValueError, match='Duplicate compressed-tensors'):
        list(normalize_ct_weights(iter([('x.weight_packed', packed)]), state))


def test_gen_tiny_ct_shards_normalize_bit_exact():
    """Every shard of the real generator converts exactly like
    convert_shard."""
    with tempfile.TemporaryDirectory() as tmp:
        gen_tiny_ct(tmp, preset='llama3_8b', num_layers=1, only=('qkv', 'o'))
        for key in (shard_key(0, name) for name in ('qkv', 'o')):
            shard = load_shard(tmp, key)
            tensors = [(f'{key}.{suffix}', shard[suffix])
                       for suffix in ('weight_packed', 'weight_scale', 'weight_zero_point', 'bias')
                       if suffix in shard]
            out = dict(normalize_ct_weights(iter(tensors)))
            converted, _ = ct_repack.convert_shard(shard)
            assert set(out) == {f'{key}.{name}' for name in converted}
            for name, tensor in converted.items():
                assert torch.equal(out[f'{key}.{name}'], tensor)


def test_weight_shape_metadata_is_consumed():
    """weight_shape validates against the packed tensor and never forwards.

    AWQ modules have no weight_shape parameter; forwarding the metadata would fail the load with a KeyError on real
    exports.
    """
    n, k = 64, 256
    packed, scale, zero = ct_repack.quantize_ct(torch.randn(n, k))
    tensors = [
        ('x.weight_shape', torch.tensor([k, n], dtype=torch.int64)),
        ('x.weight_packed', packed),
        ('x.weight_scale', scale),
        ('x.weight_zero_point', zero),
    ]
    out = dict(normalize_ct_weights(iter(tensors)))
    assert set(out) == {'x.qweight', 'x.scales', 'x.qzeros'}


def test_weight_shape_mismatch_raises():
    """A weight_shape that matches neither orientation means corruption."""
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    tensors = [
        ('x.weight_shape', torch.tensor([11, 22], dtype=torch.int64)),
        ('x.weight_packed', packed),
        ('x.weight_scale', scale),
    ]
    with pytest.raises(ValueError, match='weight_shape'):
        list(normalize_ct_weights(iter(tensors)))


def test_weight_shape_after_conversion_is_dropped():
    """Consistent metadata trailing its converted module carries nothing
    new."""
    n, k = 64, 256
    packed, scale, zero = ct_repack.quantize_ct(torch.randn(n, k))
    tensors = [
        ('x.weight_packed', packed),
        ('x.weight_scale', scale),
        ('x.weight_zero_point', zero),
        ('x.weight_shape', torch.tensor([k, n], dtype=torch.int64)),
    ]
    out = dict(normalize_ct_weights(iter(tensors)))
    assert set(out) == {'x.qweight', 'x.scales', 'x.qzeros'}


@pytest.mark.parametrize('shape_first', [True, False])
def test_weight_shape_mismatch_rejected_in_any_order(shape_first):
    """The same malformed metadata is rejected regardless of key order.

    Sorted checkpoint keys deliver ``weight_shape`` after the packed pair
    has already converted; the trailing record must still be validated.
    """
    packed, scale, zero = ct_repack.quantize_ct(torch.randn(8, 128))
    bad_shape = ('x.weight_shape', torch.tensor([128, 16], dtype=torch.int64))
    pair = [('x.weight_packed', packed), ('x.weight_scale', scale), ('x.weight_zero_point', zero)]
    tensors = [bad_shape, *pair] if shape_first else [*pair, bad_shape]
    with pytest.raises(ValueError, match='weight_shape'):
        list(normalize_ct_weights(iter(tensors)))


def test_shared_state_clones_staged_tensors():
    """Staged tensors own their storage across calls.

    Hot-update buckets may deliver views into a reused IPC flat buffer; staging a view would let the next bucket
    overwrite the staged bytes.
    """
    packed, _, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    buffer = packed.clone()
    state = new_ct_normalize_state()
    list(normalize_ct_weights(iter([('x.weight_packed', buffer)]), state))
    staged = state['staged']['x.']['weight_packed']
    buffer.fill_(12345)
    assert not torch.equal(staged, buffer)


def test_ct_suffix_matching_requires_dot_boundary():
    """Keys ending with CT suffixes without a dot boundary pass through."""
    passthrough = [
        ('model.layers.0.kv_weight_scale', torch.ones(4)),
        ('model.layers.0.aux_weight_packed', torch.zeros(4, dtype=torch.int32)),
        ('model.layers.0.aux_weight_zero_point', torch.ones(4, dtype=torch.int8)),
        ('model.layers.0.aux_weight_shape', torch.tensor([1, 2])),
    ]
    out = list(normalize_ct_weights(iter(passthrough)))
    assert len(out) == len(passthrough)
    for (got_name, got_t), (exp_name, exp_t) in zip(out, passthrough):
        assert got_name == exp_name and got_t is exp_t

    # Bare suffix names (no leading dot) still match.
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    bare = dict(normalize_ct_weights(iter([('weight_packed', packed), ('weight_scale', scale)])))
    assert set(bare) == {'qweight', 'scales', 'qzeros'}


def test_ct_late_packed_int32_zero_point():
    """A trailing packed int32 weight_zero_point is accepted iff all 0x88888888."""
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    sym_packed = torch.full((4, 1), ct_repack.AWQ_SYMMETRIC_QZEROS_WORD, dtype=torch.int32)
    out = dict(normalize_ct_weights(iter([
        ('x.weight_packed', packed),
        ('x.weight_scale', scale),
        ('x.weight_zero_point', sym_packed),
    ])))
    assert set(out) == {'x.qweight', 'x.scales', 'x.qzeros'}

    bad_packed = torch.full((4, 1), 8, dtype=torch.int32)
    with pytest.raises(ValueError, match='Duplicate compressed-tensors'):
        list(normalize_ct_weights(iter([
            ('x.weight_packed', packed),
            ('x.weight_scale', scale),
            ('x.weight_zero_point', bad_packed),
        ])))


def test_shared_state_clone_staged_false_avoids_copy():
    """Disk shard loading opts out of cloning staged tensors via clone_staged=False."""
    packed, _, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    state = new_ct_normalize_state()
    list(normalize_ct_weights(iter([('x.weight_packed', packed)]), state, clone_staged=False))
    assert state['staged']['x.']['weight_packed'] is packed


def test_ct_asymmetric_g32_waits_for_zero_point_across_shards():
    """Asymmetric CT g=32 stages until weight_zero_point arrives and rejects duplicates."""
    from lmdeploy.pytorch.weight_loader.model_weight_loader import finalize_ct_weights

    torch.manual_seed(9)
    n, k = 32, 128
    g = k // 32
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(n, k), group=32)
    zp_raw = torch.randint(0, 16, (n, g), dtype=torch.int32)
    zp_packed = torch.zeros(n // 8, g, dtype=torch.int32)
    for j in range(8):
        zp_packed |= zp_raw.view(n // 8, 8, g)[:, j, :] << (4 * j)

    state = new_ct_normalize_state()
    out1 = list(normalize_ct_weights(iter([
        ('x.weight_packed', packed),
        ('x.weight_scale', scale.to(torch.bfloat16)),
    ]), state, symmetric=False))
    assert out1 == []
    with pytest.raises(ValueError, match='Incomplete'):
        finalize_ct_weights(state)

    out2 = dict(normalize_ct_weights(iter([('x.weight_zero_point', zp_packed)]), state, symmetric=False))
    finalize_ct_weights(state)
    ref_qw, ref_sc, ref_qz = ct_repack.ct_to_awq(packed, scale.to(torch.bfloat16), zp_packed, symmetric=False)
    assert torch.equal(out2['x.qweight'], ref_qw)
    assert torch.equal(out2['x.scales'], ref_sc)
    assert torch.equal(out2['x.qzeros'], ref_qz)

    # Even an all-8 trailing zero point is a duplicate for asymmetric checkpoints.
    sym_packed = torch.full((n // 8, g), ct_repack.AWQ_SYMMETRIC_QZEROS_WORD, dtype=torch.int32)
    with pytest.raises(ValueError, match='Duplicate compressed-tensors'):
        list(normalize_ct_weights(iter([('x.weight_zero_point', sym_packed)]), state, symmetric=False))


def test_ct_repack_device_roundtrip_and_preserves_orig_device(monkeypatch):
    """When state['repack_device'] is set, convert_shard runs on that device and returns to orig."""
    from lmdeploy.pytorch.weight_loader import model_weight_loader as mwl

    torch.manual_seed(11)
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(16, 128), group=32)
    scale_bf16 = scale.to(torch.bfloat16)

    assert mwl._resolve_cuda_repack_device(None) is None
    assert mwl._resolve_cuda_repack_device('cpu') is None

    seen_devices = []
    orig_convert = ct_repack.convert_shard

    def spy_convert(shard, **kwargs):
        seen_devices.append({k: v.device for k, v in shard.items()})
        return orig_convert(shard, **kwargs)

    monkeypatch.setattr(ct_repack, 'convert_shard', spy_convert)
    if torch.cuda.is_available():
        dev = mwl._resolve_cuda_repack_device('cuda')
        assert dev is not None and dev.type == 'cuda' and dev.index is not None
        state = new_ct_normalize_state()
        state['repack_device'] = dev
        out = dict(normalize_ct_weights(iter([('x.weight_packed', packed), ('x.weight_scale', scale_bf16)]), state))
        assert seen_devices == [{'weight_packed': dev, 'weight_scale': dev}]
        assert all(t.device.type == 'cpu' for t in out.values())
        ref_qw, ref_sc, ref_qz = ct_repack.ct_to_awq(packed, scale_bf16)
        assert torch.equal(out['x.qweight'], ref_qw)
        assert torch.equal(out['x.scales'], ref_sc)
        assert torch.equal(out['x.qzeros'], ref_qz)

        # OOM during CUDA repack falls back cleanly to CPU and disables further CUDA staging.
        def oom_on_cuda(shard, **kwargs):
            if shard['weight_packed'].device.type == 'cuda':
                raise torch.cuda.OutOfMemoryError('simulated')
            return orig_convert(shard, **kwargs)

        monkeypatch.setattr(ct_repack, 'convert_shard', oom_on_cuda)
        state_oom = new_ct_normalize_state()
        state_oom['repack_device'] = dev
        out_oom = dict(
            normalize_ct_weights(iter([('y.weight_packed', packed), ('y.weight_scale', scale_bf16)]), state_oom))
        assert state_oom['repack_device'] is None
        assert torch.equal(out_oom['y.qweight'], ref_qw)


def test_loader_skips_unused_shards_and_keys_before_ct_normalize(monkeypatch):
    """Unused target shards/keys are dropped before normalize_ct_weights (e.g. bundled MTP draft)."""
    from lmdeploy.pytorch.weight_loader import model_weight_loader as mwl

    torch.manual_seed(12)
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(16, 128), group=32)
    mtp_w = torch.randn(4, 4)

    opened_shards = []
    shards = {
        '/fake/s0.safetensors': [
            ('model.layers.0.mlp.weight_packed', packed),
            ('model.layers.0.mlp.weight_scale', scale),
        ],
        '/fake/s1.safetensors': [
            ('model.layers.1.mlp.weight_packed', packed),
            ('model.layers.1.mlp.weight_scale', scale),
            ('mtp.layers.0.mlp.weight_packed', packed),
            ('mtp.layers.0.mlp.weight_scale', scale),
            ('mtp.layers.0.norm.weight', mtp_w),
        ],
    }

    converted_count = {'n': 0}
    orig_convert = ct_repack.convert_shard

    def spy_convert(shard, **kwargs):
        converted_count['n'] += 1
        return orig_convert(shard, **kwargs)

    monkeypatch.setattr(ct_repack, 'convert_shard', spy_convert)
    loaded = {}

    class _DraftModel:
        def named_modules(self):
            return []

        def is_unused_checkpoint_weight(self, name):
            return not name.startswith('mtp.')

        def rename_weight(self, name):
            return name

        def load_weights(self, it):
            for k, v in it:
                loaded[k] = v

        def eval(self):
            pass

    loader = mwl.ModelWeightLoader.__new__(mwl.ModelWeightLoader)
    loader.model_path = '/fake'
    loader._runai_uri = None
    loader._prefix = None
    loader._weight_type = 'safetensors'
    loader._weight_map = {k: p.rsplit('/', 1)[-1] for p, items in shards.items() for k, _ in items}
    loader._shard_paths = tuple(shards.keys())
    loader._get_weights_iterator = lambda p: (opened_shards.append(p) or iter(shards[p]))

    loader.load_model_weights(_DraftModel(), device=None, normalize_ct=True, normalize_quant=True)
    # Only shard 1 contains mtp.* keys; shard 0 is never even opened.
    assert opened_shards == ['/fake/s1.safetensors']
    # Only the single mtp.* CT linear was converted; both model.layers.* were skipped.
    assert converted_count['n'] == 1
    assert set(loaded) == {
        'mtp.layers.0.mlp.qweight',
        'mtp.layers.0.mlp.scales',
        'mtp.layers.0.mlp.qzeros',
        'mtp.layers.0.norm.weight',
    }


def test_get_weight_type_prefers_index_over_single_file(tmp_path):
    """Valid index files win over single-file defaults; stale indexes fall back."""
    import json

    from lmdeploy.pytorch.weight_loader import model_weight_loader as mwl

    (tmp_path / 'model.safetensors').write_bytes(b'')
    assert mwl._get_weight_type(str(tmp_path)) == ('safetensors', False)

    # Stale index pointing at a missing shard falls back to the single file.
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'missing.safetensors'}}))
    assert mwl._get_weight_type(str(tmp_path)) == ('safetensors', False)

    # Valid index listing existing shards wins over model.safetensors.
    (tmp_path / 'model_mtp.safetensors').write_bytes(b'')
    (tmp_path / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {'a': 'model.safetensors', 'b': 'model_mtp.safetensors'}}))
    assert mwl._get_weight_type(str(tmp_path)) == ('safetensors', True)

    pt_dir = tmp_path / 'pt'
    pt_dir.mkdir()
    (pt_dir / 'pytorch_model.bin').write_bytes(b'')
    assert mwl._get_weight_type(str(pt_dir)) == ('pytorch', False)
    (pt_dir / 'pytorch_model.bin.index.json').write_text(json.dumps({'weight_map': {'a': 'pytorch_model.bin'}}))
    assert mwl._get_weight_type(str(pt_dir)) == ('pytorch', True)


def test_loader_skips_undeclared_ct_scalar_kv_scales_and_keeps_declared(caplog):
    """Undeclared scalar k_scale/v_scale in CT checkpoints are skipped with one warning."""
    import logging

    from lmdeploy.pytorch.weight_loader import model_weight_loader as mwl

    items = [
        ('layers.0.self_attn.k_scale', torch.tensor([0.02], dtype=torch.bfloat16)),
        ('layers.0.self_attn.v_scale', torch.tensor([0.03], dtype=torch.bfloat16)),
        ('layers.0.self_attn.declared.k_scale', torch.tensor([0.04], dtype=torch.bfloat16)),
        ('layers.0.self_attn.buf.v_scale', torch.tensor([0.05], dtype=torch.bfloat16)),
        ('layers.0.self_attn.non_scalar.k_scale', torch.ones(2)),
        ('layers.0.norm.weight', torch.ones(4)),
    ]
    loaded = {}

    class _Model(torch.nn.Module):
        def named_parameters(self, prefix='', recurse=True, remove_duplicate=True):
            return iter([('layers.0.self_attn.declared.k_scale', torch.nn.Parameter(torch.ones(1)))])

        def named_buffers(self, prefix='', recurse=True, remove_duplicate=True):
            return iter([('layers.0.self_attn.buf.v_scale', torch.ones(1))])

        def load_weights(self, it):
            for k, v in it:
                loaded[k] = v

    loader = mwl.ModelWeightLoader.__new__(mwl.ModelWeightLoader)
    loader.model_path = '/fake'
    loader._runai_uri = None
    loader._prefix = None
    loader._weight_type = 'safetensors'
    loader._weight_map = None
    loader._shard_paths = ('/fake/s0.safetensors', )
    loader._get_weights_iterator = lambda _p: iter(items)

    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        loader.load_model_weights(_Model(), device=None, normalize_ct=True, normalize_quant=True)
    assert set(loaded) == {
        'layers.0.self_attn.declared.k_scale',
        'layers.0.self_attn.buf.v_scale',
        'layers.0.self_attn.non_scalar.k_scale',
        'layers.0.norm.weight',
    }
    assert any('Ignored 2 compressed-tensors scalar KV-cache scale' in rec.message for rec in caplog.records)


