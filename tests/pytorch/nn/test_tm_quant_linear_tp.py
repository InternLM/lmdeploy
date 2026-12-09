# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""TP regression for the merged TM-quant projections.

Each fused section must be partitioned exactly once: the merged classes
distribute per-section sizes themselves, so the base allocation must not
divide the (already local) sum again. Runs on CPU with a mocked rank
context and a stubbed native backend.
"""
from types import SimpleNamespace

import torch

import lmdeploy.pytorch.nn.linear.base as linear_base
import lmdeploy.pytorch.nn.linear.tm_quant as tm_quant_module
import lmdeploy.pytorch.nn.linear.utils as linear_utils
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.nn.linear.tm_quant import (
    MergedTmQuantLinear,
    QKVTmQuantLinear,
    TmQuantLinear,
)


class _StubImpl:

    def __init__(self, spec):
        self.spec = spec

    def update_weights(self, *args, **kwargs):
        pass

    def _release(self):
        pass


class _FakeBackend:

    def build_op(self, spec, enable_deterministic=False):
        return _StubImpl(spec)


class _FakeDistManager:

    def current_config(self):
        return SimpleNamespace(get_tp_by_layer=lambda layer_type: (TP_ENV['tp'], TPMode.DEFAULT))

    def current_context(self):
        return SimpleNamespace(dist_config=SimpleNamespace(mlp_tp=TP_ENV['tp'], attn_tp=TP_ENV['tp']))


class _FakeGroup:
    gpu_group = None
    gpu_gather_group = None


TP_ENV = {'tp': 1, 'rank': 0}


def _patch_rank_ctx(monkeypatch, tp: int, rank: int):
    TP_ENV['tp'] = tp
    TP_ENV['rank'] = rank

    def fake_tp_world_rank(layer_type=None):
        return tp, rank

    def fake_dist_group(layer_type='attn'):
        return _FakeGroup()

    for mod in (linear_base, linear_utils):
        monkeypatch.setattr(mod, 'get_tp_world_rank', fake_tp_world_rank)
    monkeypatch.setattr(linear_base, 'get_dist_manager', _FakeDistManager)
    monkeypatch.setattr(linear_base, 'get_dist_group', fake_dist_group)

    def fake_build_impl(self, device):
        return _StubImpl(SimpleNamespace(in_features=self.in_features, out_features=self.out_features))

    monkeypatch.setattr(tm_quant_module.TmQuantLinear, '_build_impl', fake_build_impl)


def _load_shard(module, bits, scale, shard_id):
    """Load one checkpoint projection through the module's loaders."""
    module.weight_loader(module.weight_packed, bits, shard_id)
    module.weight_loader(module.weight_scale, scale, shard_id)



def test_plain_colwise_tp_uses_allocation_boundary(monkeypatch):
    _patch_rank_ctx(monkeypatch, tp=2, rank=0)
    module = TmQuantLinear(256, 264, lane='nvfp4', bias=False,
                           device=torch.device('cpu'), colwise=True, is_tp=True)
    packed = torch.arange(264, dtype=torch.uint8).reshape(264, 1).expand(264, 128)
    scales = torch.arange(264, dtype=torch.float32).reshape(264, 1).expand(264, 16)
    scales = scales.to(torch.float8_e4m3fn)

    module.weight_loader(module.weight_packed, packed)
    module.weight_loader(module.weight_scale, scales)

    assert module.weight_packed.shape[0] == 136
    assert torch.equal(module.weight_packed, packed[:136])
    assert torch.equal(module.weight_scale, scales[:136])

class TestMergedTpPartitionedOnce:

    def test_gate_up_tp2_rank0(self, monkeypatch):
        """Two 256-output checkpoint projections at TP=2 rank 0: local sections
        [128, 128]; the fused allocation must keep 256 rows and loading both
        shards through param.data.split must succeed."""
        _patch_rank_ctx(monkeypatch, tp=2, rank=0)
        module = MergedTmQuantLinear(256, [256, 256], lane='nvfp4', bias=False, device=torch.device('cpu'))
        assert module.all_out_features == [128, 128]
        assert module.out_features == 256
        assert module.weight_packed.shape == (256, 128)

        bits0, scale0, _ = _quantize(torch.randn(256, 256) * 0.05)
        bits1, scale1, _ = _quantize(torch.randn(256, 256) * 0.05)
        _load_shard(module, bits0, scale0, 0)
        _load_shard(module, bits1, scale1, 1)
        assert module.weight_packed.shape == (256, 128)

    def test_qkv_tp2_rank0(self, monkeypatch):
        """QKV fused at TP=2 rank 0: head widths are already local; loading
        separate checkpoint q/k/v projections must succeed."""
        _patch_rank_ctx(monkeypatch, tp=2, rank=0)
        module = QKVTmQuantLinear(256, 4, 2, 32, 32, lane='nvfp4', bias=False, device=torch.device('cpu'))
        sections = module.get_qkv_out_feautures()
        assert sections == (64, 32, 32)
        assert list(module.all_out_features) == [64, 32, 32]
        assert module.out_features == 128
        assert module.weight_packed.shape == (128, 128)

        for shard_id, n in zip(('q', 'k', 'v'), (128, 64, 64)):
            bits, scale, _ = _quantize(torch.randn(n, 256) * 0.05)
            _load_shard(module, bits, scale, shard_id)
        assert module.weight_packed.shape == (128, 128)


class TestBlockedCtFp8MergedTp1:
    """Blocked FP8 scales section by ceil(N_i/128), not by total N: the merged
    loader splits scale rows per projection, so even TP=1 loading fails if
    allocation and packing count blocks over the fused sum."""

    def _make_scale(self, rows, base):
        return (torch.arange(rows * 4, dtype=torch.bfloat16).reshape(rows, 4) + base)

    def test_gate_up_blocked_tp1(self, monkeypatch):
        """Two projections, the first ending inside a block: scale rows
        [ceil(200/128), ceil(128/128)] = [2, 1], loaded independently."""
        _patch_rank_ctx(monkeypatch, tp=1, rank=0)
        module = MergedTmQuantLinear(512, [200, 128], lane='ct_fp8', bias=False, fp8_blocked=True,
                                     device=torch.device('cpu'), is_tp=False)
        assert module.weight_scale.shape == (3, 4)
        for shard_id, (n, rows, base) in zip((0, 1), ((200, 2, 1), (128, 1, 100))):
            module.weight_loader(module.weight, torch.randn(n, 512).to(torch.float8_e4m3fn), shard_id)
            module.weight_loader(module.weight_scale, self._make_scale(rows, base), shard_id)
        assert module.weight_scale[:, 0].tolist() == [1.0, 5.0, 100.0]
        _, scales, _, _ = module._lane_shards()
        assert [tuple(s.shape) for s in scales] == [(2, 4), (1, 4)]

    def test_qkv_blocked_tp1(self, monkeypatch):
        """Fused QKV at TP=1: q/k/v scale sections [2, 1, 1] load each through
        the merged loader without the split-by-channel mismatch."""
        _patch_rank_ctx(monkeypatch, tp=1, rank=0)
        module = QKVTmQuantLinear(512, 4, 2, 64, 64, lane='ct_fp8', bias=False, fp8_blocked=True,
                                  device=torch.device('cpu'), is_tp=False)
        assert list(module.all_out_features) == [256, 128, 128]
        assert module.weight_scale.shape == (4, 4)
        for shard_id, (n, rows, base) in zip(('q', 'k', 'v'), ((256, 2, 1), (128, 1, 100), (128, 1, 200))):
            module.weight_loader(module.weight, torch.randn(n, 512).to(torch.float8_e4m3fn), shard_id)
            module.weight_loader(module.weight_scale, self._make_scale(rows, base), shard_id)
        assert module.weight_scale[:, 0].tolist() == [1.0, 5.0, 100.0, 200.0]
        _, scales, _, _ = module._lane_shards()
        assert [tuple(s.shape) for s in scales] == [(2, 4), (1, 4), (1, 4)]

    def test_fused_checkpoint_scale_splitters_use_scale_rows(self, monkeypatch):
        _patch_rank_ctx(monkeypatch, tp=1, rank=0)
        merged = MergedTmQuantLinear(512, [200, 128], lane='ct_fp8', bias=False,
                                     fp8_blocked=True, device=torch.device('cpu'), is_tp=False)
        merged_scales = torch.empty(3, 4)
        assert [part.shape[0] for part in merged.weight_scale.weight_spliter(merged_scales)] == [2, 1]

        qkv = QKVTmQuantLinear(512, 4, 2, 64, 64, lane='ct_fp8', bias=False,
                               fp8_blocked=True, device=torch.device('cpu'), is_tp=False)
        qkv_scales = torch.empty(4, 4)
        assert [part.shape[0] for part in qkv.weight_scale.weight_spliter(qkv_scales)] == [2, 1, 1]


def _quantize(w_dense: torch.Tensor):
    """Minimal NVFP4 checkpoint bundle: codes packed two-per-byte, e4m3
    block scales, per-tensor global scale."""
    n, k = w_dense.shape
    groups = w_dense.view(n, k // 16, 16)
    amax_w = w_dense.abs().amax().clamp_min(1e-8)
    scale = (groups.abs().amax(dim=-1, keepdim=True) * (448.0 / amax_w)).clamp_max(448.0)
    scale = scale.to(torch.float8_e4m3fn).float()
    scaled = groups * ((2688.0 / amax_w) / scale)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    mag = torch.argmin((scaled.unsqueeze(-1) - grid).abs(), dim=-1)
    sign = (scaled < 0).to(torch.uint8)
    codes = ((mag.to(torch.uint8) & 0x7) | (sign << 3)).view(n, k)
    bits = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return bits, scale.view(n, k // 16).to(torch.float8_e4m3fn), (2688.0 / amax_w).float()


def test_uneven_fused_sections_keep_source_and_target_boundaries(monkeypatch):
    """Each original projection is partitioned before local fused placement."""
    sources = [torch.full((264, 128), value, dtype=torch.uint8) for value in (1, 2)]

    for rank, local_rows in ((0, 136), (1, 128)):
        _patch_rank_ctx(monkeypatch, tp=2, rank=rank)
        module = MergedTmQuantLinear(256, [264, 264], lane='nvfp4', bias=False,
                                     device=torch.device('cpu'))
        fused = torch.cat(sources)
        shards = module.weight_packed.weight_spliter(fused)
        for shard_id, shard in enumerate(shards):
            module.weight_loader(module.weight_packed, shard, shard_id)

        assert module.all_out_features == [local_rows, local_rows]
        assert torch.equal(module.weight_packed,
                           torch.cat([source[:136] if rank == 0 else source[136:] for source in sources]))


def test_qkv_fused_checkpoint_splitters_cover_all_parameter_kinds(monkeypatch):
    _patch_rank_ctx(monkeypatch, tp=1, rank=0)
    module = QKVTmQuantLinear(256, 4, 2, 32, 32, lane='nvfp4', bias=True,
                              device=torch.device('cpu'))
    sections = (128, 64, 64)

    for param, trailing in ((module.weight_packed, (128, )),
                            (module.weight_scale, (16, )),
                            (module.bias, ())):
        fused = torch.arange(sum(sections)).reshape((-1, ) + (1, ) * len(trailing))
        fused = fused.expand((sum(sections), ) + trailing).to(param.dtype)
        assert tuple(part.shape[0] for part in param.weight_spliter(fused)) == sections

    global_scale = torch.tensor([3.0])
    split_scales = module.weight_global_scale.weight_spliter(global_scale)
    assert len(split_scales) == 3
    assert all(torch.equal(scale, global_scale) for scale in split_scales)

    module.sleep_release(level=2)
    assert module.bias.device.type == 'cpu'
    assert all(param.device.type == 'meta'
               for name, param in module.named_parameters(recurse=False)
               if name != 'bias')
