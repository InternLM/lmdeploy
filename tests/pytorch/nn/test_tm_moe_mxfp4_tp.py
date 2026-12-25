# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""MoE-TP regressions for the TurboMind grouped MXFP4 route.

The down projection is row-parallel over moe-TP, so its bias must reach
the group's single outer reduce exactly once. These tests drive the real
weight loader on mocked per-rank contexts: the moe-TP lead rank owns the
down bias, non-lead ranks keep zero storage and must not expect the bias
key in their completeness ledger.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy import turbomind
from lmdeploy.pytorch.distributed import get_dist_manager
from tests.pytorch.tm_4bit_utils import skip_on_hopper

cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
tm_required = pytest.mark.skipif(
    not (torch.cuda.is_available() and turbomind.is_available()),
    reason='requires CUDA and TurboMind native modules')

NUM_EXPERTS = 8
TOP_K = 1
HIDDEN = 256
FFN = 256
GROUP = 32


def _silu_mul(inter: torch.Tensor):
    """The python-side activation override that keeps the impl on the split
    (bias-capable) lane."""
    return F.silu(inter[..., :FFN // 2]) * inter[..., FFN // 2:]


def _moe_tp_dist_context(moe_tp: int, moe_rank: int, ep: int = 1, ep_rank: int = 0):
    """Single-process fake rank context (mirrors the kernel suite's helper)."""
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup

    return DistContext(rank=ep_rank if ep > 1 else moe_rank,
                       dp_rank=0,
                       ep_rank=ep_rank,
                       dist_config=DistConfig(tp=moe_tp, ep=ep),
                       moe_tp_group=DistGroup(rank=moe_rank))


def _build_layer(device, moe_tp: int, moe_rank: int, ep: int = 1, ep_rank: int = 0):
    from lmdeploy.pytorch.nn.moe.tm_mxfp4 import FusedMoETmMXFP4

    rank_ctx = _moe_tp_dist_context(moe_tp, moe_rank, ep, ep_rank)
    with get_dist_manager().context(rank_ctx):
        layer = FusedMoETmMXFP4(
            hidden_dim=HIDDEN,
            ffn_dim=FFN,
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            bias=True,
            renormalize=True,
            dtype=torch.bfloat16,
            device=device,
            all_reduce=False,
            group_size=GROUP,
            layer_idx=moe_rank + ep_rank,
            act_func=_silu_mul,
        )
    return layer, rank_ctx


class _WeightsHolder(nn.Module):
    """Loader-only stand-in exposing just the two ``TmMoeMXFP4Weights``
    projections, without the native backend module around them."""

    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up = gate_up
        self.down = down


def _build_weights(moe_tp: int, moe_rank: int, ep: int = 1, ep_rank: int = 0):
    """Build the rank-local weight holders directly, mirroring the shapes
    ``FusedMoETmMXFP4`` gives its projections, so loader/ledger ownership tests
    run without any TurboMind native module."""
    from lmdeploy.pytorch.nn.moe.tm_mxfp4 import TmMoeMXFP4Weights

    rank_ctx = _moe_tp_dist_context(moe_tp, moe_rank, ep, ep_rank)
    local_ffn = FFN // moe_tp
    with get_dist_manager().context(rank_ctx):
        gate_up = TmMoeMXFP4Weights(NUM_EXPERTS, HIDDEN, 2 * local_ffn, True, 'gate_up', torch.bfloat16,
                                    torch.device('cpu'))
        down = TmMoeMXFP4Weights(NUM_EXPERTS, local_ffn, HIDDEN, True, 'down', torch.bfloat16, torch.device('cpu'))
    return _WeightsHolder(gate_up, down), rank_ctx


def _feed_experts(module, rank_ctx, down_bias: torch.Tensor, gate_up_bias: torch.Tensor | None = None,
                  update: bool = True):
    """Feed zero experts plus the given down bias through the real
    weight_loader path, mirroring the gpt-oss loader: full checkpoint-width
    projections, per-expert, gate rows first and up rows second.

    Zero block bytes quantize to exact zeros, so the local matmul outputs vanish and only the bias reaches the rank
    output.
    """

    gate_up_blocks = torch.zeros(NUM_EXPERTS, 2 * FFN, HIDDEN // 2, dtype=torch.uint8)
    gate_up_scales = torch.zeros(NUM_EXPERTS, 2 * FFN, HIDDEN // 32, dtype=torch.uint8)
    if gate_up_bias is None:
        gate_up_bias = torch.zeros(NUM_EXPERTS, 2 * FFN)
    down_blocks = torch.zeros(NUM_EXPERTS, HIDDEN, FFN // 2, dtype=torch.uint8)
    down_scales = torch.zeros(NUM_EXPERTS, HIDDEN, FFN // 32, dtype=torch.uint8)

    sources = (
        (module.gate_up.blocks, gate_up_blocks, 'gate_up'),
        (module.gate_up.scales, gate_up_scales, 'gate_up'),
        (module.gate_up.bias, gate_up_bias, 'gate_up'),
        (module.down.blocks, down_blocks, 'down'),
        (module.down.scales, down_scales, 'down'),
        (module.down.bias, down_bias, 'down'),
    )
    with get_dist_manager().context(rank_ctx):
        for expert in range(NUM_EXPERTS):
            for param, stacked, weight_type in sources:
                if weight_type == 'gate_up':
                    for shard_id, rows in (('gate', slice(0, FFN)), ('up', slice(FFN, 2 * FFN))):
                        param.weight_loader(param, stacked[expert][rows].contiguous(), expert_id=expert,
                                            shard_id=shard_id)
                else:
                    param.weight_loader(param, stacked[expert].contiguous(), expert_id=expert, shard_id='down')
        if update:
            module.update_weights()


def _release(layer):
    layer.sleep_release()
    torch.cuda.empty_cache()


@skip_on_hopper
@torch.inference_mode()
@tm_required
def test_moe_tp2_down_bias_counts_once():
    """MoE-TP=2, zero weights, unit down bias: summing the per-rank outputs
    must reproduce the routing weight times the bias exactly once.

    A copy of the bias on every rank doubles the sum.
    """
    device = torch.device('cuda')

    layers = []
    try:
        for rank in (0, 1):
            layer, rank_ctx = _build_layer(device, moe_tp=2, moe_rank=rank)
            _feed_experts(layer, rank_ctx, down_bias=torch.ones(NUM_EXPERTS, HIDDEN))
            layers.append((layer, rank_ctx))

        gen = torch.Generator().manual_seed(11)
        x = torch.randn(4, HIDDEN, generator=gen).to(device, torch.bfloat16)
        topk_weights = torch.ones(4, TOP_K, device=device)
        topk_idx = torch.zeros(4, TOP_K, dtype=torch.long, device=device)

        total = None
        for layer, rank_ctx in layers:
            with get_dist_manager().context(rank_ctx):
                # all_reduce=False keeps forward off the wire: the returned
                # tensor is this rank's partial of the moe-TP sum.
                out = layer.forward(x, topk_weights, topk_idx).float()
            total = out if total is None else total + out

        torch.testing.assert_close(total, torch.ones_like(total), rtol=0, atol=0)
        for rank, (layer, _rank_ctx) in enumerate(layers):
            expected_bias_sum = NUM_EXPERTS * HIDDEN if rank == 0 else 0
            assert layer.down.bias.data.sum().item() == expected_bias_sum
            if rank == 0:
                assert layer.impl._down_bias is not None
            else:
                assert layer.impl._down_bias is None
    finally:
        for layer, _rank_ctx in layers:
            _release(layer)


@torch.inference_mode()
def test_ep_only_down_bias_single_owner():
    """EP-only (moe_tp=1): every rank is the moe-TP lead, each expert has a
    single owner, the bias loads and validates exactly as before."""
    gen = torch.Generator().manual_seed(3)
    down_bias = torch.randn(NUM_EXPERTS, HIDDEN, generator=gen)
    gate_up_bias = torch.randn(NUM_EXPERTS, 2 * FFN, generator=gen)
    num_local = NUM_EXPERTS // 2
    for ep_rank in (0, 1):
        module, rank_ctx = _build_weights(moe_tp=1, moe_rank=0, ep=2, ep_rank=ep_rank)
        _feed_experts(module, rank_ctx, down_bias=down_bias, gate_up_bias=gate_up_bias, update=False)
        with get_dist_manager().context(rank_ctx):
            module.gate_up.validate_complete()
            module.down.validate_complete()
        first, last = ep_rank * num_local, (ep_rank + 1) * num_local
        assert torch.equal(module.down.bias.data, down_bias[first:last].to(torch.bfloat16))
        assert torch.equal(module.gate_up.bias.data, gate_up_bias[first:last].to(torch.bfloat16))


@torch.inference_mode()
def test_nonlead_accepts_stream_without_down_bias():
    """A non-lead moe-TP rank's completeness ledger must accept a stream
    without down-bias parts; later bias arrivals are skipped silently and the
    storage stays zero.

    Its own gate/up bias slice still loads.
    """
    module, rank_ctx = _build_weights(moe_tp=2, moe_rank=1)
    gen = torch.Generator().manual_seed(5)
    gate_up_bias = torch.randn(NUM_EXPERTS, 2 * FFN, generator=gen)
    gate_up_blocks = torch.zeros(NUM_EXPERTS, 2 * FFN, HIDDEN // 2, dtype=torch.uint8)
    gate_up_scales = torch.zeros(NUM_EXPERTS, 2 * FFN, HIDDEN // 32, dtype=torch.uint8)
    down_blocks = torch.zeros(NUM_EXPERTS, HIDDEN, FFN // 2, dtype=torch.uint8)
    down_scales = torch.zeros(NUM_EXPERTS, HIDDEN, FFN // 32, dtype=torch.uint8)
    with get_dist_manager().context(rank_ctx):
        for expert in range(NUM_EXPERTS):
            for shard_id, rows in (('gate', slice(0, FFN)), ('up', slice(FFN, 2 * FFN))):
                module.gate_up.blocks.weight_loader(module.gate_up.blocks, gate_up_blocks[expert][rows],
                                                    expert_id=expert, shard_id=shard_id)
                module.gate_up.scales.weight_loader(module.gate_up.scales, gate_up_scales[expert][rows],
                                                    expert_id=expert, shard_id=shard_id)
                module.gate_up.bias.weight_loader(module.gate_up.bias, gate_up_bias[expert][rows],
                                                  expert_id=expert, shard_id=shard_id)
            module.down.blocks.weight_loader(module.down.blocks, down_blocks[expert], expert_id=expert,
                                             shard_id='down')
            module.down.scales.weight_loader(module.down.scales, down_scales[expert], expert_id=expert,
                                             shard_id='down')
        # The bias-less stream is complete for a non-lead rank. Rank 1
        # owns the second moe-TP chunk of each projection: its bias
        # storage is gate rows [FFN//2:FFN] followed by up rows
        # [FFN + FFN//2:2*FFN].
        module.gate_up.validate_complete()
        module.down.validate_complete()
        local_ffn = FFN // 2
        expected_gate_up_bias = torch.cat(
            (gate_up_bias[:, local_ffn:FFN], gate_up_bias[:, FFN + local_ffn:2 * FFN]), dim=1)
        assert torch.equal(module.gate_up.bias.data, expected_gate_up_bias.to(torch.bfloat16))
        assert module.down.bias.data.abs().sum().item() == 0

        # A late down-bias arrival is skipped without touching the
        # storage or the ledger.
        unit = torch.ones(NUM_EXPERTS, HIDDEN)
        for expert in range(NUM_EXPERTS):
            module.down.bias.weight_loader(module.down.bias, unit[expert], expert_id=expert, shard_id='down')
        assert module.down.bias.data.abs().sum().item() == 0
        module.down.validate_complete()


@torch.inference_mode()
def test_hot_update_resets_ledger_per_ownership():
    """A complete module re-fed from the start resets the ledger on the owner
    rank (storage takes the new stream) and leaves the non-lead storage
    untouched-zero."""
    modules = []
    for rank in (0, 1):
        module, rank_ctx = _build_weights(moe_tp=2, moe_rank=rank)
        _feed_experts(module, rank_ctx, down_bias=torch.zeros(NUM_EXPERTS, HIDDEN), update=False)
        _feed_experts(module, rank_ctx, down_bias=torch.full((NUM_EXPERTS, HIDDEN), 2.0), update=False)
        modules.append(module)
        if rank == 0:
            assert module.down.bias.data.sum().item() == 2.0 * NUM_EXPERTS * HIDDEN
        else:
            assert module.down.bias.data.abs().sum().item() == 0


def test_nonlead_pack_passes_none_down_bias():
    """T-C9-2: FusedMoETmMXFP4._pack passes None for down_bias on non-lead
    moe-TP ranks so no all-zero GPU bias tensor is allocated or added."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.nn.moe.tm_mxfp4 import FusedMoETmMXFP4

    seen = {}
    for rank in (0, 1):
        holder, rank_ctx = _build_weights(moe_tp=2, moe_rank=rank)
        _feed_experts(holder, rank_ctx, down_bias=torch.ones(NUM_EXPERTS, HIDDEN), update=False)
        layer = FusedMoETmMXFP4.__new__(FusedMoETmMXFP4)
        nn.Module.__init__(layer)
        layer.gate_up = holder.gate_up
        layer.down = holder.down
        layer.impl = SimpleNamespace(
            update_weights=lambda g_b, g_s, g_bias, d_b, d_s, d_bias, r=rank: seen.__setitem__(r, (g_bias, d_bias)),
        )
        layer.update_weights()

    assert seen[0][0] is not None and seen[0][1] is not None
    assert seen[1][0] is not None and seen[1][1] is None


def test_mxfp4_rejects_ep_with_tp_and_invalid_counts():
    """T-C9-2: FusedMoETmMXFP4 rejects ep > 1 with moe_tp > 1 as well as
    top_k < 1 or num_experts < 1 with ValueError."""
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup
    from lmdeploy.pytorch.nn.moe.tm_mxfp4 import FusedMoETmMXFP4

    cfg = DistConfig(ep=2, dp=1)
    cfg.moe_tp = 2
    ctx = DistContext(rank=0, dp_rank=0, ep_rank=0, dist_config=cfg, moe_tp_group=DistGroup(rank=0))
    with get_dist_manager().context(ctx):
        with pytest.raises(ValueError, match='EP=2 and moe_tp=2'):
            FusedMoETmMXFP4(hidden_dim=64, ffn_dim=64, num_experts=4, top_k=1, device=torch.device('cpu'))

    plain_ctx = _moe_tp_dist_context(moe_tp=1, moe_rank=0)
    with get_dist_manager().context(plain_ctx):
        with pytest.raises(ValueError, match='top_k >= 1'):
            FusedMoETmMXFP4(hidden_dim=64, ffn_dim=64, num_experts=4, top_k=0, device=torch.device('cpu'))
        with pytest.raises(ValueError, match='num_experts >= 1'):
            FusedMoETmMXFP4(hidden_dim=64, ffn_dim=64, num_experts=0, top_k=1, device=torch.device('cpu'))


def test_mxfp4_meta_init_and_level2_sleep_lifecycle():
    """T-C9-2: meta-init does not swallow to_empty(), preserves weight_loader,
    redirects CUDA target to CPU (zeroing non-lead down bias), and level-2
    sleep clears _loaded_parts and guards update_weights/sleep_wakeup."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.nn.moe.tm_mxfp4 import FusedMoETmMXFP4, TmMoeMXFP4Weights

    rank_ctx = _moe_tp_dist_context(moe_tp=2, moe_rank=1)
    with get_dist_manager().context(rank_ctx):
        gate_up = TmMoeMXFP4Weights(2, 64, 128, True, 'gate_up', torch.bfloat16, 'meta')
        down = TmMoeMXFP4Weights(2, 64, 64, True, 'down', torch.bfloat16, 'meta')

    layer = FusedMoETmMXFP4.__new__(FusedMoETmMXFP4)
    nn.Module.__init__(layer)
    events = []
    layer.impl = SimpleNamespace(
        sleep_release=lambda: events.append('release'),
        update_weights=lambda *args: events.append('pack'),
    )
    layer.gate_up = gate_up
    layer.down = down

    assert gate_up.cpu_resident is False and down.cpu_resident is False
    layer.update_weights()
    assert events == []
    with pytest.raises(RuntimeError, match='empty or meta'):
        layer.sleep_wakeup()

    # Simulate to_empty(device='cuda') without requiring a CUDA GPU: _apply
    # probes with a 0-element meta tensor and redirects cuda -> cpu.
    def fake_to_empty_cuda(t):
        if t.numel() == 0 and t.is_meta:
            return SimpleNamespace(device=torch.device('cuda', 0), dtype=t.dtype)
        raise AssertionError('must not allocate full CUDA buffer')

    layer._apply(fake_to_empty_cuda)
    for weights in (gate_up, down):
        assert weights.cpu_resident is True
        assert all(p.device.type == 'cpu' for p in weights.parameters())
        assert all(getattr(p, 'weight_loader', None) == weights.weight_loader for p in weights.parameters())
    assert down.bias.data.abs().sum().item() == 0

    gate_up._loaded_parts = gate_up._expected_keys()
    down._loaded_parts = down._expected_keys()
    layer.sleep_release(level=2)
    assert events == ['release']
    layer.to(device='meta', non_blocking=True)
    assert gate_up.blocks.is_meta and down.blocks.is_meta
    assert gate_up._loaded_parts == set() and down._loaded_parts == set()
    assert gate_up.cpu_resident is False and down.cpu_resident is False
    assert all(getattr(p, 'weight_loader', None) == weights.weight_loader
               for weights in (gate_up, down) for p in weights.parameters())
    layer.update_weights()
    assert events == ['release']
    with pytest.raises(RuntimeError, match='empty or meta'):
        layer.sleep_wakeup()
