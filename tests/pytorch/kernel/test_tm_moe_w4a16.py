# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Impl-level gate and unit cases for the TurboMind grouped W4A16 MoE.

The gate compares the TurboMind grouped channel against an element-wise
fp32 reference. The reference builds from the exact packed tensors the
channel consumes, on the GLM-5.3 sparse geometry (288 experts, top-8,
hidden 4096, moe-ffn 2048, g128). The triton fused_moe anchors run on a
small cut of the same geometry and compare the full route: same weights,
same routing table, both backends. Metrics:
KL <= 1e-2 and argmax agreement >= 0.99.

All weights are random. Nothing downloads.
"""

import pytest
import torch
import torch.nn.functional as F

from lmdeploy import turbomind

if not turbomind.is_available():
    pytest.skip('TurboMind is not built', allow_module_level=True)

from lmdeploy.pytorch.backends.cuda.tm_moe_modules import blocked_route  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')

# Gate thresholds.
KL_THRESHOLD = 1e-2
ARGMAX_THRESHOLD = 0.99


def _kl(first: torch.Tensor, second: torch.Tensor) -> float:
    return F.kl_div(
        F.log_softmax(first.float(), dim=-1),
        F.log_softmax(second.float(), dim=-1),
        log_target=True,
        reduction='batchmean',
    ).item()


def _quant_awq(w: torch.Tensor, group: int, device: torch.device):
    """Quantize [N, K] into the canonical AWQ triple plus the fp16 dequant.

    The packing mirrors the AutoAWQ layout the loader produces (word per input row, nibble order ``[0, 4, 1, 5, 2, 6, 3,
    7]``), so the reference dequant walks the same codes the kernel reads.
    """
    n, k = w.shape
    groups = w.float().view(n, k // group, group)
    scale = groups.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.clamp(torch.round(groups / scale), -7, 7)
    code = (q + 8).to(torch.int32)
    scale = scale.squeeze(-1).to(torch.float16)
    codes_t = code.view(n, k).t().contiguous().view(k, n // 8, 8)
    qweight = torch.zeros(k, n // 8, dtype=torch.int32)
    for channel in range(8):
        nibble = (0, 4, 1, 5, 2, 6, 3, 7)[channel]
        qweight |= codes_t[:, :, channel].to(torch.int32) << (4 * nibble)
    scales = scale.t().contiguous()
    qzeros = torch.full((k // group, n // 8), int(torch.tensor(0x88888888).to(torch.int32).item()),
                        dtype=torch.int32)
    dequant = (q.float() * scale.unsqueeze(-1)).view(n, k).t().contiguous()
    return qweight.to(device), scales.to(device), qzeros.to(device), dequant


class _ExpertSet:
    """Stacked canonical AWQ experts plus host-side dequant copies."""

    def __init__(self, num_experts, out_features, in_features, group, device, seed0):
        qweights, scales, qzeros, dequants = [], [], [], []
        gen = torch.Generator().manual_seed(seed0)
        for expert in range(num_experts):
            w = (torch.randn(out_features, in_features, generator=gen) * (0.1 / in_features**0.5)).to(torch.float16)
            packed = _quant_awq(w, group, device)
            qweights.append(packed[0])
            scales.append(packed[1])
            qzeros.append(packed[2])
            dequants.append(packed[3].cpu())
        self.qweight = torch.stack(qweights)
        self.scales = torch.stack(scales)
        self.qzeros = torch.stack(qzeros)
        self.dequant = dequants

def _fused_gate_up(gate: _ExpertSet, up: _ExpertSet):
    """Assemble the fused gate/up storage: gate half first, up half second,
    matching the loader convention the engine produces."""
    return (
        torch.cat((gate.qweight, up.qweight), dim=-1),
        torch.cat((gate.scales, up.scales), dim=-1),
        torch.cat((gate.qzeros, up.qzeros), dim=-1),
    )


def _reference(x, gate_deq, up_deq, down_deq, topk_ids, topk_weights, device):
    """Element-wise fp32 MoE over the exact dequantized experts.

    Slots group by expert so each dequant copy crosses to the device once.
    """
    num_tokens, top_k = topk_ids.shape
    num_experts = len(down_deq)
    full = torch.zeros(num_tokens * top_k, down_deq[0].shape[1], device=device)
    for expert in range(num_experts):
        routes = (topk_ids == expert).nonzero(as_tuple=False)
        if routes.numel() == 0:
            continue
        gate = gate_deq[expert].to(device, torch.float16).float()
        up = up_deq[expert].to(device, torch.float16).float()
        down = down_deq[expert].to(device, torch.float16).float()
        for token, j in routes.tolist():
            xv = x[token].float()
            act = F.silu(xv @ gate) * (xv @ up)
            full[token * top_k + j] = act.to(torch.float16).float() @ down
        del gate, up, down
    full = full.view(num_tokens, top_k, -1)
    return (full * topk_weights.unsqueeze(-1)).sum(1)


@pytest.fixture(scope='module')
def grouped_full_setup():
    """Build the 288-expert GLM-5.3 sparse geometry once for the param sweep,
    release the packed handles afterwards."""
    num_experts, top_k, hidden, ffn, group = 288, 8, 4096, 2048, 128
    device = torch.device('cuda')

    gate = _ExpertSet(num_experts, ffn, hidden, group, device, 100)
    up = _ExpertSet(num_experts, ffn, hidden, group, device, 200)
    down = _ExpertSet(num_experts, hidden, ffn, group, device, 300)

    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import TurbomindMoeW4A16Impl

    impl = TurbomindMoeW4A16Impl(
        top_k=top_k,
        num_experts=num_experts,
        hidden_dim=hidden,
        ffn_dim=ffn,
        group_size=group,
        renormalize=True,
    )
    fused = _fused_gate_up(gate, up)
    impl.update_weights(fused[0], fused[1], fused[2], down.qweight, down.scales, down.qzeros)
    yield gate, up, down, impl, device
    impl._release()
    torch.cuda.empty_cache()


@pytest.mark.parametrize('num_tokens', [1, 8, 32])
@torch.inference_mode()
def test_grouped_matches_elementwise_reference(num_tokens, grouped_full_setup):
    """Full GLM-5.3 sparse geometry against the fp32 reference."""
    num_experts, top_k, hidden = 288, 8, 4096
    gate, up, down, impl, device = grouped_full_setup
    if impl._fused_silu:
        pytest.skip('device exposes the gated-silu family; the fused branch is covered by '
                    'test_fused_silu_branch_when_family_supported')

    gen = torch.Generator().manual_seed(900 + num_tokens)
    topk_ids = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)])
    topk_weights = torch.rand(num_tokens, top_k, generator=gen) + 0.1
    topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).to(device)
    x = (torch.randn(num_tokens, hidden, generator=gen, dtype=torch.float16) * 0.5).to(device)

    out = impl.forward(x, topk_weights, topk_ids.to(device))
    torch.cuda.synchronize()
    reference = _reference(x, gate.dequant, up.dequant, down.dequant, topk_ids, topk_weights, device)
    score = _kl(out, reference)
    agreement = (out.argmax(-1) == reference.argmax(-1)).float().mean().item()
    assert score <= KL_THRESHOLD, f'KL {score:.3e} exceeds {KL_THRESHOLD}'
    assert agreement >= ARGMAX_THRESHOLD, f'argmax agreement {agreement:.3f} below threshold'


@torch.inference_mode()
def test_route_anchors_match_triton_fused_moe():
    """Same weights, same routing: TM grouped vs the two triton anchors.

    The fp16 anchor isolates the quantization granularity (TM reads the g128 codes of the same source weights the triton
    kernel sees unquantized); the packed anchor runs the same comparison at g32. The fused branch joins when the device
    offers a gated-silu family (SM90), and the case notes the capability skip otherwise.
    """
    num_experts, top_k, hidden, ffn, group = 8, 4, 512, 256, 128
    device = torch.device('cuda')
    torch.manual_seed(13)

    gate = _ExpertSet(num_experts, ffn, hidden, group, device, 1100)
    up = _ExpertSet(num_experts, ffn, hidden, group, device, 1200)
    down = _ExpertSet(num_experts, hidden, ffn, group, device, 1300)

    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import TurbomindMoeW4A16Impl

    impl = TurbomindMoeW4A16Impl(
        top_k=top_k,
        num_experts=num_experts,
        hidden_dim=hidden,
        ffn_dim=ffn,
        group_size=group,
        renormalize=True,
    )
    fused_gate = _fused_gate_up(gate, up)
    impl.update_weights(fused_gate[0], fused_gate[1], fused_gate[2], down.qweight, down.scales, down.qzeros)
    try:
        gen = torch.Generator().manual_seed(4400)
        num_tokens = 8
        topk_ids = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)])
        topk_weights = torch.rand(num_tokens, top_k, generator=gen) + 0.1
        topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).to(device)
        x = torch.randn(num_tokens, hidden, generator=gen, dtype=torch.float16).to(device)

        out = impl.forward(x, topk_weights, topk_ids.to(device))
        torch.cuda.synchronize()

        # Anchor 1: the unquantized triton fused_moe on the source weights.
        w1 = torch.stack([
            torch.cat((gate.dequant[e].t().to(device), up.dequant[e].t().to(device))) for e in range(num_experts)
        ]).to(torch.float16)
        w2 = torch.stack([down.dequant[e].t().to(device) for e in range(num_experts)]).to(torch.float16)
        from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import fused_moe

        fp16_anchor = fused_moe(x, w1, w2, topk_weights.to(torch.float32), topk_ids.to(device), top_k,
                                renormalize=True)
        score = _kl(out, fp16_anchor)
        agreement = (out.argmax(-1) == fp16_anchor.argmax(-1)).float().mean().item()
        assert score <= KL_THRESHOLD, f'fp16 anchor KL {score:.3e} exceeds {KL_THRESHOLD} ' \
            f'(TM vs triton fp16 fused_moe: argmax={agreement:.3f})'
        assert agreement >= ARGMAX_THRESHOLD, \
            f'fp16 anchor argmax {agreement:.3f} below threshold (KL={score:.3e})'

        # Anchor 2: the packed g32 kernel on the same source weights.
        from lmdeploy.pytorch.kernels.cuda.compressed_tensors_w4a16 import fused_moe_w4a16

        def _pack_g32(w):
            n, k = w.shape
            w = w.to(device)
            groups = w.float().view(n, k // 32, 32)
            # Zero-centered symmetric codes: the packed kernel decodes
            # (code - 8) * scale, so the codes must encode (w / scale),
            # not a min-shifted value.
            scale = (groups.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-8)
            codes = torch.clamp(torch.round(groups / scale), -7, 7) + 8.0
            codes = codes.to(torch.int64)
            shifts = torch.arange(8, device=device, dtype=torch.int64) * 4
            packed = (codes.view(n, k // 8, 8) << shifts).sum(-1).to(torch.int32)
            scales = scale.expand(n, k // 32, 32)[..., 0].to(torch.bfloat16)
            return packed, scales

        gate_up_packed = torch.empty(num_experts, 2 * ffn, hidden // 8, dtype=torch.int32, device=device)
        gate_up_scale = torch.empty(num_experts, 2 * ffn, hidden // 32, dtype=torch.bfloat16, device=device)
        down_packed = torch.empty(num_experts, hidden, ffn // 8, dtype=torch.int32, device=device)
        down_scale = torch.empty(num_experts, hidden, ffn // 32, dtype=torch.bfloat16, device=device)
        for e in range(num_experts):
            fused_source = torch.cat((gate.dequant[e].t(), up.dequant[e].t())).to(torch.float16)
            gate_up_packed[e], gate_up_scale[e] = _pack_g32(fused_source)
            down_packed[e], down_scale[e] = _pack_g32(down.dequant[e].t().to(torch.float16))
        packed_anchor = fused_moe_w4a16(
            x,
            gate_up_packed,
            gate_up_scale,
            down_packed,
            down_scale,
            topk_weights.to(torch.float32),
            topk_ids.to(device),
            topk=top_k,
            renormalize=True,
            num_bits=4,
            group_size=32,
        )
        score = _kl(out, packed_anchor)
        agreement = (out.argmax(-1) == packed_anchor.argmax(-1)).float().mean().item()
        # The two backends quantize at different granularities, so the diff
        # carries both quant errors. KL gates the route; the argmax metric
        # stays on same-format comparisons (the reference gate above),
        # where near-tied raw outputs do not flip under format noise.
        assert score <= KL_THRESHOLD, f'g32 anchor KL {score:.3e} exceeds {KL_THRESHOLD} ' \
            f'(TM(g128) vs triton w4a16(g32): argmax={agreement:.3f})'
    finally:
        impl._release()
        torch.cuda.empty_cache()


@torch.inference_mode()
def test_fused_silu_branch_when_family_supported():
    """Exercise the fused gate/up branch only where a family represents it.

    SM86 exposes no gated-silu block; the impl then packs the separate w1/w3 handles. On devices with the fused family
    the branch runs the same parity gate.
    """
    num_experts, top_k, hidden, ffn, group = 4, 2, 256, 128, 128
    device = torch.device('cuda')

    gate = _ExpertSet(num_experts, ffn, hidden, group, device, 2100)
    up = _ExpertSet(num_experts, ffn, hidden, group, device, 2200)
    down = _ExpertSet(num_experts, hidden, ffn, group, device, 2300)

    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import TurbomindMoeW4A16Impl

    impl = TurbomindMoeW4A16Impl(
        top_k=top_k,
        num_experts=num_experts,
        hidden_dim=hidden,
        ffn_dim=ffn,
        group_size=group,
        renormalize=True,
    )
    fused_gate = _fused_gate_up(gate, up)
    impl.update_weights(fused_gate[0], fused_gate[1], fused_gate[2], down.qweight, down.scales, down.qzeros)
    try:
        if not impl._fused_silu:
            pytest.skip('device offers no gated-silu grouped family (SM86); H200 acceptance covers the branch')

        torch.manual_seed(31)
        topk_ids = torch.randint(0, num_experts, (4, top_k))
        topk_weights = torch.rand(4, top_k, device=device) + 0.1
        topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
        x = torch.randn(4, hidden, device=device, dtype=torch.float16)
        out = impl.forward(x, topk_weights, topk_ids.to(device))
        reference = _reference(x, gate.dequant, up.dequant, down.dequant, topk_ids, topk_weights, device)
        score = _kl(out, reference)
        assert score <= KL_THRESHOLD, f'fused branch KL {score:.3e} exceeds {KL_THRESHOLD}'
    finally:
        impl._release()
        torch.cuda.empty_cache()


@torch.inference_mode()
def test_blocked_route_semantics():
    """The blocked slot layout matches the triton sorter and parks
    sentinels."""
    num_experts, top_k = 8, 4
    device = torch.device('cuda')
    torch.manual_seed(17)
    num_tokens = 6
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k))
    topk_ids[1, 2] = -1
    topk_ids[3, 0] = -1

    indices, offsets, sorted_routes, valid = blocked_route(topk_ids.to(device), num_experts)
    assert offsets.dtype == torch.int32 and indices.dtype == torch.int32
    assert offsets.shape[0] == num_experts + 1
    counts = torch.zeros(num_experts, dtype=torch.int64)
    flat = topk_ids.view(-1)
    for route in flat.tolist():
        if route >= 0:
            counts[route] += 1
    # offsets[e] = valid routes before expert e; the last entry starts the
    # skip block parked behind the real experts.
    expected_offsets = torch.zeros(num_experts + 1, dtype=torch.int64)
    expected_offsets[1:] = counts.cumsum(0)
    assert offsets.tolist() == expected_offsets.tolist(), (offsets.tolist(), expected_offsets.tolist())

    # Every slot maps to its token row; the slot order is a permutation of
    # the flat routes, so the scatter covers each route exactly once.
    tokens = indices.cpu().long()
    for slot in range(flat.numel()):
        route = sorted_routes[slot].item()
        assert tokens[slot] == route // top_k
    permutation = sorted_routes.cpu().tolist()
    assert sorted(permutation) == list(range(flat.numel()))
    scatter = torch.empty(flat.numel(), dtype=torch.long)
    scatter[sorted_routes.cpu()] = torch.arange(flat.numel())
    assert scatter.long()[sorted_routes.cpu()].tolist() == list(range(flat.numel()))
    assert valid.cpu().tolist() == (topk_ids >= 0).tolist()

    # Expert-major property: every expert owns a contiguous slot range.
    for expert in range(num_experts):
        begin, end = offsets[expert].item(), offsets[expert + 1].item()
        rows = topk_ids.view(-1)[sorted_routes.cpu()[begin:end]]
        assert bool((rows == expert).all()), (expert, rows.tolist())


@torch.inference_mode()
def test_forward_requires_update_weights():
    """Forward before packing fails with the contract message."""
    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import TurbomindMoeW4A16Impl

    impl = TurbomindMoeW4A16Impl(top_k=2, num_experts=4, hidden_dim=64, ffn_dim=128, group_size=64)
    x = torch.randn(2, 64, dtype=torch.float16, device='cuda')
    with pytest.raises(RuntimeError, match='update_weights'):
        impl.forward(x, torch.rand(2, 2), torch.zeros(2, 2, dtype=torch.long))


def test_auto_route_falls_back_on_bf16(monkeypatch):
    """Auto reports the probe reason instead of raising.

    The shape checks need CUDA, so this case runs only with a device present.
    """
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    import lmdeploy.pytorch.envs as envs
    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import tm_moe_route

    monkeypatch.setattr(envs, '_w4a16_gemm_backend_legacy', 'auto')
    if torch.cuda.get_device_capability(0)[0] >= 9:
        pytest.skip('SM90+ may carry a bf16 grouped family; the fallback is SM86-specific')
    reason = tm_moe_route(group_size=128, w_bit=4, dtype=torch.bfloat16, hidden_dim=4096, ffn_dim=2048)
    assert reason is not None, 'SM86 has no bf16 u4 family, the route must decline'
    reason = tm_moe_route(group_size=128, w_bit=4, dtype=torch.float16, hidden_dim=4096, ffn_dim=2048)
    assert reason is None, f'fp16 GLM geometry should route to turbomind, got: {reason}'


@torch.inference_mode()
def test_sleep_release_frees_handles_and_repack_restores():
    """sleep_release closes the packed expert handles; re-pack reproduces the
    logits.

    The packed handles are not registered tensors, so sleep must free them explicitly or they stay resident across the
    whole sleep window.
    """
    num_experts, top_k, hidden, ffn, group = 8, 4, 512, 256, 128
    device = torch.device('cuda')
    gate = _ExpertSet(num_experts, ffn, hidden, group, device, 400)
    up = _ExpertSet(num_experts, ffn, hidden, group, device, 500)
    down = _ExpertSet(num_experts, hidden, ffn, group, device, 600)

    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import TurbomindMoeW4A16Impl

    impl = TurbomindMoeW4A16Impl(
        top_k=top_k,
        num_experts=num_experts,
        hidden_dim=hidden,
        ffn_dim=ffn,
        group_size=group,
        renormalize=True,
    )
    fused = _fused_gate_up(gate, up)
    impl.update_weights(fused[0], fused[1], fused[2], down.qweight, down.scales, down.qzeros)
    assert impl._published

    gen = torch.Generator().manual_seed(1200)
    x = torch.randn(2, hidden, generator=gen, dtype=torch.float16).to(device)
    topk_ids = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(2)])
    topk_weights = torch.rand(2, top_k, generator=gen) + 0.1
    topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).to(device)
    out_first = impl.forward(x, topk_weights, topk_ids.to(device)).cpu()
    torch.cuda.synchronize()

    impl.sleep_release()
    assert impl._w13 is None and impl._w_gate is None and impl._w_up is None and impl._w_down is None
    assert impl._linear is None

    # A sleep/wakeup cycle re-packs from the restored torch weights.
    impl.update_weights(fused[0], fused[1], fused[2], down.qweight, down.scales, down.qzeros)
    out_second = impl.forward(x, topk_weights, topk_ids.to(device)).cpu()
    assert torch.equal(out_first, out_second)
    impl._release()
    torch.cuda.empty_cache()


def test_layer_sleep_hooks_delegate_and_repack_from_cpu():
    """The MoE layer hooks drive release/re-pack in order.

    This is the seam the agent walk reaches (`modules()` getattr); reverting the layer hooks must fail here even though
    the impl-level test stays green. Under the CPU-direct flow the hooks have no spill to manage: release drops the
    packed handles, wakeup re-packs straight from the unchanged host storages.
    """
    from types import SimpleNamespace

    from lmdeploy.pytorch.nn.moe.tm_w4a16 import FusedMoETmW4A16, TmMoeWeights

    events = []
    layer = FusedMoETmW4A16.__new__(FusedMoETmW4A16)
    torch.nn.Module.__init__(layer)
    layer.impl = SimpleNamespace(
        sleep_release=lambda retire_sync=True: events.append(('impl_release', retire_sync)),
        update_weights=lambda *args: events.append('impl_update'),
    )

    gate_up = TmMoeWeights(2, 8, 16, 8, 'gate_up', torch.device('cpu'))
    down = TmMoeWeights(2, 16, 8, 8, 'down', torch.device('cpu'))
    gate_up._loaded_parts = gate_up._expected_keys()
    down._loaded_parts = down._expected_keys()
    layer.gate_up = gate_up
    layer.down = down

    layer.sleep_release(level=1)
    assert events == [('impl_release', True)]
    # The host storages are untouched: sleep only drops the packed handles.
    assert gate_up.qweight.numel() != 0 and down.qweight.numel() != 0
    assert gate_up.qweight.device.type == 'cpu'

    layer.sleep_wakeup()
    assert events == [('impl_release', True), 'impl_update']
    # The steady state is unchanged: host storages stay authoritative.
    assert gate_up.qweight.numel() != 0 and down.qweight.numel() != 0

    # A never-loaded module fails loudly on wakeup: its storages are
    # full-shaped but its ledger is empty, and the completeness gate fires
    # before the re-pack.
    empty = FusedMoETmW4A16.__new__(FusedMoETmW4A16)
    torch.nn.Module.__init__(empty)
    empty.impl = SimpleNamespace(
        sleep_release=lambda retire_sync=True: None,
        update_weights=lambda *args: None,
    )
    empty.gate_up = TmMoeWeights(2, 8, 16, 8, 'gate_up', torch.device('cpu'))
    empty.down = TmMoeWeights(2, 16, 8, 8, 'down', torch.device('cpu'))
    with pytest.raises(RuntimeError, match='Incomplete AWQ gate_up weights'):
        empty.sleep_wakeup()

    # Module moves skip the CPU-resident parameters.
    layer.to('cuda')
    assert gate_up.qweight.device.type == 'cpu'
    assert down.qweight.device.type == 'cpu'

    layer.sleep_release(level=2, retire_sync=False)
    assert events[-1] == ('impl_release', False)
    assert all(param.device.type == 'meta'
               for weights in (gate_up, down) for param in weights.parameters())
    assert all(getattr(param, 'weight_loader', None) == weights.weight_loader
               for weights in (gate_up, down) for param in weights.parameters())
    assert gate_up._loaded_parts == set() and down._loaded_parts == set()
    assert gate_up.cpu_resident is False and down.cpu_resident is False


@torch.inference_mode()
def test_grouped_route_consumes_gptq_repacked_experts():
    """Plan acceptance 1: GPTQ-MoE rides the TM grouped route via repack.

    The repack is exact bit work, so the converted tensors ARE the AWQ twin;
    the gate proves the grouped route consumes them and matches the GPTQ
    dequant reference elementwise.
    """
    num_experts, top_k, hidden, ffn, group = 8, 4, 512, 256, 128
    device = torch.device('cuda')

    from lmdeploy.turbomind import gptq_repack
    from lmdeploy.turbomind.ct_repack import awq_dequant

    def _gptq_triple(w):
        qw, sc, qz = gptq_repack.quantize_gptq(w.to(torch.float16), sym=True)
        qw_a, sc_a, qz_a = gptq_repack.gptq_to_awq(qw, sc, qz)
        dequant_t = awq_dequant(qw_a, sc_a.contiguous(), qz_a).t().contiguous()  # [K, N]
        return qw_a, sc_a.contiguous(), qz_a, dequant_t

    gen = torch.Generator().manual_seed(70)
    gate, up, down = [], [], []
    for expert in range(num_experts):
        wg = torch.randn(ffn, hidden, generator=gen) * (0.1 / hidden**0.5)
        wu = torch.randn(ffn, hidden, generator=gen) * (0.1 / hidden**0.5)
        wd = torch.randn(hidden, ffn, generator=gen) * (0.1 / ffn**0.5)
        gate.append(_gptq_triple(wg))
        up.append(_gptq_triple(wu))
        down.append(_gptq_triple(wd))

    fused_qw = torch.stack([torch.cat((gate[e][0], up[e][0]), dim=-1) for e in range(num_experts)])
    fused_sc = torch.stack([torch.cat((gate[e][1], up[e][1]), dim=-1) for e in range(num_experts)])
    fused_qz = torch.stack([torch.cat((gate[e][2], up[e][2]), dim=-1) for e in range(num_experts)])
    down_qw = torch.stack([down[e][0] for e in range(num_experts)])
    down_sc = torch.stack([down[e][1] for e in range(num_experts)])
    down_qz = torch.stack([down[e][2] for e in range(num_experts)])

    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import TurbomindMoeW4A16Impl

    impl = TurbomindMoeW4A16Impl(
        top_k=top_k,
        num_experts=num_experts,
        hidden_dim=hidden,
        ffn_dim=ffn,
        group_size=group,
        renormalize=True,
        output_dtype=torch.float16,
    )
    impl.update_weights(fused_qw, fused_sc, fused_qz, down_qw, down_sc, down_qz)

    num_tokens = 8
    topk_ids = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)])
    topk_weights = torch.rand(num_tokens, top_k, generator=gen) + 0.1
    topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).to(device)
    x = torch.randn(num_tokens, hidden, generator=gen, dtype=torch.float16).to(device)

    out = impl.forward(x, topk_weights, topk_ids.to(device))
    torch.cuda.synchronize()
    gate_deq = [gate[e][3].cpu() for e in range(num_experts)]
    up_deq = [up[e][3].cpu() for e in range(num_experts)]
    down_deq = [down[e][3].cpu() for e in range(num_experts)]
    reference = _reference(x, gate_deq, up_deq, down_deq, topk_ids, topk_weights, device)
    score = _kl(out, reference)
    agreement = (out.argmax(-1) == reference.argmax(-1)).float().mean().item()
    assert score <= KL_THRESHOLD, f'GPTQ-repack KL {score:.3e} exceeds {KL_THRESHOLD}'
    assert agreement >= ARGMAX_THRESHOLD, f'argmax {agreement:.3f} below threshold'
    impl._release()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# EP (expert parallelism) fill-in: rank-local weights, global->local slot
# remap, and the plain gather/reduce EP branch.
#


def _ep_dist_context(ep: int, ep_rank: int, dp: int = 1):
    """Single-process fake EP context.

    Mirrors ``DistContext.build`` for a real EP rank: the moe-TP group is a
    rank-0 stub (moe_tp==1 under EP), so no real collective ever fires.
    """
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup

    return DistContext(rank=ep_rank,
                       dp_rank=0,
                       ep_rank=ep_rank,
                       dist_config=DistConfig(ep=ep, dp=dp),
                       moe_tp_group=DistGroup(rank=0))


def get_ep_manager(context):
    """Push a fake dist context onto the DistManager stack."""
    from lmdeploy.pytorch.distributed import get_dist_manager

    return get_dist_manager().context(context)


def _build_ep_layer(ep: int, ep_rank: int, num_experts: int, hidden: int, ffn: int, group: int, device,
                    dp: int = 1, all_reduce: bool = False, top_k: int = 2):
    """Construct the module under the rank's EP view."""
    from lmdeploy.pytorch.distributed import get_dist_manager
    from lmdeploy.pytorch.nn.moe.tm_w4a16 import FusedMoETmW4A16

    rank_ctx = _ep_dist_context(ep, ep_rank, dp)
    with get_dist_manager().context(rank_ctx):
        layer = FusedMoETmW4A16(
            hidden_dim=hidden,
            ffn_dim=ffn,
            num_experts=num_experts,
            top_k=top_k,
            renormalize=True,
            dtype=torch.float16,
            device=device,
            all_reduce=all_reduce,
            group_size=group,
            layer_idx=0,
        )
    return layer, rank_ctx


_FEED_STREAMS = ('gate_up.qweight', 'gate_up.scales', 'gate_up.qzeros', 'down.qweight', 'down.scales', 'down.qzeros')


def _feed_experts(layer, gate, up, down, num_global_experts, rank_ctx):
    """Drive the real ``weight_loader`` path with global expert ids.

    Every rank sees the full checkpoint stream; the loader must keep only
    the rank-local experts (foreign keys are skipped) and ``update_weights``
    must then find its local ledger complete.
    """
    from lmdeploy.pytorch.distributed import get_dist_manager

    sources = {
        'gate_up.qweight': (layer.gate_up.qweight, gate.qweight),
        'gate_up.scales': (layer.gate_up.scales, gate.scales),
        'gate_up.qzeros': (layer.gate_up.qzeros, gate.qzeros),
        'down.qweight': (layer.down.qweight, down.qweight),
        'down.scales': (layer.down.scales, down.scales),
        'down.qzeros': (layer.down.qzeros, down.qzeros),
    }
    with get_dist_manager().context(rank_ctx):
        for expert in range(num_global_experts):
            for key in _FEED_STREAMS:
                param, stacked = sources[key]
                # gate_up carries two shards per part; down carries one.
                for shard_id in (('down', ) if key.startswith('down') else ('gate', 'up')):
                    param.weight_loader(param, stacked[expert], expert_id=expert, shard_id=shard_id)
        layer.update_weights()


@torch.inference_mode()
def test_ep_loader_filters_foreign_experts_and_maps_local_slots():
    """Loader keeps only rank-local experts; missing local keys raise.

    Rank 1 of EP=2 over 4 experts owns global experts {2, 3} in local slots
    {0, 1}: foreign tensors are skipped silently, local tensors land in the
    mapped slot, and ``validate_complete`` stays loud about missing locals.
    """
    from lmdeploy.pytorch.nn.moe.tm_w4a16 import TmMoeWeights

    device = torch.device('cpu')
    with get_ep_manager(_ep_dist_context(2, 1)):
        weights = TmMoeWeights(4, 16, 32, 8, 'gate_up', device)
        assert weights.expert_list == [2, 3]
        assert weights.expert_map == {2: 0, 3: 1}
        assert weights.qweight.shape[0] == 2

        # Foreign experts 0/1: skipped without touching the ledger.
        weights.weight_loader(weights.qweight, torch.ones(16, 2, dtype=torch.int32), expert_id=0, shard_id='gate')
        weights.weight_loader(weights.qweight, torch.ones(16, 2, dtype=torch.int32), expert_id=1, shard_id='up')
        assert weights._loaded_parts == set()

        # Out-of-range global ids still raise loudly.
        with pytest.raises(ValueError, match='global expert_id'):
            weights.weight_loader(weights.qweight, torch.ones(16, 2, dtype=torch.int32), expert_id=4,
                                  shard_id='gate')

        # Local experts land in their mapped slots.
        weights.weight_loader(weights.qweight, torch.ones(16, 2, dtype=torch.int32), expert_id=2, shard_id='gate')
        assert bool((weights.qweight.data[0, :, 0:2] == 1).all())
        weights.weight_loader(weights.qweight, torch.full((16, 2), 3, dtype=torch.int32), expert_id=3, shard_id='gate')
        assert bool((weights.qweight.data[1, :, 0:2] == 3).all())

        # Expert 3's remaining shards are missing: completeness must fail.
        with pytest.raises(RuntimeError, match='Incomplete AWQ gate_up weights'):
            weights.validate_complete()

        for expert in (2, 3):
            for shard_id in ('gate', 'up'):
                weights.weight_loader(weights.scales, torch.zeros(2, 16), expert_id=expert, shard_id=shard_id)
                weights.weight_loader(weights.qzeros, torch.zeros(2, 2, dtype=torch.int32), expert_id=expert,
                                      shard_id=shard_id)
            weights.weight_loader(weights.qweight, torch.zeros(16, 2, dtype=torch.int32), expert_id=expert,
                                  shard_id='up')
        weights.validate_complete()

    # EP=1 keeps the identity view.
    plain = TmMoeWeights(4, 16, 32, 8, 'gate_up', device)
    assert plain.expert_list == [0, 1, 2, 3] and plain.expert_map == {e: e for e in range(4)}
    assert plain.qweight.shape[0] == 4

    with get_ep_manager(_ep_dist_context(2, 0)):
        with pytest.raises(ValueError, match='divisible by EP=2'):
            TmMoeWeights(3, 16, 32, 8, 'gate_up', device)


@pytest.mark.parametrize('num_tokens', [1, 64])
@torch.inference_mode()
def test_ep2_rank_modules_match_tp_monolith(num_tokens):
    """EP=2 (two in-process rank modules over disjoint expert subsets) vs the
    TP-only monolith, aligned within 1e-6.

    Each rank builds through the full loader path (foreign experts skipped),
    serves the same full token batch, and the manual fp16 combine mirrors
    the single EP-group all-reduce ``combine`` performs in deployment.
    """
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    device = torch.device('cuda')
    num_experts, top_k, hidden, ffn, group = 4, 2, 512, 256, 128

    gate = _ExpertSet(num_experts, ffn, hidden, group, device, 1100)
    up = _ExpertSet(num_experts, ffn, hidden, group, device, 1200)
    down = _ExpertSet(num_experts, hidden, ffn, group, device, 1300)

    layer0, ctx0 = _build_ep_layer(2, 0, num_experts, hidden, ffn, group, device)
    layer1, ctx1 = _build_ep_layer(2, 1, num_experts, hidden, ffn, group, device)
    monolith, ctxm = _build_ep_layer(1, 0, num_experts, hidden, ffn, group, device)
    try:
        assert layer0.expert_list == [0, 1] and layer0.first_local_expert == 0
        assert layer1.expert_list == [2, 3] and layer1.first_local_expert == 2
        assert layer0.gate_up.qweight.shape[0] == 2 and monolith.gate_up.qweight.shape[0] == 4

        _feed_experts(layer0, gate, up, down, num_experts, ctx0)
        _feed_experts(layer1, gate, up, down, num_experts, ctx1)
        _feed_experts(monolith, gate, up, down, num_experts, ctxm)

        gen = torch.Generator().manual_seed(4400)
        topk_ids = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)])
        topk_weights = torch.rand(num_tokens, top_k, generator=gen) + 0.1
        topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).to(device)
        topk_ids = topk_ids.to(device)
        x = (torch.randn(num_tokens, hidden, generator=gen, dtype=torch.float16) * 0.5).to(device)
        split = (topk_ids[:, 0] // 2) != (topk_ids[:, 1] // 2)
        assert bool(split.any()), 'test lost its cross-rank route coverage'

        def _run(layer, rank_ctx):
            with get_ep_manager(rank_ctx):
                return layer.forward(x, topk_weights, topk_ids)

        combined = _run(layer0, ctx0) + _run(layer1, ctx1)
        monolith_out = _run(monolith, ctxm)
        torch.cuda.synchronize()

        max_diff = (combined.float() - monolith_out.float()).abs().max().item()
        assert max_diff <= 1e-6, (f'EP=2 partials diverge from the monolith by {max_diff:.3e} '
                                  f'(tokens={num_tokens} split={int(split.sum())})')
        torch.testing.assert_close(combined.float(), monolith_out.float(), atol=1e-6, rtol=1e-6)
    finally:
        for layer, rank_ctx in ((layer0, ctx0), (layer1, ctx1), (monolith, ctxm)):
            with get_ep_manager(rank_ctx):
                layer.impl.sleep_release()
        torch.cuda.empty_cache()


@torch.inference_mode()
def test_ep2_serves_top_k_above_local_experts():
    """EP=2 over 16 experts with top_k=12 > num_local=8: surplus foreign routes
    park in the skip block, each rank serves its local subset, and the summed
    partials still match the 16-expert monolith within 1e-6."""
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    device = torch.device('cuda')
    num_experts, top_k, hidden, ffn, group = 16, 12, 256, 128, 128

    gate = _ExpertSet(num_experts, ffn, hidden, group, device, 2100)
    up = _ExpertSet(num_experts, ffn, hidden, group, device, 2200)
    down = _ExpertSet(num_experts, hidden, ffn, group, device, 2300)

    layer0, ctx0 = _build_ep_layer(2, 0, num_experts, hidden, ffn, group, device, top_k=top_k)
    layer1, ctx1 = _build_ep_layer(2, 1, num_experts, hidden, ffn, group, device, top_k=top_k)
    monolith, ctxm = _build_ep_layer(1, 0, num_experts, hidden, ffn, group, device, top_k=top_k)
    try:
        assert layer0.expert_list == [e for e in range(8)] and layer1.expert_list == [e for e in range(8, 16)]
        assert monolith.gate_up.qweight.shape[0] == 16 and layer0.gate_up.qweight.shape[0] == 8

        _feed_experts(layer0, gate, up, down, num_experts, ctx0)
        _feed_experts(layer1, gate, up, down, num_experts, ctx1)
        _feed_experts(monolith, gate, up, down, num_experts, ctxm)

        gen = torch.Generator().manual_seed(4400)
        num_tokens = 8
        topk_ids = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)])
        topk_weights = torch.rand(num_tokens, top_k, generator=gen) + 0.1
        topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).to(device)
        topk_ids = topk_ids.to(device)
        x = (torch.randn(num_tokens, hidden, generator=gen, dtype=torch.float16) * 0.5).to(device)
        local = topk_ids < 8
        straddling = local.any(-1) & (~local).any(-1)
        assert bool(straddling.any()), 'test lost its cross-rank route coverage'

        def _run(layer, rank_ctx):
            with get_ep_manager(rank_ctx):
                return layer.forward(x, topk_weights, topk_ids)

        combined = _run(layer0, ctx0) + _run(layer1, ctx1)
        monolith_out = _run(monolith, ctxm)
        torch.cuda.synchronize()

        max_diff = (combined.float() - monolith_out.float()).abs().max().item()
        assert max_diff <= 1e-6, (f'EP=2 surplus partials diverge from the monolith by {max_diff:.3e} '
                                  f'(tokens={num_tokens} straddling={int(straddling.sum())})')
        torch.testing.assert_close(combined.float(), monolith_out.float(), atol=1e-6, rtol=1e-6)
    finally:
        for layer, rank_ctx in ((layer0, ctx0), (layer1, ctx1), (monolith, ctxm)):
            with get_ep_manager(rank_ctx):
                layer.impl.sleep_release()
        torch.cuda.empty_cache()


@torch.inference_mode()
def test_global_top_k_invariant_rejects_build():
    """The global router invariant (top_k <= num_experts) fires on any EP width
    before device/impl work, so a plain CPU build suffices."""
    device = torch.device('cpu')
    from lmdeploy.pytorch.nn.moe.tm_w4a16 import FusedMoETmW4A16

    with get_ep_manager(_ep_dist_context(2, 0)):
        with pytest.raises(RuntimeError, match='top_k=8 <= num_experts=4'):
            FusedMoETmW4A16(
                hidden_dim=64,
                ffn_dim=32,
                num_experts=4,
                top_k=8,
                dtype=torch.float16,
                device=device,
                group_size=16,
                layer_idx=0,
            )


def test_ep_combine_sums_partials_over_ep_group(monkeypatch):
    """The EP combine performs exactly one all-reduce over the EP group."""
    import lmdeploy.pytorch.distributed as dist
    from lmdeploy.pytorch.nn.moe.base import MoeType
    from lmdeploy.pytorch.nn.moe.tm_w4a16 import FusedMoETmW4A16

    layer = FusedMoETmW4A16.__new__(FusedMoETmW4A16)
    layer.ep = 2
    layer.all_reduce = True
    sentinel = object()
    layer.ep_group = sentinel

    calls = []

    def fake_all_reduce(tensor, group=None):
        calls.append(group)
        tensor.add_(1.0)

    monkeypatch.setattr(dist, 'all_reduce', fake_all_reduce)
    hidden = torch.zeros(4, 8)
    out = layer.combine({'hidden_states': hidden, 'moe_type': MoeType.Default})
    assert out['hidden_states'] is hidden and bool((hidden == 1).all())
    assert calls == [sentinel]

    # The caller may own a combined routed+shared reduction; suppressing the
    # inner reduction avoids summing routed output twice.
    layer.all_reduce = False
    hidden.zero_()
    out = layer.combine({'hidden_states': hidden, 'moe_type': MoeType.Default})
    assert out['hidden_states'] is hidden and bool((hidden == 0).all())
    assert calls == [sentinel]

    # DeepEP batch types stay a loud boundary.
    with pytest.raises(NotImplementedError, match='does not support MoE mode'):
        layer.all_reduce = True
        layer.combine({'hidden_states': hidden, 'moe_type': MoeType.DSAsyncPrefill})


@pytest.mark.parametrize(('dist_kwargs', 'num_experts', 'message'), [
    ({
        'ep': 2
    }, 3, 'divisible by EP=2'),
    ({
        'ep': 2,
        'dp': 2
    }, 4, 'requires dp=1'),
    ({
        'ep': 2,
        'enable_eplb': True
    }, 4, 'does not support EPLB'),
    ({
        'ep': 2,
        'enable_microbatch': True
    }, 4, 'does not support microbatch'),
])
def test_ep_build_guards_stay_loud(dist_kwargs, num_experts, message):
    """EP build-time guards: indivisible experts, DP attention, EPLB and
    microbatch keep their loud raises."""
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    device = torch.device('cuda')
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup
    from lmdeploy.pytorch.nn.moe.tm_w4a16 import FusedMoETmW4A16

    dist_config = DistConfig(**dist_kwargs)
    ctx = DistContext(rank=0, dp_rank=0, ep_rank=0, dist_config=dist_config, moe_tp_group=DistGroup(rank=0))
    with get_ep_manager(ctx):
        with pytest.raises(RuntimeError, match=message):
            FusedMoETmW4A16(
                hidden_dim=512,
                ffn_dim=256,
                num_experts=num_experts,
                top_k=2,
                dtype=torch.float16,
                device=device,
                group_size=128,
                layer_idx=0,
            )


def test_combine_ep_reduce_contract(monkeypatch):
    """Route-level contract pin: under EP, combine performs the single routed
    sum over the EP group iff the caller set all_reduce. Blocks that reduce
    only shared (Kimi-style) depend on exactly this; blocks that reduce
    routed+shared at block level keep the flag off, so a regression here
    either double-reduces or silently returns per-rank partials."""
    import lmdeploy.pytorch.distributed as dist
    import lmdeploy.pytorch.nn.moe.tm_w4a16 as tm_w4a16

    FusedMoETmW4A16 = tm_w4a16.FusedMoETmW4A16
    MoeType = tm_w4a16.MoeType

    route = FusedMoETmW4A16.__new__(FusedMoETmW4A16)
    route.ep = 2
    route.ep_group = 'ep-group'
    route.tp = 1
    route.tp_rank = 0
    route.tp_group = 'tp-group'
    route.tp_mode = 'DEFAULT'

    seen = []
    monkeypatch.setattr(dist, 'all_reduce', lambda tensor, group=None: seen.append((tensor, group)))

    state = {'hidden_states': torch.ones((2, 3)), 'moe_type': MoeType.Default}

    route.all_reduce = True
    out = route.combine(dict(state))
    assert out['hidden_states'] is state['hidden_states']
    assert seen == [(state['hidden_states'], 'ep-group')]

    route.all_reduce = False
    seen.clear()
    out = route.combine(dict(state))
    assert out['hidden_states'] is state['hidden_states']
    assert seen == []


# ---------------------------------------------------------------------------
# Wave 1 regressions (T-C4-1 / T-C5-2)
# ---------------------------------------------------------------------------


def test_w4a16_update_weights_closes_partial_handles_on_failure(monkeypatch):
    """T-C4-1: mid-pack failures close already-created handles in both split
    and fused paths without publishing partial state."""
    from types import SimpleNamespace

    import lmdeploy.pytorch.backends.cuda.tm_moe_modules as tm_mod

    class FakeHandle:

        def __init__(self, name):
            self.name = name
            self.closed = False

        def close(self):
            self.closed = True

    def _dummy_tensors():
        return (
            torch.zeros(2, 16, 4, dtype=torch.int32),
            torch.zeros(2, 1, 32, dtype=torch.float16),
            torch.zeros(2, 1, 4, dtype=torch.int32),
            torch.zeros(2, 16, 2, dtype=torch.int32),
            torch.zeros(2, 1, 16, dtype=torch.float16),
            torch.zeros(2, 1, 2, dtype=torch.int32),
        )

    # Split path: gate and up succeed, down fails.
    split_handles = []

    class SplitLinear:

        def get_weight_plan(self, **kwargs):
            return SimpleNamespace(shape_constraints=((1, 1), (1, 1)))

        def fuse_weight(self, *args, **kwargs):
            raise NotImplementedError

        def prepare_weight(self, *args, **kwargs):
            if len(split_handles) == 1:
                raise RuntimeError('down pack oom')
            handle = FakeHandle(f'split-{len(split_handles)}')
            split_handles.append(handle)
            return handle

    monkeypatch.setattr(
        tm_mod,
        '_load_turbomind_channel',
        lambda: ((lambda: SplitLinear(), lambda **kw: None, lambda **kw: None, FakeHandle), None),
    )
    impl = tm_mod.TurbomindMoeW4A16Impl(top_k=1, num_experts=2, hidden_dim=16, ffn_dim=16, group_size=16)
    with pytest.raises(RuntimeError, match='down pack oom'):
        impl.update_weights(*_dummy_tensors())
    assert len(split_handles) == 1 and all(h.closed for h in split_handles)
    assert impl._w13 is None and impl._w_gate is None and impl._w_up is None and impl._w_down is None
    assert impl._published is False

    # Fused path: w13 succeeds, down fails.
    fused_handle = FakeHandle('fused')

    class FusedLinear:

        def get_weight_plan(self, **kwargs):
            return SimpleNamespace(shape_constraints=((1, 1), (1, 1)))

        def fuse_weight(self, *args, **kwargs):
            return fused_handle

        def prepare_weight(self, *args, **kwargs):
            raise RuntimeError('down pack oom')

    monkeypatch.setattr(
        tm_mod,
        '_load_turbomind_channel',
        lambda: ((lambda: FusedLinear(), lambda **kw: None, lambda **kw: None, FakeHandle), None),
    )
    impl_fused = tm_mod.TurbomindMoeW4A16Impl(top_k=1, num_experts=2, hidden_dim=16, ffn_dim=16, group_size=16)
    with pytest.raises(RuntimeError, match='down pack oom'):
        impl_fused.update_weights(*_dummy_tensors())
    assert fused_handle.closed is True
    assert impl_fused._w13 is None and impl_fused._w_down is None and impl_fused._published is False


def test_w4a16_ready_event_per_stream_query_and_capture(monkeypatch):
    """T-C4-1: _ready_event waits once per stream, skips during capture, drops
    when query() is True, and sleep_release respects retire_sync and resets
    _published."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import TurbomindMoeW4A16Impl

    class FakeEvent:

        def __init__(self):
            self.ready = False
            self.waited = []

        def query(self):
            return self.ready

        def wait(self, stream):
            self.waited.append(stream.cuda_stream)

    class FakeHandle:

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    impl = TurbomindMoeW4A16Impl(top_k=1, num_experts=2, hidden_dim=16, ffn_dim=16, group_size=16)
    impl._w13 = FakeHandle()
    impl._w_down = FakeHandle()
    impl._linear = SimpleNamespace()
    impl._published = True
    event = FakeEvent()
    impl._ready_event = event

    state = {'stream': SimpleNamespace(cuda_stream=101), 'capturing': False}
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a, **k: state['stream'])
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: state['capturing'])

    x = torch.zeros(0, 16, dtype=torch.float16)
    w = torch.zeros(0, 1, dtype=torch.float32)
    ids = torch.zeros(0, 1, dtype=torch.long)

    assert impl.forward(x, w, ids).shape == (0, 16)
    assert impl.forward(x, w, ids).shape == (0, 16)
    assert event.waited == [101]

    state['stream'] = SimpleNamespace(cuda_stream=202)
    impl.forward(x, w, ids)
    assert event.waited == [101, 202]

    state['stream'] = SimpleNamespace(cuda_stream=303)
    state['capturing'] = True
    with pytest.raises(RuntimeError, match='CUDA graph capture'):
        impl.forward(x, w, ids)
    assert event.waited == [101, 202]

    state['capturing'] = False
    event.ready = True
    impl.forward(x, w, ids)
    assert impl._ready_event is None and impl._ready_waited_streams == set()
    assert event.waited == [101, 202]

    # 3D empty input returns 2D (0, hidden_dim).
    assert impl.forward(torch.zeros(2, 0, 16, dtype=torch.float16), w, ids).shape == (0, 16)

    # retire_sync=False skips device-wide synchronize and resets _published.
    sync_calls = []
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a, **k: sync_calls.append(True))
    impl._ready_event = FakeEvent()
    impl._ready_waited_streams.add(101)
    h13, hdown = impl._w13, impl._w_down
    impl.sleep_release(retire_sync=False)
    assert sync_calls == []
    assert h13.closed and hdown.closed
    assert impl._published is False and impl._ready_event is None and impl._ready_waited_streams == set()


def test_w4a16_support_reason_cached_per_device(monkeypatch):
    """T-C4-1: turbomind_moe_support_reason caches registry constraints by
    (group_size, probe_dtype, device) while checking each shape."""
    from types import SimpleNamespace

    import lmdeploy.pytorch.backends.cuda.tm_moe_modules as tm_mod
    import lmdeploy.turbomind.linear as tm_linear

    monkeypatch.setattr(tm_mod, '_MOE_PLAN_CONSTRAINTS_CACHE', {})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    dev = {'idx': 0}
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: dev['idx'])
    monkeypatch.setattr(turbomind, 'is_available', lambda: True)

    calls = []

    class FakeLinear:

        def get_weight_plan(self, **kwargs):
            calls.append((kwargs['dtype'], dev['idx']))
            return SimpleNamespace(shape_constraints=((16, 16), (16, 16)))

    monkeypatch.setattr(tm_linear, 'get_linear', lambda: FakeLinear())

    assert tm_mod.turbomind_moe_support_reason(128, 64, 4, 32, torch.float16) is None
    assert tm_mod.turbomind_moe_support_reason(128, 50, 4, 32, torch.float16) is not None
    assert len(calls) == 1

    dev['idx'] = 1
    assert tm_mod.turbomind_moe_support_reason(128, 64, 4, 32, torch.float16) is None
    assert len(calls) == 2

    assert tm_mod.turbomind_moe_support_reason(128, 64, 4, 32, torch.bfloat16) is None
    assert len(calls) == 3

    assert tm_mod.turbomind_moe_support_reason(128, 64, 4, 64, torch.bfloat16) is None
    assert len(calls) == 4


def test_w4a16_meta_init_to_empty_and_level2_sleep():
    """T-C5-2: meta-init does not swallow to_empty(), redirects CUDA target to
    CPU while preserving weight_loader, and level-2 sleep guards
    update_weights/sleep_wakeup."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.nn.moe.tm_w4a16 import FusedMoETmW4A16, TmMoeWeights

    layer = FusedMoETmW4A16.__new__(FusedMoETmW4A16)
    torch.nn.Module.__init__(layer)
    pack_calls = []
    layer.impl = SimpleNamespace(
        sleep_release=lambda retire_sync=True: None,
        update_weights=lambda *args: pack_calls.append(args),
    )
    layer.gate_up = TmMoeWeights(2, 8, 16, 8, 'gate_up', torch.device('meta'))
    layer.down = TmMoeWeights(2, 16, 8, 8, 'down', torch.device('meta'))

    assert layer.gate_up.cpu_resident is False and layer.down.cpu_resident is False
    layer.update_weights()
    assert pack_calls == []
    with pytest.raises(RuntimeError, match='empty or meta'):
        layer.sleep_wakeup()

    layer.to_empty(device='cuda')
    for weights in (layer.gate_up, layer.down):
        assert weights.cpu_resident is True
        assert all(p.device.type == 'cpu' for p in weights.parameters())
        assert all(getattr(p, 'weight_loader', None) == weights.weight_loader for p in weights.parameters())

    layer.to('cuda')
    assert layer.gate_up.qweight.device.type == 'cpu' and layer.down.qweight.device.type == 'cpu'

    layer.gate_up._loaded_parts = layer.gate_up._expected_keys()
    layer.down._loaded_parts = layer.down._expected_keys()
    layer.sleep_release(level=2, retire_sync=False)
    layer.to(device='meta', non_blocking=True)
    assert layer.gate_up.qweight.is_meta and layer.gate_up._loaded_parts == set()
    assert layer.gate_up.qweight.weight_loader == layer.gate_up.weight_loader
    layer.update_weights()
    assert pack_calls == []
    with pytest.raises(RuntimeError, match='empty or meta'):
        layer.sleep_wakeup()


def test_ep_combine_promotes_to_tp_reduce_dtype(monkeypatch):
    """T-C5-2: EP combine uses lmdeploy.pytorch.distributed.all_reduce and
    promotes to tp_reduce_dtype before casting back."""
    import lmdeploy.pytorch.distributed as dist
    from lmdeploy.pytorch.nn.moe.base import MoeType
    from lmdeploy.pytorch.nn.moe.tm_w4a16 import FusedMoETmW4A16

    layer = FusedMoETmW4A16.__new__(FusedMoETmW4A16)
    layer.ep = 2
    layer.all_reduce = True
    layer.ep_group = 'ep-group'

    seen_dtypes = []

    def fake_all_reduce(tensor, group=None):
        seen_dtypes.append((tensor.dtype, group))
        tensor.add_(2.0)

    monkeypatch.setattr(dist, 'all_reduce', fake_all_reduce)
    hidden = torch.ones((2, 4), dtype=torch.float16)
    out = layer.combine({'hidden_states': hidden, 'moe_type': MoeType.Default})['hidden_states']
    assert seen_dtypes == [(torch.float32, 'ep-group')]
    assert out.dtype == torch.float16
    assert torch.equal(out, torch.full((2, 4), 3.0, dtype=torch.float16))
