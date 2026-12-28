# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP whole-layer GDN implementation.

The M0 path uses an explicit per-token recurrence with the same BF16/FP32
materialization boundaries as the CUDA chunked/recurrent kernels.
"""
import os

import torch

from lmdeploy.pytorch import envs as _envs
from torch.nn import functional as F

try:
    import torch_npu
    _HAS_NPU = hasattr(torch_npu, 'npu_rms_norm')
except ImportError:
    torch_npu = None
    _HAS_NPU = False

# E2b: chunked (BT=64) pure-torch rewrite of the prefill branch (count > 1).
# Default on after gateB golden PASS (2026-12-18, near-tie margin verdict);
# ``NCP_GDN_CHUNK_PREFILL=0`` opts out to the per-token eager path.
_CHUNK_PREFILL_ENABLED = _envs.ncp_gdn_chunk_prefill

# prefill_chunk_recurrent_launch_cut (round 20261221_181226): batch the
# per-request chunked prefills of one forward into a single chunk loop with
# the request axis folded into the matmul batch, and cut the per-chunk stage
# count from ~10 device launches to 6 (hoisted q*Gexp / concatenated w|qG
# matmul, baddbmm output assembly). Cuts sequential chunk iterations R*x
# (R = requests per prefill phase) and per-chunk dispatches; prefill runs
# eager on Ascend, so host dispatch (~6.6us/op, 4236 ops per b4 layer-forward
# measured) is the dominant term. ``NCP_GDN_CHUNK_BATCHED=0`` restores the
# per-request loop.
_CHUNK_PREFILL_BATCHED = _envs.ncp_gdn_chunk_batched

# fla_npu.ops.ascendc prefill branch (round 20261222_080706): on the prefill
# (count > 1) path, replace the pure-torch chunked recurrent with the A3
# Ascend-C ``chunk_gated_delta_rule_fwd`` kernel. Default ON since the it120
# keep decision (2026-12-22); ``NCP_GDN_FLA_NPU=0`` restores the pure-torch
# chunked recurrent. Evidence: 6/6 flag-ON golden matrix total delta -2
# (real-b1 -2 both documented near-ties, margin_check POLICY_PASS 0.125
# logits/0.40%+0.56% vs policy 0.25/1.3%; real-b2 0, real-b4 +1, random-b1 0,
# random-b2 +2, random-b4 +2). The conv front-end and the decode path
# (incl. graph capture) are untouched. Overturns the 041945 round's
# "chunk_fwd does not write o" verdict: with the EZ0027 convention
# (cu_seqlens + chunk_indices paired, chunk_indices the host-flattened
# (seq, chunk) pair list) both o and final_state are written correctly
# (card5 probe_chunk_full2.py: o maxabs 2.0e-4..4.0e-4 vs fp32 reference).
_FLA_NPU_PREFILL_ENABLED = _envs.ncp_gdn_fla_npu
# Host-cut candidate (20261223_112111, default ON since 2026-12-23 card0 gate
# keep): cache the constant zero-centered output-norm gain
# ``weight.float() + 1.0`` per layer impl (identity+source-version keyed;
# works under torch.inference_mode(); bit-exact, gate parity proven).
_HOSTCUT_ENABLED = _envs.ncp_mudd_hostcut
# Cast-elimination candidate (it166, ``prefill_b1_gdn_cast_cache``, default
# OFF): prefill b1 is host-bound (site_attr_v3: 576 aten::to in GDN, 8.5ms
# CPU + 4.6ms device InplaceCopy) and the per-forward GDN cast chain is
# dominated by (a) four separate conv-window ``.float()`` upcasts of the
# same ``ext`` buffer and (b) a bf16 -> fp32 -> bf16 round trip on the
# GVA-expanded q/k/v just before ``_fla_npu_recurrent*`` re-casts them to
# bf16. The round trip is value-exact for bf16-valued inputs (documented in
# ``_fla_npu_recurrent``), so under ``NCP_GDN_CAST_CACHE=1`` the fp32
# detour is skipped on the fla_npu path (pure-torch chunked path keeps its
# fp32 inputs) and the four window casts merge into one upcast. No
# weight-derived caching is added here (already covered by
# ``_f32_weights`` / ``_out_norm_gain_cache``); per-step input/state-derived
# casts are intentionally NOT cached.
_CAST_ELIM_ENABLED = _envs.ncp_gdn_cast_cache
# prefill_b1_inplacecopy_fusion (round 20261223_094050 keep_candidate): single
# strided copy-casts replace .to(bf16)+contiguous staging pairs, an fp32
# ``ext_f`` replaces the bf16 ext + per-tap float casts. Bit-exact; gated for
# the paired card0 bench. Default flipped 0->1 on 2026-12-23 (it165): card0
# chain verdict KEEP_BAR_MET — golden parity vs gdncast (0,[]) both real/random-b1,
# prefill b1 167.734 ms = -9.32% vs tokendskip-ON ABAB median (>=5% bar) and
# under the 70% line (178.57). Evidence:
# runs/perf/prefillb1_abab_ipcopy_card0_verdict.json. NCP_INPLACECOPY_FUSION=0
# restores the pre-fusion staging path.
_INPLACE_FUSION_ENABLED = _envs.ncp_inplacecopy_fusion
try:
    from fla_npu.ops.ascendc import (
        npu_chunk_gated_delta_rule_fwd as _fla_chunk_fwd,
    )
except ImportError:  # pragma: no cover - fla_npu not installed
    _fla_chunk_fwd = None


_FLA_NPU_SUPPORTED_HEAD_DIMS = (64, 128)


def _fla_npu_available():
    return _FLA_NPU_PREFILL_ENABLED and _fla_chunk_fwd is not None


def _fla_npu_supported(query, key, value, out_dtype=None):
    """Geometry/dtype guard for the Ascend-C chunked-GDN op.

    The op rejects tiny test geometries (KD=VD=4 -> aclnn workspace error) and
    only supports bf16 outputs; fall back cleanly to ``_chunked_recurrent``.
    ``fla_npu.ops.ascendc`` is an optional third-party package whose kernel
    numerics/geometry support can drift across releases; the guard is the
    compatibility boundary, and any change to the pinned package must be
    re-gated by the golden/precision suite rather than assumed bit-identical.
    """
    if not _fla_npu_available() or out_dtype != torch.bfloat16:
        return False
    if key.ndim < 3 or value.ndim < 3 or query.ndim < 3:
        return False
    kd, vd = key.shape[-1], value.shape[-1]
    if kd != vd or kd not in _FLA_NPU_SUPPORTED_HEAD_DIMS:
        return False
    if query.shape[-1] != kd:
        return False
    if key.shape[-2] != query.shape[-2] or value.shape[-2] != key.shape[-2]:
        return False
    return True


# Chunk-diagonal masks are constant per (BT, device); build once.
_MASK_CACHE = {}


def _chunk_masks(bt: int, device):
    """Cached (idx, strict, incl) masks for a BT-chunk diagonal."""
    key = (bt, str(device))
    masks = _MASK_CACHE.get(key)
    if masks is None:
        idx = torch.arange(bt, device=device)
        strict = idx.view(-1, 1) > idx.view(1, -1)
        incl = idx.view(-1, 1) >= idx.view(1, -1)
        masks = (idx, strict, incl)
        _MASK_CACHE[key] = masks
    return masks


from ..gated_delta_chunk import (
    GatedDeltaChunkImpl,
    GatedDeltaDecodeMetadata,
)
from .graph_utils import stream_capturing

# Decode-capture state IO (gather/where/scatter chain -> fused triton
# gather/scatter). Pure data movement, bit-exact by construction.
# NOTE(2026-12-21, decode_b16_copychain_fusion worker): the triton kernels
# abort with a vector-core exception on this CANN build (reproduces even in
# minimal no-mask gather variants; existing pool_source kernel works), so the
# default is OFF and the aclnn chain stays the live path until debugged.
# ``NCP_GDN_STATE_TRITON=1`` re-enables the fused path (graph mode only).
_STATE_IO_TRITON_ENABLED = _envs.ncp_gdn_state_triton
# 2026-12-26: default restored to the fused fast path after precision hardening.
# gdn_decode_batched_state conv taps now accumulate pairwise like torch
# `.sum(-1)` (fixing a 1-ulp conv-order drift that flipped LeetCode ::32/::60);
# 4-card LeetCode: 35/180 (-0.56pp <1pp), 82.5s vs baseline 87.9s.
# Set NCP_GDN_RECURRENT_MATH_TRITON=0 for the generic torch-math fallback
# (keeps bit-exact state_io gather/scatter; 35/180 but ~112s on LeetCode).
_RECURRENT_MATH_TRITON = _envs.ncp_gdn_recurrent_math_triton
try:
    from ...kernels.ascend.triton_ops.gdn_state_io import (
        gather_masked_rows as _gather_masked_rows,
        scatter_masked_rows as _scatter_masked_rows,
    )
    try:
        from ...kernels.ascend.triton_ops.gdn_decode_fused import (
            gdn_decode_fused_update as _gdn_decode_fused_update,
        )
    except ImportError:  # pragma: no cover - non-NPU / no-triton environments
        _gdn_decode_fused_update = None
except ImportError:  # pragma: no cover - non-NPU / no-triton environments
    _gather_masked_rows = None
    _scatter_masked_rows = None
    _gdn_decode_fused_update = None

# b32_bundled_tail_cleanup_20261226: skip the dead GtScalar+Clip mask
# kernels on the fused batched decode fast path (slots are contractually >=0).
_BUNDLED_TAIL = _envs.ncp_bundled_tail


def _state_io_triton_enabled():
    return _STATE_IO_TRITON_ENABLED and _gather_masked_rows is not None


# small_op_gdn_frontend_cleanup (round 20261222_104046): decode-capture
# front/back-end PyTorch small-op cleanup, applied ONLY on the triton
# state-io branch (graph decode): fp32 weight precache (conv_weight /
# dt_bias / neg_exp_a_log), qkv bf16 passed straight to the fused triton
# math kernel (in-kernel upcast, values identical), ``core_rows.copy_``
# replaced by a single cast, and the conv+silu+unit_l2+GVA front-end fused
# into one triton kernel. Default OFF; ``NCP_GDN_DECODE_SMALL_OP=1`` enables.
_DECODE_SMALL_OP = _envs.ncp_gdn_decode_small_op
try:
    from ...kernels.ascend.triton_ops.gdn_decode_frontend import (
        gdn_conv_silu_norm as _gdn_conv_silu_norm,
    )
except ImportError:  # pragma: no cover - non-NPU / no-triton environments
    _gdn_conv_silu_norm = None


def _small_op_enabled():
    return _DECODE_SMALL_OP and _gdn_conv_silu_norm is not None


# gdn_batched_state_kernel (round 20261222_122909): single fused per-layer
# decode kernel on the graph-capture path. One triton kernel does the conv
# front-end (conv+silu+unit_l2+GVA), single-pass in-place recurrent-state
# update (state bank read ONCE instead of twice in gdn_decode_fused) and the
# conv-history write-back, writing ``core_rows`` bf16 directly. Replaces the
# conv gather/scatter, ~14 frontend small ops, two-pass state math and core
# cast per GDN layer. Default OFF; ``NCP_GDN_BATCHED_STATE_KERNEL=1`` enables.
# Numerics: same rounding boundaries as the triton state-io branch; state
# math reduction order differs at ~1e-6 relative fp32 (declared tolerance).
_BATCHED_STATE_KERNEL = _envs.ncp_gdn_batched_state_kernel
try:
    from ...kernels.ascend.triton_ops.gdn_decode_batched_state import (
        gdn_decode_batched_state_update as _gdn_decode_batched_state_update,
    )
except ImportError:  # pragma: no cover - non-NPU / no-triton environments
    _gdn_decode_batched_state_update = None


def _batched_state_enabled():
    return _BATCHED_STATE_KERNEL and _gdn_decode_batched_state_update is not None


def _neg_exp_a_log(weights):
    if weights.neg_exp_a_log is not None:
        return weights.neg_exp_a_log.float()
    return -weights.a_log.float().exp()


_UNIT_L2_EPS = 1e-6  # shared by _unit_l2 and the fused triton front-end


def _unit_l2(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().sum(-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype)


def _unit_lower_inv(A: torch.Tensor) -> torch.Tensor:
    """Inverse of ``I + A`` for batched strictly-lower-triangular ``A``.

    ``A``: [N, L, L] fp32 with L a power of two. Block-doubling (pure matmul,
    no LU/triangular-solve dispatch): merging ``[[P, 0], [R, Q]]`` gives
    ``[[P^-1, 0], [-Q^-1 R P^-1, Q^-1]]`` for unit lower triangular blocks.
    """
    *lead, L, _ = A.shape    # 1x1 unit lower blocks are the identity.
    N = A.numel() // (L * L)
    A = A.reshape(N, L, L)
    X = torch.ones((N, L, 1, 1), dtype=A.dtype, device=A.device)
    b = 1
    while b < L:
        nb = L // (2 * b)
        # R: the strict-lower bxb blocks coupling superblock rows [b:2b] to
        # their OWN columns [0:b] — both dims must be blocked per superblock.
        R = A.view(N, nb, 2 * b, nb, 2 * b)[:, :, b:, :, :b]
        R = R.permute(0, 1, 3, 2, 4).diagonal(dim1=1, dim2=2)
        R = R.permute(0, 3, 1, 2).contiguous()             # [N, nb, b, b]
        Pi = X[:, 0::2]
        Qi = X[:, 1::2]
        Ri = -(Qi @ (R @ Pi))
        # Block-diagonal merge via cat (launch-cut): the zeros+slice-assign
        # form cost ~1.4-3.2ms per iteration at [N=2048, 64, 64] (strided
        # aclnn copy dispatch); the cat tree produces the identical layout
        # in ~0.05ms, same values -> bit-exact result.
        Z = Pi.new_zeros((N, nb, b, b))
        X = torch.cat((torch.cat((Pi, Z), -1), torch.cat((Ri, Qi), -1)), -2)
        b *= 2
    return X.reshape(*lead, L, L)


def _refresh_f32(value, cache):
    if value is None:
        return None
    target = value.detach().to(dtype=torch.float32)
    if (isinstance(cache, torch.Tensor) and cache.shape == target.shape
            and cache.dtype == torch.float32 and cache.device == target.device):
        cache.copy_(target)
        return cache
    return target.to(dtype=torch.float32, copy=True)


class DefaultGatedDeltaChunkImpl(GatedDeltaChunkImpl):
    def __init__(self, spec):
        self.spec = spec
        self.key_width = spec.num_key_heads * spec.key_head_dim
        self.value_width = spec.num_value_heads * spec.value_head_dim
        self.split_sizes = (self.key_width, self.key_width, self.value_width, self.value_width,
                            spec.num_value_heads, spec.num_value_heads)
        # small-op round: fp32 precache of the static weight-derived tensors
        # (see ``_f32_weights``). One entry per impl (== per layer), refreshed
        # in place by ``prepare_weights`` on every weight reload.
        self._f32_weights_cache = None
        self._out_norm_gain_f32 = None

    def prepare_weights(self, weights):
        conv_src = weights.convolution.detach().to(dtype=torch.float32)
        dt_src = weights.dt_bias.detach().to(dtype=torch.float32)
        if weights.neg_exp_a_log is not None:
            neg_src = weights.neg_exp_a_log.detach().to(dtype=torch.float32)
        else:
            neg_src = -weights.a_log.detach().to(dtype=torch.float32).exp()
        cached = self._f32_weights_cache
        if (cached is not None and cached[1].shape == conv_src.shape
                and cached[2].shape == dt_src.shape and cached[3].shape == neg_src.shape
                and cached[1].device == conv_src.device):
            conv_f32, dt_f32, neg_f32, conv_t = cached[1], cached[2], cached[3], cached[4]
            conv_f32.copy_(conv_src)
            dt_f32.copy_(dt_src)
            neg_f32.copy_(neg_src)
            conv_t.copy_(conv_f32.t())
        else:
            conv_f32 = conv_src.to(dtype=torch.float32, copy=True)
            dt_f32 = dt_src.to(dtype=torch.float32, copy=True)
            neg_f32 = neg_src.to(dtype=torch.float32, copy=True)
            conv_t = conv_f32.t().contiguous()
        self._f32_weights_cache = ('prepared', conv_f32, dt_f32, neg_f32, conv_t)
        # Preserve the eager fp32 add order: src.float() + 1.0.
        self._out_norm_gain_f32 = _refresh_f32(
            weights.output_norm.detach().float() + 1.0, self._out_norm_gain_f32)

    def _f32_weights(self, weights):
        """Return prepared fp32 conv_weight / dt_bias / neg_exp_a_log.

        Caches are refreshed explicitly by ``prepare_weights`` after every
        weight load/reload; no ``_version``/``data_ptr`` heuristics (stale
        under ``inference_mode``/``param.data.copy_``).
        """
        cached = self._f32_weights_cache
        if cached is None:
            self.prepare_weights(weights)
            cached = self._f32_weights_cache
        return cached[1], cached[2], cached[3]

    def _project(self, q, k, v, weights):
        sides = weights.projection.split(self.split_sizes, dim=0)
        q_proj = F.linear(q, sides[0])
        k_proj = F.linear(k, sides[1])
        v_proj = F.linear(v, sides[2])
        z_proj = F.linear(q, sides[3])
        beta_proj = F.linear(q, sides[4])
        alpha_proj = F.linear(q, sides[5])
        return q_proj, k_proj, v_proj, z_proj, beta_proj, alpha_proj

    def _finish(self, core, z, weights):
        dtype = core.dtype
        values = core.float()
        gain = (self._out_norm_gain_f32 if self._out_norm_gain_f32 is not None
                else weights.output_norm.float() + 1.0)
        if _HAS_NPU and values.is_npu:
            # Fused fp32 RMSNorm: y = x * rsqrt(mean(x^2) + eps) * gamma.
            # gain is [value_head_dim] (zero-centered) and broadcasts over the
            # last axis, which is the shape aclnnRmsNorm expects for gamma.
            norm = torch_npu.npu_rms_norm(values, gain, self.spec.norm_eps)[0].to(dtype)
        else:
            inv_rms = torch.rsqrt(values.square().mean(-1, keepdim=True) + self.spec.norm_eps)
            norm = (values * inv_rms * gain).to(dtype)
        hidden = (norm.float() * F.silu(z.float())).to(dtype)
        flat = hidden.reshape(hidden.shape[0], -1)
        return F.linear(flat, weights.output)

    def _fla_npu_recurrent(self, query, key, value, beta, g, s0, query_scale,
                           out_dtype):
        """fla_npu.ops.ascendc ``chunk_gated_delta_rule_fwd`` variant of
        ``_chunked_recurrent`` (``NCP_GDN_FLA_NPU=1``).

        Same contract: query/key [T, H, K], value [T, H, V], beta/g [T, H]
        (g fp32 log-decay), s0 [H, V, K] fp32 or None. Returns (core
        [T, H, V] out_dtype, final state [H, V, K] fp32).

        Inputs carry bf16-valued data (unit-l2 / conv output / post-sigmoid
        beta were all materialized in bf16), so the fp32 -> bf16 recast for
        the kernel is exact. Tail padding (T % BT) is inert: zero
        q/k/v/beta rows contribute nothing to (I+A)^-1, vn or the state
        update, and g=0 keeps the chunk decay at 1. cu_seqlens and
        chunk_indices are passed paired (EZ0027); prefill only runs eager
        on Ascend, so host-side index lists are graph-capture safe.
        """
        BT = 64
        T, H, K = key.shape
        V = value.shape[-1]
        NT = (T + BT - 1) // BT
        Tp = NT * BT
        if Tp != T:
            query = F.pad(query, (0, 0, 0, 0, 0, Tp - T))
            key = F.pad(key, (0, 0, 0, 0, 0, Tp - T))
            value = F.pad(value, (0, 0, 0, 0, 0, Tp - T))
            beta = F.pad(beta, (0, 0, 0, Tp - T))
            g = F.pad(g, (0, 0, 0, Tp - T))
        if _INPLACE_FUSION_ENABLED:
            # Single strided copy-cast per input replaces the
            # ``.to(bf16) + transpose().contiguous()`` pair (bit-exact: copy_
            # performs the same fp32 -> bf16 widening while gathering the
            # layout).
            q_bf = query.new_empty((1, H, Tp, K), dtype=torch.bfloat16)
            k_bf = key.new_empty((1, H, Tp, K), dtype=torch.bfloat16)
            v_bf = value.new_empty((1, H, Tp, V), dtype=torch.bfloat16)
            q_bf.copy_(query.transpose(0, 1).unsqueeze(0))
            k_bf.copy_(key.transpose(0, 1).unsqueeze(0))
            v_bf.copy_(value.transpose(0, 1).unsqueeze(0))
        else:
            q_bf = query.to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()
            k_bf = key.to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()
            v_bf = value.to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()
        beta_bf = beta.to(torch.bfloat16).unsqueeze(0)
        s0_k = None
        if s0 is not None:
            s0_k = s0.transpose(-1, -2).contiguous().unsqueeze(0)  # [1,H,K,V]
        ci = []
        for c in range(NT):
            ci.extend((0, c))
        res = _fla_chunk_fwd(q_bf, k_bf, v_bf, g.unsqueeze(0), beta_bf,
                             initial_state=s0_k, output_final_state=True,
                             chunk_size=BT, cu_seqlens=[0, Tp],
                             chunk_indices=ci, scale=query_scale,
                             layout='BNSD', use_exp2=False,
                             state_v_first=False)
        o = res[0][0][:T]                                          # [T,H,V] (BSHD out)
        final = res[1][0].transpose(-1, -2)                        # [H,V,K] fp32
        return o.to(out_dtype), final

    def _fla_npu_recurrent_b(self, query, key, value, beta, g, s0,
                             query_scale, out_dtype):
        """R-way varlen ``_fla_npu_recurrent``: one kernel call over R
        requests, mirroring ``_chunked_recurrent_b``'s contract.

        query/key: [R*Tp, H, K], value: [R*Tp, H, V] (request-major, each
        request padded to Tp with inert rows), beta/g: [R*Tp, H], s0:
        [R, H, V, K] fp32. Returns (core [R*Tp, H, V] out_dtype,
        final [R, H, V, K] fp32).
        """
        BT = 64
        RT, H, K = key.shape
        V = value.shape[-1]
        R = s0.shape[0]
        Tp = RT // R
        NT = Tp // BT
        if _INPLACE_FUSION_ENABLED:
            # Single strided copy-cast per input (see _fla_npu_recurrent).
            q_bf = query.new_empty((1, H, RT, K), dtype=torch.bfloat16)
            k_bf = key.new_empty((1, H, RT, K), dtype=torch.bfloat16)
            v_bf = value.new_empty((1, H, RT, V), dtype=torch.bfloat16)
            q_bf.copy_(query.transpose(0, 1).unsqueeze(0))
            k_bf.copy_(key.transpose(0, 1).unsqueeze(0))
            v_bf.copy_(value.transpose(0, 1).unsqueeze(0))
        else:
            q_bf = query.to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()
            k_bf = key.to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()
            v_bf = value.to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()
        beta_bf = beta.to(torch.bfloat16).unsqueeze(0)
        s0_k = s0.transpose(-1, -2).contiguous()                   # [R,H,K,V]
        ci = []
        cu = [0]
        for r in range(R):
            for c in range(NT):
                ci.extend((r, c))
            cu.append((r + 1) * Tp)
        res = _fla_chunk_fwd(q_bf, k_bf, v_bf, g.unsqueeze(0), beta_bf,
                             initial_state=s0_k, output_final_state=True,
                             chunk_size=BT, cu_seqlens=cu, chunk_indices=ci,
                             scale=query_scale, layout='BNSD', use_exp2=False,
                             state_v_first=False)
        o = res[0][0]                                              # [R*Tp,H,V] (BSHD out)
        final = res[1].transpose(-1, -2)                           # [R,H,V,K]
        return o.to(out_dtype), final

    def _chunked_recurrent(self, query, key, value, beta, g, s0, query_scale, out_dtype):
        """Chunked (BT=64) delta rule over one request, pure torch fp32 math.

        Mirrors kernels/ascend/triton_ops/fla/prefill/chunk.py semantics:
        chunk-local cumsum -> scaled_dot_kkt -> unit-lower inverse ->
        recompute w/u -> chunked h recurrence -> chunk_fwd_o. Kept fully in
        fp32 (closer to the eager per-token fp32 accumulation than the bf16
        Triton tile path). Declared non-bit-exact: fp32 accumulation order is
        reordered vs the per-token reference.

        query/key: [T, H, K], value: [T, H, V], beta/g: [T, H] (g is the log
        decay, i.e. ``decay_g``), s0: [H, V, K] fp32 or None.
        Returns (core [T, H, V] out_dtype, final state [H, V, K] fp32).
        """
        BT = 64
        T, H, K = key.shape
        V = value.shape[-1]
        dev = key.device
        NT = (T + BT - 1) // BT
        Tp = NT * BT
        if Tp != T:
            pad_q = query.new_zeros((Tp, H, K))
            pad_q[:T] = query
            pad_k = key.new_zeros((Tp, H, K))
            pad_k[:T] = key
            pad_v = value.new_zeros((Tp, H, V))
            pad_v[:T] = value
            pad_b = beta.new_zeros((Tp, H))
            pad_b[:T] = beta
            pad_g = g.new_zeros((Tp, H))
            pad_g[:T] = g
        else:
            pad_q, pad_k, pad_v, pad_b, pad_g = query, key, value, beta, g

        q4 = pad_q.view(NT, BT, H, K).transpose(1, 2)   # [NT, H, BT, K]
        k4 = pad_k.view(NT, BT, H, K).transpose(1, 2)
        v4 = pad_v.view(NT, BT, H, V).transpose(1, 2)   # [NT, H, BT, V]
        b4 = pad_b.view(NT, BT, H).transpose(1, 2)      # [NT, H, BT]
        # Local (within-chunk) inclusive cumsum of the log decay.
        G = pad_g.view(NT, BT, H).transpose(1, 2).cumsum(-1)   # [NT, H, BT]
        Gexp = G.exp()
        idx, strict, incl = _chunk_masks(BT, dev)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        # Mask the upper triangle BEFORE exp: a fast-decay head can make
        # G_i - G_j > 0 there and overflow to inf before the later mask.
        Gdiff_e = torch.where(incl, diff, torch.zeros_like(diff)).exp()
        Gdiff_e = Gdiff_e.masked_fill(~incl, 0.0)
        A = (k4 @ k4.transpose(-1, -2)) * Gdiff_e * b4.unsqueeze(-1)
        A = A.masked_fill(~strict, 0.0)
        Tinv = _unit_lower_inv(A)                              # (I + A)^-1

        kb = k4 * (b4 * Gexp).unsqueeze(-1)
        w = Tinv @ kb                                          # [NT, H, BT, K]
        u = Tinv @ (v4 * b4.unsqueeze(-1))                     # [NT, H, BT, V]

        decay_last = G[..., -1:].exp()                         # [NT, H, 1]
        decay_in = (G[..., -1:] - G).exp()                     # [NT, H, BT]

        if s0 is not None:
            s = s0.float().clone()
        else:
            s = torch.zeros((H, V, K), dtype=torch.float32, device=dev)
        # Ao depends only on chunk-local quantities; hoisted out of the
        # recurrence loop (identical math and op order to the old post-loop Ao).
        Ao = (q4 @ k4.transpose(-1, -2)) * Gdiff_e
        Ao = Ao.masked_fill(~incl, 0.0)
        # Copy-assembly elimination (prefill_residual_flag1vect): the old loop
        # snapshotted the pre-update state into h_pre [NT, H, K, V] and
        # v_new_all [NT, H, BT, V] with 2 slice-copy_ dispatches per chunk
        # (32 copies/layer/forward at BT=64; ~12% of all aclnnInplaceCopy in
        # prefill b1-1024). Both consumers read the live ``s`` view instead:
        # qh uses the pre-update state within the same iteration, and Ao[c] @
        # vn consumes vn immediately. fla chunk_delta_h convention kept: vn is
        # UNDECAYED (the exp(G_last - G) decay applies only to the state
        # update; Ao already carries exp(G_i - G_j) so feeding it a decayed vn
        # would double-decay the intra-chunk term). Only the per-chunk output
        # is retained (one stack at the end). Op-level bit-exact vs the old
        # assembly on NPU (T in {1,63,64,65,127,512,1024}, s0 present/absent:
        # bf16 output AND final fp32 state torch.equal) and on CPU.
        o_chunks = [None] * NT
        for c in range(NT):
            st = s.transpose(-1, -2)                       # pre-update state
            vn = u[c] - w[c] @ st                          # [H, BT, V]
            o_c = q4[c] @ st * Gexp[c].unsqueeze(-1) + Ao[c] @ vn
            o_chunks[c] = o_c
            s.mul_(decay_last[c].unsqueeze(-1))
            s.add_((vn * decay_in[c].unsqueeze(-1)).transpose(-1, -2) @ k4[c])

        o = torch.stack(o_chunks, 0) * query_scale
        o = o.transpose(1, 2).reshape(Tp, H, V)[:T]
        return o.to(out_dtype), s

    def _chunked_recurrent_b(self, query, key, value, beta, g, s0, query_scale,
                             out_dtype):
        """R-way batched ``_chunked_recurrent``.

        query/key: [R, T, H, K], value: [R, T, H, V], beta/g: [R, T, H],
        s0: [R, H, V, K] fp32 (zeros for fresh requests). The per-request
        chunk recurrences are independent, so the sequential loop runs once
        over the shared chunk axis with the request axis folded into the
        matmul batch: R requests x NT chunks collapse to NT sequential steps
        (b4: 64 -> 16 per layer). Per-chunk stage count also drops from ~10
        launches to 6: q*Gexp is hoisted and concatenated with w into one
        [2BT, K] matmul, and the output assembly uses one baddbmm.

        Numerics: identical math per request with fp32 accumulation order
        reordered within the chunk loop (same declared non-bit-exact class as
        ``_chunked_recurrent``); op-level diff vs the per-request path is
        gated in the candidate test. Zero padding beyond a request's real
        length is inert (beta=0/k=0/q=0 rows contribute nothing to state or
        output; g=0 keeps the chunk decay unchanged).
        """
        BT = 64
        R, T, H, K = key.shape
        V = value.shape[-1]
        dev = key.device
        NT = (T + BT - 1) // BT
        Tp = NT * BT
        if Tp != T:
            pad_q = query.new_zeros((R, Tp, H, K))
            pad_q[:, :T] = query
            pad_k = key.new_zeros((R, Tp, H, K))
            pad_k[:, :T] = key
            pad_v = value.new_zeros((R, Tp, H, V))
            pad_v[:, :T] = value
            pad_b = beta.new_zeros((R, Tp, H))
            pad_b[:, :T] = beta
            pad_g = g.new_zeros((R, Tp, H))
            pad_g[:, :T] = g
        else:
            pad_q, pad_k, pad_v, pad_b, pad_g = query, key, value, beta, g

        q4 = pad_q.view(R, NT, BT, H, K).permute(1, 0, 3, 2, 4)   # [NT,R,H,BT,K]
        k4 = pad_k.view(R, NT, BT, H, K).permute(1, 0, 3, 2, 4)
        v4 = pad_v.view(R, NT, BT, H, V).permute(1, 0, 3, 2, 4)   # [NT,R,H,BT,V]
        b4 = pad_b.view(R, NT, BT, H).permute(1, 0, 3, 2)         # [NT,R,H,BT]
        G = pad_g.view(R, NT, BT, H).permute(1, 0, 3, 2).cumsum(-1)
        Gexp = G.exp()
        _idx, strict, incl = _chunk_masks(BT, dev)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        Gdiff_e = torch.where(incl, diff, torch.zeros_like(diff)).exp()
        Gdiff_e = Gdiff_e.masked_fill(~incl, 0.0)
        A = (k4 @ k4.transpose(-1, -2)) * Gdiff_e * b4.unsqueeze(-1)
        A = A.masked_fill(~strict, 0.0)
        Tinv = _unit_lower_inv(A)                                 # (I + A)^-1

        kb = k4 * (b4 * Gexp).unsqueeze(-1)
        w = Tinv @ kb                                             # [NT,R,H,BT,K]
        u = Tinv @ (v4 * b4.unsqueeze(-1))                        # [NT,R,H,BT,V]

        decay_last = G[..., -1:].exp()                            # [NT,R,H,1]
        decay_in = (G[..., -1:] - G).exp()                        # [NT,R,H,BT]

        s = s0                                                    # [R,H,V,K] fp32
        Ao = (q4 @ k4.transpose(-1, -2)) * Gdiff_e
        Ao = Ao.masked_fill(~incl, 0.0)
        WQ = torch.cat((w, q4 * Gexp.unsqueeze(-1)), dim=-2)      # [NT,R,H,2BT,K]
        o_chunks = [None] * NT
        for c in range(NT):
            st = s.transpose(-1, -2)                              # [R,H,K,V]
            tmp = WQ[c] @ st                                      # [R,H,2BT,V]
            vn = u[c] - tmp[:, :, :BT]                            # [R,H,BT,V]
            o_c = torch.baddbmm(tmp[:, :, BT:].reshape(R * H, BT, V),
                                Ao[c].reshape(R * H, BT, BT),
                                vn.reshape(R * H, BT, V)).view(R, H, BT, V)
            o_chunks[c] = o_c
            s.mul_(decay_last[c].view(R, H, 1, 1))
            s.add_((vn * decay_in[c].unsqueeze(-1)).transpose(-1, -2) @ k4[c])

        o = torch.stack(o_chunks, 0)                              # [NT,R,H,BT,V]
        o = o.permute(1, 0, 3, 2, 4).reshape(R * Tp, H, V) * query_scale
        return o.to(out_dtype), s

    @staticmethod
    def _prefill_batch_skewed(counts) -> bool:
        """True when padding requests to max(count) inflates work >2x.

        Compare against the per-request chunked path's own padding: that path
        rounds every request to a multiple of BT=64 as well, so short uniform
        requests (e.g. 64x16 warmup or mixed chunked-prefill groups) must not
        be treated as skewed merely because their raw sum is below ``R * Tp``.
        """
        if not counts:
            return False
        tp = ((max(counts) + 63) // 64) * 64
        padded_sum = sum(((count + 63) // 64) * 64 for count in counts)
        return len(counts) * tp > 2 * padded_sum

    def _prefill_chunked_batched(self, raw, beta, decay_g, conv_weight,
                                 conv_state, recurrent_state, requests,
                                 core_rows, out_dtype):
        """Batched ``_prefill_chunked`` over the prefill requests of one
        forward. The conv front-end keeps the per-row fp32 accumulation order
        (bit-exact vs the per-request path); the recurrent runs through
        ``_chunked_recurrent_b`` (declared non-bit-exact, same class as E2b).

        ``requests``: list of (slot, start, offset, count) with count > 1.
        Requests with slot == 0 or start == 0 start from zero conv/recurrent
        state; requests with slot > 0 write the new states back. Requests with
        mid-request checkpoint targets are excluded by the caller.
        """
        spec = self.spec
        nk = spec.num_key_heads
        nv = spec.num_value_heads
        kd = spec.key_head_dim
        vd = spec.value_head_dim
        ratio = nv // nk
        key_width = self.key_width
        channels = raw.shape[-1]
        history_len = conv_state.size(-1)
        BT = 64
        dev = raw.device
        R = len(requests)

        counts = [rq[3] for rq in requests]
        Tp = (max(counts) + BT - 1) // BT * BT
        aligned = all(c == Tp for c in counts)
        contiguous_rows = (aligned
                           and all(requests[i][2] == i * Tp for i in range(R)))

        gather_rows = [r for r, (slot, start, _o, _c) in enumerate(requests)
                       if slot > 0 and start != 0]
        write_rows = [r for r, (slot, _s, _o, _c) in enumerate(requests)
                      if slot > 0]

        # ---- batched conv front-end ----
        if contiguous_rows:
            rows = raw[:R * Tp].view(R, Tp, channels)
        else:
            rows = raw.new_zeros((R, Tp, channels))
            for r, (_slot, _start, offset, count) in enumerate(requests):
                rows[r, :count] = raw[offset:offset + count]
        hist = torch.zeros((R, history_len, channels), dtype=raw.dtype,
                           device=dev)
        if gather_rows:
            g_idx = torch.tensor(gather_rows, dtype=torch.long, device=dev)
            g_slot = torch.tensor([requests[r][0] for r in gather_rows],
                                  dtype=torch.long, device=dev)
            hist[g_idx] = conv_state[g_slot].transpose(1, 2)
        ext = torch.cat((hist, rows), dim=1)                      # [R,3+Tp,C]
        if _CAST_ELIM_ENABLED:
            # One upcast of ``ext`` replaces the four per-window ``.float()``
            # kernels (bit-exact: identical fp32 values, sliced views;
            # ``ext[:, history_len:history_len + Tp]`` is ``rows``).
            ext_f = ext.float()
            acc = (ext_f[:, :Tp] * conv_weight[:, 0]
                   + ext_f[:, 1:Tp + 1] * conv_weight[:, 1]
                   + ext_f[:, 2:Tp + 2] * conv_weight[:, 2]
                   + ext_f[:, history_len:history_len + Tp] * conv_weight[:, 3])
        else:
            acc = (ext[:, :Tp].float() * conv_weight[:, 0]
                   + ext[:, 1:Tp + 1].float() * conv_weight[:, 1]
                   + ext[:, 2:Tp + 2].float() * conv_weight[:, 2]
                   + rows.float() * conv_weight[:, 3])
        convolved = (acc * torch.sigmoid(acc)).to(out_dtype)
        if aligned:
            new_hist = ext[:, Tp:Tp + history_len].transpose(1, 2).contiguous()
        else:
            new_hist = torch.empty((R, channels, history_len),
                                   dtype=raw.dtype, device=dev)
            for r, (_slot, _start, _offset, count) in enumerate(requests):
                new_hist[r] = ext[r, count:count + history_len].transpose(0, 1)

        qk = convolved[:, :, :2 * key_width].reshape(R * Tp, 2 * nk, kd)
        qk = _unit_l2(qk)
        query, key = qk.split(nk, dim=1)
        # fla_npu consumes the bf16 GVA-expanded tensors directly (skipping
        # the fp32 detour is value-exact, see ``_fla_npu_recurrent``); the
        # pure-torch chunked path still requires fp32 inputs.
        query = query.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            R * Tp, nv, kd)
        key = key.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            R * Tp, nv, kd)
        value = convolved[:, :, 2 * key_width:].reshape(R * Tp, nv, vd)
        use_fla = _fla_npu_supported(query, key, value, out_dtype)
        _to_fla = _CAST_ELIM_ENABLED and use_fla
        if not _to_fla:
            query = query.float()
            key = key.float()
            value = value.float()

        if contiguous_rows:
            beta_b = beta[:R * Tp].view(R, Tp, nv)
            g_b = decay_g[:R * Tp].view(R, Tp, nv)
        else:
            beta_b = beta.new_zeros((R, Tp, nv))
            g_b = decay_g.new_zeros((R, Tp, nv))
            for r, (_slot, _start, offset, count) in enumerate(requests):
                beta_b[r, :count] = beta[offset:offset + count]
                g_b[r, :count] = decay_g[offset:offset + count]

        s0 = torch.zeros((R, nv, vd, kd), dtype=torch.float32, device=dev)
        if gather_rows:
            s0[g_idx] = recurrent_state[g_slot].float()

        if use_fla:
            core, final = self._fla_npu_recurrent_b(
                query, key, value, beta_b.view(R * Tp, nv),
                g_b.view(R * Tp, nv), s0, spec.key_head_dim ** -0.5,
                out_dtype)
        else:
            core, final = self._chunked_recurrent_b(
                query.view(R, Tp, nv, kd), key.view(R, Tp, nv, kd),
                value.view(R, Tp, nv, vd), beta_b, g_b, s0,
                spec.key_head_dim ** -0.5, out_dtype)

        for r, (_slot, _start, offset, count) in enumerate(requests):
            core_rows[offset:offset + count] = core[r * Tp:r * Tp + count]
        if write_rows:
            for r in write_rows:
                slot = requests[r][0]
                conv_state[slot].copy_(new_hist[r])
                recurrent_state[slot].copy_(
                    final[r].to(recurrent_state.dtype))

    def _prefill_chunked(self, raw, beta, decay_g, conv_weight, conv_state,
                         recurrent_state, slot, start, offset, count,
                         core_rows, out_dtype):
        """Batched conv + chunked recurrent for one prefill (count > 1) request.

        The depthwise conv reproduces the eager per-token fp32 accumulation
        order elementwise (h0*w0 + h1*w1 + h2*w2 + raw*w3, left to right), so
        it is bit-exact vs the eager branch; only the recurrent part reorders
        fp32 accumulation (declared non-bit-exact, see E2b proposal).
        """
        spec = self.spec
        nk = spec.num_key_heads
        nv = spec.num_value_heads
        kd = spec.key_head_dim
        vd = spec.value_head_dim
        ratio = nv // nk
        key_width = self.key_width
        channels = raw.shape[-1]
        history_len = conv_state.size(-1)

        init_hist = conv_state[slot] if (slot > 0 and start != 0) else None
        s0 = recurrent_state[slot].float() if init_hist is not None else None

        rows = raw[offset:offset + count]
        if _INPLACE_FUSION_ENABLED:
            # fp32 ``ext`` built by two cast-copies: the four per-tap
            # ``.float()`` casts of the eager chain are overlapping slices of
            # this one tensor (bit-exact: bf16 -> fp32 widening is exact, so
            # cast-then-slice == slice-then-cast, and
            # ``ext_f[history_len:history_len + count]`` equals ``rows.float()``
            # by construction). One [count+3, C] copy pair replaces a bf16
            # staging copy plus four full-width fp32 casts.
            ext_f = raw.new_empty((count + history_len, channels),
                                  dtype=torch.float32)
            ext_f[:history_len] = init_hist.transpose(0, 1) if init_hist is not None else 0
            ext_f[history_len:] = rows
            acc = (ext_f[:count] * conv_weight[:, 0]
                   + ext_f[1:count + 1] * conv_weight[:, 1]
                   + ext_f[2:count + 2] * conv_weight[:, 2]
                   + ext_f[history_len:history_len + count]
                   * conv_weight[:, 3])
        else:
            ext = raw.new_empty((count + history_len, channels))
            ext[:history_len] = init_hist.transpose(0, 1) if init_hist is not None else 0
            ext[history_len:] = rows
            if _CAST_ELIM_ENABLED:
                # One upcast of ``ext`` replaces the four per-window ``.float()``
                # kernels (bit-exact: identical fp32 values, sliced views;
                # ``ext[history_len:history_len + count]`` is ``rows``).
                ext_f = ext.float()
                acc = (ext_f[:count] * conv_weight[:, 0]
                       + ext_f[1:count + 1] * conv_weight[:, 1]
                       + ext_f[2:count + 2] * conv_weight[:, 2]
                       + ext_f[history_len:history_len + count]
                       * conv_weight[:, 3])
            else:
                acc = (ext[:count].float() * conv_weight[:, 0]
                       + ext[1:count + 1].float() * conv_weight[:, 1]
                       + ext[2:count + 2].float() * conv_weight[:, 2]
                       + rows.float() * conv_weight[:, 3])
        convolved = (acc * torch.sigmoid(acc)).to(out_dtype)
        if _INPLACE_FUSION_ENABLED:
            # History rows are bf16-valued data widened into ext_f, so the fp32
            # view down-casts exactly; conv_state[slot].copy_ performs the cast.
            new_hist = ext_f[count:count + history_len].transpose(0, 1).contiguous()
        else:
            new_hist = ext[count:count + history_len].transpose(0, 1).contiguous()

        qk = convolved[:, :2 * key_width].reshape(count, 2 * nk, kd)
        qk = _unit_l2(qk)
        query, key = qk.split(nk, dim=1)
        # expand+reshape reproduces repeat_interleave values.
        # fla_npu consumes the bf16 GVA-expanded tensors directly (skipping
        # the fp32 detour is value-exact, see ``_fla_npu_recurrent``); the
        # pure-torch chunked path still requires fp32 inputs.
        query = query.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            count, nv, kd)
        key = key.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            count, nv, kd)
        value = convolved[:, 2 * key_width:].reshape(count, nv, vd)
        use_fla = _fla_npu_supported(query, key, value, out_dtype)
        _to_fla = _CAST_ELIM_ENABLED and use_fla
        if not _to_fla:
            query = query.float()
            key = key.float()
            value = value.float()

        if use_fla:
            core, final = self._fla_npu_recurrent(
                query, key, value, beta[offset:offset + count],
                decay_g[offset:offset + count], s0,
                spec.key_head_dim ** -0.5, out_dtype)
        else:
            core, final = self._chunked_recurrent(
                query, key, value, beta[offset:offset + count],
                decay_g[offset:offset + count], s0,
                spec.key_head_dim ** -0.5, out_dtype)
        core_rows[offset:offset + count] = core
        if slot > 0:
            conv_state[slot].copy_(new_hist)
            recurrent_state[slot].copy_(final.to(recurrent_state.dtype))

    def _decode_capturing(self, q, raw, z, beta, decay_g, conv_weight, weights, state,
                          metadata, conv_state, recurrent_state, workspace):
        """Whole-graph decode branch: batched, static-shape, host-sync free.

        Triton state-io branch: conv state IO is bit-exact masked
        gather/scatter; the recurrent-state math (decayed/prediction/delta/
        recurrent_new/core) runs as ONE fused kernel that streams and updates
        the bf16 state bank in place (declared ~1e-6 relative fp32 tolerance
        from reduction-order differences, see
        kernels/ascend/triton_ops/gdn_decode_fused.py).

        Fallback (no triton): reproduces the per-row ``fused_decode`` math
        (count == 1) exactly: identical elementwise op order per row,
        ``expand+reshape`` head replication, fp32 accumulation boundaries and
        dtype casts. Dummy rows (slot == 0) compute garbage but write their
        gathered slot-0 originals back, leaving the protected slot untouched.
        """
        spec = self.spec
        num_tokens = len(q)
        channels = raw.shape[-1]
        history_len = conv_state.size(-1)
        ratio = spec.num_value_heads // spec.num_key_heads
        query_scale = spec.key_head_dim ** -0.5
        state_dtype = recurrent_state.dtype

        slots_t = metadata.slots

        # Only reached from the graph-capture branch of forward().
        state_io_triton = _state_io_triton_enabled() and _gdn_decode_fused_update is not None
        if (state_io_triton and _RECURRENT_MATH_TRITON and _batched_state_enabled()
                and self._f32_weights_cache is not None
                and recurrent_state.is_contiguous() and conv_state.is_contiguous()
                and history_len == 3
                and spec.key_head_dim == spec.value_head_dim
                and q.dtype == torch.bfloat16):
            if _BUNDLED_TAIL:
                # Slots are contractually >= 0 (pad/concept rows borrow slot
                # 0), so the GtScalar/Clip mask kernels below are dead on
                # this path: the fused kernel only consumes the raw slot ids.
                idx = slots_t
            else:
                # Baseline parity for the A/B-off path: dispatch the same
                # (dead) mask kernels as the main tree.
                has_state = slots_t > 0
                idx = slots_t.clamp_min(0)
                row_mask = has_state[:, None, None]
                state_mask = has_state[:, None, None, None]
            # Single fused per-layer kernel: conv front-end + single-pass
            # recurrent state update + conv history write-back.
            beta_t = beta[:num_tokens]
            g_t = decay_g[:num_tokens].exp()
            core_rows = q.new_empty(
                (num_tokens, spec.num_value_heads, spec.value_head_dim))
            _gdn_decode_batched_state_update(
                recurrent_state, conv_state, idx, raw,
                self._f32_weights_cache[4], g_t, beta_t, core_rows,
                query_scale, _UNIT_L2_EPS,
                spec.num_key_heads, spec.num_value_heads,
                spec.key_head_dim, spec.value_head_dim)
            return self._finish(core_rows, z, weights)
        has_state = slots_t > 0
        idx = slots_t.clamp_min(0)
        row_mask = has_state[:, None, None]
        state_mask = has_state[:, None, None, None]
        if state_io_triton:
            # Fused masked gather (bit-exact: slot-0 rows read as zeros).
            # The recurrent row is NOT gathered: the fused math kernel below
            # streams the state bank directly and updates it in place.
            history = _gather_masked_rows(conv_state, idx)
            history_g = None
            if not _RECURRENT_MATH_TRITON:
                recurrent = _gather_masked_rows(recurrent_state, idx).float()
        else:
            history_g = conv_state[idx]
            history = torch.where(row_mask, history_g,
                                  torch.zeros((num_tokens, channels, history_len),
                                              dtype=conv_state.dtype, device=q.device))
            rec_g = recurrent_state[idx]
            recurrent = torch.where(state_mask, rec_g.float(),
                                    torch.zeros((num_tokens, spec.num_value_heads,
                                                 spec.value_head_dim, spec.key_head_dim),
                                                dtype=torch.float32, device=q.device))

        beta_t = beta[:num_tokens]
        g_t = decay_g[:num_tokens].exp()
        fused_frontend = state_io_triton and _small_op_enabled()

        if fused_frontend:
            # One triton kernel: conv+silu(+bf16 round)+unit_l2+GVA expansion
            # + contiguous shifted-history output (see
            # kernels/ascend/triton_ops/gdn_decode_frontend.py). query/key/
            # value stay bf16: the fused math kernel upcasts on load, which
            # is the exact fp32 value the removed ``.float()`` casts produced.
            query, key, value, new_history = _gdn_conv_silu_norm(
                history, raw, self._f32_weights_cache[4], spec.num_key_heads,
                spec.key_head_dim, spec.num_value_heads, spec.value_head_dim,
                _UNIT_L2_EPS)
        else:
            # fused_decode conv: window [R, C, L + 1], one broadcast mul + sum.
            window = torch.cat((history, raw.to(history.dtype).unsqueeze(2)), dim=2)
            acc = (window.float() * conv_weight.unsqueeze(0)).sum(-1)
            convolved = F.silu(acc).to(q.dtype)
            new_history = window[:, :, 1:]

            qk = convolved[:, :2 * self.key_width].reshape(
                num_tokens, 2 * spec.num_key_heads, spec.key_head_dim)
            qk = _unit_l2(qk)
            query_b, key_b = qk.split(spec.num_key_heads, dim=1)
            # expand+reshape reproduces repeat_interleave bit-exactly.
            if state_io_triton and _DECODE_SMALL_OP:
                # bf16 is enough: the fused math kernel upcasts on load
                # (identical fp32 values, three cast kernels saved).
                # value needs an explicit contiguous materialization (the
                # channel slice is a strided view the fused kernel cannot
                # consume); bf16 copy costs half the bytes of the removed
                # fp32 cast.
                query = query_b.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
                    num_tokens, spec.num_value_heads, spec.key_head_dim)
                key = key_b.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
                    num_tokens, spec.num_value_heads, spec.key_head_dim)
                value = convolved[:, 2 * self.key_width:].reshape(
                    num_tokens, spec.num_value_heads, spec.value_head_dim).contiguous()
            else:
                query = query_b.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
                    num_tokens, spec.num_value_heads, spec.key_head_dim).float()
                key = key_b.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
                    num_tokens, spec.num_value_heads, spec.key_head_dim).float()
                value = convolved[:, 2 * self.key_width:].reshape(
                    num_tokens, spec.num_value_heads, spec.value_head_dim).float()

        if state_io_triton and _RECURRENT_MATH_TRITON:
            # Fused recurrent-state math + in-place state update: one kernel
            # streams the bf16 state bank (pass 1: prediction reduction, pass
            # 2: recurrent_new store-back + core reduction). Slot-0 rows skip
            # the state write and reproduce the baseline garbage core.
            # Declared tolerance: reduction order differs from the torch
            # chain, fp32 results differ at ~1e-6 relative (see
            # kernels/ascend/triton_ops/gdn_decode_fused.py).
            core = _gdn_decode_fused_update(recurrent_state, idx, g_t, beta_t,
                                            key, query, value, query_scale)
        else:
            decayed = recurrent * g_t[:, :, None, None]
            prediction = (decayed * key[:, :, None, :]).sum(-1)
            delta = (value - prediction) * beta_t[:, :, None]
            recurrent_new = decayed + key[:, :, None, :] * delta[:, :, :, None]
            core = (recurrent_new * query[:, :, None, :]).sum(-1) * query_scale

        if state_io_triton and _DECODE_SMALL_OP:
            # empty+copy_ is two dispatches for the same fp32->bf16 rounding
            # one cast performs.
            core_rows = core.to(q.dtype)
        else:
            core_rows = q.new_empty(
                (num_tokens, spec.num_value_heads, spec.value_head_dim))
            core_rows.copy_(core)

        # Write back. Slot-0 (padding) rows never touch the state: the eager
        # fallback rewrites the gathered slot-0 originals in place (a no-op),
        # the triton scatter skips those rows entirely.
        if state_io_triton:
            # Fused masked scatter (bit-exact: slot-0 rows skipped); the
            # recurrent state was already updated inside the fused kernel.
            _scatter_masked_rows(conv_state, idx, new_history)
            if not _RECURRENT_MATH_TRITON:
                _scatter_masked_rows(recurrent_state, idx, recurrent_new.to(state_dtype))
        else:
            hist_write = torch.where(row_mask, new_history, history_g)
            conv_state.index_copy_(0, idx, hist_write.to(conv_state.dtype))
            rec_write = torch.where(state_mask, recurrent_new.to(state_dtype), rec_g)
            recurrent_state.index_copy_(0, idx, rec_write)

        return self._finish(core_rows, z, weights)

    @torch.inference_mode()
    def forward(self, q, k, v, weights, state, metadata, workspace):
        spec = self.spec
        num_tokens = len(q)
        output_width = weights.output.shape[0]
        if num_tokens == 0:
            return q.new_empty((0, output_width))

        q_proj, k_proj, v_proj, z_proj, beta_proj, alpha_proj = self._project(q, k, v, weights)
        raw = torch.cat((q_proj, k_proj, v_proj), dim=-1)
        z = z_proj.reshape(num_tokens, spec.num_value_heads, spec.value_head_dim)
        beta = torch.sigmoid(beta_proj.float()).to(q.dtype).float()
        alpha = alpha_proj.float()
        if _DECODE_SMALL_OP or _batched_state_enabled():
            conv_weight, dt_bias, neg_exp = self._f32_weights(weights)
        else:
            neg_exp = _neg_exp_a_log(weights)
            dt_bias = weights.dt_bias.float()
            conv_weight = weights.convolution.float()
        decay_g = neg_exp * F.softplus(alpha + dt_bias)

        conv_state = state.conv_state
        recurrent_state = state.recurrent_state
        channels = raw.shape[-1]
        history_len = conv_state.size(-1)

        # Resolve the request list and their packed row spans.
        requests = []
        capturing = stream_capturing(q)
        if isinstance(metadata, GatedDeltaDecodeMetadata):
            if capturing:
                # Graph capture: no host syncs allowed. Run the decode branch
                # as one batched device-side computation (bit-exact with the
                # per-row fused_decode path; slot-0 dummy rows write their
                # gathered originals back, i.e. a no-op).
                return self._decode_capturing(
                    q, raw, z, beta, decay_g, conv_weight, weights, state,
                    metadata, conv_state, recurrent_state, workspace)
            slots = metadata.slots.tolist()
            for row, slot in enumerate(slots):
                requests.append((int(slot), -1, row, 1))
        else:
            offset = 0
            for i, (start, count, slot) in enumerate(
                    zip(metadata.starts, metadata.counts, metadata.state_ids_cpu)):
                requests.append((int(slot), int(start), offset, int(count)))
                offset += int(count)

        checkpoint = getattr(metadata, 'checkpoint', None)
        internal_targets = {}
        if checkpoint is not None and getattr(checkpoint, 'ids', None) is not None:
            ids = checkpoint.ids.tolist()
            ends = checkpoint.offsets.tolist()
            for i, (dest, end) in enumerate(zip(ids, ends)):
                if dest:
                    internal_targets[i] = (int(dest), int(end))

        if checkpoint is not None and checkpoint.short_conv_spans:
            for start_row, length, src, dst in checkpoint.short_conv_spans:
                target = conv_state[dst]
                history = target[:, :-length]
                if src:
                    history.copy_(conv_state[src, :, length:])
                else:
                    history.zero_()
                target[:, -length:].copy_(raw[start_row:start_row + length].T)

        core_rows = q_proj.new_empty((num_tokens, spec.num_value_heads, spec.value_head_dim))
        ratio = spec.num_value_heads // spec.num_key_heads
        query_scale = spec.key_head_dim ** -0.5
        state_dtype = recurrent_state.dtype

        batched_idx = [
            i for i, (_slot, _start, _offset, count) in enumerate(requests)
            if _CHUNK_PREFILL_ENABLED and _CHUNK_PREFILL_BATCHED and count > 1
            and internal_targets.get(i) is None]
        # R=1 gains nothing from R-batching (setup-only overhead, measured
        # 0.96x vs per-request path); keep the baseline path there.
        # NOTE: ``batched_set`` must stay EMPTY whenever the batched path is
        # not invoked (len(batched_idx) < 2). Marking those requests as
        # batched without running the batched kernel skips them in the
        # per-request loop below, leaving their core_rows as new_empty
        # garbage and their conv/recurrent states unwritten (the iter98
        # real-b1 step0 NaN root cause: R==1 is the common case for the
        # golden/b1 scheduling, which the R>=2 op-level gate never covered).
        if len(batched_idx) >= 2:
            _batch_counts = [requests[i][3] for i in batched_idx]
            # Skew guard: padding every request to max(count) inflates the
            # [R, Tp] intermediates up to R*Tp / sum(counts) (e.g. 63x for
            # [4033, 1, ...]). Fall back to the per-request chunked path when
            # padded volume exceeds 2x the real token count.
            if self._prefill_batch_skewed(_batch_counts):
                batched_set = set()
            else:
                self._prefill_chunked_batched(
                    raw, beta, decay_g, conv_weight, conv_state, recurrent_state,
                    [requests[i] for i in batched_idx], core_rows, q.dtype)
                batched_set = set(batched_idx)
        else:
            batched_set = set()

        for request_index, (slot, start, offset, count) in enumerate(requests):
            if request_index in batched_set:
                continue
            internal = internal_targets.get(request_index)
            if _CHUNK_PREFILL_ENABLED and count > 1 and internal is None:
                # E2b: chunked prefill (BT=64). Conv is bit-exact vs the
                # eager branch; the recurrent part is the chunked delta rule
                # with reordered fp32 accumulation (declared non-bit-exact).
                self._prefill_chunked(raw, beta, decay_g, conv_weight,
                                      conv_state, recurrent_state, slot,
                                      start, offset, count, core_rows, q.dtype)
                continue
            # E2a-v2: dispatch-reduction (conv window cat+silu fusion, clone
            # removal, repeat_interleave -> expand) is applied ONLY to the
            # decode branch (count == 1), which was verified op-level
            # bit-exact. The append/prefill branch (count > 1) keeps the
            # original per-op fp32 accumulation order unchanged, so long-run
            # fp32 recurrent state stays byte-identical (E2a gate failure was
            # traced to the append path's fp32 conv sum order change).
            fused_decode = count == 1
            if slot > 0 and start != 0:
                if fused_decode:
                    history = conv_state[slot]
                    recurrent = recurrent_state[slot].float()
                else:
                    history = conv_state[slot].clone()
                    recurrent = recurrent_state[slot].float().clone()
            elif slot > 0:
                history = torch.zeros_like(conv_state[slot])
                recurrent = torch.zeros((spec.num_value_heads, spec.value_head_dim, spec.key_head_dim),
                                        dtype=torch.float32, device=q.device)
            else:
                history = torch.zeros((channels, history_len), dtype=conv_state.dtype, device=q.device)
                recurrent = torch.zeros((spec.num_value_heads, spec.value_head_dim, spec.key_head_dim),
                                        dtype=torch.float32, device=q.device)

            for local in range(count):
                row = offset + local
                new_raw = raw[row]
                if fused_decode:
                    # [C, history_len + 1] window: history columns plus the
                    # new raw frame. One cat + one broadcast mul/sum replaces
                    # the 4-column elementwise expression (~10 fewer
                    # dispatches per token); op-level bit-exact on decode.
                    window = torch.cat((history, new_raw.to(history.dtype).unsqueeze(1)), dim=1)
                    acc = (window.float() * conv_weight).sum(-1)
                    convolved = F.silu(acc).to(q.dtype)
                    history = window[:, 1:]
                else:
                    acc = (history[:, 0].float() * conv_weight[:, 0]
                           + history[:, 1].float() * conv_weight[:, 1]
                           + history[:, 2].float() * conv_weight[:, 2]
                           + new_raw.float() * conv_weight[:, 3])
                    convolved = (acc * torch.sigmoid(acc)).to(q.dtype)
                    history = torch.stack((history[:, 1], history[:, 2], new_raw.to(history.dtype)), dim=1)

                qk = convolved[:2 * self.key_width].reshape(2 * spec.num_key_heads, spec.key_head_dim)
                qk = _unit_l2(qk)
                query, key = qk.split(spec.num_key_heads, dim=0)
                if fused_decode:
                    # expand+reshape reproduces repeat_interleave bit-exactly
                    # while avoiding the aclnn repeat_interleave dispatch.
                    query = query.unsqueeze(1).expand(-1, ratio, -1).reshape(
                        spec.num_value_heads, spec.key_head_dim).float()
                    key = key.unsqueeze(1).expand(-1, ratio, -1).reshape(
                        spec.num_value_heads, spec.key_head_dim).float()
                else:
                    query = query.repeat_interleave(ratio, dim=0).float()
                    key = key.repeat_interleave(ratio, dim=0).float()
                value = convolved[2 * self.key_width:].reshape(spec.num_value_heads, spec.value_head_dim).float()
                beta_t = beta[row]
                g_t = decay_g[row].exp()

                decayed = recurrent * g_t[:, None, None]
                prediction = (decayed * key[:, None, :]).sum(-1)
                delta = (value - prediction) * beta_t[:, None]
                recurrent = decayed + key[:, None, :] * delta[:, :, None]
                core = (recurrent * query[:, None, :]).sum(-1) * query_scale
                core_rows[row] = core.to(q.dtype)

                if internal is not None and local + 1 == internal[1]:
                    dest = internal[0]
                    if dest > 0:
                        recurrent_state[dest] = recurrent.to(state_dtype)

            if slot > 0:
                conv_state[slot].copy_(history)
                recurrent_state[slot].copy_(recurrent.to(state_dtype))

        if checkpoint is not None:
            if checkpoint.final_copies:
                checkpoint.copy_final(state)
            for end_row, dest in checkpoint.conv_spans:
                conv_state[dest].copy_(raw[end_row - history_len:end_row].T)

        return self._finish(core_rows, z, weights)
