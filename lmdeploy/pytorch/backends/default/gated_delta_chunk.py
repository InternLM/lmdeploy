# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP whole-layer GDN implementation.

The reference implementation uses an explicit per-token recurrence with the same BF16/FP32 materialization boundaries as
the CUDA chunked/recurrent kernels.
"""

import torch
from torch.nn import functional as F

from lmdeploy.pytorch import envs as _envs

from ..gated_delta_chunk import (
    GatedDeltaChunkImpl,
    GatedDeltaDecodeMetadata,
)
from .graph_utils import stream_capturing

try:
    import torch_npu
    _HAS_NPU = hasattr(torch_npu, 'npu_rms_norm')
except ImportError:
    torch_npu = None
    _HAS_NPU = False


def _neg_exp_a_log(weights):
    if weights.neg_exp_a_log is not None:
        return weights.neg_exp_a_log.float()
    return -weights.a_log.float().exp()


def _unit_l2(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().sum(-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype)


def _unit_lower_inv(A: torch.Tensor) -> torch.Tensor:
    """Inverse of ``I + A`` for batched strictly-lower-triangular ``A``.

    ``A``: [N, L, L] fp32 with L a power of two. Block-doubling (pure matmul, no LU/triangular-solve dispatch): merging
    ``[[P, 0], [R, Q]]`` gives ``[[P^-1, 0], [-Q^-1 R P^-1, Q^-1]]`` for unit lower triangular blocks.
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
        merged = A.new_zeros((N, nb, 2 * b, 2 * b))
        merged[:, :, :b, :b] = Pi
        merged[:, :, b:, b:] = Qi
        merged[:, :, b:, :b] = Ri
        X = merged
        b *= 2
    return X.reshape(*lead, L, L)


class DefaultGatedDeltaChunkImpl(GatedDeltaChunkImpl):
    def __init__(self, spec):
        self.spec = spec
        self.key_width = spec.num_key_heads * spec.key_head_dim
        self.value_width = spec.num_value_heads * spec.value_head_dim
        self.split_sizes = (self.key_width, self.key_width, self.value_width, self.value_width,
                            spec.num_value_heads, spec.num_value_heads)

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
        gain = weights.output_norm.float() + 1.0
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

    def _chunked_recurrent(self, query, key, value, beta, g, s0, query_scale, out_dtype):
        """Chunked (BT=64) delta rule over one request, pure torch fp32 math.

        Mirrors kernels/ascend/triton_ops/fla/prefill/chunk.py semantics: chunk-local cumsum -> scaled_dot_kkt -> unit-
        lower inverse -> recompute w/u -> chunked h recurrence -> chunk_fwd_o. Kept fully in fp32 (closer to the eager
        per-token fp32 accumulation than the bf16 Triton tile path). Declared non-bit-exact: fp32 accumulation order is
        reordered vs the per-token reference.

        query/key: [T, H, K], value: [T, H, V], beta/g: [T, H] (g is the log decay, i.e. ``decay_g``), s0: [H, V, K]
        fp32 or None. Returns (core [T, H, V] out_dtype, final state [H, V, K] fp32).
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
        idx = torch.arange(BT, device=dev)
        lower = idx.view(-1, 1) >= idx.view(1, -1)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        # Mask the upper triangle before exp: a fast-decay head can make
        # G_i - G_j > 0 there and overflow to inf before the later mask.
        Gdiff_e = torch.where(lower, diff, torch.zeros_like(diff)).exp()
        Gdiff_e = Gdiff_e.masked_fill(~lower, 0.0)
        strict = idx.view(-1, 1) > idx.view(1, -1)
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
        Ao = Ao.masked_fill(~(idx.view(-1, 1) >= idx.view(1, -1)), 0.0)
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

    def _prefill_chunked(self, raw, beta, decay_g, conv_weight, conv_state,
                         recurrent_state, slot, start, offset, count,
                         core_rows, out_dtype, internal=None):
        """Batched conv + chunked recurrent for one prefill (count > 1)
        request.

        The depthwise conv reproduces the eager per-token fp32 accumulation order elementwise (h0*w0 + h1*w1 + h2*w2 +
        raw*w3, left to right), so it is bit-exact vs the eager branch; only the recurrent part reorders fp32
        accumulation (declared non-bit-exact).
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
        ext = raw.new_empty((count + history_len, channels))
        ext[:history_len] = init_hist.transpose(0, 1) if init_hist is not None else 0
        ext[history_len:] = rows
        acc = (ext[:count].float() * conv_weight[:, 0]
               + ext[1:count + 1].float() * conv_weight[:, 1]
               + ext[2:count + 2].float() * conv_weight[:, 2]
               + rows.float() * conv_weight[:, 3])
        convolved = (acc * torch.sigmoid(acc)).to(out_dtype)
        new_hist = ext[count:count + history_len].transpose(0, 1).contiguous()

        qk = convolved[:, :2 * key_width].reshape(count, 2 * nk, kd)
        qk = _unit_l2(qk)
        query, key = qk.split(nk, dim=1)
        # expand+reshape reproduces repeat_interleave values.
        query = query.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            count, nv, kd).float()
        key = key.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            count, nv, kd).float()
        value = convolved[:, 2 * key_width:].reshape(count, nv, vd).float()

        query_scale = spec.key_head_dim ** -0.5
        beta_req = beta[offset:offset + count]
        decay_req = decay_g[offset:offset + count]
        if internal is not None and 0 < internal[1] < count:
            dest, end = internal
            core, final = self._chunked_recurrent(
                query[:end], key[:end], value[:end], beta_req[:end], decay_req[:end],
                s0, query_scale, out_dtype)
            core_rows[offset:offset + end] = core
            if dest > 0:
                recurrent_state[dest].copy_(final.to(recurrent_state.dtype))
            core, final = self._chunked_recurrent(
                query[end:], key[end:], value[end:], beta_req[end:], decay_req[end:],
                final, query_scale, out_dtype)
            core_rows[offset + end:offset + count] = core
        else:
            core, final = self._chunked_recurrent(
                query, key, value, beta_req, decay_req, s0, query_scale,
                out_dtype)
            core_rows[offset:offset + count] = core
        if slot > 0:
            conv_state[slot].copy_(new_hist)
            recurrent_state[slot].copy_(final.to(recurrent_state.dtype))

    def _decode_capturing(self, q, raw, z, beta, decay_g, conv_weight, weights, state,
                          metadata, conv_state, recurrent_state, workspace):
        """Whole-graph decode branch: batched, static-shape, host-sync free.

        Reproduces the per-row ``fused_decode`` math (count == 1) exactly: identical elementwise op order per row,
        ``expand+reshape`` head replication, fp32 accumulation boundaries and dtype casts. Dummy rows (slot == 0)
        compute garbage but write their gathered slot-0 originals back, leaving the protected slot untouched.
        ``workspace`` is part of the operator interface and unused by this implementation.
        """
        spec = self.spec
        num_tokens = len(q)
        channels = raw.shape[-1]
        history_len = conv_state.size(-1)
        ratio = spec.num_value_heads // spec.num_key_heads
        query_scale = spec.key_head_dim ** -0.5
        state_dtype = recurrent_state.dtype

        slots_t = metadata.slots
        has_state = slots_t > 0
        idx = slots_t.clamp_min(0)
        row_mask = has_state[:, None, None]
        state_mask = has_state[:, None, None, None]

        history_g = conv_state[idx]
        history = torch.where(row_mask, history_g,
                              torch.zeros((num_tokens, channels, history_len),
                                          dtype=conv_state.dtype, device=q.device))
        rec_g = recurrent_state[idx]
        recurrent = torch.where(state_mask, rec_g.float(),
                                torch.zeros((num_tokens, spec.num_value_heads,
                                             spec.value_head_dim, spec.key_head_dim),
                                            dtype=torch.float32, device=q.device))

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
        query = query_b.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            num_tokens, spec.num_value_heads, spec.key_head_dim).float()
        key = key_b.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            num_tokens, spec.num_value_heads, spec.key_head_dim).float()
        value = convolved[:, 2 * self.key_width:].reshape(
            num_tokens, spec.num_value_heads, spec.value_head_dim).float()

        beta_t = beta[:num_tokens]
        g_t = decay_g[:num_tokens].exp()

        decayed = recurrent * g_t[:, :, None, None]
        prediction = (decayed * key[:, :, None, :]).sum(-1)
        delta = (value - prediction) * beta_t[:, :, None]
        recurrent_new = decayed + key[:, :, None, :] * delta[:, :, :, None]
        core = (recurrent_new * query[:, :, None, :]).sum(-1) * query_scale

        core_rows = q.new_empty((num_tokens, spec.num_value_heads, spec.value_head_dim))
        core_rows.copy_(core.to(q.dtype))

        # Write back with static-shape index_copy_. Slot-0 rows write the
        # gathered originals (no-op); slot-0 stays protected.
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
        neg_exp = _neg_exp_a_log(weights)
        dt_bias = weights.dt_bias.float()
        decay_g = neg_exp * F.softplus(alpha + dt_bias)
        conv_weight = weights.convolution.float()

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

        for request_index, (slot, start, offset, count) in enumerate(requests):
            internal = internal_targets.get(request_index)
            if _envs.ncp_gdn_chunk_prefill and count > 1:
                # Chunked (BT=64) prefill: the conv front-end is bit-exact vs
                # the eager branch; the recurrent part is the chunked delta
                # rule with reordered fp32 accumulation (declared
                # non-bit-exact, covered by the accuracy acceptance). An
                # internal prefix-cache checkpoint splits the recurrence at
                # the checkpoint boundary instead of falling back to the
                # per-token Python loop.
                self._prefill_chunked(raw, beta, decay_g, conv_weight,
                                      conv_state, recurrent_state, slot,
                                      start, offset, count, core_rows, q.dtype,
                                      internal=internal)
                continue
            # The decode branch (count == 1) applies dispatch reductions
            # (conv window cat+silu fusion, clone removal, repeat_interleave
            # -> expand) verified bit-exact at op level. The append/prefill
            # branch (count > 1) keeps the original per-op fp32 accumulation
            # order unchanged, so long-run fp32 recurrent state stays
            # byte-identical (reordering the append path's fp32 conv sum
            # order changed logits).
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
