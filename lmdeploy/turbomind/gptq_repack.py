# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""GPTQ W4A16 (sym / asym) to AutoAWQ checkpoint conversion.

The pytorch engine has no native GPTQ linear modules. GPTQ dense linears
load through the AWQ family instead: this library converts one GPTQ module
of a checkpoint to the canonical AutoAWQ layout at load time, so both the
AWQ Triton kernel and the TurboMind GEMM route consume the tensors
unchanged (see ``normalize_gptq_weights``).

GPTQ checkpoint layout (AutoGPTQ, nibble LSB-first):

- ``qweight``: int32 [K // 8, N]. The word at ``[k8, n]`` packs the 8 input
  channels ``8 * k8 .. 8 * k8 + 7`` of output channel ``n``; nibble ``j``
  holds channel ``8 * k8 + j``. Packing runs along K.
- ``scales``: float [G, N]. Already in TM/AWQ orientation (no transpose).
- ``qzeros``: int32 [G, N // 8]. The word at ``[g, n8]`` packs the 8 output
  channels ``8 * n8 .. 8 * n8 + 7`` of group ``g``. The stored nibble is
  ``zero_point - 1``; consumers add 1 back (the TurboMind ``GPTQFormat``
  normalize does, and this conversion bakes it into the AWQ word).
- dequant: ``w[n, k] = (q[k, n] - (z[k // group, n] + 1)) * scale[k // group, n]``.

Differences from AWQ that this conversion absorbs:

- pack axis: GPTQ packs along K, AWQ packs along N.
- nibble order: GPTQ is sequential, AWQ uses ``[0, 4, 1, 5, 2, 6, 3, 7]``.
- zero-point offset: GPTQ stores ``zero_point - 1``, AWQ stores the raw
  zero point.

Example::

    from lmdeploy.turbomind import gptq_repack
    gptq_repack.convert_checkpoint('/path/gptq_model', '/path/awq_model')
"""

from __future__ import annotations

import json
import os

import torch

from .ct_repack import AWQ_NIBBLE_ORDER, AWQ_SYMMETRIC_QZEROS_WORD, unpack_u4_lsb


def sequential_g_idx_run_len(tensor: torch.Tensor) -> int | None:
    """The identity group-index run length of a ``g_idx`` buffer, or None.

    AutoGPTQ registers ``arange(K) // group_size`` even without act-order,
    so the identity mapping is any constant-run buffer whose runs tile the
    columns consecutively from group zero — pure ``arange`` is the
    ``group_size == 1`` special case. Anything else is real act-order
    reordering.
    """
    if tensor.numel() == 0 or tensor.ndim != 1:
        return None
    flat = tensor.flatten().long().cpu()
    nonzero = torch.nonzero(flat)
    # The run length is the index of the first nonzero group index (numel
    # when every channel shares group 0); a nonzero leading entry cannot be
    # the identity mapping at all.
    run_len = int(nonzero[0].item()) if nonzero.numel() > 0 else flat.numel()
    if run_len == 0 or flat.numel() % run_len != 0:
        return None
    if not bool((flat == torch.arange(flat.numel(), device=flat.device) // run_len).all()):
        return None
    return run_len


def _is_sequential_g_idx(tensor: torch.Tensor) -> bool:
    """Whether a ``g_idx`` buffer maps groups in identity order."""
    return sequential_g_idx_run_len(tensor) is not None

V2_SYMMETRIC_QZEROS_WORD = -2004318072  # 0x88888888 as a signed int32
GROUP_SIZE = 128
WEIGHT_DTYPE = torch.float16

GPTQ_LAYOUT_DOC = {
    'qweight': 'int32 [K // 8, N]. Sequential nibbles LSB-first along K.',
    'scales': 'float [G, N]. Same orientation as AWQ.',
    'qzeros': 'int32 [G, N // 8]. Sequential nibbles along N, value = zero_point - 1.',
    'dequant': 'w = (code - (zero + 1)) * scale. Groups along K.',
}


def validate_gptq_geometry(qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor | None) -> None:
    """Reject GPTQ shapes that cannot map onto the AWQ layout.

    ``qzeros`` is optional: symmetric checkpoints carry it, and a missing
    tensor means the conversion synthesizes the symmetric zero word.
    """
    k8, n = qweight.shape
    g, n_scales = scales.shape
    k = k8 * 8
    if n_scales != n:
        raise ValueError(f'shape mismatch: qweight {tuple(qweight.shape)} vs scales {tuple(scales.shape)}; '
                         f'GPTQ packs along K, so qweight.shape[-1] must equal scales.shape[-1]')
    if n % 8 != 0:
        raise ValueError(f'{n}: out_features is not a multiple of 8 (AWQ packs 8 channels per int32)')
    if k % g != 0:
        raise ValueError(f'in_features {k} is not a multiple of the group count {g} '
                         f'(group size {k // g})')
    if qzeros is not None and tuple(qzeros.shape) != (g, n // 8):
        raise ValueError(f'shape mismatch: scales {tuple(scales.shape)} vs qzeros {tuple(qzeros.shape)}; '
                         f'expected ({g}, {n // 8})')


def _gptq_sym_qzeros(qweight: torch.Tensor, g: int, checkpoint_format: str = 'gptq') -> torch.Tensor:
    """Synthesize the symmetric GPTQ zero word for the checkpoint format.

    v1 stores ``zero_point - 1`` (8 - 1 = 7); v2 stores the symmetric zero
    directly (8).
    """
    word = V2_SYMMETRIC_QZEROS_WORD if checkpoint_format == 'gptq_v2' else 0x77777777
    return torch.full((g, qweight.shape[-1] // 8), word, dtype=torch.int32, device=qweight.device)


def gptq_dequant(qweight: torch.Tensor,
                 scales: torch.Tensor,
                 qzeros: torch.Tensor,
                 checkpoint_format: str = 'gptq') -> torch.Tensor:
    """Reference dequant of a GPTQ module to float32 [N, K]."""
    validate_gptq_geometry(qweight, scales, qzeros)
    k8, n = qweight.shape
    k = k8 * 8
    g = scales.shape[0]
    group = k // g

    # Nibble j of word [k8, n] is input channel 8 * k8 + j.
    codes = unpack_u4_lsb(qweight).permute(1, 0, 2).reshape(n, k).float()
    # Stored nibble is zero_point - 1; the kernel semantics add 1 back.
    # gptq_v2 stores the symmetric zero directly, no offset applies.
    zero = unpack_u4_lsb(qzeros).reshape(g, n).float() + (0 if checkpoint_format == 'gptq_v2' else 1)
    zero = zero.t().repeat_interleave(group, dim=1)
    scale = scales.float().t().repeat_interleave(group, dim=1)
    return (codes - zero) * scale


def quantize_gptq(w: torch.Tensor, group: int = GROUP_SIZE, sym: bool = True):
    """Quantize a float weight [N, K] with GPTQ packing semantics.

    Returns ``(qweight int32 [K // 8, N], scales float16 [G, N], qzeros
    int32 [G, N // 8])`` — the raw GPTQ checkpoint layout. The quantization
    grid matches AutoGPTQ: symmetric divides by ``amax / 7`` with a fixed
    zero point 8 (stored as 7); asymmetric uses ``(max - min) / 15`` with a
    per-group zero point clamped to ``[1, 15]`` so the stored ``zero - 1``
    stays a valid nibble.
    """
    n, k = w.shape
    if k % group != 0:
        raise ValueError(f'in_features {k} is not a multiple of the group size {group}')
    g = k // group
    wf = w.float().view(n, g, group)
    if sym:
        amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / 7
        q = torch.clamp(torch.round(wf / scale), -8, 7).to(torch.int32) + 8
        stored_zero = torch.full((n, g), 7, dtype=torch.int32)
    else:
        wmax = wf.amax(dim=-1, keepdim=True)
        wmin = wf.amin(dim=-1, keepdim=True)
        scale = ((wmax - wmin) / 15).clamp(min=1e-8)
        # Clamp the zero point to [1, 15] so zero - 1 fits a nibble; a
        # checkpoint zero of 16 has no AWQ representation.
        zero = torch.clamp(torch.round(-wmin / scale), 1, 15).to(torch.int32)
        q = torch.clamp(torch.round(wf / scale) + zero, 0, 15).to(torch.int32)
        stored_zero = (zero - 1).squeeze(-1)
    stored_zero = stored_zero.reshape(n, g)

    # Pack 8 consecutive input channels into one int32 word, LSB-first.
    q = q.reshape(n, k // 8, 8)
    packed = torch.zeros(n, k // 8, dtype=torch.int32)
    for j in range(8):
        packed |= q[..., j] << (4 * j)
    qweight = packed.t().contiguous()

    # Pack the stored zero points along N, LSB-first sequential nibbles.
    zero_view = stored_zero.t().contiguous().reshape(g, n // 8, 8)
    qzeros = torch.zeros(g, n // 8, dtype=torch.int32)
    for j in range(8):
        qzeros |= zero_view[..., j] << (4 * j)
    return qweight, scale.squeeze(-1).t().contiguous().to(WEIGHT_DTYPE), qzeros


def gptq_to_awq(qweight: torch.Tensor,
                scales: torch.Tensor,
                qzeros: torch.Tensor | None = None,
                verify: bool = False,
                checkpoint_format: str = 'gptq',
                sym: bool = True):
    """Convert the GPTQ tensors of one linear to the AutoAWQ layout.

    Returns ``(qweight int32 [K, N // 8], scales float [G, N], qzeros int32
    [G, N // 8])``. A missing ``qzeros`` is valid only for symmetric GPTQ,
    where the conversion synthesizes the canonical zero word.
    """
    if qzeros is None and not sym:
        raise ValueError('incomplete asymmetric GPTQ module: qzeros is required')
    validate_gptq_geometry(qweight, scales, qzeros)
    k8, n = qweight.shape
    k = k8 * 8
    g, _ = scales.shape

    codes = unpack_u4_lsb(qweight).permute(1, 0, 2).reshape(n, k)
    codes_t = codes.t().contiguous()
    del codes
    view = codes_t.view(k, n // 8, 8)
    # Hot-update IPC tensors arrive on the device; allocating here would mix
    # CPU and CUDA operands in the first in-place OR.
    device = qweight.device
    awq_qweight = torch.zeros(k, n // 8, dtype=torch.int32, device=device)
    for seq_j in range(8):
        # Sequential GPTQ channel seq_j lands at nibble position
        # AWQ_NIBBLE_ORDER[seq_j].
        nibble_pos = AWQ_NIBBLE_ORDER[seq_j]
        awq_qweight |= view[..., seq_j].to(torch.int32) << (4 * nibble_pos)

    if qzeros is None:
        awq_qzeros = torch.full((g, n // 8), AWQ_SYMMETRIC_QZEROS_WORD, dtype=torch.int32, device=device)
    else:
        # gptq v1 stores zero_point - 1, v2 the symmetric zero directly;
        # bake the format-correct value into the AWQ word. The AWQ kernels
        # subtract the unpacked value directly. After the offset the zero
        # point must still fit a nibble: v1 caps the checkpoint zero at 14
        # (+1 = 15), v2 at 15 directly — a larger zero has no AWQ
        # representation, so reject it loudly.
        zero = unpack_u4_lsb(qzeros).reshape(g, n).to(torch.int32) + (0 if checkpoint_format == 'gptq_v2' else 1)
        if bool((zero > 15).any()):
            raise ValueError('GPTQ zero point exceeds 15 under the '
                             f'{checkpoint_format!r} offset; '
                             'the AWQ 4-bit layout cannot represent it')
        zero_view = zero.reshape(g, n // 8, 8)
        awq_qzeros = torch.zeros(g, n // 8, dtype=torch.int32, device=device)
        for seq_j in range(8):
            nibble_pos = AWQ_NIBBLE_ORDER[seq_j]
            awq_qzeros |= zero_view[..., seq_j] << (4 * nibble_pos)

    if verify:
        from .ct_repack import awq_dequant
        ref = gptq_dequant(qweight,
                           scales,
                           qzeros if qzeros is not None else _gptq_sym_qzeros(qweight, g, checkpoint_format),
                           checkpoint_format=checkpoint_format)
        got = awq_dequant(awq_qweight, scales.contiguous(), awq_qzeros)
        err = (ref - got).abs().max().item()
        if err > 1e-3:
            raise ValueError(f'GPTQ to AWQ conversion verification failed: max abs err {err:.3e}')
    return awq_qweight, scales.contiguous(), awq_qzeros


def convert_shard(gptq_shard: dict,
                  verify: bool = False,
                  checkpoint_format: str = 'gptq',
                  sym: bool = True):
    """Convert one GPTQ shard dict to the AutoAWQ shard dict.

    ``gptq_shard`` maps the bare suffixes ``qweight`` / ``scales`` /
    ``qzeros`` to tensors. Returns ``(out_shard, max_abs_err)``; the error
    is 0.0 unless ``verify`` asks for the dequant round trip.
    """
    qweight = gptq_shard['qweight']
    scales = gptq_shard['scales']
    qzeros = gptq_shard.get('qzeros')
    out = dict(zip(('qweight', 'scales', 'qzeros'),
                   gptq_to_awq(qweight, scales, qzeros,
                               checkpoint_format=checkpoint_format, sym=sym)))
    err = 0.0
    if verify:
        from .ct_repack import awq_dequant
        ref = gptq_dequant(qweight,
                           scales,
                           qzeros if qzeros is not None else _gptq_sym_qzeros(
                               qweight, scales.shape[0], checkpoint_format),
                           checkpoint_format=checkpoint_format)
        got = awq_dequant(out['qweight'], out['scales'], out['qzeros'])
        err = (ref - got).abs().max().item()
    return out, err


def _quant_config_location(config: dict) -> tuple[str | None, dict | None]:
    """Return the highest-precedence GPTQ metadata container and value."""
    quant_config = config.get('quantization_config')
    if isinstance(quant_config, dict):
        return None, quant_config
    for name in ('llm_config', 'text_config'):
        nested = config.get(name)
        if isinstance(nested, dict):
            quant_config = nested.get('quantization_config')
            if isinstance(quant_config, dict):
                return name, quant_config
    return None, None


def _rewrite_quant_config(config: dict) -> dict:
    """Rewrite GPTQ quantization metadata to the emitted AWQ layout."""
    rewritten = dict(config)
    location, quant_config = _quant_config_location(rewritten)
    if quant_config is None or quant_config.get('quant_method') != 'gptq':
        return rewritten
    parent = rewritten
    if location is not None:
        parent = dict(rewritten[location])
        rewritten[location] = parent
    quant_config = dict(quant_config)
    quant_config['quant_method'] = 'awq'
    quant_config['version'] = 'gemm'
    quant_config.pop('desc_act', None)
    quant_config.pop('checkpoint_format', None)
    quant_config.pop('format', None)
    parent['quantization_config'] = quant_config
    return rewritten


def convert_checkpoint(src: str, dst: str, verify: bool = False):
    """Convert a GPTQ checkpoint directory to the AutoAWQ layout.

    Gathers quant components across all safetensors shards before
    converting, so sharded checkpoints cannot flush partial modules. The
    result is written as a single ``model.safetensors`` (the shard index of
    a sharded source would go stale); the quantization config is rewritten
    to AWQ, sequential ``g_idx`` buffers are dropped, and every other file
    passes through byte for byte. Returns ``(num_modules, max_abs_err)``.
    """
    from safetensors.torch import load_file, save_file

    os.makedirs(dst, exist_ok=True)
    err = 0.0
    names = []
    staged: dict[str, dict[str, torch.Tensor]] = {}
    passthrough: dict[str, torch.Tensor] = {}
    checkpoint_format = 'gptq'
    sym = True
    for fname in sorted(os.listdir(src)):
        spath = os.path.join(src, fname)
        if fname.endswith('.safetensors'):
            for name, tensor in load_file(spath).items():
                if name.endswith('g_idx'):
                    if not _is_sequential_g_idx(tensor):
                        raise ValueError(f'{name}: desc_act (act-order) GPTQ checkpoints are '
                                         'not supported; re-quantize without desc_act.')
                    continue
                suffix = next((s for s in ('qweight', 'scales', 'qzeros') if name.endswith(s)), None)
                if suffix is None:
                    passthrough[name] = tensor
                    continue
                staged.setdefault(name[:-len(suffix)], {})[suffix] = tensor
        elif fname == 'config.json':
            with open(spath) as f:
                config = json.load(f)
            _, quant_config = _quant_config_location(config)
            if isinstance(quant_config, dict):
                from lmdeploy.pytorch.config import _resolve_gptq_checkpoint_format
                checkpoint_format = _resolve_gptq_checkpoint_format(quant_config)
                sym = bool(quant_config.get('sym', True))
            with open(os.path.join(dst, fname), 'w') as f:
                json.dump(_rewrite_quant_config(config), f)
        elif fname.endswith('model.safetensors.index.json'):
            # The gathered output is a single file; the stale index is dropped.
            continue
        else:
            with open(spath, 'rb') as f, open(os.path.join(dst, fname), 'wb') as g:
                g.write(f.read())

    out: dict[str, torch.Tensor] = dict(passthrough)
    for prefix, shard in staged.items():
        out_shard, shard_err = convert_shard(shard,
                                             verify=verify,
                                             checkpoint_format=checkpoint_format,
                                             sym=sym)
        err = max(err, shard_err)
        names.append(prefix)
        for suffix, tensor in out_shard.items():
            out[f'{prefix}{suffix}'] = tensor
    if out:
        save_file(out, os.path.join(dst, 'model.safetensors'))

    return len(names), err
