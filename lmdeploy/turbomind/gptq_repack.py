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
import shutil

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


def _has_suffix(name: str, suffix: str) -> bool:
    """Return whether ``name`` equals ``suffix`` or ends with ``.<suffix>``."""
    return name == suffix or name.endswith(f'.{suffix}')


def validate_g_idx_grouping(label: str, g_idx_run: int, g_idx_numel: int | None, k: int, g: int) -> None:
    """Reject a sequential ``g_idx`` whose length or grouping disagrees with
    ``[k, g]``."""
    if g_idx_numel is not None and g_idx_numel != k:
        raise ValueError(f'{label}: g_idx length {g_idx_numel} does not match in_features {k}; '
                         'the checkpoint grouping is inconsistent.')
    if k != g * g_idx_run:
        raise ValueError(f'{label}: g_idx run length {g_idx_run} does not divide in_features {k} '
                         f'into {g} scale groups; the checkpoint grouping is inconsistent.')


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

    # Pack directly in int32 without materializing intermediate [K, N] uint8
    # or [K // 8, N, 8] int32 buffers; peak scratch is one [K // 8, N // 8]
    # int32 slice. Hot-update IPC tensors arrive on the device, so allocate on
    # qweight.device to avoid mixing CPU and CUDA operands.
    device = qweight.device
    qw = qweight.reshape(k8, n // 8, 8)
    awq_qweight = torch.zeros(k8, 8, n // 8, dtype=torch.int32, device=device)
    for ki in range(8):
        shift_k = 4 * ki
        dst = awq_qweight[:, ki, :]
        for seq_j, nibble_pos in enumerate(AWQ_NIBBLE_ORDER):
            # Sequential GPTQ channel seq_j lands at nibble position
            # AWQ_NIBBLE_ORDER[seq_j]. Masking with 15 discards sign bits from
            # arithmetic right-shift on negative int32 words.
            col = qw[:, :, seq_j]
            nibble = col.bitwise_right_shift(shift_k).bitwise_and_(15) if shift_k else col.bitwise_and(15)
            if nibble_pos:
                nibble.bitwise_left_shift_(4 * nibble_pos)
            dst.bitwise_or_(nibble)
    awq_qweight = awq_qweight.view(k, n // 8)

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
        if err > 1e-3:
            raise ValueError(f'GPTQ to AWQ conversion verification failed: max abs err {err:.3e}')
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


def _iter_quant_configs(obj):
    """Yield every dict stored under a ``quantization_config`` key."""
    if isinstance(obj, dict):
        qc = obj.get('quantization_config')
        if isinstance(qc, dict):
            yield qc
        for key, value in obj.items():
            if key != 'quantization_config':
                yield from _iter_quant_configs(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_quant_configs(item)


def _rewrite_one_quant_config(quant_config: dict) -> dict:
    """Rewrite a single GPTQ quantization_config dict to AutoAWQ."""
    if quant_config.get('quant_method') != 'gptq':
        return quant_config
    rewritten = dict(quant_config)
    rewritten['quant_method'] = 'awq'
    rewritten['version'] = 'gemm'
    rewritten['zero_point'] = True
    rewritten.pop('desc_act', None)
    rewritten.pop('checkpoint_format', None)
    rewritten.pop('format', None)
    return rewritten


def _rewrite_quant_config(config: dict) -> dict:
    """Rewrite all GPTQ quantization metadata occurrences to the AWQ layout."""

    def _walk(obj):
        if isinstance(obj, dict):
            return {
                key: _rewrite_one_quant_config(value) if key == 'quantization_config' and isinstance(value, dict)
                else _walk(value)
                for key, value in obj.items()
            }
        if isinstance(obj, list):
            return [_walk(item) for item in obj]
        return obj

    return _walk(config)


def convert_checkpoint(src: str, dst: str, verify: bool = False):
    """Convert a GPTQ checkpoint directory to the AutoAWQ layout.

    Streams input safetensors files shard by shard so peak host memory stays
    bounded by one shard plus any cross-shard staged partial modules (instead
    of holding the entire model in RAM). A single emitted shard is written to
    ``model.safetensors``; multiple emitted shards are written as
    ``model-<i>-of-<n>.safetensors`` with a ``model.safetensors.index.json``
    weight map. All GPTQ ``quantization_config`` occurrences are rewritten to
    AWQ (with ``zero_point: True``), sequential ``g_idx`` buffers are validated
    and dropped, subdirectories are skipped, and every other regular file is
    copied verbatim. Returns ``(num_modules, max_abs_err)``.
    """
    from safetensors.torch import safe_open, save_file

    entries = [fname for fname in sorted(os.listdir(src)) if os.path.isfile(os.path.join(src, fname))]
    shard_files = [fname for fname in entries if fname.endswith('.safetensors')]

    checkpoint_format = 'gptq'
    sym = True
    config = None
    if 'config.json' in entries:
        with open(os.path.join(src, 'config.json'), encoding='utf-8') as f:
            config = json.load(f)
        for qc in _iter_quant_configs(config):
            if qc.get('quant_method') != 'gptq':
                continue
            bits = qc.get('bits', 4)
            if bits != 4:
                raise ValueError(f'Unsupported gptq `bits`: expected 4, got {bits!r}.')
            if qc.get('desc_act'):
                raise ValueError('Unsupported gptq `desc_act`: act-order reorders groups '
                                 'and the conversion assumes identity group order.')
        _, quant_config = _quant_config_location(config)
        if quant_config is None or quant_config.get('quant_method') != 'gptq':
            quant_config = next(
                (qc for qc in _iter_quant_configs(config) if qc.get('quant_method') == 'gptq'),
                quant_config,
            )
        if isinstance(quant_config, dict):
            from lmdeploy.pytorch.config import _resolve_gptq_checkpoint_format
            checkpoint_format = _resolve_gptq_checkpoint_format(quant_config)
            sym = bool(quant_config.get('sym', True))

    os.makedirs(dst, exist_ok=True)
    if config is not None:
        with open(os.path.join(dst, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(_rewrite_quant_config(config), f)
    for fname in entries:
        if fname.endswith('.safetensors') or fname in ('config.json', 'model.safetensors.index.json'):
            continue
        shutil.copyfile(os.path.join(src, fname), os.path.join(dst, fname))

    # Pre-scan safetensors headers (no tensor data loaded) so symmetric modules
    # without qzeros flush immediately upon receiving qweight + scales instead
    # of staying staged until EOF.
    known_qzeros_prefixes: set[str] | None = None
    if sym and shard_files:
        known_qzeros_prefixes = set()
        for fname in shard_files:
            with safe_open(os.path.join(src, fname), framework='pt') as f:
                for key in f.keys():
                    if _has_suffix(key, 'qzeros'):
                        known_qzeros_prefixes.add(key[:-len('qzeros')])

    err = 0.0
    num_modules = 0
    total_size = 0
    staged: dict[str, dict[str, torch.Tensor]] = {}
    converted: set[str] = set()
    converted_with_qzeros: set[str] = set()
    g_idx_info: dict[str, tuple[int, int]] = {}
    group_counts: dict[str, tuple[int, int]] = {}
    emitted_shards: list[tuple[str, list[str]]] = []

    def _flush_module(prefix: str, shard: dict[str, torch.Tensor], out: dict[str, torch.Tensor]):
        nonlocal err, num_modules
        missing = [key for key in ('qweight', 'scales') if key not in shard]
        if missing:
            raise ValueError(f'Quant shard for {prefix!r} is missing {", ".join(missing)}; '
                             'check the checkpoint integrity.')
        k = shard['qweight'].shape[0] * 8
        g = shard['scales'].shape[0]
        g_entry = g_idx_info.pop(prefix, None)
        if g_entry is not None:
            validate_g_idx_grouping(prefix, g_entry[0], g_entry[1], k, g)
        converted.add(prefix)
        if 'qzeros' in shard:
            converted_with_qzeros.add(prefix)
        group_counts[prefix] = (k, g)
        out_shard, shard_err = convert_shard(shard,
                                             verify=verify,
                                             checkpoint_format=checkpoint_format,
                                             sym=sym)
        err = max(err, shard_err)
        num_modules += 1
        for suffix, tensor in out_shard.items():
            out[f'{prefix}{suffix}'] = tensor

    def _write_shard(out: dict[str, torch.Tensor]):
        nonlocal total_size
        if not out:
            return
        tmp_name = f'.tmp-convert-{len(emitted_shards) + 1:05d}.safetensors'
        save_file(out, os.path.join(dst, tmp_name))
        total_size += sum(t.numel() * t.element_size() for t in out.values())
        emitted_shards.append((tmp_name, list(out.keys())))
        out.clear()

    try:
        for fname in shard_files:
            out: dict[str, torch.Tensor] = {}
            with safe_open(os.path.join(src, fname), framework='pt') as f:
                for name in f.keys():
                    tensor = f.get_tensor(name)
                    if _has_suffix(name, 'g_idx'):
                        run_len = sequential_g_idx_run_len(tensor)
                        if run_len is None:
                            raise ValueError(f'{name}: desc_act (act-order) GPTQ checkpoints are '
                                             'not supported; re-quantize without desc_act.')
                        prefix = name[:-len('g_idx')]
                        recorded = group_counts.get(prefix)
                        if recorded is not None:
                            validate_g_idx_grouping(name, run_len, tensor.numel(), recorded[0], recorded[1])
                        else:
                            g_idx_info[prefix] = (run_len, tensor.numel())
                        continue
                    suffix = next((s for s in ('qweight', 'scales', 'qzeros') if _has_suffix(name, s)), None)
                    if suffix is None:
                        out[name] = tensor
                        continue
                    prefix = name[:-len(suffix)]
                    if prefix in converted:
                        tolerance = 8 if checkpoint_format == 'gptq_v2' else 7
                        if (suffix == 'qzeros' and prefix not in converted_with_qzeros and sym
                                and bool((unpack_u4_lsb(tensor) == tolerance).all())):
                            converted_with_qzeros.add(prefix)
                            continue
                        raise ValueError(f'Duplicate quant key {name!r} after {prefix} converted.')
                    shard = staged.setdefault(prefix, {})
                    if suffix in shard:
                        raise ValueError(f'Duplicate quant key {name!r} staged for {prefix!r}.')
                    shard[suffix] = tensor
                    expect_qzeros = (not sym or known_qzeros_prefixes is None or prefix in known_qzeros_prefixes)
                    ready = (len(shard) == 3 if expect_qzeros else ('qweight' in shard and 'scales' in shard))
                    if ready:
                        staged.pop(prefix)
                        _flush_module(prefix, shard, out)
                        del shard
            _write_shard(out)

        leftover_out: dict[str, torch.Tensor] = {}
        for prefix, shard in list(staged.items()):
            staged.pop(prefix)
            _flush_module(prefix, shard, leftover_out)
        if g_idx_info:
            orphan = ', '.join(sorted(g_idx_info))
            raise ValueError(f'g_idx tensors for modules that never shipped quant tensors: {orphan}; '
                             'check the checkpoint integrity.')
        _write_shard(leftover_out)

        if len(emitted_shards) == 1:
            tmp_name, _ = emitted_shards[0]
            os.replace(os.path.join(dst, tmp_name), os.path.join(dst, 'model.safetensors'))
        elif len(emitted_shards) > 1:
            total = len(emitted_shards)
            weight_map: dict[str, str] = {}
            for idx, (tmp_name, keys) in enumerate(emitted_shards, start=1):
                final_name = f'model-{idx:05d}-of-{total:05d}.safetensors'
                os.replace(os.path.join(dst, tmp_name), os.path.join(dst, final_name))
                for key in keys:
                    weight_map[key] = final_name
            index = {'metadata': {'total_size': total_size}, 'weight_map': weight_map}
            with open(os.path.join(dst, 'model.safetensors.index.json'), 'w', encoding='utf-8') as f:
                json.dump(index, f, indent=2)
    except Exception:
        for tmp_name, _ in emitted_shards:
            tmp_path = os.path.join(dst, tmp_name)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        raise

    return num_modules, err
