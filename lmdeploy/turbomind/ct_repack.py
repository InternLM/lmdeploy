# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Compressed-tensors W4A16 to AutoAWQ checkpoint conversion.

The module owns the bit-level conversion between two packed u4 layouts. It
serves offline checkpoint repack and the test fixtures that synthesize tiny
compressed-tensors models. Loading-path integration is out of scope here.

Checkpoint layouts
------------------

ct input shard, one ``.pt`` file per linear, groups along the input dim K:

- ``weight_packed``     int32 [N, K // 8]. Eight 4-bit codes per int32,
  LSB-first along K. Code = q + 8, q in [-8, 7].
- ``weight_scale``      float16 [N, G]. One scale per group of 128 along K.
- ``weight_zero_point`` int8 [N, G]. Constant 8. Symmetric schemes carry
  no packed zero point. Compressed-tensors stores the constant unpacked.
- ``bias``              float16 [N].

AutoAWQ output tensors, one linear per output shard:

- ``qweight`` int32 [K, N // 8]. One int32 holds the 8 output channels of
  one input row k. Sequential channel j lands at nibble position
  ``AWQ_NIBBLE_ORDER[j]``. This permutation is not an involution: packing
  with ``AWQ_NIBBLE_ORDER.index(j)`` instead still produces valid-looking
  u4 data, but the weights are wrong. The suite keeps a defensive test on
  that trap.
- ``scales`` float16 [G, N].
- ``qzeros`` int32 [G, N // 8]. Symmetric checkpoints carry no zero point.
  The AutoAWQ convention pads every nibble with 8, so each word reads
  ``0x88888888`` (int32 value -2004318072).
- ``bias``   float16 [N].

``convert_checkpoint`` writes them under fully-qualified keys
(``<module>.qweight`` …) into per-linear ``model-*-of-*.safetensors``
shards with a ``model.safetensors.index.json`` weight map, and extends
the config with an AutoAWQ ``quantization_config`` — the layout the
TurboMind engine's checkpoint loader and quant parser consume (see
``convert_checkpoint``).

Both layouts dequantize as ``w = (code - 8) * scale`` per group along K.
``awq_dequant`` reads converted tensors back through lmdeploy's own
``weight_format._unpack_awq_gemm``, so the roundtrip shares one code
path with checkpoint loading and cannot drift from the loader.

Streaming and memory
--------------------

``convert_checkpoint`` processes one shard (one linear) at a time and never
holds two shards. Peak host memory stays near 3 bytes per weight element of
the largest shard. Breakdown: packed input 0.5, unpacked uint8 codes 1.0,
transposed copy 1.0, qweight output 0.5. The bound depends on the single
largest linear only, not on the shard count. ``verify`` adds about 8 bytes
per element for two float32 dequant copies. A 190.8 GB real checkpoint
therefore repacks in host memory bounded by its largest fused linear. A
2B-parameter shard needs about 6 GB without ``verify``. It needs about
22 GB with ``verify``.

Example
-------

    from lmdeploy.turbomind import ct_repack
    ct_repack.convert_checkpoint('/path/ct_model', '/path/awq_model')
"""

from __future__ import annotations

import json
import os

import torch
from safetensors.torch import save_file

from lmdeploy.turbomind.checkpoint import SAFE_WEIGHT_INDEX_NAME
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

AWQ_NIBBLE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
CT_SYMMETRIC_ZERO = 8

# The literal 0x88888888 exceeds the int32 range. Materialize through int64
# and cast, or torch.full with dtype=torch.int32 raises.
AWQ_SYMMETRIC_QZEROS_WORD = int(torch.full((), 0x88888888, dtype=torch.int64).to(torch.int32).item())

GROUP_SIZE = 128
SUPPORTED_GROUP_SIZES = frozenset({32, 128})
BITS = 4
WEIGHT_DTYPE = torch.float16


def _get_u4_slices(x, dtype):
    """Split a packed u4 tensor into its low/high nibble planes."""
    planes = {torch.int32: 8, torch.uint8: 2}
    xs = []
    for _ in range(planes[x.dtype]):
        xs.append((x & 15).to(dtype))
        x = x >> 4
    return xs


def _unpack_awq_gemm(x):
    """Unpack AWQ gemm words with the ``[0, 4, 1, 5, 2, 6, 3, 7]`` order.

    Pure torch on purpose: callers on a PyTorch-only installation import
    this module without the native extension present.
    """
    xs = _get_u4_slices(x, torch.uint8)
    ys = [xs[i] for i in (0, 4, 1, 5, 2, 6, 3, 7)]
    return torch.stack(ys, dim=-1).view(*x.shape[:-1], -1)

def validate_ct_geometry(lines, group_size: int = GROUP_SIZE) -> None:
    """Reject linear shapes that break the W4A16 conversion constraints.

    ``lines`` is an iterable of ``(name, out_features, in_features)``.
    """
    for name, n, k in lines:
        if k % group_size != 0:
            raise ValueError(f'{name}: in_features {k} is not a multiple of the group size {group_size}')
        if n % 8 != 0:
            raise ValueError(f'{name}: out_features {n} is not a multiple of 8 (AWQ packs 8 channels per int32)')


def quantize_ct(w: torch.Tensor, group: int = GROUP_SIZE, bits: int = BITS):
    """Quantize a float weight [N, K] with ct W4A16 symmetric semantics.

    Returns ``(weight_packed int32 [N, K // 8], weight_scale float16
    [N, G], weight_zero_point int8 [N, G])``.
    """
    n, k = w.shape
    g = k // group
    wf = w.float().view(n, g, group)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / (2 ** (bits - 1) - 1)
    q = torch.clamp(torch.round(wf / scale), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    code = (q + 2 ** (bits - 1)).to(torch.int32).view(n, g, group // 8, 8)
    packed = torch.zeros(n, g, group // 8, dtype=torch.int32)
    for j in range(8):
        # pack-quantized: element j of the group occupies bits [4j, 4j + 4)
        packed |= code[..., j] << (4 * j)
    packed = packed.view(n, k // 8)
    scale = scale.squeeze(-1).to(WEIGHT_DTYPE)
    zero = torch.full((n, g), CT_SYMMETRIC_ZERO, dtype=torch.int8)
    return packed, scale, zero


def unpack_u4_lsb(packed: torch.Tensor) -> torch.Tensor:
    """Split int32 words into uint8 nibbles LSB-first: [.., M] -> [.., M, 8]."""
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32) * 4
    return ((packed[..., None] >> shifts) & 15).to(torch.uint8)


def pack_awq_u4(codes: torch.Tensor) -> torch.Tensor:
    """Pack uint8 codes ``[rows, n]`` into AutoAWQ int32 ``[rows, n // 8]``."""
    rows, n = codes.shape
    view = codes.contiguous().view(rows, n // 8, 8)
    packed = torch.zeros(rows, n // 8, dtype=torch.int32, device=codes.device)
    for seq_j in range(8):
        # sequential channel seq_j lands at nibble position AWQ_NIBBLE_ORDER[seq_j]
        nibble_pos = AWQ_NIBBLE_ORDER[seq_j]
        packed |= view[..., seq_j].to(torch.int32) << (4 * nibble_pos)
    return packed


def unpack_ct_zero_point(weight_zero_point: torch.Tensor, n: int, g: int) -> torch.Tensor:
    """Unpack a packed ct ``weight_zero_point`` into uint8 ``[g, n]`` codes.

    Accepts packed ``int32`` ``[n // 8, g]`` (eight 4-bit codes per word,
    LSB-first along dim 0, matching ``CompressedTensorFormat.normalize``).
    Unpacked asymmetric zero points are rejected because historical exporters
    differ on signed ``[-8, 7]`` vs shifted ``[0, 15]`` offsets.
    """
    if weight_zero_point.dtype == torch.int32 and tuple(weight_zero_point.shape) == (n // 8, g):
        return unpack_u4_lsb(weight_zero_point.t().contiguous()).reshape(g, n)
    raise ValueError(
        f'unsupported asymmetric weight_zero_point shape/dtype '
        f'{tuple(weight_zero_point.shape)}/{weight_zero_point.dtype}; expected packed int32 {(n // 8, g)}')


def ct_dequant(weight_packed: torch.Tensor,
               weight_scale: torch.Tensor,
               weight_zero_point: torch.Tensor | None = None) -> torch.Tensor:
    """Reference dequant of a ct shard to float32 [N, K]."""
    n, k8 = weight_packed.shape
    k = k8 * 8
    g = weight_scale.shape[1]
    group = k // g
    codes = unpack_u4_lsb(weight_packed).reshape(n, k).float()
    if weight_zero_point is None:
        zeros = float(CT_SYMMETRIC_ZERO)
    else:
        zeros = unpack_ct_zero_point(weight_zero_point, n, g).t().float().repeat_interleave(group, dim=1)
    scale = weight_scale.float().repeat_interleave(group, dim=1)
    return (codes - zeros) * scale


def is_symmetric_zero_point(weight_zero_point: torch.Tensor) -> bool:
    """Return whether a ct ``weight_zero_point`` holds the symmetric constant.

    Unpacked zero points (e.g. int8 ``[N, G]``) store literal ``8``. Packed
    ``int32`` zero points store eight ``8`` nibbles per word (``0x88888888``,
    signed ``-2004318072`` — compared via ``AWQ_SYMMETRIC_QZEROS_WORD`` to
    avoid unsigned/signed int32 mismatch in PyTorch).
    """
    expected = AWQ_SYMMETRIC_QZEROS_WORD if weight_zero_point.dtype == torch.int32 else CT_SYMMETRIC_ZERO
    return bool((weight_zero_point == expected).all())


def ct_to_awq(weight_packed: torch.Tensor,
              weight_scale: torch.Tensor,
              weight_zero_point: torch.Tensor | None = None,
              *,
              group_size: int | None = None,
              symmetric: bool = True):
    """Convert the ct tensors of one linear to the AutoAWQ layout.

    Supports ``group_size`` in ``{32, 128}`` (inferred from ``weight_packed``
    and ``weight_scale`` unless passed explicitly), plus symmetric (default)
    and asymmetric (``symmetric=False``) 4-bit zero points.

    Returns ``(qweight int32 [K, N // 8], scales float16 [G, N], qzeros
    int32 [G, N // 8])``.
    """
    n, k8 = weight_packed.shape
    k = k8 * 8
    g = weight_scale.shape[1]
    if n % 8 != 0:
        raise ValueError(
            f'ct_to_awq requires weight_packed rows n divisible by 8, got n={n} '
            f'(weight_packed shape {tuple(weight_packed.shape)})')
    if weight_scale.shape[0] != n or g <= 0 or k % g != 0:
        raise ValueError(
            f'shape mismatch: weight_packed {tuple(weight_packed.shape)}, weight_scale {tuple(weight_scale.shape)}')
    inferred_group_size = k // g
    if group_size is not None:
        if inferred_group_size != group_size:
            raise ValueError(
                f'group_size mismatch: expected {group_size}, got {inferred_group_size} '
                f'(weight_packed {tuple(weight_packed.shape)}, weight_scale {tuple(weight_scale.shape)})')
    elif inferred_group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f'shape mismatch: weight_packed {tuple(weight_packed.shape)}, weight_scale {tuple(weight_scale.shape)} '
            f'(inferred group_size={inferred_group_size}, supported={sorted(SUPPORTED_GROUP_SIZES)})')

    if symmetric:
        if weight_zero_point is not None and not is_symmetric_zero_point(weight_zero_point):
            raise ValueError('ct symmetric zero point must be 8 everywhere')
        qzeros = torch.full((g, n // 8), AWQ_SYMMETRIC_QZEROS_WORD, dtype=torch.int32, device=weight_packed.device)
    else:
        if weight_zero_point is None:
            raise ValueError('asymmetric ct checkpoint requires weight_zero_point')
        zp_gn = unpack_ct_zero_point(weight_zero_point, n, g)
        qzeros = pack_awq_u4(zp_gn)

    codes = unpack_u4_lsb(weight_packed).reshape(n, k)
    codes_t = codes.t().contiguous()
    del codes
    qweight = pack_awq_u4(codes_t)
    scales = weight_scale.t().contiguous()
    if scales.dtype != WEIGHT_DTYPE:
        scales = scales.to(WEIGHT_DTYPE)
    return qweight, scales, qzeros


def awq_dequant(qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor) -> torch.Tensor:
    """Dequant AutoAWQ tensors back to float32 [N, K].

    Reads through lmdeploy's own AWQ unpack, so this path matches checkpoint loading bit for bit. The helper is
    module-local: this module imports without a built TurboMind extension.
    """
    k, n8 = qweight.shape
    n = n8 * 8
    g, _ = scales.shape
    group = k // g
    w = _unpack_awq_gemm(qweight).view(g, group, n)
    zero = _unpack_awq_gemm(qzeros)
    return ((w.float() - zero[:, None]) * scales.float()[:, None]).reshape(-1, n).t()


def convert_shard(ct_shard: dict,
                  verify: bool = False,
                  *,
                  group_size: int | None = None,
                  symmetric: bool = True):
    """Convert one ct shard dict to the AutoAWQ shard dict.

    With ``verify``, run the exact roundtrip and raise on any nonzero
    error. Returns ``(shard_dict, err)``. ``err`` is ``None`` without
    ``verify``.
    """
    zp = ct_shard.get('weight_zero_point')
    qweight, scales, qzeros = ct_to_awq(ct_shard['weight_packed'],
                                        ct_shard['weight_scale'],
                                        zp,
                                        group_size=group_size,
                                        symmetric=symmetric)
    out = {'qweight': qweight, 'scales': scales, 'qzeros': qzeros}
    if 'bias' in ct_shard:
        out['bias'] = ct_shard['bias']
    err = None
    if verify:
        ref_scale = ct_shard['weight_scale']
        if ref_scale.dtype != WEIGHT_DTYPE:
            ref_scale = ref_scale.to(WEIGHT_DTYPE)
        err = (ct_dequant(ct_shard['weight_packed'], ref_scale, None if symmetric else zp)
               - awq_dequant(qweight, scales, qzeros)).abs().max().item()
        if err != 0.0:
            raise AssertionError(f'roundtrip mismatch: max abs err {err}')
    return out, err


def convert_checkpoint(src: str, dst: str, verify: bool = False):
    """Convert a ct checkpoint directory to an engine-loadable AutoAWQ
    checkpoint directory.

    A ct directory holds one ``config.json`` plus one ``.pt`` file per
    linear; see the module docstring for the shard schema. Shards stream
    one at a time, so peak host memory follows the largest shard (see the
    module docstring).

    The output is what the TurboMind engine's checkpoint loader consumes:
    one ``model-<i>-of-<n>.safetensors`` per converted linear holding
    fully-qualified keys (``<module>.qweight`` / ``.scales`` /
    ``.qzeros`` / ``.bias``), a ``model.safetensors.index.json`` weight
    map, and the source ``config.json`` extended with an AutoAWQ
    ``quantization_config`` (awq / gemm / 4-bit / g128). Module spellings
    come from the shard file names: the ct checkpoint must already name
    its linear shards the way the target model expects — the conversion
    cannot invent or rename modules.

    Returns ``(shard_count, worst_roundtrip_err)``; the error is ``None``
    without ``verify``.
    """
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(src, 'config.json')) as f:
        config = json.load(f)
    names = sorted(name for name in os.listdir(src) if name.endswith('.pt'))
    if not names:
        raise FileNotFoundError(f'no .pt shards under {src}')
    total = len(names)
    weight_map: dict[str, str] = {}
    total_size = 0
    worst = None
    for idx, name in enumerate(names, start=1):
        shard = torch.load(os.path.join(src, name), map_location='cpu', weights_only=True)
        awq, err = convert_shard(shard, verify=verify)
        stem = name[:-len('.pt')]
        tensors = {f'{stem}.{suffix}': tensor for suffix, tensor in awq.items()}
        shard_name = f'model-{idx:05d}-of-{total:05d}.safetensors'
        save_file(tensors, os.path.join(dst, shard_name))
        for key, tensor in tensors.items():
            weight_map[key] = shard_name
            total_size += tensor.numel() * tensor.element_size()
        if err is not None:
            worst = err if worst is None else max(worst, err)
        del shard, awq, tensors
    index = {'metadata': {'total_size': total_size}, 'weight_map': weight_map}
    with open(os.path.join(dst, SAFE_WEIGHT_INDEX_NAME), 'w') as f:
        json.dump(index, f, indent=2)
    quant_config = {
        'quant_method': 'awq',
        'version': 'gemm',
        'bits': BITS,
        'group_size': GROUP_SIZE,
        'zero_point': True,
    }
    out_config = {**config, 'quantization_config': quant_config}
    with open(os.path.join(dst, 'config.json'), 'w') as f:
        json.dump(out_config, f, indent=2)
    note = '' if worst is None else f', worst roundtrip err {worst}'
    logger.info(f'converted {len(names)} shards to {dst}{note}')
    return len(names), worst
