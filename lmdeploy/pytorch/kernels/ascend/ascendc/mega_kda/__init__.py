"""Direct stream launch for the 910C Ascend C KDA recurrence."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch


FUSED_CONV_HEADS = (8, 16, 32)


def _select_conv_schedule(batch, steps, heads):
    # Route using the host-visible NPU graph shape.
    if heads != 8:
        return 128, False
    if batch == 1:
        return (32 if steps == 4 else 64), False
    if (batch == 2 and steps >= 2) or (batch == 3 and steps >= 3):
        return 64, False
    if (batch in (7, 8, 13, 14) or (batch in (9, 15) and steps >= 3)
            or (batch == 16 and steps == 4)):
        return 128, True
    return 128, False


@lru_cache(maxsize=16)
def _launcher(override, fused_conv, fp32_weights=False, heads=32, split=False, balance_tail=False,
              prepare_window=False):
    build_dir = 'build_native_release' if fused_conv else 'build'
    packaged = Path(__file__).with_name('libmega_kda_ascendc.so')
    default = packaged if packaged.is_file() else packaged.parent / build_dir / packaged.name
    library = ctypes.CDLL(override or os.getenv('LMD_MEGA_KDA_ASCENDC_LIB', str(default)))
    if balance_tail:
        launch = library.launch_mega_kda_ascendc_conv_balanced_8heads
    elif split == 32:
        launch = library.launch_mega_kda_ascendc_conv_split32_8heads
    elif split:
        launch = library.launch_mega_kda_ascendc_conv_split_8heads
    elif heads == 8:
        launch = library.launch_mega_kda_ascendc_conv_8heads
        if prepare_window:
            launch = getattr(library, 'launch_mega_kda_ascendc_conv_prepared_8heads', launch)
    elif heads == 16:
        launch = library.launch_mega_kda_ascendc_conv_16heads
    elif fp32_weights:
        launch = library.launch_mega_kda_ascendc_conv_fp32
    elif fused_conv:
        launch = library.launch_mega_kda_ascendc_conv
    else:
        launch = library.launch_mega_kda_ascendc
    launch.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * (4 if fused_conv else 5)
    if fused_conv:
        launch.argtypes += [ctypes.c_void_p] * 4 + [ctypes.c_int] * (5 if heads in (8, 16) else 4)
    launch.restype = None
    return launch


def recurrent_decode(qkv, gate, beta, log_decay, bias, cu, read_rows, write_rows, state,
                     lower_bound, *, tile_v=64, live_lengths=None, conv=None, library=None, balance_tail=False):
    """Write BF16 output and FP32 snapshots to disjoint caller-owned slots.

    cu delimits the packed requests, each of which must fit within the supplied
    write-row window. Pass valid row indices or a negative sentinel for cold
    reads and suppressed writes. An inactive request emits zero outputs.
    Pass tile_v=None to select a schedule for the fused convolution from the
    host-visible batch, window size and local head count.
    """
    batch, steps = write_rows.shape
    tokens = qkv.size(1)
    heads = beta.size(-1)
    prepare_window = (
        conv is not None and tile_v is None and heads == 8 and tokens == batch * steps
        and ((steps == 4 and batch in (4, 5, 6, 10, 11, 12))
             or (steps == 3 and batch in (6, 12, 16)))
    )
    if tile_v is None:
        tile_v, balance_tail = _select_conv_schedule(batch, steps, heads) if conv is not None else (64, False)
    channels = 3 * heads * 128
    if (lower_bound != -5.0 or not 1 <= steps <= 4 or tile_v not in (16, 32, 64, 128)
            or heads not in FUSED_CONV_HEADS or (heads in (8, 16) and conv is None)
            or (balance_tail and (tile_v != 128 or heads != 8))
            or not 1 <= batch or tokens > batch * steps
            or state.dtype != torch.float32 or state.stride()[1:] != (16384, 128, 1)
            or state.shape[1:] != (heads, 128, 128) or state.stride(0) < heads * 128 * 128
            or state.stride(0) > 2**31 - 1 or state.stride(0) % 8
            or state.device.type != 'npu'):
        raise ValueError('Unsupported Ascend C KDA layout or tile')
    inputs = (
        (qkv, (1, tokens, channels), torch.bfloat16),
        (gate, (1, tokens, heads, 128), torch.bfloat16),
        (beta, (1, tokens, heads), torch.bfloat16),
        (log_decay, (heads,), torch.float32),
        (bias, (heads, 128), torch.float32),
        (cu, (batch + 1,), torch.int32),
        (read_rows, (batch,), torch.int64),
        (write_rows, (batch, steps), torch.int64),
    )
    if live_lengths is not None:
        inputs += ((live_lengths, (batch,), torch.int32),)
    pointers = []
    for tensor, shape, dtype in inputs:
        if (tensor.shape != shape or tensor.dtype != dtype
                or tensor.device != state.device or not tensor.is_contiguous()):
            raise ValueError('Unsupported Ascend C KDA input shape, dtype, or stride')
        pointers.append(tensor.data_ptr())
    if live_lengths is None:
        pointers.append(None)
    output = torch.empty((1, tokens, heads, 128), dtype=qkv.dtype, device=qkv.device)
    stream = torch.npu.current_stream(device=qkv.device)
    blocks = 48 if balance_tail else min(48, batch * heads * (128 // tile_v))
    args = (stream.npu_stream, *pointers, state.data_ptr(), output.data_ptr(),
            batch, steps, state.stride(0))
    if conv is None:
        _launcher(library, False)(*args, tile_v, blocks)
    else:
        weights, cache, ids, history = conv
        capacity, ring, cache_channels = cache.shape
        row_stride, token_stride, channel_stride = cache.stride()
        split = tile_v if heads == 8 and tile_v in (32, 64) else 0
        if ((tile_v != 128 and not split) or ring < steps + 3 or cache_channels != channels or channel_stride != 1
                or row_stride < ring * token_stride or token_stride < channels
                or row_stride % 16 or token_stride % 16 or max(row_stride, token_stride) > 2**31 - 1
                or cache.dtype != torch.bfloat16 or cache.device != qkv.device):
            raise ValueError('Unsupported Ascend C ShortConv cache layout or tile')
        for tensor, shape, dtypes in ((weights, (4, channels), (torch.bfloat16, torch.float32)),
                                      (ids, (batch,), (torch.int32,)), (history, (batch,), (torch.int32,))):
            if (tensor.shape != shape or tensor.dtype not in dtypes
                    or tensor.device != qkv.device or not tensor.is_contiguous()):
                raise ValueError('Unsupported Ascend C ShortConv weights or metadata')
        fp32_weights = weights.dtype == torch.float32
        launch = _launcher(library, True, fp32_weights=fp32_weights, heads=heads,
                           split=split, balance_tail=balance_tail, prepare_window=prepare_window)
        conv_args = (weights.data_ptr(), cache.data_ptr(), ids.data_ptr(), history.data_ptr(),
                     ring, row_stride, token_stride, capacity)
        if heads in (8, 16):
            conv_args += (int(fp32_weights),)
        launch(*args, blocks, *conv_args)
    return output
