# Copyright (c) OpenMMLab. All rights reserved.
"""Bounded row reads from large safetensors, without mapping the entire
file."""

import json
import math
import os
import struct
from collections.abc import Iterator

import torch

_DTYPES = {
    'F8_E4M3': torch.float8_e4m3fn,
    'BF16': torch.bfloat16,
    'F16': torch.float16,
    'F32': torch.float32,
    'I8': torch.int8,
    'U8': torch.uint8,
    'I32': torch.int32,
    'I64': torch.int64,
}
# E8M0 was added after the PyTorch versions supported by some backends.
# Importing the common loader must still work for ordinary checkpoints.
if hasattr(torch, 'float8_e8m0fnu'):
    _DTYPES['F8_E8M0'] = torch.float8_e8m0fnu


def read_header(file: str, max_header_bytes: int = 128 << 20) -> tuple[dict, int]:
    """Read and validate a safetensors header without mmap."""
    with open(file, 'rb') as handle:
        size_bytes = handle.read(8)
        if len(size_bytes) != 8:
            raise ValueError('Truncated safetensors header length.')
        size = struct.unpack('<Q', size_bytes)[0]
        if not 2 <= size <= max_header_bytes:
            raise ValueError(f'Invalid safetensors header length: {size}.')
        payload = handle.read(size)
        if len(payload) != size:
            raise ValueError('Truncated safetensors header.')
    return json.loads(payload), 8 + size


def iter_tensor_rows(file: str, name: str, start: int, end: int,
                     max_chunk_bytes: int = 64 << 20) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield (absolute row start, tensor chunk) for a contiguous row range.

    The caller copies each chunk into its destination before requesting the
    next one. Peak temporary host memory is bounded by ``max_chunk_bytes``.
    """
    header, data_start = read_header(file)
    try:
        metadata = header[name]
    except KeyError as error:
        raise KeyError(f'Tensor {name!r} is absent from {file}.') from error
    shape = tuple(metadata['shape'])
    if len(shape) < 2 or any(not isinstance(n, int) or n < 1 for n in shape):
        raise ValueError(f'Tensor {name} must have a nonempty row-major shape.')
    dtype = _DTYPES.get(metadata['dtype'])
    if dtype is None:
        raise ValueError(f'Unsupported safetensors dtype for {name}: {metadata["dtype"]}.')
    if not 0 <= start <= end <= shape[0] or max_chunk_bytes < 1:
        raise ValueError('Invalid safetensors row range or chunk limit.')
    offset_start, offset_end = metadata['data_offsets']
    row_bytes = math.prod(shape[1:]) * dtype.itemsize
    if offset_end - offset_start != shape[0] * row_bytes:
        raise ValueError(f'Tensor {name} metadata size does not match its shape.')
    rows_per_chunk = max(1, max_chunk_bytes // row_bytes)
    fd = os.open(file, os.O_RDONLY)
    try:
        file_size = os.fstat(fd).st_size
        if data_start + offset_end > file_size:
            raise ValueError(f'Tensor {name} data exceeds file size.')
        for row_start in range(start, end, rows_per_chunk):
            row_end = min(row_start + rows_per_chunk, end)
            length = (row_end - row_start) * row_bytes
            absolute = data_start + offset_start + row_start * row_bytes
            data = bytearray(os.pread(fd, length, absolute))
            if len(data) != length:
                raise OSError(f'Short safetensors read for {name} at row {row_start}.')
            values = torch.frombuffer(data, dtype=torch.uint8).view(dtype)
            yield row_start, values.reshape((row_end - row_start, *shape[1:]))
    finally:
        os.close(fd)


def read_tensor(file: str, name: str, max_tensor_bytes: int = 1 << 30) -> torch.Tensor:
    """Read one bounded tensor from a shard that is too large to mmap."""
    header, data_start = read_header(file)
    try:
        metadata = header[name]
    except KeyError as error:
        raise KeyError(f'Tensor {name!r} is absent from {file}.') from error
    shape = tuple(metadata['shape'])
    dtype = _DTYPES.get(metadata['dtype'])
    if dtype is None or any(not isinstance(n, int) or n < 0 for n in shape):
        raise ValueError(f'Invalid safetensors shape or dtype for {name}.')
    offset_start, offset_end = metadata['data_offsets']
    length = offset_end - offset_start
    if length < 0 or length > max_tensor_bytes or length != math.prod(shape) * dtype.itemsize:
        raise ValueError(f'Tensor {name} exceeds the bounded read limit or has invalid metadata.')
    fd = os.open(file, os.O_RDONLY)
    try:
        if data_start + offset_end > os.fstat(fd).st_size:
            raise ValueError(f'Tensor {name} data exceeds file size.')
        data = bytearray(os.pread(fd, length, data_start + offset_start))
    finally:
        os.close(fd)
    if len(data) != length:
        raise OSError(f'Short safetensors read for {name}.')
    return torch.frombuffer(data, dtype=torch.uint8).view(dtype).reshape(shape)
