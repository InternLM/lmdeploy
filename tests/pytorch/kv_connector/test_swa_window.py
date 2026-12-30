# Copyright (c) OpenMMLab. All rights reserved.
import pytest

from lmdeploy.pytorch.kv_connector.mooncake.store.worker_threads import _append_swa


@pytest.mark.parametrize('boundary', [64, 1984, 2048, 4096, 131072])
def test_swa_store_window(boundary):
    count = min(32, boundary // 64)
    src = tuple(range(99, 99 - count, -1))
    dst = tuple(34 + i % 34 for i in range(boundary // 64 - count, boundary // 64))
    source = bytearray(i % 251 for i in range(3000))
    target = bytearray(3000)
    rows = ((0, 8, 100), (1000, 16, 100))
    a, b, x, y = [], [], [], []
    _append_swa(rows, src, boundary, a, x)
    _append_swa(rows, dst, boundary, b, y)
    assert x == y
    for i, j, n in zip(a, b, x, strict=True):
        target[j:j + n] = source[i:i + n]
    for offset, stride, _ in rows:
        for s, d in zip(src, dst, strict=True):
            i, j = offset + stride * s, offset + stride * d
            assert target[j:j + stride] == source[i:i + stride]
    for bad in (src[:-1], (100,) + src[1:], (-1,) + src[1:]):
        with pytest.raises(ValueError):
            _append_swa(rows, bad, boundary, [], [])


@pytest.mark.parametrize('boundary', [96, 192, 256])
def test_swa_store_window_ring(boundary):
    """Store page count and alignment follow the published ring."""
    from lmdeploy.pytorch.spec_decode.swa import Ring

    ring = Ring(32, 256, 10)
    count = min(ring.window // ring.page, boundary // ring.page)
    src = tuple(range(39, 39 - count, -1))
    dst = tuple(ring.pages + i % ring.pages
                for i in range(boundary // ring.page - count, boundary // ring.page))
    source = bytearray(i % 251 for i in range(3000))
    target = bytearray(3000)
    rows = ((0, 8, 48), )
    a, b, x, y = [], [], [], []
    _append_swa(rows, src, boundary, a, x, ring)
    _append_swa(rows, dst, boundary, b, y, ring)
    for i, j, n in zip(a, b, x, strict=True):
        target[j:j + n] = source[i:i + n]
    for s, d in zip(src, dst, strict=True):
        i, j = 8 * s, 8 * d
        assert target[j:j + 8] == source[i:i + 8]
    # The default geometry must reject a page width it cannot align.
    with pytest.raises(ValueError):
        _append_swa(rows, src, boundary, [], [])
