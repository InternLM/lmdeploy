# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.backends.cuda.cache import CudaCacheBackend
from lmdeploy.pytorch.backends.default.cache import DefaultCacheBackend
from lmdeploy.pytorch.engine.cache_engine.engine import CacheEngine
from lmdeploy.pytorch.engine.cache_engine.layout import (
    TMA_ALIGNMENT_BYTES,
    CacheAllocation,
    CachePool,
    PackedBlockCacheLayout,
    PageMajorBlockCacheLayout,
    build_unified_state_view,
    check_tma_16b_alignment,
)
from lmdeploy.pytorch.engine.cache_engine.schema import CacheDesc, CacheTensorSpec
from lmdeploy.pytorch.engine.cache_engine.unified_guards import (
    assert_flatten_kv_cache_strided_compatible,
    assert_no_separate_checkpoint_pool,
    assert_num_gpu_blocks_page_semantics,
    assert_page_major_specs_eligible,
    assert_zero_block_reservation,
    resolve_page_table_width,
)

cuda_available = torch.cuda.is_available()


def _spec(name, shape, dtype=torch.bfloat16, alignment=16):
    return CacheTensorSpec(name, CacheDesc(shape=list(shape), dtype=dtype, alignment=alignment))


def _gqa_specs():
    return (_spec('k_cache', (4, 2, 8)), _spec('v_cache', (4, 2, 8)))


def _mla_specs():
    return (_spec('k_cache', (4, 1, 64)), _spec('v_cache', (64, 1, 0)))


def _quant_specs():
    return (_spec('k_cache', (4, 2, 8)), _spec('v_cache', (4, 2, 8)), _spec('quant_0', (4, 2),
                                                                            torch.float32),
            _spec('quant_1', (4, 2), torch.float32))


def _mirror_into_page_major(raw_pool, page_bytes, layer_stride_bytes, packed_pool):
    """Copy packed layout bytes into page-major byte order for equivalence
    checks."""
    num_pages = raw_pool.size(0)
    for layer in range(packed_pool.size(0)):
        start = layer * layer_stride_bytes
        raw_pool[:, start:start + layer_stride_bytes] = packed_pool[layer].reshape(
            num_pages, layer_stride_bytes)


@pytest.mark.parametrize('specs,num_layers,num_blocks', [
    (_gqa_specs(), 2, 3),
    (_mla_specs(), 2, 2),
    (_quant_specs(), 3, 2),
])
def test_page_major_views_match_packed_layout(specs, num_layers, num_blocks):
    """Page-major typed views must be bitwise-equal to packed layout views."""
    layout = PageMajorBlockCacheLayout(specs, num_layers=num_layers)
    packed_allocation = PackedBlockCacheLayout(specs, num_layers=num_layers).allocate(
        num_blocks, 'cpu')
    raw_pool, allocation = layout.allocate_with_backing(num_blocks, 'cpu')

    assert raw_pool.numel() == num_blocks * layout.page_bytes
    assert allocation.pools[0].entry_axis == 0
    assert allocation.pools[0].tensor.size(0) == num_blocks

    kv_bytes = raw_pool.view(num_blocks, layout.page_bytes)
    _mirror_into_page_major(kv_bytes, layout.page_bytes, layout.layer_stride_bytes,
                            packed_allocation.pools[0].tensor)

    for packed_view, view in zip(packed_allocation.tensor_views, allocation.tensor_views):
        assert view.dtype == packed_view.dtype
        assert view.shape == packed_view.shape
        itemsize = packed_view.dtype.itemsize
        assert view.stride(0) == layout.layer_stride_bytes // itemsize
        assert view.stride(1) == layout.page_bytes // itemsize
        assert view.stride(-1) == 1
        assert torch.equal(view, packed_view)


@pytest.mark.parametrize('specs', [_gqa_specs(), _mla_specs(), _quant_specs()])
def test_page_major_read_write_roundtrip(specs):
    """Writes through typed views must land at the documented byte offsets."""
    num_layers, num_blocks = 2, 2
    layout = PageMajorBlockCacheLayout(specs, num_layers=num_layers)
    raw_pool, allocation = layout.allocate_with_backing(num_blocks, 'cpu')

    values = []
    for view in allocation.tensor_views:
        value = torch.randn(view.shape, dtype=view.dtype)
        view.copy_(value)
        values.append(value)

    kv_bytes = raw_pool.view(num_blocks, layout.page_bytes)
    offset = 0
    for spec, value in zip(specs, values):
        desc = spec.desc
        for layer in range(num_layers):
            start = layer * layout.layer_stride_bytes + offset
            page_view = kv_bytes[:, start:start + desc.size].view(desc.dtype)
            page_view = page_view.view((num_blocks, *desc.shape))
            assert torch.equal(page_view, value[layer])
        offset += desc.aligned_size


def test_page_major_empty_pool_and_descriptor():
    layout = PageMajorBlockCacheLayout(_gqa_specs(), num_layers=2)
    raw_pool, allocation = layout.allocate_with_backing(0, 'cpu')
    assert raw_pool.numel() == 0
    assert all(view.size(1) == 0 for view in allocation.tensor_views)

    descriptor = layout.descriptor
    assert descriptor.is_page_major
    assert descriptor.num_layers == 2
    assert descriptor.page_bytes == layout.page_bytes == 512
    assert descriptor.layer_stride_bytes == 256
    assert descriptor.kv_base_offset_bytes == 0
    assert descriptor.block_bytes == layout.page_bytes
    assert descriptor.spec_names == ('k_cache', 'v_cache')
    assert descriptor.spec_offsets == (0, 128)

    unified = PageMajorBlockCacheLayout(_gqa_specs(),
                                        num_layers=2,
                                        kv_base_offset_bytes=2048,
                                        block_bytes=2048)
    assert unified.descriptor.kv_base_offset_bytes == 2048
    assert unified.descriptor.block_bytes == 2048


def test_torch_block_cache_copy_on_page_major_pool():
    specs = _gqa_specs()
    layout = PageMajorBlockCacheLayout(specs, num_layers=2)
    _, allocation = layout.allocate_with_backing(4, 'cpu')
    allocation.tensor_views[0][0, 1].fill_(1.0)

    copier = DefaultCacheBackend.build_block_copy(allocation, num_logical_blocks=4,
                                                  pages_per_block=1)
    copier.copy(torch.tensor([1]), torch.tensor([3]))
    assert allocation.tensor_views[0][0, 3].equal(torch.full((4, 2, 8), 1.0, dtype=torch.bfloat16))

    layout2 = PageMajorBlockCacheLayout(specs, num_layers=2)
    _, allocation2 = layout2.allocate_with_backing(4, 'cpu')
    allocation2.tensor_views[0][0, 2].fill_(2.0)
    allocation2.tensor_views[1][0, 2].fill_(3.0)
    copier2 = DefaultCacheBackend.build_block_copy(allocation2, num_logical_blocks=2,
                                                   pages_per_block=2)
    copier2.copy(torch.tensor([1]), torch.tensor([0]))
    assert allocation2.tensor_views[0][0, 0].equal(torch.full((4, 2, 8), 2.0, dtype=torch.bfloat16))
    assert allocation2.tensor_views[1][0, 0].equal(torch.full((4, 2, 8), 3.0, dtype=torch.bfloat16))


def test_connector_kv_caches_rejects_page_major_entry_axis():
    """Unmigrated external KV connectors must reject entry_axis=0 pools (PR-D
    pending)."""
    layout = PageMajorBlockCacheLayout(_gqa_specs(), num_layers=2)
    _, allocation = layout.allocate_with_backing(2, 'cpu')

    engine = CacheEngine.__new__(CacheEngine)
    engine.gpu_allocation = allocation
    with pytest.raises(ValueError, match='entry_axis'):
        engine.connector_kv_caches


@pytest.mark.skipif(not cuda_available, reason='requires CUDA')
def test_cuda_block_cache_copy_on_page_major_pool():
    specs = _gqa_specs()
    layout = PageMajorBlockCacheLayout(specs, num_layers=2)
    _, allocation = layout.allocate_with_backing(4, 'cuda')
    allocation.tensor_views[0][1, 2].fill_(3.0)
    allocation.tensor_views[1][0, 3].fill_(5.0)

    copier = CudaCacheBackend.build_block_copy(allocation, num_logical_blocks=2,
                                               pages_per_block=2)
    copier.copy(torch.tensor([1], device='cuda'), torch.tensor([0], device='cuda'))
    torch.cuda.synchronize()
    assert allocation.tensor_views[0][1, 0].equal(
        torch.full((4, 2, 8), 3.0, dtype=torch.bfloat16, device='cuda'))
    assert allocation.tensor_views[1][0, 1].equal(
        torch.full((4, 2, 8), 5.0, dtype=torch.bfloat16, device='cuda'))

@pytest.mark.skipif(not cuda_available, reason='requires CUDA')
@pytest.mark.parametrize('kv_layout', ['bshd', 'bhsd'])
@pytest.mark.parametrize('flatten_kv_layout', ['hsd', 'shd'])
def test_flatten_kv_cache_matches_packed_layout(kv_layout, flatten_kv_layout):
    from lmdeploy.pytorch.kernels.cuda.flatten_kv_cache import flatten_kv_cache

    specs = (_gqa_specs() if kv_layout == 'bshd'
             else (_spec('k_cache', (2, 4, 8)), _spec('v_cache', (2, 4, 8))))
    num_layers, num_blocks = 3, 4
    page_major = PageMajorBlockCacheLayout(specs, num_layers=num_layers)
    packed = PackedBlockCacheLayout(specs, num_layers=num_layers).allocate(num_blocks, 'cuda')

    _, allocation = page_major.allocate_with_backing(num_blocks, 'cuda')
    kv_bytes = allocation.pools[0].tensor
    packed_bytes = packed.pools[0].tensor
    packed_bytes.view(-1).copy_((torch.arange(packed_bytes.numel(), device='cuda',
                                              dtype=torch.int32) % 251).to(torch.uint8))
    for layer in range(num_layers):
        start = layer * page_major.layer_stride_bytes
        kv_bytes[:, start:start + page_major.layer_stride_bytes] = packed_bytes[layer].reshape(
            num_blocks, page_major.layer_stride_bytes)

    seqlens = torch.tensor([5, 3], device='cuda')
    block_offsets = torch.tensor([[0, 1, 2], [3, 0, 0]], device='cuda', dtype=torch.int64)
    start_loc = seqlens.cumsum(0) - seqlens

    outputs = {}
    for target, views in (('page_major', allocation.tensor_views), ('packed', packed.tensor_views)):
        k_caches, v_caches = views[0][1], views[1][1]
        assert_flatten_kv_cache_strided_compatible(k_caches, v_caches, kv_layout=kv_layout)
        k_states, v_states = flatten_kv_cache(k_caches,
                                              v_caches,
                                              seqlens,
                                              block_offsets,
                                              start_loc=start_loc,
                                              kv_layout=kv_layout,
                                              flatten_kv_layout=flatten_kv_layout)
        outputs[target] = (k_states, v_states)

    assert torch.equal(outputs['page_major'][0], outputs['packed'][0])
    assert torch.equal(outputs['page_major'][1], outputs['packed'][1])


@pytest.mark.skipif(not cuda_available, reason='requires CUDA')
def test_indexed_chunk_state_rejects_aliased_separate_checkpoint_pool():
    """Verify indexed_chunk_state.py:486-487 rejects a separate checkpoint view
    from the unified pool."""
    from lmdeploy.pytorch.kernels.cuda.indexed_chunk_state import indexed_chunk_state_fwd

    raw_pool = torch.zeros(4 * 4096, dtype=torch.uint8, device='cuda')
    pool = build_unified_state_view(raw_pool,
                                    g_bytes=2048,
                                    slot_shape=(2, 16, 16),
                                    dtype=torch.float32,
                                    num_units=4)
    cp_alias = build_unified_state_view(raw_pool,
                                        g_bytes=2048,
                                        slot_shape=(2, 16, 16),
                                        dtype=torch.float32,
                                        num_units=4)
    k = torch.zeros((1, 4, 2, 16), dtype=torch.bfloat16, device='cuda')
    w = torch.zeros((1, 4, 2, 16), dtype=torch.bfloat16, device='cuda')
    u = torch.zeros((1, 4, 2, 16), dtype=torch.bfloat16, device='cuda')
    ids = torch.tensor([1], dtype=torch.int64, device='cuda')
    with pytest.raises(ValueError, match='must not share storage'):
        indexed_chunk_state_fwd(k, w, u, pool, input_ids=ids, final_ids=ids,
                                checkpoint_pool=cp_alias)

def test_flatten_kv_cache_strided_guard():
    k = torch.zeros((2, 4, 2, 8), dtype=torch.bfloat16)
    v = torch.zeros((2, 4, 2, 8), dtype=torch.bfloat16)
    assert_flatten_kv_cache_strided_compatible(k, v)

    # MLA zero head-dim value cache is accepted without strict inner checks.
    v_zero = torch.zeros((2, 4, 2, 0), dtype=torch.bfloat16)
    assert_flatten_kv_cache_strided_compatible(k, v_zero)

    # A non-contiguous inner axis or misaligned page stride must be rejected.
    k_noncontig = torch.zeros((2, 8, 2, 8), dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(ValueError, match='contiguous'):
        assert_flatten_kv_cache_strided_compatible(k_noncontig, v)

    k_page_pad = torch.as_strided(torch.zeros(64, dtype=torch.bfloat16), (2, 4, 1, 3),
                                  (10, 3, 3, 1))
    with pytest.raises(ValueError, match='page stride'):
        assert_flatten_kv_cache_strided_compatible(k_page_pad, v)

    with pytest.raises(ValueError, match='Unsupported kv_layout'):
        assert_flatten_kv_cache_strided_compatible(k, v, kv_layout='nhwc')


def test_separate_checkpoint_pool_guards():
    storage = torch.zeros(256, dtype=torch.uint8)
    runtime_pool = storage[64:].view(torch.float32).as_strided((1, 1, 4, 4), (16, 16, 4, 1))
    checkpoint_pool = storage[64:].view(torch.float32).as_strided((1, 1, 4, 4), (16, 16, 4, 1))
    with pytest.raises(ValueError, match='must not share storage'):
        assert_no_separate_checkpoint_pool(runtime_pool, checkpoint_pool)

    assert_no_separate_checkpoint_pool(runtime_pool, torch.zeros(1, 1, 4, 4))
    assert_no_separate_checkpoint_pool(runtime_pool, None, unified_mode=True)
    with pytest.raises(ValueError, match='separate checkpoint pool'):
        assert_no_separate_checkpoint_pool(runtime_pool, torch.zeros(1, 1, 4, 4), unified_mode=True)


def test_resolve_page_table_width():
    assert resolve_page_table_width(5, 64, 16, unified_mode=True) == 20
    assert resolve_page_table_width(5, 64, 16, unified_mode=False) == 5
    assert resolve_page_table_width(0, 64, 16, unified_mode=True) == 0
    with pytest.raises(ValueError, match='multiple'):
        resolve_page_table_width(5, 64, 48, unified_mode=True)
    with pytest.raises(ValueError, match='positive'):
        resolve_page_table_width(5, 0, 16, unified_mode=True)
    with pytest.raises(ValueError, match='non-negative'):
        resolve_page_table_width(-1, 64, 16, unified_mode=False)


def test_num_gpu_blocks_page_semantics():
    assert_num_gpu_blocks_page_semantics(6, kv_view_pages=6)
    assert_num_gpu_blocks_page_semantics(3,
                                         kv_view_pages=6,
                                         kernel_blocks_per_logical_block=2,
                                         pages_per_unified_block=2,
                                         unified_mode=True)
    with pytest.raises(ValueError, match='kv_view_pages'):
        assert_num_gpu_blocks_page_semantics(5, kv_view_pages=6)
    with pytest.raises(ValueError, match='pages_per_unified_block'):
        assert_num_gpu_blocks_page_semantics(6, kv_view_pages=6, unified_mode=True)
    with pytest.raises(ValueError, match='multiple'):
        assert_num_gpu_blocks_page_semantics(6,
                                             kv_view_pages=6,
                                             pages_per_unified_block=4,
                                             unified_mode=True)


def test_structural_guards_reject_ineligible_specs():
    per_row = CacheTensorSpec('idx', CacheDesc(shape=[4], dtype=torch.float32, alignment=16),
                              per_row_contiguous=True)
    with pytest.raises(ValueError, match='contiguous'):
        PageMajorBlockCacheLayout((per_row, ), num_layers=2)
    with pytest.raises(ValueError, match='contiguous'):
        assert_page_major_specs_eligible((per_row, ))

    consumer_rows = CacheTensorSpec('row', CacheDesc(shape=[4], dtype=torch.float32, alignment=16),
                                    consumer_rows=(0, 1))
    with pytest.raises(ValueError, match='uniform-layer'):
        PageMajorBlockCacheLayout((consumer_rows, ), num_layers=2)
    with pytest.raises(ValueError, match='consumer rows'):
        assert_page_major_specs_eligible((consumer_rows, ))

    with pytest.raises(ValueError, match='CUDA'):
        assert_page_major_specs_eligible(_gqa_specs(), device_type='ascend')


def test_tma_alignment_guards():
    # Misaligned layer stride: alignment=8 with an 8-byte payload.
    misaligned_specs = (_spec('k_cache', (4, ), torch.bfloat16, alignment=8), )
    with pytest.raises(ValueError, match='16B aligned'):
        PageMajorBlockCacheLayout(misaligned_specs, num_layers=2)

    with pytest.raises(ValueError, match='16B aligned'):
        PageMajorBlockCacheLayout(_gqa_specs(), num_layers=2, kv_base_offset_bytes=8)

    with pytest.raises(ValueError, match='multiple of page_bytes'):
        PageMajorBlockCacheLayout(_gqa_specs(), num_layers=2, block_bytes=1040)

    raw_pool = torch.empty(256, dtype=torch.uint8)
    with pytest.raises(ValueError, match='g_bytes'):
        build_unified_state_view(raw_pool, g_bytes=8, slot_shape=(4, ), dtype=torch.float32,
                                 num_units=4)
    with pytest.raises(ValueError, match='intra_slot_offset_bytes'):
        build_unified_state_view(raw_pool, g_bytes=16, slot_shape=(4, ), dtype=torch.float32,
                                 num_units=4, intra_slot_offset_bytes=8)

    # A misaligned base address (2-byte offset slice) must be rejected.
    misaligned_pool = torch.empty(272, dtype=torch.uint8)[2:]
    with pytest.raises(ValueError, match='base address'):
        build_unified_state_view(misaligned_pool, g_bytes=16, slot_shape=(4, ), dtype=torch.float32,
                                 num_units=4)

    with pytest.raises(ValueError, match='16B aligned'):
        check_tma_16b_alignment(24)

    zero_view = build_unified_state_view(torch.zeros(64, dtype=torch.uint8),
                                         g_bytes=16,
                                         slot_shape=(4, ),
                                         dtype=torch.float32,
                                         num_units=4)
    assert zero_view.shape == (4, 4)
    assert torch.count_nonzero(zero_view) == 0

    wide_view = build_unified_state_view(torch.zeros(64, dtype=torch.uint8),
                                         g_bytes=16,
                                         slot_shape=(4, ),
                                         dtype=torch.float32,
                                         num_units=3,
                                         intra_slot_offset_bytes=16)
    wide_view[2].fill_(1.0)
    assert wide_view[0, 0].item() == 0.0


@pytest.mark.skipif(not cuda_available, reason='requires CUDA')
def test_scheme_a_zero_block_isolation_on_cuda():
    _run_scheme_a_zero_block_isolation('cuda')


def test_scheme_a_zero_block_isolation_on_cpu():
    _run_scheme_a_zero_block_isolation('cpu')


def _run_scheme_a_zero_block_isolation(device):
    """Dummy KV writes into reserved page 0 must never touch Block 0 bytes."""
    specs = _gqa_specs()
    num_layers, num_pages = 2, 8
    page_bytes = PageMajorBlockCacheLayout(specs, num_layers=num_layers).page_bytes
    block_bytes = 4 * page_bytes
    kv_base = block_bytes

    layout = PageMajorBlockCacheLayout(specs,
                                       num_layers=num_layers,
                                       kv_base_offset_bytes=kv_base,
                                       block_bytes=block_bytes)
    raw_pool, kv_allocation = layout.allocate_with_backing(num_pages, device)
    kv_views = kv_allocation.tensor_views

    g_bytes = TMA_ALIGNMENT_BYTES
    state_view = build_unified_state_view(raw_pool,
                                          g_bytes=g_bytes,
                                          slot_shape=(4, ),
                                          dtype=torch.float32,
                                          num_units=raw_pool.numel() // g_bytes)
    assert torch.count_nonzero(state_view[0]) == 0

    assert_zero_block_reservation(raw_pool,
                                  kv_allocation,
                                  block_bytes=block_bytes,
                                  num_reserved_gpu_blocks=1)

    # Simulate dummy/padding KV writes into reserved KV page 0 (Block 1) and live state write in Block 2.
    kv_views[0][:, 0].fill_(42.0)
    kv_views[1][:, 0].fill_(-7.0)
    block2_unit = (2 * block_bytes) // g_bytes
    state_view[block2_unit].fill_(99.0)

    assert torch.count_nonzero(raw_pool[:block_bytes]) == 0
    assert torch.count_nonzero(state_view[0]) == 0
    assert torch.equal(state_view[block2_unit], torch.full((4, ), 99.0, device=device))
    assert_zero_block_reservation(raw_pool,
                                  kv_allocation,
                                  block_bytes=block_bytes,
                                  num_reserved_gpu_blocks=1)
    # Reserved-block accounting must be mandatory.
    with pytest.raises(ValueError, match='reserve'):
        assert_zero_block_reservation(raw_pool,
                                      kv_allocation,
                                      block_bytes=block_bytes,
                                      num_reserved_gpu_blocks=0)

    # A dirtied zero block must fail the reservation check.
    dirty_raw = torch.zeros_like(raw_pool)
    dirty_raw[0] = 1
    dirty_kv_pool = dirty_raw[kv_base:].view(num_pages, page_bytes)
    dirty_allocation = CacheAllocation(pools=(CachePool(dirty_kv_pool, entry_axis=0), ),
                                       tensor_views=kv_allocation.tensor_views)
    with pytest.raises(ValueError, match='all-zero'):
        assert_zero_block_reservation(dirty_raw,
                                      dirty_allocation,
                                      block_bytes=block_bytes,
                                      num_reserved_gpu_blocks=1)
