# Copyright (c) OpenMMLab. All rights reserved.
"""Contract A/C tests for split SWA storage, immutable prefix blocks and Engram
replay."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata, V41AttentionRunner
from lmdeploy.pytorch.backends.cuda.v4_compressor import _get_v4_packed_index_cache_views
from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder
from lmdeploy.pytorch.kernels.cuda.v4_compressor import fill_compressed_kv
from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv
from lmdeploy.pytorch.kernels.cuda.v4_pack_window import (
    copy_ring_to_replica_fp8,
    pack_window_tokens_fp8,
    restore_replica_to_ring_fp8,
)
from lmdeploy.pytorch.kernels.cuda.v41_compressor import c2_compress_and_update_state
from lmdeploy.pytorch.kernels.cuda.v41_sparse_mla_cute import _normalize_v4_cache
from lmdeploy.pytorch.kernels.cuda.v41_spec_rollback import restore_window_slots_fp8, snapshot_window_slots_fp8
from lmdeploy.pytorch.models.deepseek_v41 import engram

R = consts.V41_SWA_RING_CAPACITY
W = consts.V41_WINDOW_SIZE
D = consts.V4_PACKED_TOKEN_DIM
HOT = consts.V41_HOT_SWA_LAYERS
FP8 = torch.float8_e4m3fn
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
fp8_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason='CUDA SM89+ required for float8_e4m3fn Triton kernels',
)
sm90 = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
                          reason='SM90+ FlashMLA required')
devices = ['cpu', pytest.param('cuda', marks=cuda)]


def _parts(cache):
    """Independent byte-level views.

    A row in cache[..., r, :] is not one record.
    """
    rows = cache.size(-2)
    flat = cache.view(torch.uint8).flatten(-2)
    return (flat[..., :rows * 576].unflatten(-1, (rows, 576)),
            flat[..., rows * 576:].unflatten(-1, (rows, 8)))


def test_storage_alignment_and_stride():
    assert (W, R, D, HOT) == (128, 144, 584, 20)
    assert R * D % 128 == R * 576 % 1024 == R * 8 % 128 == 0
    assert R >= W + consts.V41_MAX_VERIFY_Q - 1
    assert consts.V41_REPLICA_ROWS == W
    assert HOT * W * D == 1_495_040
    ring = torch.empty((2, 3, R, D), dtype=torch.uint8)[:, 1]
    _, rows, stride = _normalize_v4_cache(ring.unsqueeze(2), 'swa_cache', ring.device)
    assert (rows, stride) == (R, 3 * R * D)


@pytest.mark.parametrize('width', [128, 32, 77])
def test_config_ring_capacity(width):
    cfg = SimpleNamespace(num_hidden_layers=2, hidden_size=512, num_attention_heads=8, vocab_size=64,
                          kv_source_layer_ids=[], index_source_layer_ids=[], compress_ratios=[0, 0],
                          sliding_window=width, engram_layer_ids=[1])
    built = DeepseekV41ModelConfigBuilder.build(cfg)
    specs = {spec.name: spec for spec in built.state_cache_specs}
    assert built.sliding_window == width
    assert specs[consts.V41_WINDOW_KV_CACHE_NAME].shape == (((width + 6 + 15) // 16) * 16, D)
    assert built.engram_prefix_lookback == 3


@pytest.mark.parametrize('device', devices)
@pytest.mark.parametrize('boundary', [128, 256, 384, 512, 301])
def test_replica_split_gather_and_scatter(device, boundary):
    # Non-contiguous outer axes as in packed state storage. Include one cold layer.
    ring = torch.randint(256, (3, HOT + 1, R, D), dtype=torch.uint8, device=device).transpose(0, 1)
    replica = torch.full((3, HOT, W, D), 0xA7, dtype=torch.uint8, device=device)
    dst = torch.full_like(ring, 0x39)
    src_ids = torch.tensor([2, -1, 1, 0], dtype=torch.int32, device=device)
    dst_ids = torch.tensor([1, 0, -1, 2], device=device)
    attach = torch.tensor([boundary, boundary, boundary, W - 1], device=device)
    copy_ring_to_replica_fp8(ring.view(FP8), replica, src_ids, dst_ids, attach)
    restore_replica_to_ring_fp8(replica.view(FP8), dst, dst_ids, src_ids, attach)
    positions = torch.arange(boundary - W, boundary, device=device)
    expected_replica = torch.full_like(replica, 0xA7)
    expected_ring = torch.full_like(dst, 0x39)
    for raw, rep, restored in zip(_parts(ring), _parts(expected_replica), _parts(expected_ring)):
        rep[1, :, positions % W] = raw[:HOT, 2, positions % R]
        restored[:HOT, 2, positions % R] = raw[:HOT, 2, positions % R]
    assert torch.equal(replica, expected_replica)
    assert torch.equal(dst, expected_ring)


@pytest.mark.parametrize('device', devices)
def test_partial_replica_and_rollback_across_wrap(device):
    ring = torch.randint(256, (2, 2, R, D), dtype=torch.uint8, device=device)
    replica = torch.full((2, 2, W, D), 71, dtype=torch.uint8, device=device)
    slots = torch.tensor([1, 0], device=device)
    attach = torch.tensor([256, 384], dtype=torch.int32, device=device)
    copy_ring_to_replica_fp8(ring, replica, slots, slots, attach, num_layers=2, end_pos=attach - 19)
    for b, boundary in enumerate((384, 256)):
        pos = torch.arange(boundary - W, boundary - 19, device=device)
        for src, rep in zip(_parts(ring), _parts(replica)):
            assert torch.equal(rep[b, :, :W - 19], src[:, b, pos % R])
            assert (rep[b, :, W - 19:] == 71).all()
    # Accept two tokens and restore the rejected suffix, crossing physical row 143.
    start = torch.tensor([141, 285], device=device)
    saved = snapshot_window_slots_fp8(ring, slots, start, 6)
    before = ring.clone()
    rows = torch.arange(141, 147, device=device) % R
    for part in _parts(ring):
        part[:, :, rows] = 0
    restore_window_slots_fp8(ring, slots, start, torch.full_like(start, 2), *saved)
    for part in _parts(before):
        part[:, :, rows[:2]] = 0
    assert torch.equal(ring, before)


def test_reject_invalid_layouts():
    ring = torch.empty((2, 2, R, D), dtype=torch.uint8)
    replica = torch.empty((2, 2, W, D), dtype=torch.uint8)
    ids = torch.zeros(1, dtype=torch.int32)
    for bad in (ring[0, :, :, :-1], ring[0, :, ::2], ring[0].transpose(0, 1)):
        with pytest.raises(ValueError):
            pack_window_tokens_fp8(torch.zeros((1, 512)), bad, ids, ids)
        with pytest.raises(ValueError):
            pack_window_tokens_fp8(torch.zeros((1, 512)), ring[0], ids, ids, dst2_cache=bad, slot2=ids, positions2=ids)
    misaligned = torch.empty(replica.numel() + 1, dtype=torch.uint8)[1:].view_as(replica)
    with pytest.raises(ValueError, match='aligned'):
        copy_ring_to_replica_fp8(ring, misaligned, ids, ids, ids, num_layers=2)
    with pytest.raises(ValueError, match='capacity'):
        flatten_v4_kv(ring[0, :, :W - 1], ids[None], ids, W, 0, W, W)


@fp8_cuda
@pytest.mark.parametrize('start', [128, 144, 256, 300, 512])
def test_flatten_ring_wrap(start):
    win = torch.zeros((2, 2, R, D), dtype=FP8, device='cuda')[:, 1]
    rows = torch.arange(R, device='cuda')
    payload, scales = _parts(win)
    # Distinct RoPE values and independent scale exponents test both partitions.
    payload[1, :, :448].fill_(0x38)  # E4M3 1.0
    payload[1, :, 448:].view(torch.bfloat16).copy_(rows[:, None])
    scales[1, :, :7] = (rows[:, None] % 7 + 124).byte()
    raw = torch.randn((5, 512), dtype=torch.bfloat16, device='cuda')
    sp = torch.tensor([start], dtype=torch.int32, device='cuda')
    q = torch.full_like(sp, len(raw))
    flat, cu = flatten_v4_kv(win, sp[None], sp + q, W, 0, W + len(raw), W + len(raw),
                             slot=torch.ones_like(sp), raw_kv=raw, raw_kv_lens=q, start_pos=sp)
    idx = torch.arange(start - W, start, device='cuda') % R
    expected = torch.cat([torch.exp2((idx % 7 - 3).float())[:, None].expand(-1, 448),
                          idx[:, None].expand(-1, 64)], dim=1).bfloat16()
    assert cu.tolist() == [0, W + len(raw)]
    assert torch.equal(flat[:, 0], torch.cat((expected, raw)))


@fp8_cuda
@pytest.mark.parametrize('ratio', [1, 2])
@pytest.mark.parametrize('index', [False, True])
@pytest.mark.parametrize('floor_dtype', [torch.int32, torch.int64])
def test_shared_page_and_negative_block_never_written(ratio, index, floor_dtype):
    # Allocate an actual guard page before the cache so a missing -1 check
    # would corrupt a detectable sentinel instead of making an illegal access.
    epb = 64 // ratio
    shape = (8, epb, 1, 132) if index else (8, epb, D)
    buf = torch.full(shape, 0xBD, dtype=torch.uint8, device='cuda')
    reference = buf.clone()
    tokens = torch.randn((2 * 256, 128 if index else 512), dtype=torch.bfloat16, device='cuda')
    cu = torch.tensor([0, 256, 512], dtype=torch.int32, device='cuda')
    kv = torch.tensor([384, 256], dtype=torch.int32, device='cuda')
    floors = torch.tensor([256, 128], dtype=floor_dtype, device='cuda')
    # Row 0 starts at 128, row 1 starts at 0. Shared physical pages
    # 0 and 1 are deliberately aliased. Each row has a PAD after its floor.
    pages = torch.tensor([[5, 6, 0, 1, -1, 2], [0, 1, 3, -1, 5, 6]], dtype=torch.int32, device='cuda')

    def write(storage, table, floor):
        cache = storage[1:]
        if index:
            values, scales = _get_v4_packed_index_cache_views(cache, 128)
            fill_compressed_kv(tokens, values, cu, kv, table, ratio, 64, 256,
                               kv_scale_cache=scales, is_decoding=False, write_floor=floor)
        else:
            fill_compressed_kv(tokens, None, cu, kv, table, ratio, 64, 256,
                               fp8_cache=cache.view(FP8), is_decoding=False, write_floor=floor)

    # Independent unmasked, non-aliasing references for the two writable pages.
    for b, page in enumerate((2, 3)):
        table = torch.tensor([[5, 6, 0, 1, 4, 2], [0, 1, 3, 4, 5, 6]], dtype=torch.int32, device='cuda')
        one = buf.clone()
        values, scales = _get_v4_packed_index_cache_views(one[1:], 128) if index else (None, None)
        fill_compressed_kv(tokens[b * 256:(b + 1) * 256], values, cu[:2], kv[b:b + 1], table[b:b + 1],
                           ratio, 64, 256, fp8_cache=None if index else one[1:].view(FP8),
                           kv_scale_cache=scales, is_decoding=False)
        reference[page + 1].copy_(one[page + 1])
        assert (reference[page + 1] != 0xBD).any()
    write(buf, pages, floors)
    assert torch.equal(buf, reference)


def _meta(start, count, *, device='cpu', decode=False, cache=None, **fields):
    slot = torch.tensor([1], device=device)
    total = start + count
    pages = torch.arange((total + 63) // 64, dtype=torch.int32, device=device)[None]
    attn = SimpleNamespace(q_seqlens=torch.tensor([count], dtype=torch.int32, device=device),
                           kv_seqlens=torch.tensor([total], dtype=torch.int32, device=device),
                           block_offsets=pages, cu_seqlens_q=None)
    ctx = SimpleNamespace(is_decoding=decode, cache_config=SimpleNamespace(block_size=64),
                          named_state_caches={consts.V41_WINDOW_KV_CACHE_NAME: cache} if cache is not None else None,
                          max_q_seqlen=count, sum_q_seqlen=count, max_kv_seqlen=total, sum_kv_seqlen=total, **fields)
    return V41AttentionMetadata.from_step_context(attn, ctx, slot=slot), slot


@pytest.mark.parametrize('device', devices)
def test_metadata_replay_floors_and_legacy_capacity(device):
    floor = torch.tensor([128], dtype=torch.int32, device=device)
    write = floor + W
    meta, slot = _meta(128, 256, device=device, swa_kv_floor=floor, swa_write_floor=write)
    assert meta.ring_storage_capacity == R
    assert meta.prefill_shared.uncompressed_kv_lens.tolist() == [256]
    assert meta.prefill_window.ring_pos[-W:].tolist() == [p % R for p in range(256, 384)]
    assert torch.equal(meta.kv_floor, floor)
    assert torch.equal(meta.write_floor, write)
    for ratio in (1, 2):
        assert meta.get_ratio_meta(ratio).prefill.flat_kv_lens.tolist() == [256 + 384 // ratio]
    replay = V41AttentionMetadata.build_replay(meta, meta.q_seqlens, torch.zeros_like(floor), slot)
    assert torch.equal(replay.write_floor, write)
    assert replay.prefill_shared.uncompressed_kv_lens.tolist() == [256]
    for shape in [(2, W, D), (1, 2, W, D)]:
        legacy, _ = _meta(144, 1, device=device, cache=torch.empty(shape, dtype=FP8, device=device))
        assert legacy.ring_storage_capacity == W
        assert legacy.prefill_window.ring_pos.item() == 16


def test_explicit_floors_override_context_and_cache_capacity_is_checked():
    attn = SimpleNamespace(q_seqlens=torch.tensor([1]), kv_seqlens=torch.tensor([257]),
                           block_offsets=torch.arange(5)[None], cu_seqlens_q=None)
    ctx = SimpleNamespace(is_decoding=False, cache_config=SimpleNamespace(block_size=64),
                          max_q_seqlen=1, max_kv_seqlen=257, sum_kv_seqlen=257,
                          swa_kv_floor=torch.tensor([0]), swa_write_floor=torch.tensor([0]))
    slot = torch.tensor([0])
    meta = V41AttentionMetadata.from_step_context(
        attn, ctx, slot=slot, kv_floor=torch.tensor([255]), write_floor=torch.tensor([256]))
    assert meta.prefill_shared.uncompressed_kv_lens.tolist() == [2]
    assert meta.write_floor.tolist() == [256]
    with pytest.raises(ValueError, match='ring_storage_capacity'):
        V41AttentionRunner()(None, None, None, meta, torch.empty((1, W, D)), None, slot)


def test_replay_rejects_empty_suffix_and_odd_c2_start():
    floors = dict(kv_floor=torch.tensor([128]), write_floor=torch.tensor([256]))
    with pytest.raises(RuntimeError, match='write_floor'):
        _meta(128, 128, **floors)
    # A non-final chunk may end precisely at the owner boundary.
    _meta(128, 128, is_chunk=True, is_last_chunk=False, **floors)
    with pytest.raises(RuntimeError, match='even'):
        _meta(129, 256, kv_floor=torch.tensor([129]), write_floor=torch.tensor([256]))


@cuda
def test_c2_replay_never_reads_stale_state():
    meta, slot = _meta(128, 257, device='cuda', kv_floor=torch.tensor([128], device='cuda'),
                       write_floor=torch.tensor([256], device='cuda'))
    # Integral inputs and equal scores give exactly representable BF16 averages.
    kv = torch.randint(-120, 120, (257, 512), device='cuda').float()
    score = torch.zeros_like(kv)
    state = torch.full((2, 2, 2, 512), float('nan'), device='cuda')
    pooled = c2_compress_and_update_state(kv, score, state, slot, meta)
    assert torch.equal(pooled[1::2], ((kv[:-1:2] + kv[1::2]) * 0.5).bfloat16())
    assert torch.equal(state[1, 0, 0], kv[-1])
    assert torch.equal(state[1, 0, 1], kv[-2])
    assert (state[1, 1] == 0).all()


@sm90
def test_verify_six_matches_sequential_across_wrap():
    start = 285
    ring = torch.zeros((2, R, D), dtype=FP8, device='cuda')
    hist = torch.randn((W, 512), dtype=torch.bfloat16, device='cuda')
    pos = torch.arange(start - W, start, device='cuda')
    pack_window_tokens_fp8(hist, ring, torch.ones_like(pos), pos % R)
    seq_ring = ring.clone()
    meta, slot = _meta(start, 6, device='cuda', decode=True, cache=ring)
    assert meta.decode_verify.needs_window_scratch is False
    assert meta.decode_verify.write_pos.tolist() == [141, 142, 143, 0, 1, 2]
    runner = V41AttentionRunner()
    q = torch.randn((1, 6, 8, 512), dtype=torch.bfloat16, device='cuda') * 0.4
    kv = torch.randn((1, 6, 512), dtype=torch.bfloat16, device='cuda') * 0.4
    sink = torch.zeros(8, device='cuda')
    actual = runner(q, kv, sink, meta, ring, None, slot)
    outputs = []
    for i in range(6):
        one, _ = _meta(start + i, 1, device='cuda', decode=True, cache=seq_ring)
        outputs.append(runner(q[:, i:i + 1], kv[:, i:i + 1], sink, one, seq_ring, None, slot))
    torch.testing.assert_close(actual.float(), torch.cat(outputs, dim=1).float(), atol=0.02, rtol=0.02)
    assert torch.equal(ring.view(torch.uint8), seq_ring.view(torch.uint8))


@sm90
def test_replay_runner_ignores_poisoned_ring():
    # Pure SWA replay must produce the same attention as a fresh 256-token chunk.
    floor = torch.tensor([128], dtype=torch.int32, device='cuda')
    meta, slot = _meta(128, 256, device='cuda', swa_kv_floor=floor, swa_write_floor=floor + W)
    fresh, _ = _meta(0, 256, device='cuda')
    ring = torch.full((2, R, D), 0x7F, dtype=torch.uint8, device='cuda').view(FP8)
    q = torch.randn((1, 256, 8, 512), dtype=torch.bfloat16, device='cuda')
    kv = torch.randn((1, 256, 512), dtype=torch.bfloat16, device='cuda')
    sink = torch.zeros(8, device='cuda')
    runner = V41AttentionRunner()
    expected = runner(q, kv, sink, fresh, torch.zeros_like(ring), None, slot)
    actual = runner(q, kv, sink, meta, ring, None, slot)
    assert torch.equal(actual, expected)


def _hasher(device, monkeypatch):
    # Deliberately map multiple raw IDs onto the same compressed ID.
    monkeypatch.setattr(engram, 'build_compressed_token_map', lambda _: ([(7 * p + 3) % 31 for p in range(64)], 31))
    layout = engram.EngramLayout.from_config(dict(engram_layer_ids=[1, 3], engram_max_ngram_size=4,
                                                   engram_n_heads=2, engram_vocab_size=101, engram_head_dim=16))
    return engram.EngramHasher(layout, None, compressed_vocab_size=31, device=device)


@pytest.mark.parametrize('device', devices)
@pytest.mark.parametrize('with_images', [False, True])
@pytest.mark.parametrize('start', [0, 1, 2, 3, 128, 256, 384])
def test_seed_four_gram_hashes_match_full_prefill(device, start, with_images, monkeypatch):
    hasher = _hasher(device, monkeypatch)
    ids = (torch.arange(start + 7, device=device) * 13 + 8) % 64
    mask = torch.zeros_like(ids, dtype=torch.bool)
    if with_images:
        mask[max(0, start - 3):max(1, start - 1)] = True
        mask[start + 4] = True
    slot = torch.tensor([1], device=device)
    full = torch.full((2, 3), -1, dtype=torch.int32, device=device)
    expected = hasher(ids, torch.full_like(slot, ids.numel()), torch.zeros_like(slot), slot, full, mask)
    prefix = torch.full((1, 3), 2, dtype=torch.int32, device=device)
    prefix_mask = torch.zeros_like(prefix, dtype=torch.bool)
    n = min(start, 3)
    prefix[0, 3 - n:] = ids[start - n:start]
    prefix_mask[0, 3 - n:] = mask[start - n:start]
    history = torch.full_like(full, 999)
    hasher.seed_history_from_prefix(history, slot, prefix, torch.full_like(slot, n, dtype=torch.int32),
                                    prefix_mask if with_images else None)
    assert (history[1, :3 - n] == -1).all()
    assert (history[0] == 999).all()
    actual = hasher(ids[start:], torch.full_like(slot, 7), torch.full_like(slot, start), slot, history, mask[start:])
    assert torch.equal(actual, expected[start:])
    assert torch.equal(history[1], full[1])


@pytest.mark.parametrize('device', devices)
def test_seed_skip_and_zero(device, monkeypatch):
    hasher = _hasher(device, monkeypatch)
    cache = torch.full((3, 3), 37, dtype=torch.int32, device=device)
    ids = torch.arange(9, dtype=torch.int32, device=device).reshape(3, 3)
    slots = torch.tensor([-1, 1, 2], device=device)
    lengths = torch.tensor([3, -1, 0], dtype=torch.int32, device=device)
    hasher.seed_history_from_prefix(cache, slots, ids, lengths)
    assert (cache[:2] == 37).all()
    assert (cache[2] == -1).all()


def test_inputs_maker_prefix_chunk_and_decode(monkeypatch):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
    from lmdeploy.pytorch.messages import HistoryMultiModals

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = InputsMakerConfig(max_batches=2, max_prefill_token_num=8, role=None, block_size=64,
                                     kernel_block_size=64, window_size=-1, enable_prefix_caching=True,
                                     prefix_cache_decode_state_interval=0, engram_prefix_lookback=3,
                                     engram_prefix_pad_id=2)
    maker.executor = SimpleNamespace(device_type='cpu')
    maker.scheduler = SimpleNamespace(get_block_tables=lambda msgs: [np.array([1]) for _ in msgs])
    maker.adapter_manager = SimpleNamespace(num_adapters=lambda: 0)
    maker.kernel_blocks_per_kv = 1

    def sequence(start):
        ids = np.arange(start + 4) + 10
        image = SimpleNamespace(start=1, end=7, meta={'token_types': torch.tensor([1, 1, 1, 2, -1, 1])})
        return SimpleNamespace(num_history_ids=start, history_cache=ids, token_ids=ids[start:],
                               history_multimodals=HistoryMultiModals({'image': [image]} if start else {}),
                               history_embeddings=[], get_input_multimodals=lambda: {}, num_ignored_history=0,
                               model_meta=None, prefill_input_shift=False, logprob_start_pos=-1)

    seqs = [sequence(0), sequence(7)]
    inputs = maker.create_model_inputs(seqs, is_prefill=True)
    assert inputs.engram_prefix_ids.dtype == inputs.engram_prefix_len.dtype == torch.int32
    assert inputs.engram_prefix_ids.tolist() == [[2, 2, 2], [14, 15, 16]]
    assert inputs.engram_prefix_len.tolist() == [0, 3]
    assert inputs.engram_prefix_image_mask.tolist() == [[False] * 3, [True, False, True]]
    chunk = maker.create_model_inputs_long_context(seqs[1], 2)
    assert torch.equal(chunk.engram_prefix_ids, inputs.engram_prefix_ids[1:])
    assert torch.equal(chunk.engram_prefix_image_mask, inputs.engram_prefix_image_mask[1:])
    chunk.swa_kv_floor = torch.tensor([6], dtype=torch.int32)
    chunk.swa_write_floor = torch.tensor([8], dtype=torch.int32)
    monkeypatch.setattr(model_inputs, 'get_backend', lambda: SimpleNamespace(update_step_context=lambda ctx: ctx))
    ctx = model_inputs.StepContext.new(chunk.to_device('cpu'), None, maker.config)
    for key in ('engram_prefix_ids', 'engram_prefix_len', 'engram_prefix_image_mask',
                'swa_kv_floor', 'swa_write_floor'):
        assert torch.equal(getattr(chunk, key), getattr(ctx, key))
    assert maker.create_model_inputs(seqs, is_prefill=False).engram_prefix_ids is None
    maker.config.engram_prefix_lookback = 0
    assert maker.create_model_inputs(seqs, is_prefill=True).engram_prefix_ids is None


@cuda
def test_replica_and_engram_cuda_graph_replay(monkeypatch):
    ring = torch.randint(256, (2, 2, R, D), dtype=torch.uint8, device='cuda')
    replica = torch.zeros((2, 2, W, D), dtype=torch.uint8, device='cuda')
    dst = torch.zeros_like(ring)
    hasher = _hasher('cuda', monkeypatch)
    history = torch.full((2, 3), 77, dtype=torch.int32, device='cuda')
    ids = torch.arange(6, dtype=torch.int32, device='cuda').reshape(2, 3)
    lengths = torch.tensor([3, 3], dtype=torch.int32, device='cuda')
    mask = ids == 4
    slots = torch.tensor([0, 1], device='cuda')
    attach = torch.tensor([128, 256], dtype=torch.int32, device='cuda')

    def run():
        copy_ring_to_replica_fp8(ring, replica, slots, slots, attach, num_layers=2)
        restore_replica_to_ring_fp8(replica, dst, slots, slots, attach, num_layers=2)
        hasher.seed_history_from_prefix(history, slots, ids, lengths, mask)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    dst.zero_()
    history.fill_(77)
    attach.add_(128)
    slots[0] = -1
    graph.replay()
    assert (history[0] == 77).all()
    assert history[1].tolist() == [24, -1, 7]
    assert (dst[:, 0] == 0).all()
    pos = torch.arange(256, 384, device='cuda') % R
    for src_part, dst_part in zip(_parts(ring), _parts(dst)):
        assert torch.equal(src_part[:, 1, pos], dst_part[:, 1, pos])


@fp8_cuda
def test_prefix_then_dual_pack_into_strided_replica():
    # Seed [128, 190) before a chunk overwrites the old ring. Capture
    # [190, 256) from this chunk even though only [254, 382) stays live.
    ring = torch.zeros((2, 2, R, D), dtype=FP8, device='cuda')
    replica = torch.zeros((2, 2, W, D), dtype=torch.uint8, device='cuda')
    tokens = torch.randn((254, 512), dtype=torch.bfloat16, device='cuda')
    pos = torch.arange(128, 382, device='cuda')
    slots = torch.ones_like(pos)
    pack_window_tokens_fp8(tokens[:62], ring[0], slots[:62], pos[:62] % R)
    copy_ring_to_replica_fp8(ring, replica, slots[:1], slots[:1], pos[128:129], end_pos=pos[62:63], num_layers=2)
    chunk = pos[62:]
    pack_window_tokens_fp8(tokens[62:], ring[0], torch.where(chunk >= 254, 1, -1), chunk % R,
                           dst2_cache=replica[:, 0], slot2=torch.where(chunk < 256, 1, -1), positions2=chunk % W)
    expected = torch.zeros((2, W, D), dtype=FP8, device='cuda')
    pack_window_tokens_fp8(tokens[:W], expected, slots[:W], pos[:W] % W)
    assert torch.equal(replica[:, 0], expected.view(torch.uint8))
    assert (replica[:, 1] == 0).all()


def test_pd_metadata_only_engram_image_lookback(monkeypatch):
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
    from lmdeploy.pytorch.messages import HistoryMultiModals
    from lmdeploy.pytorch.prefix_cache_state import MultimodalSpan, PrefixCacheState

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(engram_prefix_lookback=3)
    images = HistoryMultiModals()
    pc = PrefixCacheState()
    pc.multimodal_spans = [MultimodalSpan(250, 256, 'image', 'h')]
    seq = SimpleNamespace(pd_metadata_only=True, prefix_cache=pc, num_history_ids=256,
                          history_cache=[i % 64 for i in range(256)], history_multimodals=images)
    hasher = _hasher('cpu', monkeypatch)
    for metadata_only in (True, False):
        seq.pd_metadata_only = metadata_only
        if not metadata_only:
            images.multimodals['image'] = [SimpleNamespace(start=250, end=256, meta={})]
        inputs = SimpleNamespace()
        maker._set_engram_prefix(inputs, [seq])
        assert inputs.engram_prefix_image_mask.tolist() == [[True] * 3]
        history = torch.zeros((1, 3), dtype=torch.int32)
        hasher.seed_history_from_prefix(history, torch.tensor([0]), inputs.engram_prefix_ids,
                                        inputs.engram_prefix_len, inputs.engram_prefix_image_mask)
        assert history.tolist() == [[hasher.DEAD] * 3]


def test_engram_payload_token_types_override_coarse_spans():
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
    from lmdeploy.pytorch.messages import HistoryMultiModals
    from lmdeploy.pytorch.prefix_cache_state import MultimodalSpan, PrefixCacheState

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(engram_prefix_lookback=3)
    pc = PrefixCacheState(multimodal_spans=[MultimodalSpan(250, 256, 'image', 'h')])
    image = SimpleNamespace(start=250, end=256, meta={'token_types': torch.tensor([1, 1, 1, 2, -1, 1])})
    seq = SimpleNamespace(prefix_cache=pc, num_history_ids=256, history_cache=list(range(256)),
                          history_multimodals=HistoryMultiModals({'image': [image]}))
    packet = SimpleNamespace()
    maker._set_engram_prefix(packet, [seq])
    assert packet.engram_prefix_image_mask.tolist() == [[True, False, True]]
    image.end = 255
    maker._set_engram_prefix(packet, [seq])
    assert packet.engram_prefix_image_mask.tolist() == [[True, False, True]]
