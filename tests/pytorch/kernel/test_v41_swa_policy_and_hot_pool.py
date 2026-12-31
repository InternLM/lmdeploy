# Copyright (c) OpenMMLab. All rights reserved.
"""SWA policy resolution, worker storage and model integration."""
import argparse
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.cli.utils import ArgumentHelper
from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.config import CacheConfig
from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder, update_cache_config
from lmdeploy.pytorch.consts import V41_WINDOW_KV_CACHE_NAME
from lmdeploy.pytorch.engine.cache_engine.state import V41HotSWAStorage
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.engine.executor.base import ExecutorBase
from lmdeploy.pytorch.kernels.cuda.v4_pack_window import _split_pack_window_views, pack_window_tokens_fp8

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
fp8_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason='CUDA SM89+ required for float8_e4m3fn Triton kernels',
)
sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason='CUDA SM90+ required for DeepSeek-V4.1 FlashMLA/FP8 model forward',
)
devices = ['cpu', pytest.param('cuda', marks=cuda)]
HOT = 'hot_swa_plus_bounded_replay'
ALWAYS = 'always_bounded_replay'


def _config(**options):
    return CacheConfig(max_batches=4, num_cpu_blocks=0, num_gpu_blocks=16, enable_prefix_caching=True,
                       block_size=64, **options)


def _builder(cache, window=128):
    hf = SimpleNamespace(num_hidden_layers=40, hidden_size=5120, num_attention_heads=64, vocab_size=256,
                         kv_source_layer_ids=[1, 20], index_source_layer_ids=[1, 20], engram_layer_ids=[1],
                         compress_ratios=[0] + [2] * 19 + [1] * 20, sliding_window=window)
    return DeepseekV41ModelConfigBuilder.build(hf, cache_config=cache)


@pytest.mark.parametrize('policy', [None, HOT, ALWAYS, 'exact'])
def test_state_partition(policy):
    cfg = _config(swa_recovery_policy=policy)
    model = _builder(cfg)
    expected_policy = policy or 'exact'
    assert cfg.swa_recovery_policy == expected_policy
    exact = expected_policy == 'exact'
    assert cfg.encoder_swa_bounded_replay == cfg.decoder_swa_bounded_replay == ('off' if exact else 'compact')
    assert not cfg._decoder_swa_replay_explicit
    # Re-running update_cache_config on a default-resolved config preserves _decoder_swa_replay_explicit=False.
    model.update_cache_config_func(cfg)
    assert not cfg._decoder_swa_replay_explicit
    assert cfg.prefill_save_alignment == 128
    assert cfg.prefix_cache_state_budget == (1024 if exact else 0)
    assert cfg.hot_swa_pool_slots == (1024 if expected_policy == HOT else 0)
    assert cfg.hot_swa_pool_backend == 'host' and cfg.hot_swa_ttl_sec == 180
    assert [spec.shape for spec in model.state_cache_specs] == [(144, 584), (2, 2, 512), (3,)]
    assert all(spec.store_cacheable == spec.prefix_checkpoint == exact for spec in model.state_cache_specs)
    assert cfg.store_state_specs == (tuple(model.state_cache_specs) if exact else ())
    assert cfg.has_store_checkpoints is exact


def test_cli_and_env(monkeypatch):
    monkeypatch.setenv('LMDEPLOY_V41_SWA_RECOVERY_POLICY', ALWAYS)
    monkeypatch.setenv('LMDEPLOY_V41_DECODER_REPLAY', '0')
    monkeypatch.setenv('LMDEPLOY_V41_ENCODER_SWA_BOUNDED_REPLAY', 'mask')
    cfg = _config()
    update_cache_config(cfg)
    assert (cfg.swa_recovery_policy, cfg.encoder_swa_bounded_replay, cfg.decoder_swa_bounded_replay) == (
        ALWAYS, 'mask', 'off')
    assert not cfg._decoder_swa_replay_explicit
    monkeypatch.setenv('LMDEPLOY_V41_DECODER_SWA_BOUNDED_REPLAY', 'mask')
    monkeypatch.setenv('LMDEPLOY_V41_HOT_SWA_POOL_BACKEND', 'hbm')
    monkeypatch.setenv('LMDEPLOY_V41_HOT_SWA_TTL_SEC', '32')
    cfg = _config(swa_recovery_policy=HOT)
    update_cache_config(cfg)
    assert (cfg.decoder_swa_bounded_replay, cfg.hot_swa_pool_slots, cfg.hot_swa_ttl_sec) == ('mask', 256, 32)
    assert cfg._decoder_swa_replay_explicit
    parser = argparse.ArgumentParser()
    ArgumentHelper.swa_recovery(parser)
    args = parser.parse_args(['--swa-recovery-policy', HOT, '--encoder-swa-bounded-replay', 'compact',
                              '--decoder-swa-bounded-replay', 'compact', '--hot-swa-pool-backend', 'host',
                              '--hot-swa-pool-slots', '11', '--hot-swa-ttl-sec', '7.5'])
    cfg = ConfigBuilder.build_cache_config(PytorchEngineConfig(max_batch_size=4, **vars(args)))
    update_cache_config(cfg)
    assert all(getattr(cfg, k) == v for k, v in vars(args).items())
    assert cfg._decoder_swa_replay_explicit

    # Explicit --hot-swa-ttl-sec 180 overrides LMDEPLOY_V41_HOT_SWA_TTL_SEC=0; omitting TTL consults env.
    monkeypatch.setenv('LMDEPLOY_V41_HOT_SWA_TTL_SEC', '0')
    args_explicit_180 = parser.parse_args(['--swa-recovery-policy', HOT, '--hot-swa-ttl-sec', '180'])
    cfg_explicit_180 = ConfigBuilder.build_cache_config(
        PytorchEngineConfig(max_batch_size=4, **vars(args_explicit_180))
    )
    update_cache_config(cfg_explicit_180)
    assert cfg_explicit_180.hot_swa_ttl_sec == 180.0
    args_omitted_ttl = parser.parse_args(['--swa-recovery-policy', HOT])
    cfg_omitted_ttl = ConfigBuilder.build_cache_config(
        PytorchEngineConfig(max_batch_size=4, **vars(args_omitted_ttl))
    )
    update_cache_config(cfg_omitted_ttl)
    assert cfg_omitted_ttl.hot_swa_ttl_sec == 0.0


@pytest.mark.parametrize('flag', ['enable_return_routed_experts', 'enable_deterministic'])
def test_exact_guard_and_test_override(flag, monkeypatch):
    engine = PytorchEngineConfig(max_batch_size=4, swa_recovery_policy=HOT, **{flag: True})
    for override in (False, True):
        monkeypatch.setenv('LMDEPLOY_V41_ALLOW_APPROX_REPLAY_IN_EXACT', str(int(override)))
        cfg = ConfigBuilder.build_cache_config(engine)
        model = _builder(cfg)
        assert cfg.swa_recovery_policy == (HOT if override else 'exact')
        assert cfg.encoder_swa_bounded_replay == cfg.decoder_swa_bounded_replay == ('compact' if override else 'off')
        assert all(s.prefix_checkpoint != override for s in model.state_cache_specs)


def test_host_budget_cap():
    default_cfg = _config()
    update_cache_config(default_cfg)
    assert default_cfg.swa_recovery_policy == 'exact'
    assert default_cfg.hot_swa_pool_slots == 0

    cfg = _config(swa_recovery_policy=HOT)
    update_cache_config(cfg)
    assert V41HotSWAStorage.slot_bytes() == 1_495_040
    executor = SimpleNamespace(cache_config=cfg, _read_host_mem_available_bytes=lambda: 4 * 8 * 3 * 1_495_040)
    ExecutorBase._cap_hot_swa_pool(executor, 8)
    assert cfg.hot_swa_pool_slots == 3


def _parts(t):
    n = t.size(-2)
    raw = t.view(torch.uint8).flatten(-2)
    return raw[..., :n * 576].unflatten(-1, (n, 576)), raw[..., n * 576:].unflatten(-1, (n, 8))


@pytest.mark.parametrize('device', devices)
@pytest.mark.parametrize('backend', ['host', 'hbm'])
@pytest.mark.parametrize('step', [128, 256, 384])
def test_ordered_commit_restore(device, backend, step):
    storage = V41HotSWAStorage(3, 69, backend, device=device)
    assert storage.replica_buf.shape == (3, 20, 128, 584)
    source = storage.replica_buf[1].view(torch.uint8)
    source.random_(0, 256)
    expected = source.clone()
    ring = torch.full((3, 21, 144, 584), 13, device=device, dtype=torch.uint8).transpose(0, 1)
    stream = torch.cuda.current_stream() if device == 'cuda' else None
    storage.commit_replica([(1, 65)], stream)
    storage.wait_replica_d2h([1], stream)
    source.zero_()
    plan = [(65, 2, step)]
    storage.restore_to_ring(plan, ring, stream, also_seed_replica=plan)
    # Reuse the pool slot immediately, before the H2D read has necessarily finished.
    storage.commit_replica([(1, 65)], stream)
    assert torch.equal(storage.replica_buf[2].view(torch.uint8), expected)
    pos = torch.arange(step - 128, step, device=device)
    for dst, ref in zip(_parts(ring), _parts(expected)):
        assert torch.equal(dst[:20, 2, pos % 144], ref[:, pos % 128])
        assert (dst[20] == 13).all()
    if backend == 'host':
        slab = storage.host_pool.slabs[-1]
        assert slab.shape == (5, 1_495_040) and slab.dtype == torch.uint8
        if device == 'cuda':
            assert slab.is_pinned()
    else:
        assert storage.hbm_pool.shape == (69, 20, 128, 584)


@pytest.mark.parametrize('device', devices)
@pytest.mark.parametrize('accepted,overshoot', [(1, 0)] + [(6, n) for n in range(6)])
def test_decode_overshoot(device, accepted, overshoot):
    storage = V41HotSWAStorage(3, 1, 'hbm', device=device, num_layers=2)
    storage.replica_buf.zero_()
    ring = torch.randint(256, (2, 3, 144, 584), dtype=torch.uint8, device=device)
    slots = torch.tensor([1, 2, -1], device=device)
    prev = torch.tensor([256 - accepted + overshoot, 260, 255], device=device)
    storage.capture_decode(ring, slots, prev, torch.full_like(prev, accepted))
    positions = torch.arange(128, 256, device=device)
    for dst, src in zip(_parts(storage.replica_buf), _parts(ring)):
        assert torch.equal(dst[1], src[:, 1, positions % 144])
        assert (dst[0] == 0).all() and (dst[2] == 0).all()


@fp8_cuda
@pytest.mark.parametrize('chunks', [(255,), (192, 8), (63, 80, 57)])
def test_prefill_dual_capture(chunks):
    from lmdeploy.pytorch.models.deepseek_v41.model import _build_internal_window_save
    store = V41HotSWAStorage(2, 1, 'hbm')
    store.replica_buf.zero_()
    dst = store.replica_buf[:, 7]
    parts = _split_pack_window_views(dst, 448, 64, 7)
    assert parts[0].data_ptr() == dst.data_ptr() and parts[0].stride(0) == 20 * 128 * 584
    tokens = torch.randn((sum(chunks), 512), device='cuda', dtype=torch.bfloat16)
    ring = torch.zeros((2, 144, 584), device='cuda', dtype=torch.float8_e4m3fn)
    expected = torch.zeros_like(dst, memory_format=torch.contiguous_format)
    pos = torch.arange(128, device='cuda')
    pack_window_tokens_fp8(tokens[:128], expected, torch.ones_like(pos), pos)
    start = 0
    for count in chunks:
        local = torch.arange(count, device='cuda')
        absolute = local + start
        shared = SimpleNamespace(token_seq=torch.zeros_like(local), token_pos=local)
        meta = SimpleNamespace(start_pos=torch.tensor([start], device='cuda'), prefill_shared=shared,
                               ring_storage_capacity=144)
        slots, rows = _build_internal_window_save(meta, torch.tensor([1], device='cuda'),
                                                 torch.tensor([128], device='cuda'), 128, replica=True)
        pack_window_tokens_fp8(tokens[start:start + count], ring, torch.ones_like(local),
                               torch.where(local >= count - 128, absolute % 144, -1),
                               dst2_cache=dst, slot2=slots, positions2=rows)
        start += count
    assert torch.equal(dst.view(torch.uint8), expected.view(torch.uint8))
    assert (store.replica_buf[:, 6].view(torch.uint8) == 0).all()


@sm90
@torch.inference_mode()
def test_tiny_model_owner_protection_mask_compact_and_hot_hit(monkeypatch):
    """Exercise real source projections at L1/L20 and a decoder consumer at
    L21."""
    from tests.pytorch.models.test_deepseek_v41_model import (
        TestDeepseekV41TinyForward,
        _clone_state_and_block_caches,
        _make_batch_step,
        _make_engram_v41_config,
    )

    monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
    device = torch.device('cuda')
    cfg = _make_engram_v41_config(engram_layer_ids=[])
    for c in (cfg, cfg.text_config):
        c.num_hidden_layers = 22
        c.compress_ratios = [0, 2] + [0] * 18 + [1, 1]
        c.kv_source_layer_ids = [1, 20]
        c.index_source_layer_ids = [1, 20, 21]
        c.candidate_source_layer_id = 20
    helper = TestDeepseekV41TinyForward()
    model, manager = helper._init_deterministic_tiny_model(
        cfg, device, enable_return_routed_experts=False, weight_std=0.02, expert_scale_exp=118)
    state, pages = helper._allocate_caches(model, cfg, device, num_blocks=8, num_slots=2)
    state._data[V41_WINDOW_KV_CACHE_NAME] = torch.zeros((22, 2, 144, 584), device=device, dtype=torch.float8_e4m3fn)
    tokens = [(17 * i + 3) % 251 for i in range(384)]
    store = V41HotSWAStorage(2, 1, 'hbm')
    store.replica_buf.zero_()
    rows = []
    original = model.layers[20].attn.forward_kv

    def record(x, *args, **kwargs):
        rows.append(x.size(1))
        return original(x, *args, **kwargs)

    monkeypatch.setattr(model.layers[20].attn, 'forward_kv', record)

    def run(st, bc, start, end, encoder='mask', decoder='off', floor=None, capture=False):
        ctx, kw = _make_batch_step(tokens[start:end], [end - start], [end], [1], [[0, 1, 2, 3, 4, 5]],
                                   st, bc, device, is_decoding=False)
        ctx.cache_config.swa_recovery_policy = HOT
        ctx.cache_config.encoder_swa_bounded_replay = encoder
        ctx.cache_config.decoder_swa_bounded_replay = decoder
        if floor is not None:
            ctx.swa_kv_floor = torch.tensor([floor], dtype=torch.int32, device=device)
            ctx.swa_write_floor = torch.tensor([256], dtype=torch.int32, device=device)
            ctx.swa_skip_lengths = (256 - start,)
        if capture:
            ctx.swa_attach_pos = torch.tensor([256], device=device)
            ctx.swa_replica_buf = store.replica_buf
        with manager.context(ctx):
            h = model(**kw)
            return model.get_logits(h[:, -1:]).clone()

    run(state, pages, 0, 256, capture=True)
    store.commit_replica([(1, 0)])
    # Poison both matched blocks in the replay span, including index scales,
    # with finite values so the check also catches silent requantization.
    poisoned, immutable = _clone_state_and_block_caches(state, pages)
    for page in immutable.values():
        page[:, 2:4].view(torch.uint8).fill_(0x01)
    assert len(immutable) == 4
    mask_logits = mask_ring = compact_logits = compact_ring = None
    for encoder, decoder in [('mask', 'mask'), ('mask', 'compact'), ('compact', 'compact')]:
        st, bc = _clone_state_and_block_caches(poisoned, immutable)
        win = st._data[V41_WINDOW_KV_CACHE_NAME]
        win.view(torch.uint8).fill_(0x7F)
        logits = run(st, bc, 128, 384, encoder, decoder, floor=128)
        assert rows[-1] == (128 if encoder == 'compact' else 256)
        assert torch.isfinite(logits).all()
        for key, cache in bc.items():
            assert torch.equal(cache[:, :4].view(torch.uint8), immutable[key][:, :4].view(torch.uint8)), key
        if decoder == 'mask':
            mask_logits, mask_ring = logits, win.view(torch.uint8).clone()
        elif compact_logits is None:
            compact_logits, compact_ring = logits, win.view(torch.uint8).clone()
            # Decoder mask (M=256 GEMM) vs compact (M=128 GEMM) matches L0..L20 rings bit-for-bit
            # and differs by <=1 ULP BF16 in L20 FFN -> L21.
            torch.testing.assert_close(compact_logits, mask_logits, atol=1e-2, rtol=1e-2)
            assert torch.equal(compact_ring[:21], mask_ring[:21])
        else:
            # Encoder compact vs encoder mask under decoder compact is bitwise identical.
            assert torch.equal(logits, compact_logits)
            assert torch.equal(win.view(torch.uint8), compact_ring)

    # The cold reference computes every prompt token in two chunks so both
    # executions consume the same FP8 representation across the chunk boundary.
    restored, restored_pages = _clone_state_and_block_caches(state, pages)
    restored_ring = restored._data[V41_WINDOW_KV_CACHE_NAME]
    restored_ring.view(torch.uint8).zero_()
    store.restore_to_ring([(0, 1, 256)], restored_ring)
    live = torch.arange(128, 256, device=device) % 144
    for actual, expected in zip(_parts(restored_ring), _parts(state._data[V41_WINDOW_KV_CACHE_NAME])):
        assert torch.equal(actual[:20, 1, live], expected[:20, 1, live])
    run(state, pages, 256, 384, decoder='compact')
    run(restored, restored_pages, 256, 384, encoder='compact', decoder='compact', floor=0)
    live = torch.arange(256, 384, device=device) % 144
    for actual, expected in zip(_parts(restored_ring), _parts(state._data[V41_WINDOW_KV_CACHE_NAME])):
        assert torch.equal(actual[:20, 1, live], expected[:20, 1, live])


def test_only_transferable_checkpoints_enable_store():
    from lmdeploy.pytorch.config import StateCacheSpec

    cfg = _config(states_shapes=[((3,), torch.int32)])
    assert cfg.has_store_checkpoints  # Legacy anonymous states.
    runtime = StateCacheSpec('runtime', (3,), torch.int32, prefix_checkpoint=False, store_cacheable=False)
    cfg.bind_store_state_specs([runtime])
    assert cfg.store_state_specs == () and not cfg.has_store_checkpoints
    local = StateCacheSpec('local', (3,), torch.int32, store_cacheable=False)
    exact = StateCacheSpec('persist', (3,), torch.int32)
    cfg.bind_store_state_specs([runtime, local, exact])
    assert cfg.store_state_specs == (exact,) and cfg.has_store_checkpoints


@pytest.mark.parametrize('window', [32, 77])
def test_custom_window_requires_exact(window, monkeypatch):
    monkeypatch.setenv('LMDEPLOY_V41_ALLOW_APPROX_REPLAY_IN_EXACT', '1')
    cfg = _config(swa_recovery_policy=HOT, hot_swa_pool_slots=4,
                  encoder_swa_bounded_replay='mask', decoder_swa_bounded_replay='compact')
    model = _builder(cfg, window)
    assert cfg.swa_recovery_policy == 'exact' and cfg.hot_swa_pool_slots == 0
    assert cfg.encoder_swa_bounded_replay == cfg.decoder_swa_bounded_replay == 'off'
    assert cfg.store_state_specs == tuple(model.state_cache_specs)
    assert model.state_cache_specs[0].shape == (((window + 6 + 15) // 16) * 16, 584)


@pytest.mark.parametrize('version,limit,usage,expected', [
    (2, '1000', 300, 700), (1, '500', 600, 0), (2, 'max', 200, 2048),
    (1, str(2**63 - 4096), 10, 2048), (2, '9000', 2000, 2048),
])
def test_host_budget_respects_cgroup(monkeypatch, version, limit, usage, expected):
    from io import StringIO

    files = {'/proc/meminfo': 'MemAvailable: 2 kB\n'}
    if version == 2:
        files.update({'/sys/fs/cgroup/memory.max': limit, '/sys/fs/cgroup/memory.current': str(usage)})
    else:
        files.update({'/sys/fs/cgroup/memory/memory.limit_in_bytes': limit,
                      '/sys/fs/cgroup/memory/memory.usage_in_bytes': str(usage)})

    def read(path, **kwargs):
        if path not in files:
            raise FileNotFoundError(path)
        return StringIO(files[path])

    monkeypatch.setattr('lmdeploy.pytorch.engine.executor.base.open', read, raising=False)
    assert ExecutorBase._read_host_mem_available_bytes() == expected


@cuda
@pytest.mark.parametrize('error', [RuntimeError, MemoryError])
@pytest.mark.parametrize('backend', ['host', 'hbm'])
def test_restore_plan_pin_failure(monkeypatch, error, backend):
    storage = V41HotSWAStorage(2, 1, backend, num_layers=1)
    storage.replica_buf[0].view(torch.uint8).fill_(37)
    storage.commit_replica([(0, 0)])
    window = torch.zeros((1, 2, 144, 584), dtype=torch.uint8, device='cuda')
    tensor = torch.tensor
    attempts = []

    def allocate(*args, **kwargs):
        if kwargs.get('pin_memory'):
            attempts.append(True)
            raise error('injected pinned allocation failure')
        return tensor(*args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', allocate)
    for _ in range(2):
        storage.restore_to_ring([(0, 1, 128)], window)
    for part in _parts(window):
        assert (part[0, 1, :128] == 37).all()
    if backend == 'host':
        assert storage.host_pool._pageable and len(attempts) == 1
    else:
        assert len(attempts) == 2
    storage.drain_events()
    assert not storage.host_h2d_events and not storage.host_d2h_events and not storage.replica_d2h_events


@sm90
@torch.inference_mode()
def test_bounded_prefill_sync_debug_ragged_and_odd_live_continuation(monkeypatch):
    """Exercise actual L1/L20 owner writes, mixed hot/replay rows and live
    ratio-2 state."""
    from lmdeploy.pytorch.consts import V41_COMPRESS_STATE_R2_CACHE_NAME
    from tests.pytorch.models.test_deepseek_v41_model import (
        TestDeepseekV41TinyForward,
        _clone_state_and_block_caches,
        _make_batch_step,
        _make_engram_v41_config,
    )

    monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
    device = torch.device('cuda')
    cfg = _make_engram_v41_config(engram_layer_ids=[])
    for c in (cfg, cfg.text_config):
        c.num_hidden_layers = 22
        c.compress_ratios = [0, 2] + [0] * 18 + [1, 1]
        c.kv_source_layer_ids = [1, 20]
        c.index_source_layer_ids = [1, 20, 21]
        c.candidate_source_layer_id = 20
    helper = TestDeepseekV41TinyForward()
    model, manager = helper._init_deterministic_tiny_model(
        cfg, device, enable_return_routed_experts=False, weight_std=0.02, expert_scale_exp=118)
    state, pages = helper._allocate_caches(model, cfg, device, num_blocks=16, num_slots=3)
    state._data[V41_WINDOW_KV_CACHE_NAME] = torch.zeros((22, 3, 144, 584), device=device, dtype=torch.float8_e4m3fn)
    tokens = [(13 * n + 5) % 251 for n in range(512)]
    tables = [list(range(8)), list(range(8, 16))]

    def prepare(st, bc, starts, ends):
        q = [end - start for start, end in zip(starts, ends)]
        ids = [t for start, end in zip(starts, ends) for t in tokens[start:end]]
        ctx, kw = _make_batch_step(ids, q, ends, [1, 2][:len(q)], tables[:len(q)], st, bc, device,
                                   is_decoding=False, num_gpu_blocks=16)
        ctx.cache_config.enable_prefix_caching = True
        ctx.cache_config.swa_recovery_policy = HOT
        ctx.cache_config.encoder_swa_bounded_replay = 'compact'
        ctx.cache_config.decoder_swa_bounded_replay = 'compact'
        ctx.is_first_chunk = True
        return ctx, kw

    ctx, kw = prepare(state, pages, [0, 0], [256, 256])
    replica = V41HotSWAStorage(3, 1, 'hbm')
    ctx.swa_attach_pos = torch.tensor([256, 0], device=device)
    ctx.swa_replica_buf = replica.replica_buf
    with manager.context(ctx):
        model(**kw)
    replica.commit_replica([(1, 0)])
    original = {k: v[:, 8:12].view(torch.uint8).clone() for k, v in pages.items()}
    win = state._data[V41_WINDOW_KV_CACHE_NAME]
    win.zero_()
    replica.restore_to_ring([(0, 1, 256)], win)
    # Interrupt the first replay after [128, 192). The restarted request
    # below sees the same owner pages and a freshly allocated runtime slot.
    chunk, chunk_kw = prepare(state, pages, [128], [192])
    chunk.is_chunk, chunk.is_last_chunk = True, False
    chunk.swa_kv_floor = torch.tensor([128], device=device)
    chunk.swa_write_floor = torch.tensor([256], device=device)
    chunk.swa_skip_lengths = (64,)
    chunk.swa_sum_uncompressed_kv = 64
    chunk.block_offsets = torch.tensor([tables[1]], dtype=torch.int32, device=device)
    chunk.attn_metadata.block_offsets = chunk.block_offsets
    chunk.state_offsets = chunk_kw['state_ids'] = torch.tensor([2], device=device)
    with manager.context(chunk):
        model(**chunk_kw)
    for name, prior in original.items():
        assert torch.equal(pages[name][:, 8:12].view(torch.uint8), prior), name
    win[:, 2].view(torch.uint8).fill_(0x7F)
    ctx, kw = prepare(state, pages, [256, 128], [384, 384])
    ctx.swa_kv_floor = torch.tensor([0, 128], device=device)
    ctx.swa_write_floor = torch.tensor([256, 256], device=device)
    ctx.swa_decoder_start = torch.tensor([256, 0], device=device)
    ctx.swa_skip_lengths = (0, 128)
    ctx.swa_sum_uncompressed_kv = 512
    with manager.context(ctx):
        model(**kw)  # Warm allocations and kernel selection outside the measured forward.
        replica.restore_to_ring([(0, 1, 256)], win)
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode('error')
            hidden = model(**kw)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    assert torch.isfinite(hidden).all()
    for name, prior in original.items():
        assert torch.equal(pages[name][:, 8:12].view(torch.uint8), prior), name

    # The first token in the second turn must consume the live odd half pair.
    ctx, kw = prepare(state, pages, [0], [257])
    with manager.context(ctx):
        model(**kw)
    ref_state, ref_pages = _clone_state_and_block_caches(state, pages)
    results = []
    for st, bc, first in [(ref_state, ref_pages, False), (state, pages, True)]:
        ctx, kw = prepare(st, bc, [257], [450])
        ctx.is_chunk, ctx.is_first_chunk, ctx.is_last_chunk = True, first, False
        with manager.context(ctx):
            results.append(model(**kw))
    assert torch.equal(*results)
    assert torch.equal(state._data[V41_COMPRESS_STATE_R2_CACHE_NAME][1],
                       ref_state._data[V41_COMPRESS_STATE_R2_CACHE_NAME][1])
    for name in pages:
        assert torch.equal(pages[name].view(torch.uint8), ref_pages[name].view(torch.uint8)), name


@sm90
@torch.inference_mode()
def test_spec_stop_continuation_matches_sequential_ar(tmp_path, monkeypatch):
    """Stop after 2/6 inputs, discard a prefetched row, then resume the live
    session."""
    from lmdeploy.pytorch.consts import V41_COMPRESS_STATE_R2_CACHE_NAME, V41_ENGRAM_HISTORY_CACHE_NAME
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from tests.pytorch.models.test_deepseek_v41_model import (
        TestDeepseekV41TinyForward,
        _clone_state_and_block_caches,
        _close_model_engram_tables,
        _load_model_engram_tables,
        _make_batch_step,
        _make_engram_v41_config,
        _write_tiny_engram_ckpt,
    )

    monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'gpu')
    monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
    device = torch.device('cuda')
    cfg = _make_engram_v41_config()
    checkpoint = tmp_path / 'tiny'
    _write_tiny_engram_ckpt(checkpoint, cfg)
    cfg._model_path = str(checkpoint)
    helper = TestDeepseekV41TinyForward()
    model, manager = helper._init_deterministic_tiny_model(
        cfg, device, enable_return_routed_experts=False, weight_std=0.01, expert_scale_exp=118)
    _load_model_engram_tables(model, checkpoint, tmp_path / 'shm', device)
    tokens = [(i * 7 + 1) % 251 for i in range(256)]

    def run(st, bc, start, end, decode=False, slot=1):
        # The tiny fixture exposes layer views. Also supply their owning
        # tensors for the same fused rollback used by production.
        st._tensors = {
            V41_WINDOW_KV_CACHE_NAME: st._data[V41_WINDOW_KV_CACHE_NAME],
            V41_COMPRESS_STATE_R2_CACHE_NAME: st._data[V41_COMPRESS_STATE_R2_CACHE_NAME][1].unsqueeze(0),
            V41_ENGRAM_HISTORY_CACHE_NAME: st._data[V41_ENGRAM_HISTORY_CACHE_NAME][0],
        }
        ctx, kw = _make_batch_step(tokens[start:end], [end - start], [end], [slot], [[0, 1, 2, 3]],
                                   st, bc, device, is_decoding=decode)
        ctx.cache_config.enable_prefix_caching = True
        ctx.is_first_chunk = not decode
        with manager.context(ctx):
            return model(**kw)

    try:
        state, pages = helper._allocate_caches(model, cfg, device, num_slots=2)
        state._data[V41_WINDOW_KV_CACHE_NAME] = torch.zeros((4, 2, 144, 584), device=device,
                                                            dtype=torch.float8_e4m3fn)
        run(state, pages, 0, 127)
        ref, ref_pages = _clone_state_and_block_caches(state, pages)
        for start in (127, 128):
            run(ref, ref_pages, start, start + 1, decode=True)
        run(state, pages, 127, 133, decode=True)
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.spec_agent = SimpleNamespace(is_enabled=lambda: True, num_spec_tokens=5)
        agent.need_output = True
        agent.dist_config = SimpleNamespace(attn_tp=1)
        agent.patched_model = model
        agent.state_cache_engine = SimpleNamespace(hot_swa=None, named_state_caches=state)
        extra = SimpleNamespace(num_rejected_tokens=torch.tensor([1], device=device))
        inputs = SimpleNamespace(is_decoding=True, is_dummy=False, state_offsets=torch.tensor([1], device=device),
                                 history_lengths=torch.tensor([127], device=device),
                                 seq_length=torch.tensor([6], device=device))
        agent._commit_swa_decode(inputs, extra, SimpleNamespace(stop_pos=torch.tensor([1], device=device)))
        assert extra.effective_accepted.tolist() == [2]
        assert torch.equal(state._tensors[V41_ENGRAM_HISTORY_CACHE_NAME], ref._tensors[V41_ENGRAM_HISTORY_CACHE_NAME])
        frozen = [v.view(torch.uint8).clone() for v in (*state._tensors.values(), *pages.values())]
        # A final prefill stop must disable the first prefetched verify on
        # device. Exercise the handoff rather than injecting a negative slot.
        from lmdeploy.pytorch.model_inputs import ModelInputs
        from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs, ARSpecExtraOutputs
        from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs
        prefill = ModelInputs(input_ids=torch.arange(2, device=device)[None],
                              seq_length=torch.tensor([2], device=device),
                              history_lengths=inputs.history_lengths,
                              block_offsets=torch.arange(4, device=device)[None],
                              is_decoding=False, num_ignored_history=torch.zeros(1, dtype=torch.long, device=device),
                              max_q_seqlen=2, max_kv_seqlen=129, sum_kv_seqlen=129, state_offsets=inputs.state_offsets)
        stopped = ARSpecExtraInputs()
        agent._commit_swa_decode(prefill, stopped, SimpleNamespace(stopped=torch.tensor([True], device=device)))
        step = ARSpecStepInputs(_num_spec_tokens=5)
        from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
        sampling = SamplingInputsDelta(num_ignore_eos=torch.ones(1, device=device))
        drafts = ARSpecExtraOutputs(draft_token_ids=torch.arange(5, device=device)[None])
        step.merge_prefill(prefill, stopped, SimpleNamespace(clone=lambda: None), sampling,
                           torch.tensor([129], device=device), None, drafts)
        run(state, pages, 129, 135, decode=True, slot=int(step.model_inputs.state_offsets[0]))
        for before, after in zip(frozen, (*state._tensors.values(), *pages.values())):
            assert torch.equal(before, after.view(torch.uint8))
        actual = run(state, pages, 129, 151)
        expected = run(ref, ref_pages, 129, 151)
        torch.testing.assert_close(model.get_logits(actual[:, -1:]), model.get_logits(expected[:, -1:]),
                                   atol=1e-2, rtol=1e-2)
    finally:
        _close_model_engram_tables(model)


@pytest.mark.parametrize('cut,engram', [(21, 1), (20, 20), (20, 24)])
def test_unsafe_decoder_layout_forces_exact(monkeypatch, cut, engram):
    monkeypatch.setenv('LMDEPLOY_V41_ALLOW_APPROX_REPLAY_IN_EXACT', '1')
    cfg = _config(swa_recovery_policy=HOT)
    hf = SimpleNamespace(num_hidden_layers=40, hidden_size=5120, num_attention_heads=64, vocab_size=256,
                         kv_source_layer_ids=[1, cut], index_source_layer_ids=[1, cut], engram_layer_ids=[engram],
                         compress_ratios=[0] + [2] * (cut - 1) + [1] * (40 - cut), sliding_window=128)
    model = DeepseekV41ModelConfigBuilder.build(hf, cache_config=cfg)
    assert cfg.swa_recovery_policy == 'exact' and cfg.hot_swa_pool_slots == 0
    assert cfg.encoder_swa_bounded_replay == cfg.decoder_swa_bounded_replay == 'off'
    assert cfg.store_state_specs == tuple(model.state_cache_specs)


@pytest.mark.parametrize('version', [1, 2])
@pytest.mark.parametrize('parent_left,child_left', [(100, 800), (800, 50), (9000, 9000)])
def test_nested_cgroup_memory_budget(monkeypatch, version, parent_left, child_left):
    from io import StringIO

    if version == 2:
        base, limit, usage = '/sys/fs/cgroup', 'memory.max', 'memory.current'
        membership = '0::/job/worker'
    else:
        base, limit, usage = '/sys/fs/cgroup/memory', 'memory.limit_in_bytes', 'memory.usage_in_bytes'
        membership = '3:cpu:/other\n9:memory,foo:/job/worker'
    files = {'/proc/meminfo': 'MemAvailable: 2 kB\n', '/proc/self/cgroup': membership,
             f'{base}/{limit}': 'max' if version == 2 else str(2**63 - 4096)}
    for path, left in [('job', parent_left), ('job/worker', child_left)]:
        files[f'{base}/{path}/{limit}'] = '10000'
        files[f'{base}/{path}/{usage}'] = str(10000 - left)

    def read(path, **kwargs):
        if path not in files:
            raise FileNotFoundError(path)
        return StringIO(files[path])

    monkeypatch.setattr('lmdeploy.pytorch.engine.executor.base.open', read, raising=False)
    assert ExecutorBase._read_host_mem_available_bytes() == min(2048, parent_left, child_left)


@cuda
def test_multimodal_bounded_prefill_sync_debug():
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
    from lmdeploy.pytorch.models.deepseek_v41.vision import build_image_span_embeddings
    from lmdeploy.pytorch.multimodal.data_type import MultiModalData

    image = MultiModalData(torch.zeros((1, 3)), 126, 131, meta={
        'image_grid_thw': torch.tensor([[1, 3, 6]]), 'token_types': torch.tensor([0, 1, 1, 2, 3])})
    mm = image.to_device('cuda')
    ctx = SimpleNamespace(swa_q_lengths=(128, 256), swa_start_pos=(256, 128),
                          input_multimodals=[{}, {'image': [mm]}])
    q = torch.tensor([128, 256], device='cuda')
    start = torch.tensor([256, 128], device='cuda')
    patches = torch.arange(8, device='cuda').reshape(2, 4).float()
    delimiters = torch.arange(12, device='cuda').view(3, 4).float()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode('error')
        item, = DeepseekV41ForCausalLM._extract_vision_items(ctx, q, start)
        mask = DeepseekV41ForCausalLM._build_image_mask(384, [item], q.device)
        embeds = build_image_span_embeddings(patches, item.token_types, *delimiters)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert (item.n_h, item.n_w, item.span_lo, item.span_hi, item.dst_lo, item.dst_hi) == (3, 6, 2, 5, 128, 131)
    assert mask.sum().item() == 3 and mask[0, 128:131].all()
    assert torch.equal(embeds[1:3], patches) and torch.equal(embeds[[0, 3, 4]], delimiters[[0, 2, 1]])


@pytest.mark.parametrize('bundled', [False, True])
@pytest.mark.parametrize('policy', [None, HOT, ALWAYS, 'exact'])
def test_executor_resolves_swa_checkpoint_ownership(bundled, policy):
    from lmdeploy.pytorch.config import DistConfig, StateCacheSpec
    from lmdeploy.pytorch.models.deepseek_v41.dspark import V41_DSPARK_WINDOW_KV_CACHE_NAME

    cache = _config(swa_recovery_policy=policy)
    target = _builder(cache)
    target.hf_config.model_type = 'deepseek_v41'
    spec = None
    if bundled:
        draft_state = StateCacheSpec(V41_DSPARK_WINDOW_KV_CACHE_NAME, (144, 584), torch.float8_e4m3fn,
                                     layer_ids=[0, 1, 2], prefix_checkpoint=True, store_cacheable=True)
        draft = SimpleNamespace(hf_config=SimpleNamespace(architectures=['DeepseekV41DSparkModel'],
                                                          model_type='deepseek_v41_dspark'),
                                state_cache_specs=[draft_state])
        spec = SimpleNamespace(method='dspark', model_config=draft, cache_config=_config(),
                               dspark=SimpleNamespace(bundled_draft=True),
                               enable_adaptive_verification=False)
    ExecutorBase('', target, cache, SimpleNamespace(), DistConfig(), SimpleNamespace(), specdecode_config=spec)
    expected_policy = policy or 'exact'
    exact = expected_policy == 'exact'
    assert cache.swa_recovery_policy == expected_policy
    assert cache.hot_swa_enabled is (expected_policy == HOT)
    assert cache.has_store_checkpoints is exact
    assert all(s.prefix_checkpoint == s.store_cacheable == exact for s in target.state_cache_specs)
    assert (cache.prefix_cache_state_budget > 0) is exact
    if bundled:
        assert draft_state.prefix_checkpoint == draft_state.store_cacheable == exact
        assert spec.cache_config.has_store_checkpoints is exact
        assert spec.cache_config.prefix_cache_state_budget == cache.prefix_cache_state_budget
