# Copyright (c) OpenMMLab. All rights reserved.
"""Block-only Mooncake recovery, paging ownership and cross-worker V4.1
replay."""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder, update_cache_config
from lmdeploy.pytorch.consts import (
    V41_COMPRESSED_KV_R1_CACHE_NAME,
    V41_COMPRESSED_KV_R2_CACHE_NAME,
    V41_INDEX_KV_R1_CACHE_NAME,
    V41_INDEX_KV_R2_CACHE_NAME,
    V41_WINDOW_KV_CACHE_NAME,
)
from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
from lmdeploy.pytorch.kv_connector import KVConnectorOutput, KVConnectorOutputAggregator
from lmdeploy.pytorch.kv_connector.mooncake.store.data import (
    MooncakeStoreConnectorMetadata,
    MooncakeStoreKeyMetadata,
    MooncakeStoreLoadRequest,
    build_prefix_block_hashes,
)
from lmdeploy.pytorch.kv_connector.mooncake.store.scheduler import MooncakeStoreScheduler
from lmdeploy.pytorch.kv_connector.mooncake.store.worker import MooncakeStoreWorker
from lmdeploy.pytorch.messages import MessageStatus, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.prefix_cache_state import MultimodalSpan
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

HOT = 'hot_swa_plus_bounded_replay'
ALWAYS = 'always_bounded_replay'
OWNERS = (V41_COMPRESSED_KV_R2_CACHE_NAME, V41_INDEX_KV_R2_CACHE_NAME,
          V41_COMPRESSED_KV_R1_CACHE_NAME, V41_INDEX_KV_R1_CACHE_NAME)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason='CUDA SM90+ required for DeepSeek-V4.1 FlashMLA/FP8 model forward',
)


def _cache(policy=HOT, *, apc=True, role='kv_both', path=None, blocks=32):
    cfg = CacheConfig(max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=blocks,
                      enable_prefix_caching=apc, prefill_save_alignment=128, prefix_cache_state_budget=1,
                      states_shapes=[((144, 584), torch.float8_e4m3fn)], hot_swa_pool_slots=3,
                      swa_recovery_policy=policy, mooncake_state_save_slots=2,
                      kv_transfer_config=KVTransferConfig(
                          kv_connector='MooncakeStoreConnector', kv_role=role,
                          kv_connector_extra_config={'mooncake_config_path': str(path)} if path else {}))
    update_cache_config(cfg)
    cfg.num_state_caches = cfg.max_batches + 2 + cfg.prefix_cache_state_budget + cfg.num_store_state_caches
    return cfg


@contextmanager
def _paging(cfg, hit=0):
    store = MooncakeStoreScheduler(cfg)
    if store.client is not None:
        store.client.lookup = Mock(return_value=hit)
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=2048), cfg,
                          seq_meta=SequenceMeta(64, strategy=ARSequenceStrategy()), kv_connector=store)
    try:
        yield scheduler, store
    finally:
        scheduler.shutdown()


def _inputs(scheduler, seq):
    cfg = scheduler.cache_config
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.scheduler = scheduler
    maker.executor = SimpleNamespace(device_type='cuda')
    maker.adapter_manager = SimpleNamespace(num_adapters=lambda: 0)
    maker.kernel_blocks_per_kv = 1
    maker.config = InputsMakerConfig(
        max_batches=cfg.max_batches, max_prefill_token_num=cfg.max_prefill_token_num, role=cfg.role,
        block_size=64, kernel_block_size=64, window_size=-1, is_ssm=True, prefix_cache_decode_state_interval=0,
        enable_prefix_caching=cfg.enable_prefix_caching, swa_alignment=cfg.swa_alignment,
        hot_swa_enabled=cfg.hot_swa_enabled, engram_prefix_lookback=3, engram_prefix_pad_id=2)
    return maker.create_model_inputs([seq], is_prefill=True)


def _seed(scheduler, n=256, *, hot=False):
    seq = scheduler.add_session(99).add_sequence(range(n))
    scheduler.block_manager.allocate(seq)
    scheduler.block_trie.allocate(seq)
    node = seq.prefix_cache.trie_cursor
    blocks = tuple(map(int, scheduler.block_manager.get_block_table(seq)))
    if hot:
        index = scheduler.hot_swa.index
        index.publish(index.reserve(node))
    scheduler.end_session(99)
    return node, blocks


def _issue(scheduler, seq):
    assert not scheduler.schedule(is_prefill=True).running
    assert seq.status == MessageStatus.WAITING_FOR_REMOTE_KVS
    assert seq.logical_state == -1
    packet = scheduler.build_connector_meta([])
    load, = packet.load_requests
    assert load.state_destination is None
    return packet


def _complete(scheduler, seq, success=True):
    scheduler.update_connector_output(KVConnectorOutput(
        finished_receiving={seq.seq_id}, failed_receiving=set() if success else {seq.seq_id}))


def test_alignment_and_exact_guard():
    cfg = _cache()
    assert cfg.lookup_alignment == 128 and cfg.num_store_state_caches == 0
    assert cfg.states_shapes and not cfg.has_store_checkpoints
    assert not cfg.enable_decode_checkpoints
    fa = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=8)
    assert not fa.has_store_checkpoints and fa.lookup_alignment == 64
    fa.states_shapes = [((2,), torch.float32)]
    fa.prefill_save_alignment, fa.prefix_cache_decode_state_interval = 1024, 256
    assert fa.has_store_checkpoints and fa.lookup_alignment == 256
    with _paging(cfg) as (paging, store):
        short = paging.add_session(1).add_sequence(range(200))
        seq = paging.add_session(2).add_sequence(range(256))
        assert store._lookup_range(short, 0) == (0, 0)
        assert store._lookup_range(seq, 0) == (128, 0)
        assert store._lookup_range(seq, 128) == (0, 0)
        cfg.encoder_swa_bounded_replay = 'off'
        assert store._lookup_range(seq, 0) == (0, 0)
        cfg.encoder_swa_bounded_replay = 'mask'
        seq.sampling_param.return_routed_experts = True
        store._store_routes = True
        assert store._lookup_range(seq, 0) == (0, 0)
        seq.sampling_param.return_routed_experts = False
        seq.sampling_param.out_ce_loss = True
        assert store._lookup_range(seq, 0) == (0, 0)
        seq.sampling_param.out_ce_loss = False
        seq.sampling_param.num_logprobs = 1
        seq.sampling_param.logprob_start_len = 0
        assert store._lookup_range(seq, 0) == (0, 0)
        store.client.submit = Mock()
        paging.prefetch_kv_lookups()
        store.client.submit.assert_not_called()


@pytest.mark.parametrize('margin,available,probed,expected', [(0, 5, 6, 256), (1, 6, 7, 256), (0, 1, 6, 0)])
def test_worker_lookup_without_state_or_probe(monkeypatch, margin, available, probed, expected):
    cfg = _cache()
    monkeypatch.setattr(envs, 'mooncake_store_selective_lease', True)
    worker = MooncakeStoreWorker.__new__(MooncakeStoreWorker)
    worker._cache_config = cfg
    worker.global_rank = worker.tp_rank = 0
    worker.tp_size = 2
    worker._store_routes = False
    worker.key_metadata = MooncakeStoreKeyMetadata('model', '', 2, 64)
    worker.store = SimpleNamespace(batch_is_exist=Mock(return_value=[1] * (2 * available) +
                                                     [0] * (2 * (probed - available))))
    hashes = build_prefix_block_hashes(range(448), 64)
    assert worker.lookup(448, hashes, recompute_blocks=margin) == expected
    keys, = worker.store.batch_is_exist.call_args.args
    assert len(keys) == 2 * probed
    assert all('@group:0@' in key for key in keys)


def test_multimodal_clamp_checks_replay_start_too():
    with _paging(_cache(), hit=384) as (paging, store):
        seq = paging.add_session(1).add_sequence(range(768))
        seq.prefix_cache.multimodal_spans = [MultimodalSpan(240, 270, 'image', 'span')]
        # 384 is safe, but replay at 256 cuts the image. The next
        # candidate (256) also cuts that image, leaving only 128.
        assert store.get_num_new_matched_tokens(seq, 0) == (128, True)
        assert store._lookup_plans[seq.seq_id].remote_token_len == 128


@pytest.mark.parametrize('apc', [False, True])
@pytest.mark.parametrize('policy', [HOT, ALWAYS])
def test_remote_hit_and_deferred_runtime_admission(apc, policy, monkeypatch):
    cfg = _cache(policy, apc=apc)
    with _paging(cfg, hit=256) as (paging, store):
        assert paging.is_ssm and paging.kv_load_coordinator.state_manager is None
        assert store._state_slots is None
        seq = paging.add_session(1).add_sequence(range(384))
        assert store.reserve_decode_snapshot(seq) == -1
        # Store GET can progress under runtime pressure.
        held = []
        while paging.state_manager.get_num_free_runtime():
            held.append(paging.state_manager.allocate_state())
        load, = _issue(paging, seq).load_requests
        assert len(load.block_ids) == seq.num_blocks == 4
        _complete(paging, seq)
        pc = seq.prefix_cache
        assert (seq.num_history_ids, pc.swa_kv_floor, pc.swa_write_floor) == (128, 128, 256)
        assert seq.cached_tokens == 256 and pc.hot_swa_restore is None
        assert seq.logical_state == -1 and paging.block_manager.num_required_blocks(seq) == 2
        if apc:
            assert pc.trie_cursor.prefix_len == 256
            assert paging.hot_swa.index.encoder_bounded_replays == 1
        assert not paging.schedule(is_prefill=True).running
        assert paging.kv_load_coordinator.is_remote_ready(seq)
        for slot in held:
            paging.state_manager.free_state(slot)
        with monkeypatch.context() as patch:
            patch.setattr(paging.eviction_helper, 'try_make_capacity_for', lambda *a, **kw: False)
            assert not paging.schedule(is_prefill=True).running
        assert seq.num_blocks == 4 and pc.swa_write_floor == 256
        assert paging.schedule(is_prefill=True).running == [seq]
        assert seq.logical_state > 0 and seq.num_blocks == 6
        assert tuple(paging.block_manager.get_block_table(seq)[:4]) == load.block_ids
        inputs = _inputs(paging, seq)
        assert inputs.swa_kv_floor.tolist() == [128]
        assert inputs.swa_write_floor.tolist() == [256]
        assert inputs.swa_skip_lengths == (128,)
        assert inputs.engram_prefix_ids.tolist() == [[125, 126, 127]]
        assert inputs.engram_prefix_len.tolist() == [3]
        assert inputs.input_ids[0, 0].item() == 128
        store.client.lookup.assert_called_once()
        paging.end_session(1)


@pytest.mark.parametrize('hot', [False, True])
@pytest.mark.parametrize('success', [False, True])
def test_extension_never_loads_over_shared_local_blocks(hot, success):
    with _paging(_cache(), hit=512) as (paging, store):
        local, blocks = _seed(paging, hot=hot)
        seq = paging.add_session(2).add_sequence(range(640))
        load, = _issue(paging, seq).load_requests
        assert seq.num_history_ids == (256 if hot else 128)
        assert not paging.hot_swa.index.is_pinned(local)
        assert not set(load.block_ids).intersection(blocks)
        assert load.remote_block_count == 8 and len(load.block_ids) == 4
        assert load.block_hashes == build_prefix_block_hashes(seq.valid_ids[:512], 64)[4:]
        assert tuple(paging.block_manager.get_block_table(seq)[:4]) == blocks
        assert store._inflight_loads[seq.seq_id] == load
        _complete(paging, seq, success)
        pc = seq.prefix_cache
        if success:
            assert (seq.num_history_ids, pc.swa_kv_floor, pc.swa_write_floor) == (384, 384, 512)
            assert seq.cached_tokens == pc.trie_cursor.prefix_len == 512
            assert paging.kv_load_coordinator.num_loaded_tokens == 256
            assert paging.schedule(is_prefill=True).running == [seq]
            assert seq.num_blocks == 10
        else:
            assert seq.num_history_ids == seq.num_blocks == 0 and seq.logical_state == -1
            assert pc.swa_kv_floor == pc.swa_write_floor == pc.swa_decoder_start == 0
            assert pc.trie_cursor is pc.hot_swa_restore is None
            assert paging.state_manager.get_num_runtime_states() == 0
            assert paging.block_manager.get_num_free_gpu_blocks() == 28
            assert not paging.kv_load_coordinator.soft_reserved_blocks()
            assert paging.schedule(is_prefill=True).running == [seq]
            assert pc.swa_write_floor == 256
            assert seq.num_history_ids == (256 if hot else 128)
        paging.end_session(2)
        assert not paging.hot_swa.index.is_pinned(local)
        paging.block_trie.clear()
        assert paging.block_manager.get_num_free_gpu_blocks() == 32


def test_concurrent_hot_publication_while_remote_load_in_flight():
    with _paging(_cache(), hit=256) as (paging, _):
        seq = paging.add_session(1).add_sequence(range(384))
        _issue(paging, seq)
        node, _ = _seed(paging, hot=True)
        _complete(paging, seq)
        pc = seq.prefix_cache
        assert pc.trie_cursor is node and pc.hot_swa_restore[2] is node
        assert seq.num_history_ids == pc.swa_decoder_start == pc.swa_write_floor == 256
        assert pc.swa_kv_floor == 0 and paging.hot_swa.index.is_pinned(node)
        assert paging.schedule(is_prefill=True).running == [seq]
        assert paging.hot_swa.index.is_pinned(node)
        paging.end_session(1)
        assert not paging.hot_swa.index.is_pinned(node)


@pytest.mark.parametrize('apc', [False, True])
def test_load_failure_without_local_blocks_releases_every_destination(apc):
    with _paging(_cache(ALWAYS, apc=apc), hit=256) as (paging, _):
        seq = paging.add_session(1).add_sequence(range(384))
        _issue(paging, seq)
        _complete(paging, seq, False)
        assert seq.status == MessageStatus.WAITING and seq.num_blocks == 0
        assert (seq.num_history_ids, seq.cached_tokens, seq.logical_state) == (0, 0, -1)
        assert paging.block_manager.get_num_free_gpu_blocks() == 32
        assert not paging.kv_load_coordinator.soft_reserved_blocks()
        assert paging.schedule(is_prefill=True).running == [seq]
        assert seq.prefix_cache.swa_write_floor == 0


@pytest.mark.parametrize('before_completion', [False, True])
def test_cancel_drops_remote_blocks_and_unconsumed_hot_pin(before_completion):
    with _paging(_cache(), hit=256) as (paging, _):
        seq = paging.add_session(1).add_sequence(range(384))
        _issue(paging, seq)
        node, _ = _seed(paging, hot=True)
        if before_completion:
            paging.stop_session(1)
            assert seq.status == MessageStatus.WAITING_FOR_REMOTE_KVS and seq.num_blocks == 4
            _complete(paging, seq)
        else:
            _complete(paging, seq)
            assert paging.hot_swa.index.is_pinned(node)
            paging.stop_session(1)
        assert seq.status == MessageStatus.STOPPED and seq.num_blocks == 0
        assert seq.prefix_cache.swa_write_floor == 0 and not paging.hot_swa.index.is_pinned(node)
        assert not paging.kv_load_coordinator.is_remote_ready(seq)
        paging.end_session(1)
        paging.block_trie.clear()
        assert paging.block_manager.get_num_free_gpu_blocks() == 32


def test_prefetch_compares_against_kv_end_and_binding_failure_preserves_pin(monkeypatch):
    with _paging(_cache(), hit=512) as (paging, store):
        node, _ = _seed(paging, hot=True)
        seq = paging.add_session(2).add_sequence(range(640))
        paging.block_trie.match(seq)
        assert paging.hot_swa.index.is_pinned(node)
        original = store.update_state_after_alloc
        with monkeypatch.context() as patch:
            patch.setattr(store, 'update_state_after_alloc', Mock(side_effect=RuntimeError('bind')))
            with pytest.raises(RuntimeError, match='bind'):
                paging.kv_load_coordinator.try_load(seq, prealloc_size=0, evictable_seqs=[],
                                                    eviction_helper=paging.eviction_helper)
        assert store.update_state_after_alloc == original
        assert seq.status == MessageStatus.WAITING and seq.num_blocks == 4
        assert paging.hot_swa.index.is_pinned(node)
        paging.end_session(2)
        assert not paging.hot_swa.index.is_pinned(node)
        paging.hot_swa.index.discard(node)
        other = paging.add_session(3).add_sequence(range(384))
        paging.block_trie.match(other)
        assert other.num_history_ids == 128 and other.prefix_cache.swa_write_floor == 256
        store.client.submit = Mock()
        paging.prefetch_kv_lookups()
        store.client.submit.assert_not_called()


@pytest.mark.parametrize('action', ['finish', 'stop', 'end', 'preempt'])
@pytest.mark.parametrize('policy,apc', [(HOT, True), (ALWAYS, False), (HOT, False)])
def test_decode_suffix_save_leased_until_all_workers_finish(policy, apc, action):
    with _paging(_cache(policy, apc=apc, role='kv_producer')) as (paging, store):
        seq = paging.add_session(1).add_sequence(range(128))
        assert paging.schedule(is_prefill=True).running == [seq]
        seq.state.activate()
        first, = paging.build_connector_meta([seq], connector_token_lens=(128,)).save_requests
        assert first.state is None and len(first.block_ids) == 2
        # Keep the prefill PUT in flight. The final PUT must cover only
        # the new complete page. The last sampled token has no KV yet.
        seq.update_token_ids([128], mode=UpdateTokenMode.PREFILL)
        for token in range(129, 194):
            seq.update_token_ids([token], mode=UpdateTokenMode.DECODE)
        paging.block_manager.allocate(seq)
        assert seq.num_history_ids == 193
        suffix = int(seq.logical_blocks[2])
        if action == 'finish':
            from lmdeploy.pytorch.engine.engine_loop import EngineLoop
            from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs

            loop = EngineLoop.__new__(EngineLoop)
            loop.scheduler = paging
            loop.seq_strategy = ARSequenceStrategy()
            loop.config = SimpleNamespace(num_speculative_tokens=None, enable_metrics=False)
            seq.resp = SimpleNamespace(_input_logprobs=None, data=None, first_token_timestamp=0)
            output = BatchedOutputs(next_token_ids=torch.tensor([[194]]), stopped=torch.tensor([True]))
            delta = SimpleNamespace(is_decoding=True, seq_length=torch.tensor([1]))
            answers = loop._finish_forward_output(output, [seq], None, delta)
            assert answers[1].finish
        elif action == 'stop':
            paging.stop_session(1)
        elif action == 'preempt':
            paging.preempt_seqs([seq])
        if action != 'end':
            assert store._next_save_block[seq.seq_id] == 3
        paging.end_session(1)
        assert not seq.prefix_cache.decode_store_save_pending
        assert paging.has_unfinished() and paging.kv_save_coordinator.has_pending()
        packet = paging.build_connector_meta([])
        save, = packet.save_requests
        assert save.state is None and not packet.get_state_save_copies()
        assert save.start_block == 2 and save.logical_block_ids == (suffix,)
        assert save.block_hashes == build_prefix_block_hashes(range(192), 64)[2:]
        assert not paging.build_connector_meta([]).save_requests
        allocator = paging.block_manager.allocator
        assert allocator.get_ref_count(suffix) == 1
        complete = KVConnectorOutput(completed_save_ids={first.save_id, save.save_id})
        aggregator = KVConnectorOutputAggregator(2)
        paging.update_connector_output(aggregator.aggregate([complete, None]))
        assert allocator.get_ref_count(suffix) == 1 and paging.has_unfinished()
        paging.update_connector_output(aggregator.aggregate([None, complete]))
        assert not paging.kv_save_coordinator.has_pending() and not paging.has_unfinished()
        assert not store._inflight_saves and not seq.prefix_cache.decode_store_save_pending
        assert paging.build_connector_meta([]) is None
        paging.block_trie.clear()
        assert paging.block_manager.get_num_free_gpu_blocks() == 32


def test_followup_can_match_the_previous_turns_generated_blocks():
    with _paging(_cache(ALWAYS, apc=False, role='kv_producer')) as (producer, _):
        seq = producer.add_session(1).add_sequence(range(128))
        assert producer.schedule(is_prefill=True).running == [seq]
        first, = producer.build_connector_meta([seq], connector_token_lens=(128,)).save_requests
        producer.update_connector_output(KVConnectorOutput(completed_save_ids={first.save_id}))
        seq.update_token_ids([128], mode=UpdateTokenMode.PREFILL)
        for token in range(129, 257):
            seq.update_token_ids([token], mode=UpdateTokenMode.DECODE)
        producer.block_manager.allocate(seq)
        producer.end_session(1)
        suffix, = producer.build_connector_meta([]).save_requests
        assert suffix.start_block == 2 and len(suffix.block_ids) == 2
        producer.update_connector_output(KVConnectorOutput(completed_save_ids={suffix.save_id}))
        stored = first.block_hashes + suffix.block_hashes
    assert stored == build_prefix_block_hashes(range(256), 64)
    with _paging(_cache(HOT, apc=False, role='kv_consumer')) as (consumer, store):
        def lookup(req_id, token_len, hashes, **kwargs):
            assert token_len == 256 and tuple(hashes) == stored
            return token_len

        store.client.lookup = lookup
        followup = consumer.add_session(2).add_sequence(range(384))
        _issue(consumer, followup)
        _complete(consumer, followup)
        assert followup.cached_tokens == followup.prefix_cache.swa_write_floor == 256
        assert followup.num_history_ids == 128


def test_exact_store_restores_state_without_rewind():
    cfg = _cache('exact', apc=False)
    with _paging(cfg, hit=256) as (paging, store):
        assert cfg.has_store_checkpoints and cfg.num_store_state_caches == 2
        assert store._is_hybrid and store._state_slots.get_num_free() == 2
        seq = paging.add_session(1).add_sequence(range(257))
        assert not paging.schedule(is_prefill=True).running
        load, = paging.build_connector_meta([]).load_requests
        assert load.state_slot == seq.logical_state > 0
        _complete(paging, seq)
        assert seq.num_history_ids == seq.cached_tokens == 256
        assert seq.prefix_cache.swa_write_floor == 0
        assert paging.schedule(is_prefill=True).running == [seq]
        assert seq.num_token_ids == 1


class _TensorStore:
    """Resolve the real sender/receiver address lists to bytes inside
    registered tensors."""

    def __init__(self):
        self.buffers = {}
        self.objects = {}
        self.lookups = []
        self.puts = []
        self.gets = []

    def setup(self, *_):
        return 0

    def close(self):
        return 0

    def bind(self, tensor):
        self.buffers[tensor.data_ptr()] = tensor.view(torch.uint8).view(-1)

    def register_buffer(self, address, size):
        assert self.buffers[address].numel() == size
        return 0

    def batch_is_exist(self, keys):
        self.lookups.extend(keys)
        return [int(key in self.objects) for key in keys]

    def _view(self, address, size):
        for base, data in self.buffers.items():
            if base <= address and address + size <= base + data.numel():
                return data.narrow(0, address - base, size)
        raise AssertionError('Mooncake fragment is outside the registered allocations')

    @torch.inference_mode()
    def batch_put_from_multi_buffers(self, keys, addresses, sizes, replicate_config):
        self.puts.extend(keys)
        for key, ptrs, lengths in zip(keys, addresses, sizes, strict=True):
            self.objects[key] = tuple(self._view(p, n).cpu().clone() for p, n in zip(ptrs, lengths, strict=True))
        return [0] * len(keys)

    @torch.inference_mode()
    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        self.gets.extend(keys)
        for key, ptrs, lengths in zip(keys, addresses, sizes, strict=True):
            for p, n, payload in zip(ptrs, lengths, self.objects[key], strict=True):
                assert payload.numel() == n
                self._view(p, n).copy_(payload)
        return [sum(row) for row in sizes]


def _worker(stack, cfg, model_config, model, store, rank):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    plan = build_block_cache_plan(model_config, cfg, world_size=1,
                                  request_collector=lambda ctx: collect_block_cache_requests(model, ctx))
    engine = CacheEngine(cfg, rank=rank, tp_rank=0, block_cache_plan=plan)
    states = StateCacheEngine(cfg, model_config)
    # Even a draft engine offering a pool cannot contaminate the bounded wire layout.
    draft = SimpleNamespace(connector_kv_caches={'draft': torch.empty(1)}) if cfg.bounded_swa else None
    agent = SimpleNamespace(cache_config=cfg, cache_engine=engine, model_config=model_config,
                            spec_agent=SimpleNamespace(cache_engine=draft))
    owners = BaseModelAgent._get_connector_kv_caches(agent)
    schema = BaseModelAgent._get_connector_cache_schema(agent)
    if cfg.bounded_swa:
        assert tuple(owners) == OWNERS
        assert states.connector_state_cache_pools == ()
        assert 'v41_window_kv_fp8' not in schema and 'draft' not in schema
    for tensor in owners.values():
        store.bind(tensor)
    for pool in states.connector_state_cache_pools:
        store.bind(pool.tensor)
    worker = MooncakeStoreWorker(cfg, global_rank=rank, store_factory=lambda: store, replicate_config=object())
    stack.callback(worker.shutdown)
    worker.register_kv_caches(owners, state_cache_pools=states.connector_state_cache_pools, cache_schema=schema)
    return worker, engine, states


@pytest.fixture
def local_store_config(tmp_path, monkeypatch):
    from lmdeploy.pytorch.kv_connector.mooncake.store import worker as worker_module
    from tests.pytorch.kv_connector.test_mooncake_store_worker import write_store_config

    monkeypatch.setattr(worker_module, '_get_local_hostname', lambda: '127.0.0.1')
    monkeypatch.setattr(MooncakeStoreWorker, '_start_lookup_server', lambda self: None)
    return write_store_config(tmp_path)


@cuda
@torch.inference_mode()
def test_registration_and_multirow_owner_transfer(local_store_config, monkeypatch):
    from lmdeploy.pytorch.models.deepseek_v41.model import V41CacheOwner

    # Three ratio-2 sources and one ratio-1 source fold into four owning
    # allocations. Each 64-token object must carry all eight row fragments.
    hf = SimpleNamespace(num_hidden_layers=40, hidden_size=5120, num_attention_heads=64, vocab_size=256,
                         compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
                         kv_source_layer_ids=[2, 8, 14, 20], index_source_layer_ids=[2, 8, 14, 20],
                         sliding_window=128, engram_layer_ids=[1])
    store = _TensorStore()
    hashes = build_prefix_block_hashes(range(320), 64)
    fingerprints = []
    with ExitStack() as stack:
        for policy in (HOT, ALWAYS, 'exact'):
            cfg = _cache(policy, path=local_store_config, blocks=8)
            mc = DeepseekV41ModelConfigBuilder.build(hf, cache_config=cfg)
            cfg.states_shapes = mc.states_shapes
            owners = torch.nn.ModuleList([V41CacheOwner(r, 512, 128) for r in (2, 2, 2, 1)])
            monkeypatch.setattr(envs, 'mooncake_store_selective_lease', policy != 'exact')
            monkeypatch.setattr(envs, 'mooncake_store_strict_state_publication', policy != 'exact')
            worker, engine, states = _worker(stack, cfg, mc, owners, store, 0)
            fingerprints.append(worker.key_metadata.layout_fingerprint)
            if policy == 'exact':
                assert states.connector_state_cache_pools and worker._registered_state_regions
                assert worker.lookup(256, hashes) == 0
                assert any('@group:1@' in key for key in store.lookups)
                with _paging(cfg) as (paging, _):
                    seq = paging.add_session(1).add_sequence(range(320))
                    paging.block_manager.allocate(seq)
                    paging.state_manager.allocate(seq)
                    slot = seq.logical_state
                    for pool in states.connector_state_cache_pools:
                        pool.tensor.select(pool.entry_axis, slot).view(torch.uint8).random_(0, 256)
                    packet = paging.build_connector_meta([seq], connector_token_lens=(256,),
                                                         connector_state_ids=(slot,))
                    save, = packet.save_requests
                    assert save.state.source_slot == slot
                    states.copy_slots(slot, save.state.snapshot_slot, checkpoint_only=True)
                    worker.start_save_kv(packet)
                    worker.kv_send_thread.request_queue.join()
                    done = worker.get_finished()
                    assert done.completed_save_ids == {save.save_id} and not done.failed_save_ids
                    paging.update_connector_output(done)
                    assert worker.lookup(256, hashes) == 256
                    assert sum('@group:1@' in key for key in store.puts) == 1
                    dest = paging.state_manager.allocate_state()
                    load = MooncakeStoreLoadRequest(seq.seq_id, save.block_ids, save.block_hashes,
                                                    remote_block_count=4, state_slot=dest)
                    worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(load,)))
                    worker.kv_recv_thread.request_queue.join()
                    done = worker.get_finished()
                    assert done.finished_receiving == {seq.seq_id} and not done.failed_receiving
                    for pool in states.connector_state_cache_pools:
                        assert torch.equal(pool.tensor.select(pool.entry_axis, slot).view(torch.uint8),
                                           pool.tensor.select(pool.entry_axis, dest).view(torch.uint8))
                    paging.state_manager.free_state(dest)
                continue
            assert cfg.num_store_state_caches == 0 and cfg.lookup_alignment == 128
            assert not worker._registered_state_regions
            assert [r.num_rows for r in worker._registered_regions] == [3, 3, 1, 1]
            assert len(worker._registered_regions) == 4
            with _paging(cfg) as (paging, _):
                seq = paging.add_session(1).add_sequence(range(320))
                paging.block_manager.allocate(seq)
                ids = paging.block_manager.get_block_table(seq).tolist()
                pools = engine.connector_kv_caches
                if policy == HOT:
                    for tensor in pools.values():
                        tensor.view(torch.uint8).random_(0, 256)
                    expected = {k: t.view(torch.uint8)[:, ids].clone() for k, t in pools.items()}
                    packet = paging.build_connector_meta([seq], connector_token_lens=(320,))
                    worker.start_save_kv(packet)
                    worker.kv_send_thread.request_queue.join()
                    done = worker.get_finished()
                    assert done.completed_save_ids and not done.failed_save_ids
                    paging.update_connector_output(done)
                    assert len(store.objects) == 5
                    assert all(len(fragments) == 8 for fragments in store.objects.values())
                else:
                    reverse = tuple(reversed(ids))
                    load = MooncakeStoreLoadRequest(seq.seq_id, reverse, hashes, remote_block_count=5)
                    worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(load,)))
                    worker.kv_recv_thread.request_queue.join()
                    done = worker.get_finished()
                    assert done.finished_receiving and not done.failed_receiving
                    for name, tensor in pools.items():
                        assert torch.equal(tensor.view(torch.uint8)[:, list(reverse)], expected[name])
                assert worker.lookup(320, hashes) == 256
                assert all('@group:0@' in key for key in store.lookups + store.puts + store.gets)
        assert fingerprints[0] and fingerprints[0] == fingerprints[1] != fingerprints[2]


@sm90
@torch.inference_mode()
def test_two_worker_owner_only_replay_with_engram(local_store_config, tmp_path, monkeypatch):
    """Two DP-local TP1 workers.

    Use separate devices when two GPUs are visible.
    """
    from tests.pytorch.models.test_deepseek_v41_model import (
        TestDeepseekV41TinyForward,
        _close_model_engram_tables,
        _load_model_engram_tables,
        _make_batch_step,
        _make_engram_v41_config,
        _write_tiny_engram_ckpt,
    )

    monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'gpu')
    monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
    monkeypatch.setattr(envs, 'mooncake_store_strict_state_publication', True)
    monkeypatch.setattr(envs, 'mooncake_store_selective_lease', True)
    ckpt = tmp_path / 'tiny'
    hf = _make_engram_v41_config(engram_layer_ids=[1])
    for c in (hf, hf.text_config):
        c.num_hidden_layers = 22
        c.compress_ratios = [0, 2] + [0] * 18 + [1, 1]
        c.kv_source_layer_ids = [1, 20]
        c.index_source_layer_ids = [1, 20, 21]
        c.candidate_source_layer_id = 20
    _write_tiny_engram_ckpt(ckpt, hf)
    hf._model_path = str(ckpt)
    tokens = [i % 256 for i in range(384)]
    store = _TensorStore()
    helper = TestDeepseekV41TinyForward()

    def build(stack, rank):
        device = torch.device('cuda', torch.cuda.current_device())
        cfg = _cache(HOT, role='kv_consumer' if rank else 'kv_producer', path=local_store_config, blocks=16)
        cfg.num_reserved_gpu_blocks = rank  # force different physical addresses on the consumer
        cfg.decoder_swa_bounded_replay = 'compact' if rank else 'off'
        mc = DeepseekV41ModelConfigBuilder.build(hf, cache_config=cfg)
        cfg.states_shapes = mc.states_shapes
        model, ctx_mgr = helper._init_deterministic_tiny_model(
            hf, device, enable_return_routed_experts=False, weight_std=0.01, expert_scale_exp=118)
        stack.callback(_close_model_engram_tables, model)
        _load_model_engram_tables(model, ckpt, tmp_path / f'shm_{rank}', device)
        worker, engine, state = _worker(stack, cfg, mc, model, store, rank)
        assert len(worker._registered_regions) == 4 and not worker._registered_state_regions

        def run(paging, seq):
            inputs = _inputs(paging, seq)
            ctx, kwargs = _make_batch_step(
                inputs.input_ids[0].tolist(), inputs.seq_length.tolist(),
                (inputs.seq_length + inputs.history_lengths).tolist(), inputs.state_offsets.tolist(),
                inputs.block_offsets.tolist(), state.named_state_caches, engine.block_caches, device,
                is_decoding=False, num_gpu_blocks=cfg.num_gpu_blocks, model_config=mc)
            ctx.cache_config = cfg
            gpu = inputs.to_device(device)
            for key in ('engram_prefix_ids', 'engram_prefix_len', 'engram_prefix_image_mask',
                        'swa_write_floor', 'swa_kv_floor', 'swa_decoder_start', 'swa_skip_lengths',
                        'swa_force_exact', 'swa_attach_pos'):
                setattr(ctx, key, getattr(gpu, key))
            ctx.swa_replica_buf = state.hot_swa.replica_buf
            with ctx_mgr.context(ctx):
                hidden = model(**kwargs)
                return model.get_logits(hidden[:, -1:]).cpu().clone()

        return cfg, model, worker, engine, state, run

    with ExitStack() as stack:
        with torch.cuda.device(0):
            cfg, _, producer, engine, state0, run = build(stack, 0)
            with _paging(cfg) as (paging, _):
                seq = paging.add_session(0).add_sequence(tokens[:256])
                assert paging.schedule(is_prefill=True).running == [seq]
                run(paging, seq)
                first = paging.build_connector_meta([seq], connector_token_lens=(256,))
                save, = first.save_requests
                assert save.state is None
                producer.start_save_kv(first)
                producer.kv_send_thread.request_queue.join()
                completed = producer.get_finished()
                assert not completed.failed_save_ids and completed.completed_save_ids == {save.save_id}
                paging.update_connector_output(completed)
                assert len(store.puts) == 4 and all('@group:0@' in key for key in store.puts)
                original = {name: t.view(torch.uint8)[:, list(save.block_ids)].cpu().clone()
                            for name, t in engine.connector_kv_caches.items()}
                # Local Encoder Bounded Replay baseline on rank 0 (same decoder='compact',
                # no Hot SWA) must match cross-rank Mooncake replay bit-for-bit.
                paging.block_trie.allocate(seq)
                paging.end_session(0)
                cfg.decoder_swa_bounded_replay = 'compact'
                cfg.encoder_swa_bounded_replay = 'compact'
                state0.named_state_caches[V41_WINDOW_KV_CACHE_NAME].view(torch.uint8).fill_(0x7F)
                local_seq = paging.add_session(1).add_sequence(tokens)
                assert paging.schedule(is_prefill=True).running == [local_seq]
                assert local_seq.num_history_ids == 128 and local_seq.prefix_cache.swa_write_floor == 256
                local_replay_ref = run(paging, local_seq)
                assert torch.isfinite(local_replay_ref).all()

        with torch.cuda.device(1 if torch.cuda.device_count() > 1 else 0):
            cfg, model, consumer, engine, state, run = build(stack, 1)
            assert consumer.key_metadata.layout_fingerprint == producer.key_metadata.layout_fingerprint
            seeded = []
            seed = model.engram_hasher.seed_history_from_prefix

            def capture(history, slots, ids, lengths, mask=None):
                seeded.append((ids.tolist(), lengths.tolist()))
                seed(history, slots, ids, lengths, mask)
                assert torch.equal(history.index_select(0, slots.long()).long(),
                                   model.engram_hasher.token_map[ids.long()])

            monkeypatch.setattr(model.engram_hasher, 'seed_history_from_prefix', capture)
            results = []
            for encoder in ('mask', 'compact'):
                cfg.encoder_swa_bounded_replay = encoder
                ring = state.named_state_caches[V41_WINDOW_KV_CACHE_NAME]
                ring.view(torch.uint8).fill_(0x7F)
                for tensor in engine.connector_kv_caches.values():
                    tensor.view(torch.uint8).fill_(0x7F)
                with _paging(cfg) as (paging, scheduler):
                    scheduler.client.lookup = lambda req, length, hashes, non_block, **kw: consumer.lookup(
                        length, hashes, **kw)
                    seq = paging.add_session(2).add_sequence(tokens)
                    assert not paging.hot_swa.index.entries and not paging.block_trie.leaves
                    packet = _issue(paging, seq)
                    load, = packet.load_requests
                    assert len(load.block_ids) == 4 and load.block_ids != save.block_ids
                    consumer.start_load_kv(packet)
                    consumer.kv_recv_thread.request_queue.join()
                    done = consumer.get_finished()
                    assert done.finished_receiving == {seq.seq_id} and not done.failed_receiving
                    paging.update_connector_output(done)
                    assert seq.num_history_ids == 128 and seq.cached_tokens == 256
                    assert paging.schedule(is_prefill=True).running == [seq]
                    assert seq.prefix_cache.swa_write_floor == 256
                    assert (ring.view(torch.uint8) == 0x7F).all()

                    def snapshot():
                        return {name: tensor.view(torch.uint8)[:, list(load.block_ids)].cpu().clone()
                                for name, tensor in engine.connector_kv_caches.items()}

                    before = snapshot()
                    assert all(torch.equal(before[k], original[k]) for k in OWNERS)
                    logits = run(paging, seq)
                    after = snapshot()
                    for name in OWNERS:
                        assert torch.equal(before[name], after[name]), name
                    assert torch.isfinite(logits).all()
                    # Cross-rank Mooncake replay on GPU 1 must be bitwise identical to
                    # local Encoder Bounded Replay on GPU 0.
                    assert torch.equal(logits, local_replay_ref)
                    results.append(logits)
            assert torch.equal(*results)
            assert seeded == [([[125, 126, 127]], [3])] * 2
            assert len(store.gets) == 8
            assert all('@group:0@' in key for key in store.lookups + store.gets + store.puts)
