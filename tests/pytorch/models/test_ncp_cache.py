# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_ncp import make_config, make_model

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.cache_engine.schema import build_state_cache_tensor_specs
from lmdeploy.pytorch.engine.cache_engine.state import _allocate_state_caches
from lmdeploy.pytorch.engine.cache_engine.view import NamedCacheView
from lmdeploy.pytorch.engine.executor.base import ExecutorBase
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
from lmdeploy.pytorch.engine.model_agent.agent import _reset_request_state, model_forward
from lmdeploy.pytorch.messages import SequenceMeta
from lmdeploy.pytorch.model_inputs import ModelInputs, SequenceInfo
from lmdeploy.pytorch.models.ncp.metadata import NCPMetadata
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.model_inputs import (
    ARModelInputsStrategy,
    get_model_inputs_next_decoding,
    index_select_model_inputs,
    merge_model_inputs,
)
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy


def make_inputs(histories, counts, slots, prompts=None, device='cpu'):
    prompts = prompts or [h + q for h, q in zip(histories, counts)]
    return ModelInputs(
        input_ids=torch.arange(sum(counts), device=device)[None],
        seq_length=torch.tensor(counts, device=device), history_lengths=torch.tensor(histories, device=device),
        block_offsets=torch.arange(len(counts) * 2, device=device).view(len(counts), 2),
        is_decoding=all(q == 1 for q in counts), num_ignored_history=torch.zeros(len(counts), device=device),
        max_q_seqlen=max(counts, default=0), max_kv_seqlen=max((h + q for h, q in zip(histories, counts)), default=0),
        sum_kv_seqlen=sum(histories) + sum(counts), state_offsets=torch.tensor(slots, device=device),
        model_metas=[{'slot': slot} for slot in slots],
        sequence_info=SequenceInfo(tuple(histories), tuple(counts), tuple(prompts), tuple(slots)))


def test_two_clocks_seven_text_rows_two_concepts():
    inputs = make_inputs([2, 3, 64], [3, 1, 3], [5, 2, 8], [4098, 4099, 4096])
    meta = NCPMetadata.build(inputs.sequence_info)
    assert meta.text.query_offsets == (0, 3, 4, 7)
    assert meta.carry_lengths == (2, 3, 0)
    assert meta.next_carry_lengths == (1, 0, 3)
    assert meta.concept.request_indices == (0, 1)
    assert meta.concept.query_lengths == (1, 1)
    assert meta.concept.state_ids == (5, 2)
    assert meta.concept_text_indices == (1, 3)
    assert meta.text.to_device('cpu')['position_ids'].tolist() == [2, 3, 4, 3, 64, 65, 66]
    assert meta.concept.to_device('cpu')['position_ids'].tolist() == [0, 0]
    assert meta.phase_cutoffs == (4096, 4096, 4096)


@pytest.mark.parametrize('history', [0, 1, 2, 3, 63, 64, 65, 66, 127, 128, 129, 4098, 4099])
def test_clock_boundaries(history):
    meta = NCPMetadata.build(make_inputs([history], [1], [1]).sequence_info)
    assert meta.text.num_tokens == 1
    assert meta.concept.num_tokens == ((history + 1) // 4 - history // 4)
    assert meta.next_carry_lengths == ((history + 1) % 4,)
    if meta.concept.num_tokens:
        assert meta.concept.history_lengths == (history // 4,)
        assert meta.concept.num_tokens == 1
    else:
        tensors = meta.concept.to_device('cpu')
        assert tensors['position_ids'].shape == (0,)
        assert tensors['cu_seqlens'].tolist() == [0]


def test_prefill_decode_merge_equal_size_reorder_and_empty():
    first = make_inputs([0, 0], [66, 67], [1, 3], [66, 67])
    decode = get_model_inputs_next_decoding(first, torch.tensor([8, 9]), 1, first.model_metas)
    assert decode.sequence_info.history_lengths == (66, 67)
    after = decode.step(torch.tensor([10, 11]))
    assert after.sequence_info.history_lengths == (67, 68)
    other = get_model_inputs_next_decoding(make_inputs([0], [65], [2]), torch.tensor([12]), 1, [{'slot': 2}])
    merged = merge_model_inputs(after, other)
    unchanged = index_select_model_inputs(merged, torch.arange(3), np.arange(3))
    assert unchanged.input_ids.data_ptr() == merged.input_ids.data_ptr()
    assert unchanged.state_offsets.data_ptr() == merged.state_offsets.data_ptr()
    assert unchanged.sequence_info is merged.sequence_info
    indices = torch.tensor([2, 0, 1])
    reordered = index_select_model_inputs(merged, indices, np.array([2, 0, 1]))
    assert reordered.sequence_info.state_ids == (2, 1, 3)
    assert reordered.state_offsets.tolist() == [2, 1, 3]
    assert reordered.history_lengths.tolist() == [65, 67, 68]
    assert reordered.block_offsets.tolist() == merged.block_offsets[indices].tolist()
    assert reordered.input_ids.tolist() == [[12, 10, 11]]
    assert [m['slot'] for m in reordered.model_metas] == [2, 1, 3]
    assert reordered.to_device('cpu').sequence_info == reordered.sequence_info
    selected = index_select_model_inputs(reordered, torch.tensor([1]), np.array([1]))
    assert NCPMetadata.build(selected.sequence_info).concept.state_ids == (1,)
    empty = index_select_model_inputs(selected, torch.empty(0, dtype=torch.long), np.array([], dtype=np.int64),
                                      max_q_seqlen=0, max_kv_seqlen=0, sum_kv_seqlen=0)
    assert empty.sequence_info.state_ids == () and empty.sum_kv_seqlen == 0
    assert NCPMetadata.build(empty.sequence_info).text.num_tokens == 0


def make_scheduler(max_batches=3, blocks=32, logical_block=64, kernel_block=64):
    config = AutoModelConfigBuilder.build(make_config())
    config.dtype = torch.bfloat16
    cache = CacheConfig(max_batches, logical_block, 0, blocks, kernel_block_size=kernel_block,
                        num_state_caches=max_batches + 2, states_shapes=config.states_shapes)
    scheduler = Scheduler(SchedulerConfig(max_batches, max_session_len=8192, max_request_output_len=1024), cache,
                          SequenceMeta(logical_block, strategy=ARSequenceStrategy()))
    return config, cache, scheduler


def make_maker(scheduler, cache):
    config = InputsMakerConfig(cache.max_batches, 64, cache.role, cache.block_size, cache.kernel_block_size,
                               -1, False, 0, is_ssm=True, requires_sequence_info=True)
    adapters = SimpleNamespace(num_adapters=lambda: 0)
    return InputsMakerAsync(SimpleNamespace(device_type='cuda'), scheduler, None, adapters, None, None, None, config)


def test_real_inputs_maker_chunk_recompute_and_logical_page_mapping():
    _, cache, scheduler = make_scheduler(logical_block=128, kernel_block=64)
    seq = scheduler.add_session(1).add_sequence(torch.arange(129))
    scheduler.schedule(is_prefill=True)
    maker = make_maker(scheduler, cache)
    first = maker.create_model_inputs_long_context(seq, 63)
    assert first.sequence_info.history_lengths == (0,)
    assert first.sequence_info.prompt_lengths == (129,)
    seq.set_step(63)
    middle = maker.create_model_inputs_long_context(seq, 64)
    meta = NCPMetadata.build(middle.sequence_info)
    assert meta.carry_lengths == (3,) and meta.concept.history_lengths == (15,)
    assert meta.concept.query_lengths == (16,)
    seq.set_step(127)
    last = maker.create_model_inputs([seq], is_prefill=True)
    assert last.sequence_info.query_lengths == (2,)
    assert last.sequence_info.prompt_lengths == (129,)
    assert last.block_offsets[0, 1] == last.block_offsets[0, 0] + 1
    slot = seq.logical_state
    seq.set_step(0)
    replay = maker.create_model_inputs_long_context(seq, 64)
    assert replay.sequence_info.state_ids == (slot,)
    assert replay.sequence_info.history_lengths == (0,) and replay.sequence_info.prompt_lengths == (129,)
    scheduler.end_session(1)
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert scheduler.block_manager.get_num_free_gpu_blocks() == cache.num_gpu_blocks


def test_dummy_and_invalid_slot_identities():
    config = AutoModelConfigBuilder.build(make_config())
    strategy = ARModelInputsStrategy()
    dummy = strategy.make_dummy(3, False, max_q_seqlen=64, meta=strategy.create_make_dummy_meta(config))
    assert dummy.sequence_info.state_ids == (0, 0, 0)
    assert NCPMetadata.build(dummy.sequence_info, is_dummy=dummy.is_dummy).text.num_tokens == 0
    decode = get_model_inputs_next_decoding(dummy, torch.tensor([0, 0, 0]), 1, None)
    assert decode.is_dummy
    assert NCPMetadata.build(decode.sequence_info, is_dummy=True).concept.num_tokens == 0
    for slots in ([0], [1, 1]):
        with pytest.raises(ValueError, match='distinct, nonzero'):
            NCPMetadata.build(make_inputs([0] * len(slots), [1] * len(slots), slots).sequence_info)


def test_cache_plan_shapes_and_geometry():
    config, cache, _ = make_scheduler()
    model = make_model(device='meta')
    plan = build_block_cache_plan(config, cache, 1, partial(collect_block_cache_requests, model))
    assert plan.model_cache_indices == ()
    by_name = {spec.name: spec for spec in plan.tensor_specs}
    assert set(by_name) == {'ncp_text_key', 'ncp_text_value', 'ncp_concept_key', 'ncp_concept_value'}
    assert by_name['ncp_text_key'].num_rows == 2
    assert by_name['ncp_concept_key'].num_rows == 1
    assert by_name['ncp_text_key'].desc.shape == [64, 2, 68]
    assert by_name['ncp_concept_key'].desc.shape == [16, 2, 68]
    allocation = plan.allocate(3, 'cpu')
    assert allocation.nbytes == plan.logical_block_nbytes * 3
    view = NamedCacheView(plan.tensor_specs, allocation.tensor_views)
    k, v = model.model.predictor.layers[3].attention.get_kv_caches(view)
    assert k.shape == (3, 16, 2, 68)
    assert v.shape == (3, 16, 2, 8)
    assert k.is_contiguous() and v.is_contiguous()
    config.update_cache_config_func(cache)
    with pytest.raises(ValueError, match='text kernel pages'):
        config.update_cache_config_func(replace(cache, block_size=32, kernel_block_size=32))
    with pytest.raises(ValueError, match='transfer'):
        config.update_cache_config_func(replace(cache, kv_transfer_config=object()))


def cpu_state_engine(config, cache):
    state = object.__new__(StateCacheEngine)
    state.compact_plan = None
    state.cache_config = cache
    specs = build_state_cache_tensor_specs(config.states_shapes, config.state_cache_specs)
    state.allocation = _allocate_state_caches(specs, cache.num_state_caches, 'cpu')
    state._cache_tensors = list(state.allocation.tensor_views)
    state._slot_tensors = tuple((pool.tensor, pool.entry_axis) for pool in state.allocation.pools)
    return state


def test_reset_only_requested_slots_and_preserve_zero_and_inactive_predictor():
    config, cache, _ = make_scheduler()
    state = cpu_state_engine(config, cache)
    for pool in state.allocation.pools:
        pool.tensor.fill_(7)
    inputs = make_inputs([0, 67, 0], [3, 1, 0], [1, 2, 3])
    _reset_request_state(inputs, config, state)
    for pool in state.allocation.pools:
        assert not pool.tensor[1].any()
        assert torch.all(pool.tensor[[0, 2, 3]] == 7)
    _reset_request_state(inputs.clone(is_dummy=True), config, state)
    with pytest.raises(ValueError, match='reserved zero'):
        state.reset_slots([0])
    with pytest.raises(ValueError, match='out of range'):
        state.reset_slots([cache.num_state_caches])
    state.reset_slots([3, 4, 3])
    assert not state.allocation.pools[0].tensor[3:].any()


def test_budget_uses_padded_owning_storage_and_preserves_explicit_blocks():
    config, cache, _ = make_scheduler()
    cache.num_state_caches = None
    executor = object.__new__(ExecutorBase)
    executor.cache_config, executor.model_config = cache, config
    slot = StateCacheEngine.get_state_slot_nbytes(config.states_shapes, config.state_cache_specs)
    assert executor._get_state_cache_mem() == slot * (cache.max_batches + 2)
    assert cache.num_state_caches == cache.max_batches + 2
    assert slot >= sum(torch.tensor(shape).prod().item() * dtype.itemsize for shape, dtype in config.states_shapes)
    config.prefix_caching_unsupported_reason = 'complete NCP state'
    cache.enable_prefix_caching = True
    with pytest.raises(ValueError, match='complete NCP state'):
        executor._maybe_disable_unsupported_prefix_caching()
    cache.enable_prefix_caching = False
    before = cache.num_gpu_blocks
    executor._update_num_gpu_blocks([0], [], None)
    assert cache.num_gpu_blocks == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA cache ownership test')
def test_cuda_real_model_forward_resets_reused_slots():
    config, cache, scheduler = make_scheduler()
    model = make_model(device='meta')
    plan = build_block_cache_plan(config, cache, 1, partial(collect_block_cache_requests, model))
    block_engine = CacheEngine(cache, block_cache_plan=plan)
    state_engine = StateCacheEngine(cache, config)
    maker = make_maker(scheduler, cache)

    # Exercise the production model_forward/reset/prepare chain. Computation is
    # replaced by a marker consumer because GDN/MLA arithmetic belongs to later work.
    class CacheConsumer(type(model)):
        def forward(self, ncp_metadata, state_caches, block_caches, **kwargs):
            for slot in ncp_metadata.text.state_ids:
                assert torch.count_nonzero(state_caches['latest_concept'][slot]) == 0
                state_caches['latest_concept'][slot].fill_(slot)
            return torch.zeros(ncp_metadata.text.num_tokens, 16, device='cuda')

    consumer = CacheConsumer(model.config, model.ctx_mgr, dtype=torch.bfloat16, device='meta')
    seen = []
    for session_id in range(3):
        seq = scheduler.add_session(session_id).add_sequence(torch.arange(67))
        scheduler.schedule(is_prefill=True)
        slot = seq.logical_state
        inputs = maker.create_model_inputs([seq], is_prefill=True).to_device('cuda')
        result = model_forward(consumer, inputs, config, block_engine, state_engine)
        assert result['hidden_states'].shape == (67, 16)
        torch.cuda.synchronize()
        seen.append(slot)
        assert torch.all(state_engine.named_state_caches['latest_concept'][slot] == slot)
        scheduler.stop_session(session_id)
        scheduler.end_session(session_id)
        assert scheduler.state_manager.get_num_runtime_states() == 0
        assert scheduler.block_manager.get_num_free_gpu_blocks() == cache.num_gpu_blocks
    assert seen == [seen[0]] * 3
    assert not state_engine.allocation.pools[0].tensor[0].any()


def test_eviction_recompute_and_cancel_release_framework_ownership():
    config, cache, scheduler = make_scheduler(max_batches=1, blocks=1)
    maker = make_maker(scheduler, cache)
    original = scheduler.add_session(1).add_sequence(torch.arange(63))
    assert scheduler.schedule(is_prefill=True).running == [original]
    slot = original.logical_state
    original.set_step(62)
    scheduler.stop_session(1)
    replacement = scheduler.add_session(2).add_sequence(torch.arange(64))
    assert scheduler.schedule(is_prefill=True).running == [replacement]
    assert original.logical_state == -1 and original.num_blocks == 0
    assert original.num_history_ids == 0 and original.input_end_pos == 63
    scheduler.end_session(2)
    original.state.activate()
    assert scheduler.schedule(is_prefill=True).running == [original]
    replay = maker.create_model_inputs([original], is_prefill=True)
    assert replay.sequence_info.history_lengths == (0,)
    assert replay.sequence_info.prompt_lengths == (63,)
    assert original.logical_state == slot
    state = cpu_state_engine(config, cache)
    state.allocation.pools[0].tensor.fill_(9)
    _reset_request_state(replay, config, state)
    assert not state.allocation.pools[0].tensor[slot].any()
    scheduler.end_session(1)
    pending = scheduler.add_session(3).add_sequence(torch.arange(5))
    scheduler.stop_session(3)
    scheduler.end_session(3)
    assert pending.logical_state == -1
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 1


def test_capacity_denial_does_not_allocate_partial_request_state():
    _, cache, scheduler = make_scheduler(max_batches=2, blocks=1)
    running = scheduler.add_session(1).add_sequence(torch.arange(64))
    assert scheduler.schedule(is_prefill=True).running == [running]
    running.state.activate()
    waiting = scheduler.add_session(2).add_sequence(torch.arange(64))
    assert scheduler.schedule(is_prefill=True).running == []
    assert waiting.logical_state == -1 and waiting.num_blocks == 0
    assert scheduler.state_manager.get_num_runtime_states() == 1
    scheduler.end_session(1)
    assert scheduler.schedule(is_prefill=True).running == [waiting]
    scheduler.end_session(2)
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert scheduler.block_manager.get_num_free_gpu_blocks() == cache.num_gpu_blocks


def test_recurrent_state_axes_with_unequal_key_and_value_dimensions():
    from lmdeploy.pytorch import envs as _envs

    config = AutoModelConfigBuilder.build(make_config(linear_key_head_dim=3, linear_value_head_dim=5))
    specs = {spec.name: spec for spec in config.state_cache_specs}
    assert specs['gdn_recurrent'].shape == (4, 5, 3)
    assert specs['gdn_conv'].shape == (32, 3)
    expected_dtype = torch.float32 if _envs.ncp_fp32_gdn_state else torch.bfloat16
    assert specs['gdn_recurrent'].dtype == expected_dtype
    assert specs['gdn_recurrent'].layer_ids == specs['gdn_conv'].layer_ids
    assert {name for name in specs if name.startswith('gdn_')} == {'gdn_conv', 'gdn_recurrent'}


@pytest.mark.parametrize('override, ncp, qwen', [(None, True, False), ('0', False, False), ('1', True, True)])
def test_recurrent_state_defaults(monkeypatch, override, ncp, qwen):
    from runpy import run_path

    from lmdeploy.pytorch import envs

    key = 'LMDEPLOY_FP32_MAMBA_SSM_DTYPE'
    if override is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, override)
    # Evaluate the import-time defaults without changing a running engine's settings.
    settings = run_path(envs.__file__)
    assert settings['ncp_fp32_gdn_state'] is ncp
    assert settings['fp32_mamba_ssm_dtype'] is qwen


def test_recurrent_state_dtype_follows_fp32_mamba_ssm_env(monkeypatch):
    from lmdeploy.pytorch import envs as _envs

    hf_config = make_config(linear_key_head_dim=16, linear_value_head_dim=32)
    monkeypatch.setattr(_envs, 'ncp_fp32_gdn_state', False)
    bf16_cfg = AutoModelConfigBuilder.build(hf_config)
    bf16_specs = {spec.name: spec for spec in bf16_cfg.state_cache_specs}
    bf16_bytes = StateCacheEngine.get_state_slot_nbytes(bf16_cfg.states_shapes, bf16_cfg.state_cache_specs)

    monkeypatch.setattr(_envs, 'ncp_fp32_gdn_state', True)
    fp32_cfg = AutoModelConfigBuilder.build(hf_config)
    fp32_specs = {spec.name: spec for spec in fp32_cfg.state_cache_specs}
    fp32_bytes = StateCacheEngine.get_state_slot_nbytes(fp32_cfg.states_shapes, fp32_cfg.state_cache_specs)

    assert bf16_specs['gdn_recurrent'].dtype == torch.bfloat16
    assert fp32_specs['gdn_recurrent'].dtype == torch.float32
    assert fp32_specs['gdn_conv'].dtype == torch.bfloat16
    assert all(spec.dtype == torch.bfloat16 for name, spec in fp32_specs.items() if name != 'gdn_recurrent')
    assert [dtype for _, dtype in fp32_cfg.states_shapes] == [spec.dtype for spec in fp32_cfg.state_cache_specs]
    recurrent_elems = len(fp32_specs['gdn_recurrent'].layer_ids) * 4 * 32 * 16
    assert fp32_bytes - bf16_bytes == recurrent_elems * 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA cache ownership test')
def test_cuda_inactive_predictor_reorder_dummy_and_error_cleanup():
    config, cache, scheduler = make_scheduler()
    model = make_model(device='meta')
    plan = build_block_cache_plan(config, cache, 1, partial(collect_block_cache_requests, model))
    blocks = CacheEngine(cache, block_cache_plan=plan)
    state = StateCacheEngine(cache, config)
    maker = make_maker(scheduler, cache)

    class ConceptConsumer(type(model)):
        fail = False

        def forward(self, ncp_metadata, state_caches, **kwargs):
            if self.fail:
                raise RuntimeError('injected forward failure')
            layer = self.model.predictor.layers[0].attention
            boundary = layer.get_state_caches(state_caches)['gdn_recurrent']
            for slot, count in zip(ncp_metadata.concept.state_ids, ncp_metadata.concept.query_lengths):
                state_caches['latest_concept'][slot].add_(count)
                boundary[slot].add_(count)
            return torch.zeros(ncp_metadata.text.num_tokens, 16, device='cuda')

    consumer = ConceptConsumer(model.config, model.ctx_mgr, dtype=torch.bfloat16, device='meta')
    seqs = [scheduler.add_session(i).add_sequence(torch.arange(length)) for i, length in enumerate([6, 7, 8])]
    assert scheduler.schedule(is_prefill=True).running == seqs
    inputs = maker.create_model_inputs(seqs, is_prefill=True).to_device('cuda')
    model_forward(consumer, inputs, config, blocks, state)
    slots = [seq.logical_state for seq in seqs]
    boundary = consumer.model.predictor.layers[0].attention.get_state_caches(state.named_state_caches)['gdn_recurrent']
    inactive_before = boundary[[slots[0], slots[2]]].clone()
    decode = get_model_inputs_next_decoding(inputs, torch.tensor([1, 2, 3], device='cuda'), 1, None)
    decode = index_select_model_inputs(decode, torch.tensor([2, 0, 1], device='cuda'), np.array([2, 0, 1]))
    model_forward(consumer, decode, config, blocks, state)
    assert torch.equal(boundary[[slots[0], slots[2]]], inactive_before)
    assert torch.all(boundary[slots[1]] == 2)
    assert state.named_state_caches['latest_concept'][slots, 0].tolist() == [1, 2, 2]
    before = state.allocation.pools[0].tensor.clone()
    model_forward(consumer, decode.clone(is_dummy=True), config, blocks, state)
    assert torch.equal(state.allocation.pools[0].tensor, before)
    consumer.fail = True
    try:
        with pytest.raises(RuntimeError, match='injected forward failure'):
            model_forward(consumer, decode, config, blocks, state)
    finally:
        # The engine/session owner performs cleanup after a failed forward;
        # this checks its existing paging release path, not API-server handling.
        for i in range(3):
            scheduler.end_session(i)
    torch.cuda.synchronize()
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert scheduler.block_manager.get_num_free_gpu_blocks() == cache.num_gpu_blocks
    assert not state.allocation.pools[0].tensor[0].any()
