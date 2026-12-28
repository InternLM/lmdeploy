# Copyright (c) OpenMMLab. All rights reserved.
"""Gate-2 v3 regressions for online commits, external tables and worker
histories."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from lmdeploy.pytorch.engine.request import RequestType
from tests.pytorch.engine.test_engine_sleep import _build_sleeping_test_engine

from lmdeploy.pytorch.engine.model_agent import agent as agent_module
from tests.pytorch.spec_decode import test_v41_dspark_gate2 as gate
from tests.pytorch.spec_decode import test_v41_dspark_staging_and_overlap as staging
from tests.pytorch.spec_decode.test_v41_dspark_rl_exactness_and_update import _distributed, _model_inputs, _params

worker = gate.worker
fp8_draft = gate.fp8_draft
maker = staging.maker


def _live_engine(worker):
    engine, _ = _build_sleeping_test_engine(asyncio.get_running_loop())
    engine.scheduler.has_unfinished = lambda: False
    engine.scheduler.num_running = lambda: 0
    engine.scheduler.reset_cache_after_worker_drain = Mock(side_effect=lambda: engine.events.append('invalidate'))
    engine.executor.get_weight_update_state = worker.get_weight_update_state
    return engine


@pytest.mark.parametrize('failure', ['pre_write', 'cleanup', 'rpc', 'distributed_cleanup', 'dirty', 'query'])
def test_rpc_failure_after_commit_invalidates_before_resume(worker, monkeypatch, failure):
    _params(worker, [('actor.weight', torch.tensor([2.]))])
    assert worker.get_weight_update_state() == (False, 1, None)

    async def check():
        engine = _live_engine(worker)
        if failure in ('cleanup', 'distributed_cleanup'):
            monkeypatch.setattr(torch.cuda, 'empty_cache', Mock(side_effect=RuntimeError('cleanup failed')))
        if failure == 'query':
            engine.executor.get_weight_update_state = Mock(side_effect=[(False, 1, None), RuntimeError('lost worker')])

        def update(_):
            if failure not in ('pre_write', 'query'):
                _params(worker, [('actor.weight', torch.tensor([7.]))], finished=failure != 'dirty')
            raise RuntimeError('rpc failed')

        if failure == 'distributed_cleanup':
            engine.executor.update_weights_from_distributed = lambda _: _distributed(
                worker, [('actor.weight', torch.tensor([7.]))], monkeypatch)
            ok, msg = await engine.update_weights_from_distributed(SimpleNamespace(finished=True))
            assert not ok and 'cleanup failed' in msg
        else:
            engine.executor.update_params = update
            with pytest.raises(RuntimeError, match='cleanup failed' if failure == 'cleanup' else 'rpc failed'):
                await engine.async_update_params(SimpleNamespace(finished=True))
        committed = failure in ('cleanup', 'rpc', 'distributed_cleanup')
        blocked = failure in ('dirty', 'query')
        assert worker.get_weight_update_state() == (failure == 'dirty', 1 + committed,
                                                     ('update_params', None) if failure == 'dirty' else None)
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE) == blocked
        assert engine.events == (['drain'] + (['invalidate', 'reset_engine_loop'] if committed else [])
                                 + ([] if blocked else ['resume']))

    asyncio.run(check())


@pytest.mark.parametrize('executor', ['uni', 'mp', 'ray', 'worker'])
def test_epoch_aggregation(executor):
    from lmdeploy.pytorch.engine.executor.base_worker import WorkerWrapperBase
    from lmdeploy.pytorch.engine.executor.mp_executor import MPExecutor
    from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor
    if executor in ('mp', 'ray'):
        cls = MPExecutor
        if executor == 'ray':
            pytest.importorskip('ray')
            from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor
            cls = RayExecutor
        state = (True, 7, ('distributed', 'A'))
        rpc = Mock(return_value=[(True, 4, None), (False, 7, None), (False, 6, state[2])])
        if executor == 'mp':
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1) as pool:
                obj = SimpleNamespace(_control_votes=rpc, _version_checks=pool)
                assert cls.get_weight_update_state(obj) == state
            rpc.assert_called_once_with('get_weight_update_state', ())
        else:
            assert cls.get_weight_update_state(SimpleNamespace(collective_rpc=rpc)) == state
            rpc.assert_called_once_with('get_weight_update_state')
    else:
        cls = UniExecutor if executor == 'uni' else WorkerWrapperBase
        ag = SimpleNamespace(get_weight_update_state=lambda: (False, 3, None))
        assert cls.get_weight_update_state(SimpleNamespace(model_agent=ag)) == (False, 3, None)


@pytest.mark.parametrize('fmt', [None, 'flattened_bucket'])
def test_store_policy_rejection_drains_before_rejecting_at_engine(worker, monkeypatch, fmt):
    async def check():
        engine = _live_engine(worker)
        engine.scheduler.has_kv_connector = lambda: True
        engine.executor.update_weights_from_distributed = worker.update_weights_from_distributed
        req = gate._wire_request(['actor.weight'])
        req.load_format = fmt
        events = []
        monkeypatch.setattr(torch.distributed, 'broadcast',
                            lambda *a, **kw: events.append('broadcast') or SimpleNamespace(
                                wait=lambda: events.append('wait')))
        ok, msg = await engine.update_weights_from_distributed(req)
        assert not ok and 'rl_weight_versioning' in msg
        assert events == (['broadcast'] if fmt else ['broadcast', 'wait'])
        assert worker.get_weight_update_state() == (False, 0, None)
        assert not worker.patched_model.model.aborted and engine.events == []

    asyncio.run(check())


def test_distributed_policy_failure_on_peer_is_voted_before_load(worker, monkeypatch):
    worker.dist_config.world_size = 2
    worker.dist_ctx.cpu_group = object()
    worker._has_distributed_error_vote = lambda: True
    events = []

    def vote(votes, local, group):
        events.append('vote')
        if events.count('vote') == 3:
            votes[1] = (local[0], 'peer refused policy')

    monkeypatch.setattr(torch.distributed, 'all_gather_object', vote)
    monkeypatch.setattr(torch.distributed, 'broadcast', lambda *a, **kw: SimpleNamespace(
        wait=lambda: events.append('receive')))
    ok, msg = worker.update_weights_from_distributed(gate._wire_request(['actor.weight']))
    assert not ok and 'rank 1: peer refused policy' in msg
    assert events == ['vote', 'receive', 'vote', 'vote']
    assert worker.get_weight_update_state() == (False, 0, None) and not worker.patched_model.model.aborted


@pytest.mark.parametrize('recreate', ['destroy_init', 'direct_replacement'])
def test_same_name_group_never_pairs_scale_with_old_weight(worker, fp8_draft, monkeypatch, recreate):
    worker.spec_agent.proposer.model.model = fp8_draft
    req = SimpleNamespace(group_name='test', rank_offset=1, master_address='localhost', master_port=1234,
                          world_size=2, backend='gloo')
    pg = worker._model_update_group.pop('test')
    # Reuse the same Python object on purpose. The generation must still change.
    monkeypatch.setattr(agent_module, 'init_custom_process_group', lambda **kwargs: pg)
    monkeypatch.setattr(torch.distributed, 'destroy_process_group', Mock())
    if recreate == 'destroy_init':
        assert worker.init_weights_update_group(req)[0]
    else:
        worker._model_update_group['test'] = pg
    weight = ('mtp.0.main_proj.weight', torch.ones_like(fp8_draft.main_proj.weight))
    assert _distributed(worker, [weight], monkeypatch, finished=False)[0]
    old_token = worker._active_weight_tx_source[2]
    assert old_token == (int(recreate == 'destroy_init'), id(pg))
    if recreate == 'destroy_init':
        assert worker.destroy_weights_update_group(req)[0]
        assert worker._active_weight_tx_source is worker._pending_weight_group is None
        assert worker.has_dirty_weight_update() and not fp8_draft._online_fp8_weight_keys
        assert 'test' not in worker._model_update_group_gen
        assert worker.init_weights_update_group(req)[0]
        assert worker._model_update_group_gen['test'] > old_token[0]
    else:
        worker._model_update_group['test'] = object()
    scale = ('mtp.0.main_proj.scale', torch.ones_like(fp8_draft.main_proj.weight_scale_inv))
    ok, msg = _distributed(worker, [scale], monkeypatch, finished=True)
    assert not ok and ('Unpaired' if recreate == 'destroy_init' else 'Unfinished weight transaction') in msg
    assert worker.get_weight_update_state() == (True, 0, None)
    assert not fp8_draft._has_completed_initial_load and not fp8_draft._weights_materialized
    assert worker._active_weight_tx_source is None


def test_noncanonical_stage_cannot_replace_native_weight(fp8_draft):
    draft = fp8_draft
    w = torch.ones_like(draft.main_proj.weight)
    draft.load_weights([('mtp.0.main_proj.weight', w)])
    with pytest.raises(ValueError, match=r'Non-canonical DSpark stage index.*mtp\.00\.main_proj\.weight'):
        draft.load_weights([('mtp.00.main_proj.weight', torch.full_like(w, 3., dtype=torch.bfloat16)),
                            ('mtp.0.main_proj.scale', torch.ones_like(draft.main_proj.weight_scale_inv))])
    assert torch.equal(draft.main_proj.weight.float(), w.float())
    assert torch.all(draft.main_proj.weight_scale_inv == 12)
    assert not draft._weights_materialized and not draft._online_projection_keys


def _pass_one(model, cfg):
    """Real shapes for the tiny CPU checkpoint, including stacked and packed
    FFN shards."""
    params = dict(model.named_parameters())
    for name in sorted(model.expected_checkpoint_weight_names(include_external=False)):
        if name.endswith('.attn.wo_a.weight'):
            shape = (cfg.o_groups * cfg.o_lora_rank, cfg.num_attention_heads * cfg.head_dim // cfg.o_groups)
        elif name.endswith('.attn.wq_a.weight'):
            shape = (cfg.q_lora_rank, cfg.hidden_size)
        elif name.endswith('.attn.wkv.weight'):
            shape = (cfg.head_dim, cfg.hidden_size)
        elif '.shared_experts.' in name or '.ffn.experts.' in name:
            shape = (cfg.moe_intermediate_size, cfg.hidden_size)
            if '.w2.' in name:
                shape = shape[::-1]
            if '.ffn.experts.' in name:
                if name.endswith('.weight'):
                    yield name, torch.full((shape[0], shape[1] // 2), 0x11, dtype=torch.int8)
                else:
                    yield name, torch.full((shape[0], shape[1] // 32), 122, dtype=torch.uint8)
                continue
        else:
            yield name, torch.ones_like(params[name])
            continue
        yield name, torch.ones(shape, dtype=torch.bfloat16)


@pytest.fixture
def two_tables(tmp_path, monkeypatch):
    from lmdeploy.pytorch.models.patch import build_model_context

    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41.engram import V41Engram
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
    from tests.pytorch.models.test_deepseek_v41_model import (
        _build_ctx_for_config,
        _make_engram_v41_config,
        _write_tiny_engram_ckpt,
    )

    for key, value in (('ENGRAM_PLACEMENT', 'cpu'), ('ENGRAM_CPU_UVA', '0'),
                       ('V41_ENGRAM_FROZEN', '0'), ('ENGRAM_LOAD_ON_EMPTY_INIT', '1')):
        monkeypatch.setenv('LMDEPLOY_' + key, value)
    path = tmp_path / 'checkpoint'
    cfg = _make_engram_v41_config(engram_layer_ids=[1, 2])
    _write_tiny_engram_ckpt(path, cfg)
    ctx = _build_ctx_for_config(cfg, enable_deterministic=True)
    with build_model_context(ctx):
        model = DeepseekV41ForCausalLM(cfg, StepContextManager(ctx), dtype=torch.bfloat16, device='cpu')
    model.set_external_weights_context({'model_path': str(path)})
    model.engram_hasher = SimpleNamespace()
    load = V41Engram.load_embed_from_source
    reads = []

    def disk_read(layer, **kwargs):
        reads.append(layer.layer_id)
        return load(layer, shm_dir=str(tmp_path / 'tables'), **kwargs)

    monkeypatch.setattr(V41Engram, 'load_embed_from_source', disk_read)
    try:
        yield model, path, reads, list(_pass_one(model, cfg))
    finally:
        model.on_release()


def _online_pair(model, lid, value):
    table = model.layers[lid].engram
    w, s = table.embed_tensor_names(lid)
    rows, dim = table.store.num_embeddings, table.store.head_dim
    return [(w, torch.full((rows, dim), value, dtype=torch.uint8)),
            (s, torch.full((rows, dim // table.store.block_size), value + 1, dtype=torch.uint8))]


def test_autoload_cannot_repair_aborted_table_or_overwrite_retry(two_tables):
    model, path, reads, pass_one = two_tables
    model.load_external_weights(str(path), device='cpu')
    assert reads == [1, 2]
    model.begin_weight_update()
    model.load_weights(_online_pair(model, 1, 1) + _online_pair(model, 2, 2))
    model.abort_weight_update()
    assert model._online_engram_invalidated_layers == {1, 2}
    assert not any(model.layers[i].engram.store.is_loaded for i in (1, 2))

    model.begin_weight_update()
    model.load_weights(pass_one)
    model.load_weights(_online_pair(model, 1, 31))
    with pytest.raises(RuntimeError, match=r'not loaded for layer\(s\) \[2\]'):
        model.process_weights_after_loading()
    assert reads == [1, 2]
    assert torch.all(model.layers[1].engram.store.weight == 31)
    assert model._online_engram_invalidated_layers == {1, 2}
    assert not model._weights_materialized

    model.begin_weight_update()
    model.load_weights(pass_one)
    model.load_weights(_online_pair(model, 1, 45) + _online_pair(model, 2, 65))
    model.process_weights_after_loading()
    assert model._online_engram_invalidated_layers == {1, 2}
    model.commit_weight_update()
    assert model._weights_materialized and not model._online_engram_invalidated_layers
    assert reads == [1, 2]
    for lid, value in [(1, 45), (2, 65)]:
        store = model.layers[lid].engram.store
        assert store.is_loaded and torch.all(store.weight == value) and torch.all(store.scale == value + 1)


def test_autoload_only_reads_missing_untouched_tables(two_tables):
    model, path, reads, pass_one = two_tables
    model.begin_weight_update()
    model.load_weights(pass_one)
    model.load_weights(_online_pair(model, 1, 37))
    model.process_weights_after_loading()
    assert reads == [2]
    assert torch.all(model.layers[1].engram.store.weight == 37)
    model.abort_weight_update()
    assert model._online_engram_invalidated_layers == {1}
    model.load_external_weights(str(path), device='cpu', only_layers={1})
    assert reads == [2, 1] and not model._online_engram_invalidated_layers
    model.validate_external_weights_ready()


@pytest.mark.parametrize('policy', ['penalty', 'ngram'])
def test_bounded_continuous_batch_history(maker, monkeypatch, policy):
    """512 steps, a replacement every four steps, and one-step stale host
    counters."""
    from copy import copy

    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.engine.logits_process import _process_repetition_penalty_, ngram
    from lmdeploy.pytorch.messages import MessageStatus
    from lmdeploy.pytorch.strategies.ar.model_agent import ARExtraInputs, ARStoppingCriteria
    from lmdeploy.pytorch.strategies.ar.step_inputs import ARStepInputs
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import (
        ARSpecExtraInputs,
        ARSpecExtraOutputs,
        ARSpecStoppingCriteria,
    )
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs
    from lmdeploy.pytorch.utils import forbid_cuda_sync

    width = maker.engine_strategy.get_num_decode_tokens()
    spec = width > 1
    window = 7
    monkeypatch.setattr(envs, 'repetition_window_size', window)
    step = ARSpecStepInputs(_num_spec_tokens=width - 1) if spec else ARStepInputs()
    template = maker.running_seqs[0]
    maker.running_seqs = []
    generated = []
    prompt = [12, 13, 14, 15]
    peaks = [0, 0]
    bounds = [0, 0]
    ngram_results = set()

    def join(i):
        seq = copy(template)
        seq.seq_id = i
        seq.sampling_param = gate._policy_row(i, penalty=2. if policy == 'penalty' else 1.,
                                               n=2 if policy == 'ngram' else 0).sampling_param
        seq.num_new_tokens = 0
        seq.num_valid_ids = seq.num_all_ids = len(prompt)
        maker.running_seqs.append(seq)
        generated.append([i % 8])
        inputs = _model_inputs([len(prompt)], decoding=False)
        policy_in = maker.sampling_strategy.make_sampling_inputs([seq]).to_device('cpu')
        policy_in.all_ids = torch.tensor([prompt])
        drafts = torch.zeros(1, width - 1, dtype=torch.long)
        if spec:
            extra = ARSpecExtraInputs(output_draft_token_ids=drafts,
                                      num_rejected_tokens=torch.zeros(1, dtype=torch.long))
            outputs = ARSpecExtraOutputs(drafts)
            stop = ARSpecStoppingCriteria(torch.tensor([100]))
        else:
            extra, outputs, stop = ARExtraInputs(), None, ARStoppingCriteria(torch.tensor([100]))
        with forbid_cuda_sync(guard_all_tensors=True):
            step.merge_prefill(inputs, extra, stop, policy_in.get_delta(), torch.tensor([i % 8]), None, outputs)

    join(0)
    join(1)
    for t in range(512):
        if t and t % 4 == 0:
            maker.running_seqs[0].status = MessageStatus.STOPPED
            delta, survivors, _ = maker.create_model_inputs_delta_valid_only()
            delta = delta.to_device('cpu')
            maker.running_seqs = survivors
            generated.pop(0)
            with forbid_cuda_sync(guard_all_tensors=True):
                step.reindex(delta)
            join(1 + t // 4)
        delta = staging._next(maker)
        assert delta.is_identity
        sizes = [len(row) for row in generated]
        host_bound = max(s.num_new_tokens for s in maker.running_seqs)
        if policy == 'ngram':
            host_bound = min(host_bound, window)
        assert delta.max_generated_len == host_bound + 2 * width
        assert delta.max_all_len == max(s.num_valid_ids for s in maker.running_seqs) + 2 * width
        modulus = 2 if t % 16 < 8 else 8
        tokens = [[(i + j + t) % modulus for j in range(width)] for i in range(2)]
        raw = [width, 1 + t % width]
        stop_pos = [-1, 0 if t % 3 == 0 else -1]
        for i, seq in enumerate(maker.running_seqs):
            seq.num_new_tokens = sizes[i]
            seq.num_valid_ids = seq.num_all_ids = len(prompt) + sizes[i]
            accepted = raw[i] if stop_pos[i] < 0 else stop_pos[i] + 1
            generated[i].extend(tokens[i][:accepted])
        ids = torch.tensor(tokens)
        with forbid_cuda_sync(guard_all_tensors=True):
            step.reindex(delta)
            extra = step.extra_inputs
            if spec:
                extra.num_rejected_tokens = width - torch.tensor(raw)
                extra.output_token_ids = ids
                extra.stop_pos = torch.tensor(stop_pos)
            step.step_decode(step.model_inputs, extra, step.stopping_criteria, step.sampling_delta,
                             ids[:, 0], None, None)
            hist, full = step.sampling_delta.generated_ids, step.sampling_delta.all_ids
            for i, (tensor, bound) in enumerate(((hist, delta.max_generated_len), (full, delta.max_all_len))):
                assert tensor.size(1) <= max(64, 2 * bound)
                peaks[i] = max(peaks[i], tensor.size(1))
                bounds[i] = max(bounds[i], max(64, 2 * bound))
            if policy == 'penalty':
                scores = _process_repetition_penalty_(torch.full((2, 16), 2.), hist, torch.full((2,), 2.))
            else:
                _, found = ngram(hist, None, torch.full((2,), 2), 2, window)
        for i, row in enumerate(generated):
            assert [x for x in full[i].tolist() if x >= 0] == prompt + row
            actual = [x for x in hist[i].tolist() if x >= 0]
            if policy == 'penalty':
                assert actual == row
                assert scores[i].tolist() == [1. if j in row else 2. for j in range(16)]
            else:
                recent = row[-window:]
                assert actual[-window:] == recent
                count = sum(recent[j:j + 2] == recent[-2:] for j in range(len(recent) - 1))
                assert found[i].item() == (count >= 2)
                ngram_results.add(count >= 2)
    if policy == 'ngram':
        assert ngram_results == {False, True}
    print(f'width={width} policy={policy} steps=512 peaks={peaks} limits={bounds}')


@pytest.mark.parametrize('width', [1, 6])
def test_steady_ngram_history_and_long_penalty(width, monkeypatch):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.engine.logits_process import _compact_history
    from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy
    from lmdeploy.pytorch.strategies.ar.step_inputs import step_sampling_delta
    from lmdeploy.pytorch.utils import forbid_cuda_sync

    monkeypatch.setattr(envs, 'repetition_window_size', 17)
    strategy = ARSamplingStrategy(0)
    seq = gate._policy_row(0, range(512), penalty=1., n=3)
    short = strategy.make_sampling_inputs([seq]).to_device('cpu').get_delta()
    assert short.generated_ids.tolist() == [list(range(495, 512))]
    seq.sampling_param.repetition_penalty = 2.
    full = strategy.make_sampling_inputs([seq]).to_device('cpu').get_delta()
    assert full.generated_ids.size(1) == 512
    with forbid_cuda_sync(guard_all_tensors=True):
        for i in range(512):
            tokens = torch.arange(512 + width * i, 512 + width * (i + 1))[None]
            step_sampling_delta(short, tokens, width)
            step_sampling_delta(full, tokens, width)
            assert short.generated_ids.size(1) <= 64
        compact = _compact_history(torch.tensor([[0, -1, 2], [-1, -1, -1]]), 4)
        assert _compact_history(compact, 0).shape == (2, 0)
    assert compact.tolist() == [[-1, -1, 0, 2], [-1, -1, -1, -1]]
    assert full.generated_ids.tolist() == [list(range(512 + width * 512))]
    assert torch.equal(short.generated_ids[:, -17:], full.generated_ids[:, -17:])

def test_history_window_cannot_truncate_mixed_penalty_batch(maker, monkeypatch):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
    from lmdeploy.pytorch.strategies.ar.step_inputs import reindex_sampling_delta
    from lmdeploy.pytorch.utils import forbid_cuda_sync

    monkeypatch.setattr(envs, 'repetition_window_size', 13)
    width = maker.engine_strategy.get_num_decode_tokens()
    long_row, short_row = maker.running_seqs
    long_row.sampling_param.repetition_penalty = 1.5
    short_row.sampling_param.repetition_ngram_size = 3
    long_row.num_new_tokens = 129
    long_row.num_all_ids = long_row.num_valid_ids = 140
    short_row.num_new_tokens = 29
    short_row.num_all_ids = short_row.num_valid_ids = 41
    delta = staging._next(maker)
    assert delta.max_generated_len == 129 + 2 * width
    assert delta.max_all_len == 140 + 2 * width
    ids = torch.full((2, 400), -1, dtype=torch.long)
    live = torch.arange(129 + width)
    ids[0, :2 * live.numel():2] = live
    ids[1, :29] = torch.arange(29)
    state = SamplingInputsDelta(generated_ids=ids)
    with forbid_cuda_sync(guard_all_tensors=True):
        state = reindex_sampling_delta(state, delta)
    assert torch.equal(state.generated_ids[0, -live.numel():], live)
    maker.scheduler.schedule_running.return_value = [False, True]
    delta = staging._next(maker)
    assert not delta.is_identity and delta.max_generated_len == 13 + 2 * width
    assert delta.max_all_len == 41 + 2 * width
    with forbid_cuda_sync(guard_all_tensors=True):
        state = reindex_sampling_delta(state, delta)
    assert torch.equal(state.generated_ids[0, -13:], torch.arange(16, 29))


def test_epoch_advanced_with_dirty_peer_keeps_admission_paused(worker):
    async def check():
        engine = _live_engine(worker)
        engine.executor.get_weight_update_state = Mock(side_effect=[(False, 6, None), (True, 7, None)])
        engine.executor.update_weights_from_ipc = Mock(return_value=(False, 'peer failed'))
        assert not (await engine.update_weights_from_ipc(object()))[0]
        assert engine.events == ['drain', 'invalidate', 'reset_engine_loop']
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    asyncio.run(check())


@pytest.mark.parametrize('bad_dtype', [torch.float8_e5m2, torch.int8])
def test_fp8_rejects_cross_fp8_dtype_mismatch(fp8_draft, bad_dtype):
    """P1-v4-1 + P1-v5-2: cross-FP8 dtype is rejected before writing, keeping
    healthy draft intact."""
    draft = fp8_draft
    orig_weight = draft.main_proj.weight.clone()
    w = torch.ones_like(orig_weight, dtype=bad_dtype)
    s = torch.ones_like(draft.main_proj.weight_scale_inv)
    with pytest.raises(ValueError, match=r'Unsupported DSpark projection weight dtype'):
        draft.load_weights([('mtp.0.main_proj.weight', w), ('mtp.0.main_proj.scale', s)])
    assert torch.equal(draft.main_proj.weight.view(torch.uint8), orig_weight.view(torch.uint8))
    assert torch.all(draft.main_proj.weight_scale_inv == 12)
    assert draft._weights_materialized and draft._has_completed_initial_load
    assert draft._online_write_generation == 0 and not draft._online_fp8_weight_keys


def test_shared_experts_w13_fp8_target_dtype_exact_match(fp8_draft):
    """P1-v5-1: shared_experts w1/w3 resolve layers.S.ffn.shared_experts.w13.weight with exact dtype."""
    draft = fp8_draft
    w13 = draft.layers[0].ffn.shared_experts.w13
    assert w13.weight.dtype == torch.float8_e4m3fn
    with pytest.raises(ValueError, match=r'Unsupported DSpark projection weight dtype'):
        draft.load_weights([('mtp.0.ffn.shared_experts.w1.weight', torch.ones(128, 256, dtype=torch.float8_e5m2))])
    assert draft._online_write_generation == 0 and draft._weights_materialized

    # Retype w13 target parameter to E5M2: E4M3FN must be rejected (no silent e4m3fn fallback),
    # while native E5M2 + scale succeeds.
    w13.weight.data = w13.weight.data.to(torch.float8_e5m2)
    w13.fp8_dtype = torch.float8_e5m2
    draft.begin_weight_update()
    with pytest.raises(ValueError, match=r'Unsupported DSpark projection weight dtype'):
        draft.load_weights([('mtp.0.ffn.shared_experts.w1.weight', torch.ones(128, 256, dtype=torch.float8_e4m3fn))])
    assert draft._online_write_generation == 0 and draft._weights_materialized

    scale_shape = (w13.weight_scale_inv.shape[0] // 2, w13.weight_scale_inv.shape[1])
    draft.begin_weight_update()
    draft.load_weights([
        ('mtp.0.ffn.shared_experts.w1.weight', torch.ones(128, 256, dtype=torch.float8_e5m2)),
        ('mtp.0.ffn.shared_experts.w1.scale', torch.ones(scale_shape, dtype=w13.weight_scale_inv.dtype)),
    ])
    draft.process_weights_after_loading()
    assert draft._weights_materialized and draft._online_write_generation == 2

    # Missing target parameter (e.g. main_proj on stage 1) must fail explicitly, never guess e4m3fn.
    draft.begin_weight_update()
    with pytest.raises(ValueError, match=r'Unexpected DSpark projection parameter'):
        draft.load_weights([('mtp.1.main_proj.weight', torch.ones(256, 768, dtype=torch.float8_e4m3fn))])


def test_prewrite_validation_rejection_keeps_healthy_draft_and_resumes_engine(worker, fp8_draft, monkeypatch):
    """P1-v5-2: rejecting 1st tensor before write keeps worker clean, draft servable, and target-only valid."""
    worker.spec_agent.proposer.model.model = fp8_draft
    monkeypatch.setattr(torch.distributed, 'broadcast', lambda *a, **kw: SimpleNamespace(wait=lambda: None))

    async def check():
        engine = _live_engine(worker)
        engine.executor.update_weights_from_distributed = worker.update_weights_from_distributed
        bad_req = gate._wire_request(['mtp.0.main_proj.weight'], dtypes=['float8_e5m2'], shapes=[[256, 768]])
        ok, msg = await engine.update_weights_from_distributed(bad_req)
        assert not ok and 'Unsupported DSpark projection weight dtype' in msg
        assert fp8_draft._weights_materialized and fp8_draft._has_completed_initial_load
        assert worker.get_weight_update_state() == (False, 0, None)
        assert not getattr(worker, '_bundled_update_pending', False)
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert engine.events == ['drain', 'resume']

        # A subsequent target-only live update commits cleanly without forcing a draft reload.
        target_req = gate._wire_request(['actor.weight'], dtypes=['float32'], shapes=[[1]])
        ok, msg = await engine.update_weights_from_distributed(target_req)
        assert ok, msg
        assert worker.get_weight_update_state() == (False, 1, None)
        assert fp8_draft._weights_materialized and fp8_draft._has_completed_initial_load

    asyncio.run(check())


@pytest.mark.parametrize('bad_key', ['mtp.0.main_proj.scale\n', 'mtp.0.main_proj.weight\n'])
def test_trailing_newline_mtp_key_rejected_before_write(fp8_draft, bad_key):
    """P1-v5-3: trailing newline cannot bypass _MTP_KEY_RE or FP8 pair tracking."""
    draft = fp8_draft
    t = torch.ones_like(draft.main_proj.weight_scale_inv if 'scale' in bad_key else draft.main_proj.weight)
    with pytest.raises(ValueError, match=r'Unexpected DSpark update key'):
        draft.load_weights([(bad_key, t)])
    assert torch.all(draft.main_proj.weight_scale_inv == 12)
    assert draft._online_write_generation == 0 and draft._weights_materialized


def test_triton_moe_unrepacked_rejects_incomplete_expert_pair(worker, monkeypatch):
    """P1-v5-4: Triton native layout (_repacked=False) must still reject unpaired expert weight/scale."""
    from tests.pytorch.v41_checkpoint import build_tiny_model, checkpoint_tensors

    draft = build_tiny_model(True, quantized=False)
    worker.spec_agent.proposer.model.model = draft
    complete = list(checkpoint_tensors(draft))
    draft.load_weights(complete)
    draft.process_weights_after_loading()
    experts = draft.layers[1].ffn.experts
    assert not experts.down._repacked and not experts.gate_up._repacked
    experts.impl = SimpleNamespace(
        supports_partial_expert_repack=False,
        _repacked=False,
        update_weights=lambda w1, s1, w2, s2: (w1, s1, w2, s2),
    )
    lone_w2 = [('mtp.1.ffn.experts.0.w2.weight', torch.full((256, 128 // 2), 1, dtype=torch.int8))]
    with pytest.raises(RuntimeError, match=r'Incomplete canonical reload'):
        _params(worker, lone_w2, finished=True)
    assert not draft._weights_materialized and worker.has_dirty_weight_update()

    # Retrying the failed shard alone cannot restore a poisoned model.
    with pytest.raises(RuntimeError, match='Missing'):
        _params(worker, lone_w2, finished=True)
    assert worker.has_dirty_weight_update()
    _params(worker, complete, finished=True)
    assert draft._weights_materialized and not worker.has_dirty_weight_update()


def test_wo_a_rejects_duplicate_field_in_online_transaction(fp8_draft):
    """P2-v5-1: duplicate wo_a.weight in one transaction raises instead of overwriting _load_buffers."""
    draft = fp8_draft
    draft.begin_weight_update()
    w = torch.ones(256, 1024, dtype=torch.float8_e4m3fn)
    prior = draft._loaded_checkpoint_keys.copy()
    draft.load_weights([('mtp.0.attn.wo_a.weight', w)])
    assert draft._loaded_checkpoint_keys == prior and draft._online_write_generation == 0
    with pytest.raises(ValueError, match=r'Duplicate DSpark wo_a field'):
        draft.load_weights([('mtp.0.attn.wo_a.weight', w)])
    assert draft._weights_materialized and not draft._load_buffers
    assert draft._has_completed_initial_load and draft._online_write_generation == 0


def test_baseline_epoch_query_failure_does_not_strand_live_pause(worker):
    """P1-v5-5: failure fetching initial epoch before pause must not leave admission blocked."""
    async def check():
        engine = _live_engine(worker)
        engine.executor.get_weight_update_state = Mock(side_effect=[RuntimeError('transient rpc'), (False, 0, None)])
        engine.executor.update_params = lambda _: _params(worker, [('actor.weight', torch.tensor([3.]))])
        with pytest.raises(RuntimeError, match='transient rpc'):
            await engine.async_update_params(SimpleNamespace(finished=True))
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert getattr(engine, '_live_update_blocked', None) is None
        assert engine.events == []

        await engine.async_update_params(SimpleNamespace(finished=True))
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert engine.events == ['drain', 'invalidate', 'reset_engine_loop', 'resume']

    asyncio.run(check())


def test_sleep_serialized_with_destroy_group_and_resume_respects_sleeping(worker, monkeypatch):
    """P1-v5-6: destroy_weights_update_group cannot unblock a sleeping engine or bypass lifecycle lock."""
    import inspect
    import threading

    from lmdeploy.serve.openai.endpoints import management as mgmt

    mgmt_src = inspect.getsource(mgmt.register)
    assert '@serialize_lifecycle\n    async def destroy_weights_update_group' in mgmt_src
    monkeypatch.setattr(torch.distributed, 'destroy_process_group', Mock())
    monkeypatch.setattr(torch.distributed, 'broadcast', lambda *a, **kw: SimpleNamespace(wait=lambda: None))

    async def check():
        engine = _live_engine(worker)
        engine.executor.update_weights_from_distributed = worker.update_weights_from_distributed
        entered = asyncio.Event()
        release = threading.Event()

        def slow_destroy(req):
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=5.0)
            return worker.destroy_weights_update_group(req)

        loop = asyncio.get_running_loop()
        engine.executor.destroy_weights_update_group = slow_destroy
        ok, msg = await engine.update_weights_from_distributed(gate._wire_request([], finished=False))
        assert ok, msg

        destroy_task = asyncio.create_task(engine.destroy_weights_update_group(SimpleNamespace(group_name='test')))
        await entered.wait()
        sleep_task = asyncio.create_task(engine.sleep(1))
        await asyncio.sleep(0.01)
        assert not sleep_task.done()  # serialized behind _weights_update_lock
        release.set()
        assert (await destroy_task)[0]
        await sleep_task
        assert engine._sleeping_tags and engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

        # Direct _resume_live_update while sleeping must never unblock inputs or resume the loop.
        engine._live_update_blocked = {RequestType.ADD_MESSAGE}
        before = list(engine.events)
        engine._resume_live_update()
        assert engine._live_update_blocked is None
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert engine.events == before

    asyncio.run(check())


@pytest.mark.parametrize('has_writes', [False, True])
def test_destroy_group_resumes_clean_zero_write_but_blocks_dirty_live_update(worker, monkeypatch, has_writes):
    """P1-v4-2 + P2-v5-2: unrelated group teardown keeps active group paused;
    owning group resumes if clean."""
    monkeypatch.setattr(torch.distributed, 'destroy_process_group', Mock())
    monkeypatch.setattr(torch.distributed, 'broadcast', lambda *a, **kw: SimpleNamespace(wait=lambda: None))
    worker._model_update_group['other'] = object()

    async def check():
        engine = _live_engine(worker)
        engine.executor.update_weights_from_distributed = worker.update_weights_from_distributed
        engine.executor.destroy_weights_update_group = worker.destroy_weights_update_group
        req = gate._wire_request(['actor.weight'] if has_writes else [], finished=False)
        ok, msg = await engine.update_weights_from_distributed(req)
        assert ok, msg
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert worker._active_weight_tx_source is not None

        # P2-v5-2: destroying an unrelated or missing group must NOT resume the active 'test' group.
        ok, msg = await engine.destroy_weights_update_group(SimpleNamespace(group_name='other'))
        assert ok, msg
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert engine._live_update_group == 'test' and engine._live_update_epoch == 0
        assert worker._active_weight_tx_source[:2] == ('distributed', 'test')

        ok, msg = await engine.destroy_weights_update_group(SimpleNamespace(group_name='test'))
        assert ok, msg
        assert worker._active_weight_tx_source is None
        assert worker.get_weight_update_state() == (has_writes, 0, None)
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE) == has_writes
        assert engine.events == (['drain'] if has_writes else ['drain', 'resume'])

    asyncio.run(check())
