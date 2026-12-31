# Copyright (c) OpenMMLab. All rights reserved.
"""CPU contract tests using real admission, strategy, worker and engine-loop
code."""
import argparse
import asyncio
import hashlib
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.cli.utils import ArgumentHelper
from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.config import CacheConfig, ModelCapabilities, SchedulerConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig, compute_mixed_prefill_budget
from lmdeploy.pytorch.engine.logits_process import SamplingInputs, SamplingInputsDelta
from lmdeploy.pytorch.engine.model_agent import agent as worker
from lmdeploy.pytorch.long_context import plan_long_context_chunk
from lmdeploy.pytorch.messages import MessageStatus, SamplingParam, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.model_inputs import ModelInputs
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
from lmdeploy.pytorch.spec_decode.proposers.base import BaseSpecProposer
from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.strategies.ar import ARStrategyFactory
from lmdeploy.pytorch.strategies.ar.model_inputs import pack_mixed_model_inputs
from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory


def test_configuration_and_cli():
    parser = argparse.ArgumentParser()
    ArgumentHelper.mixed_prefill_decode(parser)
    defaults = parser.parse_args([])
    assert not defaults.enable_mixed_prefill_decode and defaults.max_mixed_prefill_tokens == 0
    args = parser.parse_args(['--enable-mixed-prefill-decode', '--max-mixed-prefill-tokens', '96'])
    cfg = PytorchEngineConfig(max_batch_size=8, **vars(args))
    assert not PytorchEngineConfig().enable_mixed_prefill_decode
    assert not ModelCapabilities().supports_mixed_prefill_decode
    with pytest.raises(ValueError):
        PytorchEngineConfig(max_mixed_prefill_tokens=-1)
    for builder in (ConfigBuilder.build_scheduler_config, ConfigBuilder.build_cache_config,
                    ConfigBuilder.build_misc_config):
        effective = builder(cfg)
        assert effective.enable_mixed_prefill_decode and effective.max_mixed_prefill_tokens == 96
        effective.resolve_mixed(ModelCapabilities(), True)
        assert not effective.enable_mixed_prefill_decode
    for override in (None, False, True):
        opts = {} if override is None else dict(enable_mixed_prefill_decode=override)
        config = ConfigBuilder.build_cache_config(PytorchEngineConfig(max_batch_size=8, **opts))
        config.resolve_mixed(ModelCapabilities(True, True, True, 128, 64), config.mixed_explicit)
        assert config.enable_mixed_prefill_decode == (override is not False)
        assert (config.mixed_prefill_min_final_chunk_tokens, config.mixed_prefill_chunk_alignment) == (128, 64)


@pytest.mark.parametrize('width', [1, 4, 6])
def test_budget(width):
    cfg = SchedulerConfig(64, 100000)
    previous = 8192
    for n in (1, 4, 16, 32, 63, 64):
        seqs = [NS(num_history_ids=1024)] * n
        value = compute_mixed_prefill_budget(seqs, decode_width=width)
        assert value == cfg.compute_mixed_prefill_budget(n, active_decode_seqs=seqs, decode_width=width)
        assert 0 <= value <= previous
        previous = value
        assert compute_mixed_prefill_budget(seqs, max_mixed_prefill_tokens=32, decode_width=width) <= 32
        assert compute_mixed_prefill_budget(seqs, max_prefill_token_num=n * width, decode_width=width) == 0
    assert previous == 0
    short = [NS(num_history_ids=1024)] * 8
    assert compute_mixed_prefill_budget(short) > compute_mixed_prefill_budget([NS(num_history_ids=32000)] * 8)
    assert compute_mixed_prefill_budget(short) > compute_mixed_prefill_budget(short, NS(num_history_ids=100000))


@pytest.mark.parametrize('override', [1024, 2048])
def test_explicit_mixed_budget_reserves_decode_room(override):
    seqs = [NS(num_history_ids=125000)] * 4
    opts = dict(decode_width=6, max_mixed_prefill_tokens=override)
    assert compute_mixed_prefill_budget(seqs, seqs[0], **opts) == override
    assert compute_mixed_prefill_budget(seqs, max_prefill_token_num=1024, **opts) == 1000
    assert compute_mixed_prefill_budget(seqs, max_prefill_token_num=24, **opts) == 0
    assert compute_mixed_prefill_budget(seqs, max_batches=4, **opts) == 0


def test_dynamic_mixed_budget_caps_each_sparse_history():
    seqs = [NS(num_history_ids=125000)] * 4
    caps = ModelCapabilities(mixed_prefill_reference_tokens=1536, mixed_prefill_sparse_kv_cap=4096)
    cfg = SchedulerConfig(64, 131072, capabilities=caps)
    opts = dict(active_decode_seqs=seqs, waiting_seq=seqs[0], decode_width=6)
    assert cfg.compute_mixed_prefill_budget(4, **opts) == 921
    assert compute_mixed_prefill_budget(seqs, seqs[0], decode_width=6, capabilities=caps) == 921
    dense = int(512 * (1 - 4 / 64) / (1 + 500000 / 131072 + 125000 / 32768 + 20 / 64))
    assert cfg.compute_mixed_prefill_budget(4, capabilities=ModelCapabilities(), **opts) == dense
    assert compute_mixed_prefill_budget(seqs, seqs[0], decode_width=6) == dense


def _maker(spec=False, budget=8, max_batches=12, limit=256, *, blocks=1024, prefix=False, floor=0,
           stateful=False, method='mtp', num_spec_tokens=3):
    model = NS(bos_token_id=0)
    factory = (ARSpecStrategyFactory(
        model, NS(method=method, num_speculative_tokens=num_spec_tokens, enable_adaptive_verification=False))
        if spec else ARStrategyFactory(model))
    cache = CacheConfig(max_batches, 64, 0, blocks, max_prefill_token_num=limit,
                        enable_mixed_prefill_decode=True, max_mixed_prefill_tokens=budget,
                        enable_prefix_caching=prefix, mixed_prefill_min_final_chunk_tokens=floor,
                        mixed_prefill_chunk_alignment=64, prefill_save_alignment=1024,
                        states_shapes=[((2,), torch.float32)] if stateful else [],
                        num_state_caches=8 if stateful else 0)
    cfg = SchedulerConfig(max_batches, 32768)
    seq_strategy = factory.build_sequence_strategy()
    scheduler = Scheduler(cfg, cache, seq_meta=SequenceMeta(64, strategy=seq_strategy))
    caps = ModelCapabilities(True, supports_stateful_mixed_prefill_decode=stateful)
    inputs_cfg = InputsMakerConfig(max_batches, limit, EngineRole.Hybrid, 64, 64, -1, prefix, 0,
                                   is_ssm=stateful, mixed_prefill_min_final_chunk_tokens=floor,
                                   mixed_prefill_chunk_alignment=64,
                                   spec_decoding=spec, enable_mixed_prefill_decode=True,
                                   capabilities=caps, max_mixed_prefill_tokens=budget)
    maker = InputsMakerAsync(NS(device_type='cuda'), scheduler, scheduler.state_checkpoints,
                             NS(num_adapters=lambda: 0), factory.build_engine_strategy(cache, cfg),
                             factory.build_sampling_strategy(), factory.build_model_agent_strategy(), inputs_cfg)
    return maker, factory, seq_strategy


def _add(maker, sid, size, **kwargs):
    seq = maker.scheduler.add_session(sid).add_sequence([sid + 1] * size,
                                                        sampling_param=SamplingParam(top_k=1, **kwargs))
    seq.resp = NS(data=None, first_token_timestamp=0., _input_logprobs=None)
    return seq


def _dispatch(maker, payload):
    running = payload['running']
    maker.scheduler.activate_seqs(running)
    maker.update_running_seqs(running, payload['inputs'])


def _start(maker, count=1):
    seqs = [_add(maker, i, 3) for i in range(count)]
    first = maker._make_forward_inputs(True)
    _dispatch(maker, first)
    return seqs


@pytest.mark.parametrize('size,budget,expected', [(8200, 8192, 8064), (200, 128, 64), (160, 128, 128)])
def test_tail_floor(size, budget, expected):
    maker, _, _ = _maker(budget=budget, limit=10000)
    _start(maker)
    seq = _add(maker, 2, size)
    maker.config.mixed_prefill_min_final_chunk_tokens = 128
    plan = plan_long_context_chunk(seq, budget, min_final_chunk_tokens=128, chunk_alignment=64)
    assert plan.chunk_size == expected and not plan.is_last_chunk
    # Check full admission independently of the dynamic latency envelope.
    rows = maker.scheduler.schedule_mixed_prefill(budget, 1, min_final_chunk_tokens=128, chunk_alignment=64)
    assert rows == [seq] and seq.kv_token_limit == expected
    pre = maker.create_mixed_prefill_inputs(rows, 1)
    assert pre.remaining_prompt_tokens.tolist() == [size - expected]
    _dispatch(maker, dict(running=maker.running_seqs + rows, inputs=pre))
    final = maker.plan_active_chunk(seq, budget)
    assert final.chunk_size == size - expected and final.is_last_chunk


@pytest.mark.parametrize('remaining,expected', [(136, True), (128, True), (32, False)])
def test_single_chunk_tail_without_mixed_scheduling(monkeypatch, remaining, expected):
    from lmdeploy.pytorch import model_inputs

    maker, _, _ = _maker(limit=128)
    maker.config.enable_mixed_prefill_decode = False
    seq = _add(maker, 0, 128 + remaining)
    inputs = maker.create_model_inputs_long_context(seq, 128)
    assert inputs.remaining_prompt_tokens.dtype == torch.long
    assert inputs.remaining_prompt_tokens.tolist() == [remaining]
    assert inputs.prefill_layout == model_inputs.PrefillLayout((128,), (), (remaining,))
    monkeypatch.setattr(model_inputs, 'get_backend', lambda: NS(update_step_context=lambda ctx: ctx))
    context = model_inputs.StepContext.new(inputs, NS(), maker.scheduler.cache_config)
    for batch in (inputs, context):
        assert batch.is_nonfinal_with_safe_tail is expected
        batch.is_last_chunk = True
        assert batch.is_nonfinal_with_safe_tail is False
        batch.is_last_chunk = False
        batch.is_mixed_batch = True
        assert batch.is_nonfinal_with_safe_tail is False
        batch.is_mixed_batch = False
        batch.is_chunk = False
        assert batch.is_nonfinal_with_safe_tail is False


def test_safe_tail_uses_host_metadata_only(monkeypatch):
    from lmdeploy.pytorch import model_inputs

    maker, _, _ = _maker()
    inputs = maker.create_model_inputs_long_context(_add(maker, 0, 264), 128)
    monkeypatch.setattr(model_inputs, 'get_backend', lambda: NS(update_step_context=lambda ctx: ctx))
    context = model_inputs.StepContext.new(inputs, NS(), maker.scheduler.cache_config)
    context.cache_config.mixed_prefill_min_final_chunk_tokens = 144
    device_counts = Mock(is_cuda=True)
    device_counts.tolist.side_effect = AssertionError('Must not read the device tensor')
    for batch in (inputs, context):
        batch.remaining_prompt_tokens = device_counts
        assert batch.is_nonfinal_with_safe_tail is (batch is inputs)
        batch.prefill_layout = None
        assert batch.is_nonfinal_with_safe_tail is False
        batch.remaining_prompt_tokens = torch.tensor([144, 160])
        assert batch.is_nonfinal_with_safe_tail is True
        batch.remaining_prompt_tokens = torch.tensor([144, 32])
        assert batch.is_nonfinal_with_safe_tail is False
    device_counts.tolist.assert_not_called()


@pytest.mark.parametrize('size', [0, -1, 9])
def test_invalid_active_chunk_is_skipped_before_reserving_kv(monkeypatch, size):
    maker, _, _ = _maker(budget=8)
    decode = _start(maker)
    seq = _add(maker, 1, 32)
    _dispatch(maker, maker._make_forward_inputs(False))
    assert seq.num_history_ids == 8
    monkeypatch.setattr(maker, 'plan_active_chunk', lambda *args: NS(chunk_size=size, is_last_chunk=False))
    reserve = Mock(side_effect=AssertionError('Invalid chunk must not reserve KV'))
    monkeypatch.setattr(maker.scheduler, 'reserve_long_context_chunk', reserve)
    batch = maker._make_forward_inputs(False)
    assert batch['running'] == decode and batch['inputs'] is None
    assert seq.num_history_ids == 8 and maker.has_pending_long_context_chunk()
    reserve.assert_not_called()


def test_final_prompt_extent_ignores_tentative_tokens(monkeypatch):
    maker, _, _ = _maker(spec=True)
    seq = _add(maker, 0, 10)
    seq.set_step(4)
    monkeypatch.setattr(type(seq), 'num_all_ids', property(lambda self: 13))
    inputs = maker.create_mixed_prefill_inputs([seq], 1)
    assert inputs.seq_length.tolist() == [6]
    assert inputs.max_kv_seqlen == inputs.sum_kv_seqlen == 10
    assert inputs.prefill_layout.final_rows == (0,)
    assert inputs.remaining_prompt_tokens.tolist() == [0]


@pytest.mark.parametrize('kwargs', [
    dict(max_new_tokens=0), dict(num_logprobs=1, logprob_start_len=0), dict(out_ce_loss=True),
    dict(out_logits=True), dict(repetition_penalty=1.2), dict(repetition_ngram_size=2),
    dict(logits_processors=[object()]), dict(response_format={'type': 'json_object'}),
])
def test_skip_incompatible_waiter_without_blocking(kwargs):
    maker, _, _ = _maker()
    decode = _start(maker)
    bad = _add(maker, 1, 1, **kwargs)
    assert maker._make_forward_inputs(False)['inputs'] is None
    good = _add(maker, 2, 2)
    mixed = maker._make_forward_inputs(False)
    assert mixed['running'] == decode + [good] and bad.status == MessageStatus.WAITING


@pytest.mark.parametrize('guard', ['compact', 'role', 'single', 'microbatch', 'stateful', 'replay', 'unsupported',
                                    'paradigm', 'off', 'connector', 'processor'])
def test_guards(guard):
    maker, _, _ = _maker()
    seq, = _start(maker)
    cfg = maker.config
    if guard == 'compact':
        maker.compact_state_manager = object()
    elif guard == 'role':
        cfg.role = EngineRole.Decode
    elif guard == 'single':
        cfg.requires_single_prefill = True
    elif guard == 'microbatch':
        cfg.enable_microbatch = True
    elif guard == 'stateful':
        cfg.is_ssm = True
    elif guard == 'replay':
        cfg.enable_replayssm = True
    elif guard == 'unsupported':
        cfg.capabilities = ModelCapabilities()
    elif guard == 'paradigm':
        cfg.model_paradigm = 'dllm'
    elif guard == 'off':
        cfg.enable_mixed_prefill_decode = False
    elif guard == 'connector':
        maker.scheduler.has_kv_connector = lambda: True
    else:
        seq.sampling_param.repetition_penalty = 1.1
        _add(maker, 1, 1)
        assert maker._make_forward_inputs(True)['running'][0] is not seq
        return
    assert not maker.can_mix()


def test_round_robin_pressure_cancel_and_single_decode_admission():
    maker, _, _ = _maker()
    d = _start(maker)
    a, b = _add(maker, 1, 50), _add(maker, 2, 50)
    sched = maker.scheduler
    sched.schedule_running = Mock(wraps=sched.schedule_running)
    batch = maker._make_forward_inputs(False)
    assert batch['running'] == d + [a, b]
    _dispatch(maker, batch)
    assert (a.num_history_ids, b.num_history_ids) == (4, 4)
    maker.config.max_mixed_prefill_tokens = 1
    for expected in (a, b):
        batch = maker._make_forward_inputs(False)
        assert batch['running'] == d + [expected]
        _dispatch(maker, batch)
    assert (a.num_history_ids, b.num_history_ids) == (5, 5)
    original = sched.reserve_long_context_chunk
    sched.reserve_long_context_chunk = lambda s, *args, **kwargs: s is not a and original(s, *args, **kwargs)
    batch = maker._make_forward_inputs(False)
    assert batch['running'] == d + [b]
    _dispatch(maker, batch)
    assert (a.num_history_ids, b.num_history_ids) == (5, 6)
    b.state.stop()
    assert maker.has_pending_long_context_chunk() and len(maker.mixed_chunks) == 1
    assert maker._make_forward_inputs(False)['inputs'] is None
    assert sched.schedule_running.call_count == 5
    a.state.stop()
    assert not maker.has_pending_long_context_chunk()


def test_saturated_decode_budget_and_drain():
    maker, _, _ = _maker()
    d, = _start(maker)
    seq = _add(maker, 1, 11)
    maker.config.max_prefill_token_num = 1
    maker.scheduler.schedule_running = Mock(wraps=maker.scheduler.schedule_running)
    assert maker._make_forward_inputs(False)['inputs'] is None
    maker.scheduler.schedule_running.assert_called_once()
    maker.config.max_prefill_token_num = 256
    _dispatch(maker, maker._make_forward_inputs(False))
    d.state.stop()
    payload = maker._make_forward_inputs(False)
    assert not payload['inputs'].is_mixed_batch and payload['inputs'].is_last_chunk
    assert payload['delta'].indice_cpu.tolist() == []
    _dispatch(maker, payload)
    assert maker.running_seqs == [seq] and not maker.has_pending_long_context_chunk()


def test_sampling_partition():
    policy = SamplingInputs(batch_size=3, top_k=torch.tensor([1, 2, 3]), has_greedy=True, max_top_k=3,
                            session_ctx=[1, 2, 3], response_formats=('a', 'b', 'c'), session_to_cleanup=[9],
                            all_ids=torch.tensor([[0], [0], [8]]), random_offsets=torch.tensor([0, 0, 7]),
                            num_ignore_eos=torch.tensor([0, 0, 3]))
    policy.overlay_decode_delta(SamplingInputsDelta(torch.tensor([3, 4]), torch.tensor([5, 6]),
                                                    torch.tensor([[1, 2], [3, 4]])), 2)
    assert policy.all_ids.tolist() == [[1, 2], [3, 4], [8, -1]]
    assert policy.num_ignore_eos.tolist() == [3, 4, 3]
    selected = policy.select_rows([2, 0])
    assert selected.random_offsets.tolist() == [7, 5]
    assert selected.response_formats == ('c', 'a') and selected.session_ctx == [3, 1]
    assert selected.session_to_cleanup == [9]
    assert not policy.select_rows(slice(1, None)).has_greedy


# Freeze the normalized target, Hot SWA and draft references from 32ba26927.
# Any new model-specific line in generic scheduling/worker code must fail this check.
_LEGACY_DRAFT_REFERENCES = {
    'config.py': '9d8a60be79a3cc188ae0a1637d901345979981b735039cc07ea0ef833b96d688',
    'engine/cache_engine/state.py': '57c215c009f4e34466577ed0eed2a6d11e17705e02d89082b4e12c5c04f7a243',
    'engine/engine.py': '906dc288ba5a24b4cc5ef3197fd6f85033c8be605f69db4385fa887d1caff57c',
    'engine/executor/base.py': '30ec3207f80bd8a33e3e4af515e20188e9d4166520db7cf83f15f89cd0d0d1fb',
    'engine/model_agent/agent.py': '3ca43dbcf9783500022987cb7de58cf8ba54867aa5a7c728332a11b2ca3998c3',
    'paging/block_trie/hot_swa.py': '3a5743e1b11c99f45d1a3e102d65103ea4f70a084a100cca756041d8a23a0ceb',
    'strategies/ar_spec/__init__.py': '3c22c39e2474bb378ef17b0b9c4ed54120d21703ac750f0b82b65b46a0985e29',
    'strategies/ar_spec/cudagraph.py': 'b921310dabf4410de4fae6e3d729dd7f1ae0cadf301748999172de0c2993a422',
}


def _check_generic_source(path, source):
    matches = [line for line in source.splitlines() if 'dspark' in line.lower() or 'v41' in line.lower()]
    if matches:
        assert hashlib.sha256('\n'.join(matches).encode()).hexdigest() == _LEGACY_DRAFT_REFERENCES.get(path), path


def test_generic_modules_have_no_checkpoint_specific_imports():
    root = Path(__file__).resolve().parents[3] / 'lmdeploy/pytorch'
    generic = {root / 'config.py', root / 'model_inputs.py'}
    for directory in ('paging', 'engine', 'strategies'):
        generic.update(path for path in (root / directory).rglob('*')
                       if path.is_file() and '__pycache__' not in path.parts)
    for path in generic:
        _check_generic_source(path.relative_to(root).as_posix(), path.read_text())


@pytest.mark.parametrize('name', ['dspark', 'DeepSeek_V41', 'V41'])
def test_reject_new_references_even_in_legacy_files(name):
    root = Path(__file__).resolve().parents[3] / 'lmdeploy/pytorch'
    for path in _LEGACY_DRAFT_REFERENCES:
        with pytest.raises(AssertionError):
            _check_generic_source(path, (root / path).read_text() + f'\n# {name}\n')


def _dense(k, width):
    return ModelInputs(input_ids=torch.arange(k * width)[None], seq_length=torch.full((k,), width),
                       history_lengths=torch.arange(k) + 10, block_offsets=torch.ones(k, 3, dtype=torch.int32),
                       is_decoding=True, num_ignored_history=torch.zeros(k, dtype=torch.long),
                       max_q_seqlen=width, max_kv_seqlen=10 + k + width, sum_kv_seqlen=k * (10 + k + width))


@pytest.mark.parametrize('width', [1, 4])
@pytest.mark.parametrize('k', [1, 3])
def test_pack_projection_and_reset(width, k):
    maker, _, _ = _maker(width > 1)
    _start(maker, k)
    rows = [_add(maker, 4 + j, n) for j, n in enumerate([2, 20, 1])]
    rows[1].kv_token_limit = 5
    pre = maker.create_mixed_prefill_inputs(rows, k).to_device('cpu')
    inputs = pack_mixed_model_inputs(_dense(k, width), pre)
    d = k * width
    assert inputs.is_mixed_batch and not inputs.is_decoding
    assert inputs.block_offsets.shape == (k + 3, 3)
    assert inputs.seq_length.tolist() == [width] * k + [2, 5, 1]
    assert inputs.prefill_is_last_chunk.tolist() == [False] * k + [True, False, True]
    assert inputs.seq_emits_token_mask.tolist() == [True] * k + [True, False, True]
    assert inputs.remaining_prompt_tokens.tolist() == [0] * k + [0, 15, 0]
    assert inputs.logits_indices.tolist() == list(range(d)) + [d + 1, d + 7]
    assert not worker.BaseModelAgent._is_prefill_input_logprobs(inputs)
    inputs.is_decoding = True
    stepped = inputs.step(inputs.input_ids)
    assert not stepped.is_mixed_batch and stepped.num_decode_seqs == 0
    assert stepped.remaining_prompt_tokens is stepped.logits_indices is None


class _Block(DFlash):
    def __init__(self):
        self.queries = []
        self.contexts = []
        self.guided_helper = GuidedSpecHelper()
        self.num_speculative_tokens = 3
        self.specdecode_config = NS(enable_adaptive_verification=False)

    def _draft_model(self):
        return self

    def materialize_context(self, inputs, extra, cache):
        self.contexts.append(inputs.seq_length.tolist())

    async def propose_block(self, inputs, extra, cache):
        self.queries.append(inputs.seq_length.tolist())
        assert extra.target_hidden_states.size(1) == inputs.input_ids.numel()
        return extra.next_token_ids[:, None] + torch.arange(1, 4)


class _Autoregressive(BaseSpecProposer):
    def __init__(self):
        self.queries = []

    async def get_outputs(self, output, inputs, extra=None, **kwargs):
        n = len(extra.last_token_indices) if extra is not None else len(inputs.seq_length)
        self.queries.append(n)
        return torch.ones(n, 1, dtype=torch.long), None, torch.zeros(1, n, 1)


def _worker(monkeypatch, factory, spec, accepted, ar_draft=False):
    agent = object.__new__(worker.BaseModelAgent)
    agent.rank = 0
    agent.dist_ctx = NS(dist_config=NS(attn_tp=1, dp=1))
    agent.dist_config = agent.dist_ctx.dist_config
    monkeypatch.setattr(worker, 'get_dist_manager', lambda: NS(current_context=lambda: agent.dist_ctx))
    agent.cache_config = NS(role=EngineRole.Hybrid)
    agent.misc_config = NS(logprobs_mode='raw_logits')
    agent.need_output = True
    agent.memdecode_agent = agent.kv_connector = agent.guided_decoding_manager = None
    agent.state_cache_engine = None
    agent.cache_engine = NS()
    agent.patched_model = NS(get_model=lambda: NS())
    agent.model_config = NS(enable_replayssm=False)
    agent.agent_strategy = factory.build_model_agent_strategy()
    agent.strategy_factory = factory
    agent._init_runtime_state()
    agent.forwarded = []
    agent.replies = []
    agent._push_output = agent.replies.append
    draft = object.__new__(SpecModelAgent if spec else BaseSpecModelAgent)
    agent.spec_agent = draft
    draft._enabled = spec
    draft.method = factory.specdecode_config.method if spec else None
    draft.packed_verification = None
    draft.num_spec_tokens = factory.specdecode_config.num_speculative_tokens if spec else 0
    draft.specdecode_config = NS(target_layer_ids=(), model_config=None)
    draft.cache_engine = None
    draft.agent_strategy = agent.agent_strategy
    draft.misc_config = agent.misc_config
    draft.guided_helper = GuidedSpecHelper()
    draft.draft_context = nullcontext
    draft.proposer = _Autoregressive() if ar_draft else _Block()
    draft.shifted = []

    def forward_draft(inputs):
        draft.shifted.append(inputs.input_ids.tolist()[0])
        return {}

    draft._forward_impl = forward_draft

    def reject(logits, drafts, policy):
        width = draft.num_spec_tokens + 1
        assert logits.shape[:2] == (len(drafts), width)
        out = logits.argmax(-1)
        out[:, accepted:] = -1
        return out, torch.full((len(drafts),), width - accepted), out[:, accepted - 1]

    draft.rejection_sampler = reject

    async def forward(inputs, **kwargs):
        agent.forwarded.append(inputs)
        hidden = inputs.input_ids.unsqueeze(-1)
        return dict(hidden_states=hidden, aux_hidden_states=hidden + 10, seq_length=inputs.seq_length,
                    model_metas=[{'step': len(agent.forwarded)} for _ in inputs.seq_length],
                    all_routed_experts=hidden[0].unsqueeze(-1).clone())

    agent.async_forward = forward
    agent.get_logits = lambda h: torch.nn.functional.one_hot((h[..., 0] + 1) % 64, 64).float()
    return agent


def _execute(agent, payload):
    kwargs = dict(payload)
    kwargs.pop('running')
    for key in worker._H2D_INPUT_KEYS:
        if kwargs.get(key) is not None:
            kwargs[key] = kwargs[key].to_device('cpu')
    with torch.inference_mode():
        asyncio.run(agent._async_step(**kwargs))
    return agent.replies[-1]


@pytest.mark.parametrize('spec,accepted,ar_draft', [
    (False, 1, False), (True, 1, False), (True, 2, False), (True, 4, False), (True, 2, True)])
def test_prefetch_worker_loop(monkeypatch, spec, accepted, ar_draft):
    maker, factory, strategy = _maker(spec)
    agent = _worker(monkeypatch, factory, spec, accepted, ar_draft)
    loop = object.__new__(EngineLoop)
    loop.scheduler = maker.scheduler
    loop.seq_strategy = strategy
    loop.config = NS(num_speculative_tokens=3 if spec else None, enable_metrics=True)

    def finish(reply, payload):
        return loop._make_infer_outputs(reply, payload['running'], payload['inputs'], payload['delta'])

    a, dropped, c = [_add(maker, i, 3, num_logprobs=2) for i in range(3)]
    first = maker._make_forward_inputs(True)
    _dispatch(maker, first)
    dropped.state.stop()
    final = _add(maker, 3, 2, num_logprobs=2)
    mid = _add(maker, 4, 9, num_logprobs=2, return_routed_experts=True)
    batch = maker._make_forward_inputs(False)
    assert batch['delta'].indice_cpu.tolist() == [0, 2]
    assert batch['inputs'].is_mixed_batch and batch['inputs'].seq_length.tolist() == [2, 6]
    assert batch['sampling_inputs'].batch_size == 3
    assert batch['stopping_criteria'].num_appendable_ids.shape == (1,)
    assert a.token_ids.tolist() == [1, 1, 1]
    result = _execute(agent, first)
    finish(result, first)
    _dispatch(maker, batch)
    assert maker.running_seqs == [a, c, final]
    assert mid.num_history_ids == 6
    # Submit the next mixed step before the current worker has sampled anything.
    nxt = maker._make_forward_inputs(False)
    assert nxt['delta'].is_identity and nxt['delta'].batch_size == 3
    assert final.token_ids.tolist() == [4, 4]
    result = _execute(agent, batch)
    mixed = agent.forwarded[-1]
    width = 4 if spec else 1
    assert mixed.input_ids[0, ::width][:2].tolist() == [2, 4]
    assert mixed.history_lengths.tolist() == [3, 3, 0, 0]
    assert result.next_token_ids.shape[0] == 3 and len(result.model_metas) == 4
    assert agent.step_inputs.model_inputs.history_lengths.tolist() == [3 + accepted, 3 + accepted, 2]
    assert agent.step_inputs.sampling_delta.random_offsets.tolist() == [4 + accepted, 4 + accepted, 3]
    assert agent.step_inputs.stopping_criteria.num_appendable_ids.tolist() == [511 - accepted, 511 - accepted, 511]
    if spec:
        assert result.next_token_ids[-1].tolist() == [5, -1, -1, -1]
        assert result.extra_outputs.draft_token_ids.shape == (3, 3)
        if ar_draft:
            assert agent.spec_agent.proposer.queries[-3:] == [3, 3, 3]
            assert agent.spec_agent.shifted[-3][-1] == 5
        else:
            assert agent.spec_agent.proposer.contexts == [[6]]
            assert agent.spec_agent.proposer.queries[-1] == [4, 4, 2]
    responses = finish(result, batch)
    assert set(responses) == {0, 2, 3}
    assert final.generated_ids.tolist() == [5]
    assert mid.num_new_tokens == 0 and len(mid.all_routed_experts) == 6
    if spec:
        assert responses[0].req_metrics.spec_info['num_accepted_tokens'] == accepted - 1
        assert responses[3].req_metrics.spec_info is None
    assert len(responses[3].logprobs) == 1
    _dispatch(maker, nxt)
    decode = maker._make_forward_inputs(False)
    assert decode['inputs'] is None
    reply = _execute(agent, nxt)
    assert agent.forwarded[-1].model_metas[-1] == {'step': 2}
    assert agent.forwarded[-1].input_ids[0, width * 2] == 5
    assert not agent._chunk_model_metas
    assert set(finish(reply, nxt)) == {0, 2, 3, 4}
    assert len(mid.all_routed_experts) == 9
    _dispatch(maker, decode)
    _add(maker, 5, 15)
    mixed_again = maker._make_forward_inputs(False)
    assert mixed_again['inputs'].prefill_layout.final_rows == ()
    finish(_execute(agent, decode), decode)
    _dispatch(maker, mixed_again)
    reply = _execute(agent, mixed_again)
    assert set(finish(reply, mixed_again)) == {0, 2, 3, 4}
    assert agent.step_inputs.model_inputs.seq_length.tolist() == [width] * 4
    assert len(agent.forwarded) == 5
    agent.reset_runtime_state()
    assert not agent._chunk_model_metas


def test_proposerless_follower_uses_resolved_query_width():
    from lmdeploy.pytorch.config import SpecDecodeConfig

    agent = object.__new__(BaseSpecModelAgent)
    agent.method = 'dspark'
    agent.num_spec_tokens = 3
    agent.proposer = None
    agent.specdecode_config = SpecDecodeConfig(model='draft', method=agent.method, num_speculative_tokens=3,
                                                dspark=NS(draft_query_len=3))
    assert agent.get_planned_draft_num_tokens(_dense(2, 4)) == 6


@pytest.mark.parametrize('kind', ['mixed', 'nonfinal', 'dummy', 'decode'])
def test_dp8_metadata_and_query_plan(monkeypatch, kind):
    from lmdeploy.pytorch.engine.model_agent.dp_utils import DPForwardMeta, GatheredDPForwardMeta
    from lmdeploy.pytorch.model_inputs import DPMeta
    from lmdeploy.pytorch.spec_decode.block_parallel import prepare_query

    maker, _, _ = _maker(True)
    _start(maker)
    rows = [_add(maker, 1, 3), _add(maker, 2, 100)]
    rows[-1].kv_token_limit = 8
    if kind == 'mixed':
        inputs = pack_mixed_model_inputs(_dense(1, 4), maker.create_mixed_prefill_inputs(rows, 1))
    elif kind == 'nonfinal':
        inputs = maker.create_mixed_prefill_inputs(rows[-1:], 0)
        inputs.is_chunk = True
    else:
        inputs = _dense(1, 4)
        inputs.is_dummy = kind == 'dummy'
    inputs.state_offsets = torch.arange(len(inputs.seq_length)) + 1
    agent = object.__new__(worker.BaseModelAgent)
    agent.rank = 0
    agent.cache_config = NS(enable_mixed_prefill_decode=True)
    agent.enable_microbatch = False
    agent.state = NS(is_sleeping=False)
    agent.dist_config = NS(world_size=8)
    agent.dist_ctx = NS(cpu_group=None)
    agent._dp_schedule_round = 0
    graph = NS(padding_batch_size=None)
    raw = NS(get_post_cut_num_tokens=Mock(return_value=7 if kind == 'mixed' else inputs.input_ids.numel()),
             prepare_mixed_dp_meta=Mock())
    agent.patched_model = NS(update_inputs=lambda inputs: inputs, get_model=lambda: raw, get_meta=lambda: graph)
    spec = object.__new__(BaseSpecModelAgent)
    agent.spec_agent = spec
    spec._enabled = True
    spec.method = 'dflash'
    spec.num_spec_tokens = 3
    spec.proposer = NS(draft_query_len=3)
    schema = dict(is_spec_enabled=True, is_microbatch_enabled=False, is_block_spec_enabled=True, is_mixed_enabled=True)
    peers = DPForwardMeta(True, False, 12, False, 3, 48, draft_num_tokens=9, block_query_ready=True,
                          post_cut_num_tokens=12, num_decode_seqs=3)
    captured = []

    class Gather:
        def __init__(self, values, size, **kwargs):
            assert size == 8
            captured.append(values)
            self.values = torch.tensor([values] + [peers.values(**schema)] * 7)

        async def async_wait(self):
            return self.values

    monkeypatch.setattr(worker, 'DistGatherScalar', Gather)
    monkeypatch.setattr(DPMeta, 'build', staticmethod(lambda n, counts: DPMeta(dp_token_counts=tuple(counts))))
    result, sleeping = asyncio.run(agent._prepare_dp_v1(inputs))
    assert not sleeping and len(captured) == 1
    raw.get_post_cut_num_tokens.assert_called_once()
    raw.prepare_mixed_dp_meta.assert_called_once()
    meta = result.dp_meta
    assert len(peers.values(**{**schema, 'is_microbatch_enabled': True})) == 13
    gathered = GatheredDPForwardMeta.from_values(torch.tensor(captured), **schema)
    assert gathered.any_mixed_batch == (kind == 'mixed')
    assert meta.dp_is_mixed_batch == (kind == 'mixed')
    assert meta.dp_is_decoding == (kind in ('decode', 'dummy'))
    assert meta.dp_post_cut_num_tokens == (raw.get_post_cut_num_tokens.return_value,) + (12,) * 7
    k = int(kind in ('mixed', 'decode'))
    f = int(kind == 'mixed')
    assert meta.dp_num_decode_seqs == (k,) + (3,) * 7
    assert meta.dp_num_final_prefill_seqs == (f,) + (0,) * 7
    assert meta.dp_draft_num_tokens == [max(1, k + f) * 3] + [9] * 7
    assert meta.block_plan.query_batches == (k + f,) + (3,) * 7
    assert meta.block_plan.run_query and meta.block_plan.batch_bound == 3
    if kind == 'nonfinal':
        proposer = NS(model=NS(backend_config=NS(eager_mode=True), get_meta=lambda: graph,
                               update_inputs=lambda inputs: inputs), specdecode_config=NS(mask_token_id=1))
        dummy = inputs.clone(input_ids=torch.ones(1, 3, dtype=torch.long), max_q_seqlen=3, is_decoding=True)
        query = prepare_query(proposer, dummy, NS(cache_config=NS(kernel_block_size=64)))
        assert query.state_offsets.tolist() == [-1] * 3
        assert query.block_offsets.count_nonzero() == 0
        assert query.input_ids.numel() == 9


def test_block_context_skip_and_ragged_acceptance():
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
    maker, _, _ = _maker(True)
    _start(maker, 2)
    pre = [_add(maker, 2, 8), _add(maker, 3, 2)]
    pre[0].kv_token_limit = 6
    dense = _dense(2, 4)
    ragged = dense.clone(input_ids=dense.input_ids[:, :4], seq_length=torch.tensor([3, 1]))
    mixed = pack_mixed_model_inputs(ragged, maker.create_mixed_prefill_inputs(pre, 2))
    assert mixed.logits_indices.tolist() == [0, 1, 2, 3, 11]
    agent = object.__new__(SpecModelAgent)
    agent.proposer = _Block()
    agent.proposer.skip_nonfinal_context = True
    agent.cache_config = maker.scheduler.cache_config
    agent.cache_engine = object()
    agent.num_spec_tokens = 3
    extra = ARSpecExtraInputs(num_rejected_tokens=torch.tensor([2, 3, 0]),
                              target_hidden_states=mixed.input_ids.unsqueeze(-1))
    view, selected = agent._prepare_mixed_block_inputs(mixed, extra)
    assert agent.proposer.contexts == [[6]]  # Two tokens remain, so this row must seed the tail.
    assert view.seq_length.tolist() == [3, 1, 2]
    assert agent.proposer._context_lengths(view, selected).tolist() == [2, 1, 2]
    assert selected.target_hidden_states.size(1) == 6


def test_cli_to_engine_config(monkeypatch):
    import sys

    from lmdeploy.cli import serve

    parser = argparse.ArgumentParser()
    monkeypatch.setattr(serve.SubCliServe, 'subparsers', parser.add_subparsers())
    serve.SubCliServe.add_parser_api_server()
    args = parser.parse_args(['api_server', 'local-test', '--backend', 'pytorch', '--max-batch-size', '8',
                              '--enable-mixed-prefill-decode', '--max-mixed-prefill-tokens', '111'])
    run = Mock()
    monkeypatch.setitem(sys.modules, 'lmdeploy.serve.openai.api_server', NS(serve=run))
    monkeypatch.setattr(serve, 'get_chat_template', lambda *args: None)
    serve.SubCliServe.api_server(args)
    engine = run.call_args.kwargs['backend_config']
    assert engine.enable_mixed_prefill_decode and engine.max_mixed_prefill_tokens == 111


def test_builder_capability_and_context(monkeypatch):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.configurations.llama import LlamaModelConfigBuilder
    from lmdeploy.pytorch.model_inputs import StepContext

    hf = NS(num_hidden_layers=2, hidden_size=64, num_attention_heads=2, num_key_value_heads=2,
            eos_token_id=[1], bos_token_id=0, vocab_size=64)
    model = LlamaModelConfigBuilder.build(hf)
    assert model.supports_mixed_prefill_decode and not model.capabilities.default_mixed_prefill_decode
    maker, _, _ = _maker()
    _start(maker)
    _add(maker, 1, 1)
    _add(maker, 2, 18)
    inputs = pack_mixed_model_inputs(_dense(1, 1), maker._make_forward_inputs(False)['inputs'])
    monkeypatch.setattr(model_inputs, 'get_backend', lambda: NS(update_step_context=lambda ctx: ctx))
    context = StepContext.new(inputs, model, maker.scheduler.cache_config)
    assert context.num_decode_seqs == 1 and context.is_mixed_batch and not context.is_decoding
    assert context.prefill_is_last_chunk.tolist() == [False, True, False]
    assert context.seq_emits_token_mask.tolist() == [True, True, False]
    assert context.remaining_prompt_tokens.tolist() == [0, 0, 11]
    assert context.q_start_loc.tolist() == [0, 1, 2]


@pytest.mark.parametrize('spec', [False, True])
def test_prefetched_after_stop_drops_exact_row(monkeypatch, spec):
    maker, factory, strategy = _maker(spec)
    agent = _worker(monkeypatch, factory, spec, 2)
    loop = object.__new__(EngineLoop)
    loop.scheduler = maker.scheduler
    loop.seq_strategy = strategy
    loop.config = NS(num_speculative_tokens=3 if spec else None, enable_metrics=False)
    seq = _add(maker, 0, 2)
    cold = maker._make_forward_inputs(True)
    _dispatch(maker, cold)
    first = _execute(agent, cold)
    loop._make_infer_outputs(first, [seq], cold['inputs'], None)
    final = _add(maker, 1, 3, max_new_tokens=1)
    batch = maker._make_forward_inputs(False)
    _dispatch(maker, batch)
    ahead = maker._make_forward_inputs(False)
    assert ahead['running'] == [seq, final]
    reply = _execute(agent, batch)
    finished = loop._make_infer_outputs(reply, batch['running'], batch['inputs'], batch['delta'])
    assert finished[1].finish and final.num_new_tokens == 1
    _dispatch(maker, ahead)
    following = maker._make_forward_inputs(False)
    assert following['delta'].indice_cpu.tolist() == [0]
    reply = _execute(agent, ahead)
    assert set(loop._make_infer_outputs(reply, ahead['running'], None, ahead['delta'])) == {0}
    assert final.num_new_tokens == 1
    _execute(agent, following)
    assert agent.step_inputs.model_inputs.seq_length.numel() == 1


def test_tp_follower_and_state_commit(monkeypatch):
    from contextlib import contextmanager

    maker, factory, _ = _maker(True)
    agent = _worker(monkeypatch, factory, True, 2)
    _add(maker, 0, 3)
    cold = maker._make_forward_inputs(True)
    _dispatch(maker, cold)
    _execute(agent, cold)
    agent.step_inputs.model_inputs.state_offsets = torch.tensor([43])
    maker.config.is_ssm = maker.config.capabilities.supports_stateful_mixed_prefill_decode = True
    _add(maker, 1, 2)
    _add(maker, 2, 20)
    batch = maker._make_forward_inputs(False)
    agent.need_output = False
    agent.dist_ctx.dist_config.attn_tp = 2
    agent.state_cache_engine = NS(named_state_caches={})
    commit = Mock()
    agent.patched_model.get_model = lambda: NS(commit_spec_state=commit)
    agent.spec_agent.async_sampling_logits = Mock(side_effect=AssertionError('TP follower must not sample'))

    @contextmanager
    def broadcast(anchors, extra, enable):
        assert enable and anchors.shape == (2,)
        anchors.copy_(torch.tensor([9, 3]))
        extra.num_rejected_tokens.copy_(torch.tensor([2, 0]))
        extra.last_token_indices.copy_(torch.tensor([1, 5]))
        extra.output_token_ids.copy_(torch.tensor([[2, 9, -1, -1], [3, -1, -1, -1]]))
        yield

    agent._broadcast_next_token = broadcast
    agent.spec_agent.post_broadcast = lambda *args: nullcontext()
    _execute(agent, batch)
    commit.assert_called_once()
    assert commit.call_args.args[1].tolist() == [43]
    assert commit.call_args.args[-1].tolist() == [2]
    assert len(agent.replies) == 1  # Only the preceding leader prefill
    assert agent.step_inputs.model_inputs.history_lengths.tolist() == [5, 2]


def test_direct_admission_and_cold_chunk_continuation():
    maker, _, _ = _maker(limit=8)
    long = _add(maker, 0, 15)
    first = maker._make_forward_inputs(True)
    _dispatch(maker, first)
    assert maker.has_pending_long_context_chunk()
    last = maker._make_forward_inputs(False)
    assert last['inputs'].is_last_chunk and last['inputs'].seq_length.tolist() == [7]
    _dispatch(maker, last)
    assert maker.running_seqs == [long]
    invalid = _add(maker, 1, 2, max_new_tokens=0)
    long = _add(maker, 2, 18)
    accepted = maker.scheduler.schedule_mixed_prefill(5, 2)
    assert accepted == [long] and long.kv_token_limit == 5
    assert invalid.status == MessageStatus.WAITING and invalid.num_blocks == 0


@pytest.mark.parametrize('spec', [False, True])
def test_zero_generation_legacy_turn_keeps_retained_table(monkeypatch, spec):
    maker, factory, strategy = _maker(spec)
    agent = _worker(monkeypatch, factory, spec, 1)
    maker.scheduler.cache_config.enable_mixed_prefill_decode = True
    zero = _add(maker, 0, 5, max_new_tokens=0)
    valid = _add(maker, 1, 4)
    payload = maker._make_forward_inputs(True)
    _dispatch(maker, payload)
    assert payload['running'] == [zero] and not maker.running_seqs
    reply = _execute(agent, payload)
    strategy.update_running([zero], reply, payload['inputs'], None)
    assert zero.num_new_tokens == 0 and zero.status == MessageStatus.STOPPED
    assert agent.step_inputs.model_inputs is None
    next_payload = maker._make_forward_inputs(True)
    _dispatch(maker, next_payload)
    _execute(agent, next_payload)
    assert maker.running_seqs == [valid]
    assert agent.step_inputs.model_inputs.history_lengths.tolist() == [4]


def test_ragged_worker_keeps_rectangular_history_and_routes(monkeypatch):
    maker, factory, _ = _maker(True)
    agent = _worker(monkeypatch, factory, True, 1)
    _add(maker, 0, 3, return_routed_experts=True)
    _add(maker, 1, 3)
    first = maker._make_forward_inputs(True)
    _dispatch(maker, first)
    _execute(agent, first)
    _add(maker, 2, 2)
    payload = maker._make_forward_inputs(False)
    _dispatch(maker, payload)
    spec = agent.spec_agent
    sample = spec.async_sampling_logits

    def pack(dense, extra, sampling):
        assert dense.seq_length.tolist() == [4, 4] and sampling.batch_size == 2
        layout = NS(restore=torch.tensor([[0, 1, 2, 2], [3, 3, 3, 3]]))
        return (dense.clone(input_ids=dense.input_ids[:, [0, 1, 2, 4]], seq_length=torch.tensor([3, 1])),
                extra.clone(verification_layout=layout))

    async def verify(inputs, extra, sampling):
        if not inputs.is_decoding:
            return await sample(inputs, extra, sampling)
        assert extra.target_logits.shape[0] == 4
        return extra.clone(num_rejected_tokens=torch.tensor([2, 3]), next_token_ids=torch.tensor([5, 8]),
                           last_token_indices=torch.tensor([1, 3]), verification_layout=None,
                           output_token_ids=torch.tensor([[3, 5, -1, -1], [8, -1, -1, -1]]))

    spec.prepare_mixed_verification = pack
    spec.async_sampling_logits = verify
    reply = _execute(agent, payload)
    assert agent.forwarded[-1].seq_length.tolist() == [3, 1, 2]
    assert agent.step_inputs.model_inputs.seq_length.tolist() == [4, 4, 4]
    assert agent.step_inputs.model_inputs.history_lengths.tolist() == [5, 4, 2]
    assert reply.all_routed_experts.size(0) == 10
    assert reply.all_routed_experts[-2:].flatten().tolist() == [3, 3]


def test_gate2_prefetch_five_blocks_drains_before_exclusive_prompt(monkeypatch):
    maker, factory, strategy = _maker(blocks=5, limit=64, budget=12)
    agent = _worker(monkeypatch, factory, False, 1)
    loop = object.__new__(EngineLoop)
    loop.scheduler = maker.scheduler
    loop.seq_strategy = strategy
    loop.config = NS(num_speculative_tokens=None, enable_metrics=False)
    assert maker.config.prefill_interval == 16
    d = _add(maker, 0, 3, max_new_tokens=17)
    batch = maker._make_forward_inputs(True)
    a = _add(maker, 1, 180, max_new_tokens=1)
    b = _add(maker, 2, 212, max_new_tokens=0)
    completed = set()
    overlap = []
    for step in range(48):
        if batch is None:
            batch = maker._make_forward_inputs(maker.do_prefill())
        assert batch is not None, (step, a.num_history_ids, b.num_history_ids, overlap)
        _dispatch(maker, batch)
        maker._last_forward_kind = maker._forward_kind(batch['inputs'], batch['delta'])
        # One-step prefetch must see the queued rows before their latest tokens.
        ahead = maker._make_forward_inputs(maker.do_prefill(), enable_empty=True)
        if maker.long_context_chunker.enabled() and maker.mixed_chunks:
            overlap.append(step)
        reply = _execute(agent, batch)
        responses = loop._finish_forward_output(reply, batch['running'], batch['inputs'], batch['delta'])
        completed.update(sid for sid, out in responses.items() if out.finish)
        maker.preempt_invalid_decode_seqs()
        if len(completed) == 3:
            break
        batch = ahead
    assert completed == {0, 1, 2}
    assert [s.num_new_tokens for s in (d, a, b)] == [17, 1, 0]
    assert not overlap and not maker.has_pending_long_context_chunk()
    print('five-block completion steps', step + 1)


def test_gate2_drain_only_excludes_new_arrivals_until_waiter_runs():
    maker, _, _ = _maker(budget=12, limit=64)
    _start(maker)
    a = _add(maker, 1, 39)
    _dispatch(maker, maker._make_forward_inputs(False))
    b = _add(maker, 2, 212, max_new_tokens=0)
    c = _add(maker, 3, 3)
    maker._mixed_rounds = maker.config.prefill_interval
    for _ in range(5):
        batch = maker._make_forward_inputs(True)
        if b in batch['running']:
            assert not maker.mixed_chunks and maker.long_context_chunker.seq is b
            break
        assert batch['running'][-1] is a
        _dispatch(maker, batch)
        assert c.status == MessageStatus.WAITING
    else:
        pytest.fail('The deferred waiter did not receive the next standalone turn')


def test_gate2_shifted_boundary_is_private():
    maker, _, _ = _maker(True, prefix=True, budget=64, method='eagle3')
    _start(maker)
    a, b = [maker.scheduler.add_session(i).add_sequence([2] * 64 + [i]) for i in (7, 9)]
    assert a.prefill_input_shift == 1 and a.prefix_cache.recompute_overlap.recompute_blocks == 1
    assert not a._seq_meta.prefix_cache_token_lookahead
    first = maker._make_forward_inputs(False)
    assert first['inputs'].seq_length.tolist() == [32, 32]
    _dispatch(maker, first)
    pages = first['inputs'].block_offsets[:, 0].tolist()
    assert pages[0] != pages[1]
    second = maker._make_forward_inputs(False)
    inputs = second['inputs']
    assert inputs.history_lengths.tolist() == inputs.seq_length.tolist() == [32, 32]
    assert inputs.prefill_next_token_ids.tolist() == [7, 9]
    print('concurrent shifted pages', pages, inputs.block_offsets[:, 0].tolist())
    assert inputs.block_offsets[:, 0].tolist() == pages
    assert b.prefix_cache.trie_cursor.prefix_len == 0
    assert not b.prefix_cache.recompute_overlap.trie_block_map


@pytest.mark.parametrize('method', ['eagle3', 'dflash'])
def test_gate2_partial_recompute_retains_fresh_page(method):
    maker, _, _ = _maker(True, prefix=True, budget=32, method=method)
    _start(maker)
    sched = maker.scheduler
    cached = sched.add_session(1).add_sequence([2] * 128 + [7])
    sched.block_manager.allocate(cached)
    sched.block_trie.allocate(cached)
    cached.state.stop()
    seq = sched.add_session(2).add_sequence([2] * 128 + [9])
    first = maker._make_forward_inputs(False)
    assert first['inputs'].seq_length.tolist() == [32] and seq.num_history_ids == 64
    overlap = seq.prefix_cache.recompute_overlap
    assert overlap.recompute_blocks == 1 and overlap.fresh_block_range == range(1, 2)
    page = seq.logical_blocks[1]
    assert page != cached.logical_blocks[1]
    _dispatch(maker, first)
    second = maker._make_forward_inputs(False)
    assert second['inputs'].history_lengths.tolist() == [96]
    assert seq.logical_blocks[1] == page
    if seq.prefill_input_shift:
        assert not overlap.trie_block_map and seq.prefix_cache.trie_cursor.prefix_len == 64
    else:
        assert overlap.trie_block_map[1] == cached.logical_blocks[1]
    assert overlap.fresh_block_range is None
    print('partial recompute', method, 'shared/private', cached.logical_blocks[1], page)


@pytest.mark.parametrize('last_only', [False, True])
def test_gate2_stateful_checkpoint_chain(last_only):
    maker, _, _ = _maker(prefix=True, stateful=True, floor=128, budget=8192, limit=8192)
    maker.scheduler.seq_meta.prefill_save_last_only = last_only
    seq = _add(maker, 0, 8200)
    assert seq._seq_meta.prefill_save_alignment == 1024
    sizes = []
    for _ in range(5):
        payload = maker._make_forward_inputs(True)
        sizes.append(payload['inputs'].input_ids.numel())
        _dispatch(maker, payload)
        if seq in maker.running_seqs:
            break
    print('stateful alignment chain', last_only, sizes)
    assert sum(sizes) == 8200 and min(sizes) >= 128 and sizes[-1] >= 128


def test_gate2_mixed_tail_absorption():
    maker, _, _ = _maker(budget=128, limit=1024, floor=128)
    _start(maker)
    seq = _add(maker, 1, 200)
    sizes = []
    for _ in range(4):
        batch = maker._make_forward_inputs(False)
        sizes.append(batch['inputs'].seq_length.item())
        _dispatch(maker, batch)
        if seq in maker.running_seqs:
            break
    print('mixed fixed-budget chain', sizes)
    assert sizes == [64, 136] and not maker.mixed_chunks


def test_gate2_pending_context_skip_is_per_row():
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
    maker, _, _ = _maker(True, floor=128)
    _start(maker)
    rows = [_add(maker, i, n) for i, n in enumerate([200, 96, 2], 1)]
    rows[0].kv_token_limit = rows[1].kv_token_limit = 64
    mixed = pack_mixed_model_inputs(_dense(1, 4), maker.create_mixed_prefill_inputs(rows, 1))
    assert mixed.prefill_layout.remaining == (136, 32, 0)
    agent = object.__new__(SpecModelAgent)
    agent.proposer = _Block()
    agent.cache_config = maker.scheduler.cache_config
    agent.cache_engine = object()
    agent.num_spec_tokens = 3
    agent.proposer.skip_nonfinal_context = True
    agent.proposer.materialize_context = Mock()
    extra = ARSpecExtraInputs(num_rejected_tokens=torch.tensor([1, 0]),
                              target_hidden_states=mixed.input_ids.unsqueeze(-1))
    emit, _ = agent._prepare_mixed_block_inputs(mixed, extra)
    assert emit.seq_length.tolist() == [4, 2]
    agent.proposer.materialize_context.assert_called_once()
    pending, features, _ = agent.proposer.materialize_context.call_args.args
    assert pending.seq_length.tolist() == [64]
    assert pending.input_ids.eq(3).all() and features.target_hidden_states.eq(3).all()


def test_gate2_exhausted_kv_scheduling_time(monkeypatch):
    from lmdeploy.pytorch.paging import prefill_scheduler
    calls = 0
    original = prefill_scheduler._PrefillAdmissionAttempt.run

    def count(attempt):
        nonlocal calls
        calls += 1
        return original(attempt)

    maker, _, _ = _maker(blocks=32, limit=8192, budget=64)
    _add(maker, 0, 32 * 64 - 16)
    _dispatch(maker, maker._make_forward_inputs(True))
    assert maker.scheduler.block_manager.get_num_free_gpu_blocks() == 0
    monkeypatch.setattr(prefill_scheduler._PrefillAdmissionAttempt, 'run', count)
    times = {}
    start = 1
    for size in (100, 500, 1000):
        for i in range(start, size + 1):
            _add(maker, i, 16)
        start = size + 1
        samples = []
        for _ in range(3):
            begin = perf_counter()
            batch = maker._make_forward_inputs(False)
            samples.append(perf_counter() - begin)
            assert batch['inputs'] is None and batch['delta'] is not None
        times[size] = median(samples)
    print('exhausted KV median ms', {n: round(t * 1000, 3) for n, t in times.items()}, 'attempts', calls)
    assert times[1000] < 0.025
    assert times[1000] / max(times[100], 1e-4) < 16
    assert calls == 9


def _saturated_history():
    maker, _, _ = _maker(max_batches=64, limit=8192, blocks=63 * 257 + 809, budget=0)
    sched = maker.scheduler
    for i in range(63):
        seq = _add(maker, i, 16385)
        seq.set_step(16384)
        sched.block_manager.allocate(seq, 16)
        seq.state.activate()
        seq.state.activate()
        maker.running_seqs.append(seq)
    assert sched.block_manager.get_num_free_gpu_blocks() == 809
    waiting = _add(maker, 63, 16)
    assert compute_mixed_prefill_budget(maker.running_seqs, waiting) == 0
    sched.schedule_running = Mock(wraps=sched.schedule_running)
    return maker, waiting


def test_gate2_overdue_prefill_with_zero_dynamic_budget():
    maker, waiting = _saturated_history()
    sched = maker.scheduler
    for step in range(1, 18):
        batch = maker._make_forward_inputs(maker.do_prefill())
        assert sched.schedule_running.call_count == step
        if waiting in batch['running']:
            print('zero-budget admission at step', step)
            assert batch['inputs'].seq_length.tolist() == [16]
            return
        _dispatch(maker, batch)
    pytest.fail('Prefill starved past its interval despite spare slots and KV')


@pytest.mark.parametrize('active_rows,dp', [((), 2), ((), 1), ((0, 2), 2)])
def test_gate2_ar_draft_physical_rows(monkeypatch, active_rows, dp):
    from lmdeploy.pytorch.engine.model_agent.dp_utils import DPForwardMeta
    from lmdeploy.pytorch.model_inputs import DPMeta, PrefillLayout
    from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    maker, factory, _ = _maker(True)
    rows = [_add(maker, i, 5, max_new_tokens=int(i in active_rows)) for i in range(3)]
    maker.scheduler.schedule(is_prefill=True)
    inputs = maker.create_model_inputs(rows, True)
    assert inputs.prefill_layout == PrefillLayout((5, 5, 5), active_rows, (0, 0, 0))
    agent = _worker(monkeypatch, factory, True, 1, ar_draft=True)
    spec = agent.spec_agent
    spec.rank = 0
    spec.get_proposal_method = lambda: ProposalMethod.AUTOREGRESSIVE
    spec.proposer.model = agent.patched_model = NS(update_inputs=lambda x: x, get_meta=lambda: NS(),
                                                  get_model=lambda: NS())
    if dp > 1:
        agent.cache_config.enable_mixed_prefill_decode = True
        agent.dist_config = NS(world_size=2)
        agent.dist_ctx.cpu_group = None
        agent.state = NS(is_sleeping=False)
        agent.enable_microbatch = False
        agent._dp_schedule_round = 0
        peer = DPForwardMeta(True, False, 4, False, 1, 64, draft_num_tokens=4, num_decode_seqs=1)

        class Gather:
            def __init__(self, values, *args, **kwargs):
                self.values = torch.tensor([values, peer.values(is_spec_enabled=True, is_microbatch_enabled=False,
                                                                is_mixed_enabled=True)])

            async def async_wait(self):
                return self.values

        monkeypatch.setattr(worker, 'DistGatherScalar', Gather)
        monkeypatch.setattr(DPMeta, 'build', staticmethod(lambda n, sizes: DPMeta(dp_token_counts=tuple(sizes))))
        inputs, _ = asyncio.run(agent._prepare_dp_v1(inputs))
        assert inputs.dp_meta.dp_draft_num_tokens == [15, 4]

    extra = ARSpecExtraInputs(next_token_ids=torch.tensor([2, 3, 4]), num_rejected_tokens=torch.zeros(3).long(),
                              last_token_indices=torch.tensor([4, 9, 14]), output_token_ids=torch.ones(3, 1).long(),
                              target_hidden_states=torch.ones(1, 15, 4))
    draft, extra = spec._prepare_inputs_from_main(inputs, extra)
    draft.state_offsets = torch.tensor([9, 10, 11])
    seen = []

    def forward(x):
        seen.append(x)
        return {}

    async def outputs(out, x, extra=None, **kwargs):
        ids = torch.arange(len(x.seq_length)) + 5
        return ids[:, None], ids.tolist(), ids.view(1, -1, 1).expand(1, -1, 4)

    spec._forward_impl = forward
    spec.proposer.get_outputs = outputs
    result = asyncio.run(spec._async_autoregressive_model_forward(draft, extra, None))
    physical = [x.input_ids.numel() for x in seen]
    print('AR draft', dp, active_rows, physical)
    if dp == 1:
        assert physical == [15]
    else:
        assert physical == [15, max(1, len(active_rows)), max(1, len(active_rows))]
        assert [x.dp_meta.dp_token_counts[0] for x in seen] == physical
        for x in seen[1:]:
            assert x.is_dummy == (not active_rows)
            if not active_rows:
                assert x.block_offsets.count_nonzero() == 0 and x.history_lengths.tolist() == [0]
                assert x.state_offsets.tolist() == [-1] and x.target_position_ids is None
                assert x.seq_length.tolist() == [1] and x.target_hidden_states.shape == (1, 1, 4)
    if active_rows:
        assert seen[1].input_ids.tolist() == [[5, 7]] and seen[1].model_metas == [5, 7]
        assert seen[1].target_hidden_states[0, :, 0].tolist() == [5, 7]
        assert result.output_draft_token_ids.shape == (2, 3)
    else:
        assert result.output_draft_token_ids.shape == (3, 3)
        assert result.output_draft_token_ids.count_nonzero() == 0


@pytest.mark.parametrize('exclusive', [False, True])
def test_gate2_reclaim_waits_for_quiescent_boundary(exclusive):
    """Inject conflicting owners directly to exercise the defensive reclaim
    paths."""
    maker, _, _ = _maker(blocks=2, limit=64, budget=64)
    sched = maker.scheduler
    n = 1 if exclusive else 2
    queued = []
    for i in range(n):
        seq = _add(maker, i, 100)
        queued.append(seq)
        assert sched.schedule_mixed_prefill(64, 1) == [seq]
        _dispatch(maker, dict(running=[seq], inputs=maker.create_mixed_prefill_inputs([seq], 0)))
    if exclusive:
        owner = _add(maker, 2, 100, max_new_tokens=0)
        assert sched.schedule(is_prefill=True).running == [owner]
        maker.long_context_chunker.set_seq(owner)
        _dispatch(maker, dict(running=[owner], inputs=maker.create_model_inputs_long_context(owner, 64)))
    else:
        owner = queued[0]
    assert sched.block_manager.get_num_free_gpu_blocks() == 0
    assert maker._make_forward_inputs(True, enable_empty=True) is None
    assert all(s.status == MessageStatus.RUNNING and s.num_blocks == 1 for s in queued)
    payload = maker._make_forward_inputs(True, enable_empty=False)
    assert payload['running'] == [owner]
    assert payload['inputs'].is_last_chunk and owner.num_blocks == 2
    victim = queued[-1]
    assert victim.status == MessageStatus.WAITING and victim.num_blocks == 0
    assert victim.num_history_ids == 0 and victim.seq_id not in maker.mixed_chunks.keys


@pytest.mark.parametrize('remaining,floor,skip', [(136, 128, True), (32, 128, False), (136, 144, False)])
@pytest.mark.parametrize('method', ['dflash', 'dspark'])
def test_gate2_single_nonfinal_draft_context(remaining, floor, skip, method):
    from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    maker, _, _ = _maker(True, floor=floor)
    inputs = maker.create_model_inputs_long_context(_add(maker, 0, remaining + 64), 64)
    cache = NS(cache_config=maker.scheduler.cache_config)
    cfg = NS(num_speculative_tokens=3, mask_token_id=0, dspark=NS(draft_query_len=3))
    proposer = (DFlash if method == 'dflash' else DSpark)(cfg, device='cpu')
    proposer.skip_nonfinal_context = True
    proposer._materialize_context = Mock()
    extra = ARSpecExtraInputs(next_token_ids=torch.zeros(1).long(), target_hidden_states=torch.ones(1, 64, 4))
    proposer.materialize_context(inputs, extra, cache)
    assert proposer._materialize_context.call_count == int(not skip)
    # A peer may force a padded query on this otherwise context-only rank.
    proposer._forward = Mock(return_value=dict(hidden_states=torch.zeros(1, 4, 4),
                                              draft_token_ids=torch.zeros(1, 3).long()))
    proposer.get_logits = Mock(return_value=torch.zeros(1, 3, 4))
    asyncio.run(proposer.propose_block(inputs, extra, cache))
    assert proposer._materialize_context.call_count == 2 * int(not skip)


def test_gate2_prefix_hit_absorbs_tail_within_physical_room():
    maker, _, _ = _maker(prefix=True, budget=128, limit=1024, floor=128)
    _start(maker)
    sched = maker.scheduler
    cached = sched.add_session(1).add_sequence([2] * 64 + [3])
    sched.block_manager.allocate(cached)
    sched.block_trie.allocate(cached)
    cached.state.stop()
    waiting = sched.add_session(2).add_sequence([2] * 200)
    batch = maker._make_forward_inputs(False)
    assert batch['running'][-1] is waiting and waiting.num_history_ids == 64
    assert batch['inputs'].prefill_layout.lengths == (136,)
    assert batch['inputs'].prefill_layout.final_rows == (0,)


def test_gate2_tail_borrowing_never_exceeds_physical_room():
    maker, _, _ = _maker(budget=128, limit=129, floor=128)
    _start(maker)
    _add(maker, 1, 200)
    first = maker._make_forward_inputs(False)
    _dispatch(maker, first)
    second = maker._make_forward_inputs(False)
    assert second['inputs'].seq_length.tolist() == [128]
    assert second['inputs'].prefill_layout.remaining == (8,)
    assert not second['inputs'].prefill_layout.final_rows


def test_gate2_bounded_scan_preserves_eviction_candidates(monkeypatch):
    from lmdeploy.pytorch.paging import prefill_scheduler as policy
    maker, _, _ = _maker()
    waiting = [_add(maker, i, 4) for i in range(100)]
    owner = waiting[-1]
    maker.scheduler.block_manager.allocate(owner)
    attempts = []

    def skip(attempt):
        attempts.append(attempt.seq.seq_id)
        # Reclamation may use allocated waiters outside the bounded scan.
        assert list(attempt._evictable_sequences()) == [owner]
        return policy._PrefillAdmissionResult.skip()

    monkeypatch.setattr(policy._PrefillAdmissionAttempt, 'run', skip)
    assert not maker.scheduler.schedule_mixed_prefill(128, 2)
    assert attempts == [seq.seq_id for seq in waiting[:64]]


def test_gate2_cancel_deferred_waiter_reopens_admission():
    maker, _, _ = _maker(budget=12, limit=64)
    _start(maker)
    a = _add(maker, 1, 100)
    _dispatch(maker, maker._make_forward_inputs(False))
    b = _add(maker, 2, 212, max_new_tokens=0)
    c = _add(maker, 3, 3)
    maker._mixed_rounds = maker.config.prefill_interval
    _dispatch(maker, maker._make_forward_inputs(True))
    assert maker.mixed_chunks.deferred_waiter is b
    maker.scheduler.stop_session(b.session_id)
    batch = maker._make_forward_inputs(True)
    assert batch['running'][1:] == [a, c]
    assert maker.mixed_chunks.deferred_waiter is None


def test_gate2_reject_mismatched_draft_count_before_forward(monkeypatch):
    from lmdeploy.pytorch.model_inputs import DPMeta
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    _, factory, _ = _maker(True)
    agent = _worker(monkeypatch, factory, True, 1, ar_draft=True).spec_agent
    agent.rank = 0
    agent.proposer.model = NS(get_meta=lambda: NS(), update_inputs=lambda x: x)
    inputs = _dense(2, 1)
    inputs.dp_meta = DPMeta(dp_batches=[1, 1])
    extra = ARSpecExtraInputs(last_token_indices=torch.arange(2))
    monkeypatch.setattr(DPMeta, 'build', staticmethod(lambda n, counts: DPMeta(dp_token_counts=tuple(counts))))
    with pytest.raises(AssertionError, match='physical DP plan'):
        asyncio.run(agent._async_autoregressive_model_forward(inputs, extra, None))
    assert not agent.shifted
    inputs.dp_meta = DPMeta(dp_batches=[2, 1], dp_num_decode_seqs=(1, 1), dp_num_final_prefill_seqs=(0, 0))
    with pytest.raises(AssertionError, match='expected 1 tokens, got 2'):
        asyncio.run(agent._async_autoregressive_model_forward(inputs, extra, None))
    assert len(agent.shifted) == 1


@pytest.mark.parametrize('mixed_enabled', [False, True])
def test_long_context_final_chunk_layout_and_worker_merge(monkeypatch, mixed_enabled):
    from lmdeploy.pytorch.spec_decode.block_parallel import has_query

    maker, factory, _ = _maker(limit=64)
    maker.config.enable_mixed_prefill_decode = mixed_enabled
    # repetition_penalty makes the seq ineligible for mixed batching so it exercises LongContextChunker.
    seq = _add(maker, 1, 90, max_new_tokens=8, repetition_penalty=1.2 if mixed_enabled else 1.0)
    first = maker._make_forward_inputs(True)
    assert first['inputs'].is_chunk and not first['inputs'].is_last_chunk
    assert first['inputs'].prefill_layout.final_rows == ()
    assert first['inputs'].draft_batch_size() == 0
    assert not has_query(first['inputs'])
    _dispatch(maker, first)
    agent = _worker(monkeypatch, factory, False, 1)
    _execute(agent, first)

    final = maker._make_forward_inputs(False)
    assert final['inputs'].is_chunk and final['inputs'].is_last_chunk
    if mixed_enabled:
        assert final['inputs'].prefill_layout.final_rows == (0,)
    assert final['inputs'].draft_batch_size() == 1
    assert has_query(final['inputs'])
    _dispatch(maker, final)
    _execute(agent, final)
    assert agent.step_inputs.model_inputs is not None
    assert agent.step_inputs.model_inputs.seq_length.numel() == 1
    assert maker.running_seqs == [seq]

    decode = maker._make_forward_inputs(False)
    assert decode['inputs'] is None and decode['running'] == [seq]
    _dispatch(maker, decode)
    _execute(agent, decode)

    direct = _add(maker, 2, 10, max_new_tokens=4)
    maker.scheduler.block_manager.allocate(direct)
    direct_final = maker.create_model_inputs_long_context(direct, 10)
    direct_final.is_last_chunk = True
    assert direct_final.prefill_layout.final_rows == (0,)
    assert direct_final.draft_batch_size() == 1
    assert has_query(direct_final)

    zero = _add(maker, 3, 10, max_new_tokens=0)
    maker.scheduler.block_manager.allocate(zero)
    zero_final = maker.create_model_inputs_long_context(zero, 10)
    zero_final.is_last_chunk = True
    assert zero_final.prefill_layout.final_rows == ()
    assert zero_final.draft_batch_size() == 0
    assert not has_query(zero_final)


def test_scoring_prefill_has_no_draft_query():
    from lmdeploy.pytorch.model_inputs import PrefillLayout
    from lmdeploy.pytorch.spec_decode.block_parallel import has_query

    inputs = ModelInputs(
        input_ids=torch.zeros((1, 4), dtype=torch.long),
        seq_length=torch.tensor([4]),
        history_lengths=torch.tensor([0]),
        block_offsets=torch.zeros((1, 1), dtype=torch.long),
        is_decoding=False,
        num_ignored_history=torch.tensor([0]),
        max_q_seqlen=4,
        max_kv_seqlen=4,
        sum_kv_seqlen=4,
        logits_indices=torch.arange(4),
        seq_logit_length=torch.tensor([4]),
        prefill_layout=PrefillLayout((4,), (0,), (0,)),
    )
    assert inputs.draft_batch_size() == 0
    assert not has_query(inputs)


def _run_spec_prefetch(maker, agent, strategy, batch, requests):
    """Exercise the one-step overlap, including retirement of the last
    prefetched decode."""
    loop = object.__new__(EngineLoop)
    loop.scheduler, loop.seq_strategy = maker.scheduler, strategy
    loop.config = NS(num_speculative_tokens=agent.spec_agent.num_spec_tokens, enable_metrics=False)
    finished = set()
    trace = []
    for _ in range(24):
        if batch is None:
            batch = maker._make_forward_inputs(maker.do_prefill())
        assert batch is not None, ('stalled', trace)
        _dispatch(maker, batch)
        maker._last_forward_kind = maker._forward_kind(batch['inputs'], batch['delta'])
        ahead = maker._make_forward_inputs(maker.do_prefill(), enable_empty=True)
        trace.append(tuple((seq.num_history_ids, seq.num_blocks) for seq in requests))
        yield batch
        outputs = loop._finish_forward_output(_execute(agent, batch), batch['running'], batch['inputs'], batch['delta'])
        finished.update(key for key, out in outputs.items() if out.finish)
        maker.preempt_invalid_decode_seqs()
        if len(finished) == len(requests) and ahead is None:
            break
        batch = ahead
    assert finished == {s.session_id for s in requests}
    assert all(s.status == MessageStatus.STOPPED for s in requests)
    assert not maker.has_pending_long_context_chunk()
    print('completed steps', len(trace), 'history/pages', trace)


def test_v2_four_page_shifted_prefix_drain(monkeypatch):
    maker, factory, strategy = _maker(True, method='eagle3', prefix=True, blocks=4, limit=64, budget=60)
    agent = _worker(monkeypatch, factory, True, 1, ar_draft=True)
    sched = maker.scheduler
    assert sched.block_manager.get_num_free_gpu_blocks() == 4
    d = _add(maker, 0, 3, max_new_tokens=1)
    first = maker._make_forward_inputs(True)
    a = _add(maker, 1, 65, max_new_tokens=1)
    b = _add(maker, 2, 190, max_new_tokens=1)
    a.token_ids[64] = 7
    b.token_ids[:64] = 2
    b.token_ids[64] = 9
    assert a.token_ids.tolist() == [2] * 64 + [7]
    assert b.token_ids.tolist() == [2] * 64 + [9] + [3] * 125
    ancestor = None
    pinned = False
    for batch in _run_spec_prefetch(maker, agent, strategy, first, [d, a, b]):
        if batch is first:
            assert a.num_blocks == b.num_blocks == 1 and d.num_blocks == 2
        if ancestor is None and a.num_blocks and a.prefix_cache.trie_cursor.prefix_len == 64:
            ancestor = a.prefix_cache.trie_cursor
        if ancestor is not None and ancestor.children:
            pinned = True
    assert ancestor is not None and not pinned
    assert [s.num_new_tokens for s in (d, a, b)] == [1, 1, 1]
    for seq in (d, a, b):
        sched.end_session(seq.session_id)
    sched.block_trie.clear()
    assert sched.block_manager.get_num_free_gpu_blocks() == 4
    assert sched.block_manager.allocator.get_num_free_blocks() == 4


@pytest.mark.parametrize('common', [64, 128, 192])
def test_v2_shifted_rewind_at_actual_frontier(common):
    maker, _, _ = _maker(True, method='eagle3', prefix=True)
    sched = maker.scheduler
    a = sched.add_session(0).add_sequence([2] * common + [7])
    sched.block_manager.allocate(a)
    sched.block_trie.allocate(a)
    b = sched.add_session(1).add_sequence([2] * common + [9] + [3] * 64)
    sched.block_trie.match(b)
    print('frontier', common, 'matched', b.num_history_ids, 'fresh', b.prefix_cache.recompute_overlap.fresh_block_range)
    assert b.num_history_ids == common - 64
    boundary = common // 64 - 1
    assert b.prefix_cache.recompute_overlap.fresh_block_range == range(boundary, boundary + 1)
    assert all(a.logical_blocks[i] == b.logical_blocks[i] for i in range(boundary))
    sched.block_manager.allocate(b)
    private = b.logical_blocks[boundary]
    for history in (common - 64, common, common + 64):
        b.set_step(history)
        sched.block_trie.allocate(b)
        assert b.logical_blocks[boundary] == private != a.logical_blocks[boundary]
        assert b.prefix_cache.trie_cursor.prefix_len == common - 64
        assert not a.prefix_cache.trie_cursor.children
    c = sched.add_session(2).add_sequence([2] * common + [9] + [3] * 64)
    sched.block_trie.match(c)
    assert c.num_history_ids == common - 64


@pytest.mark.parametrize('limit', [64, 256])
def test_v2_speculative_preallocation_fits_session(monkeypatch, limit):
    from lmdeploy.pytorch.engine.engine import Engine
    maker, factory, strategy = _maker(True, blocks=5, limit=limit, num_spec_tokens=5)
    sched = maker.scheduler
    engine = NS(cache_config=sched.cache_config, scheduler_config=sched.scheduler_config,
                engine_strategy=maker.engine_strategy, specdecode_config=factory.specdecode_config)
    assert Engine._get_max_session_len(engine) == 256
    assert maker.engine_strategy.get_prealloc_size(True) == 96
    assert maker.engine_strategy.get_num_required_tokens() == 12
    seq = _add(maker, 0, 225, max_new_tokens=1)
    agent = _worker(monkeypatch, factory, True, 1, ar_draft=True)
    reserve = Mock(wraps=sched.reserve_long_context_chunk)
    sched.reserve_long_context_chunk = reserve
    first = maker._make_forward_inputs(True)
    chunks = []
    for batch in _run_spec_prefetch(maker, agent, strategy, first, [seq]):
        if batch['inputs'] is not None:
            chunks.append(batch['inputs'].input_ids.numel())
    assert chunks == ([64, 64, 64, 33] if limit == 64 else [225])
    if limit == 64:
        sizes = [c.kwargs['prealloc_size'] for c in reserve.call_args_list if c.kwargs['is_last_chunk']]
        assert sizes == [96, 12]
    assert seq.num_blocks == 4 and seq.num_new_tokens == 1


@pytest.mark.parametrize('blocks,expected', [(6, True), (5, False)])
def test_v2_single_mixed_preallocation_fallback(blocks, expected):
    maker, _, _ = _maker(True, blocks=blocks, budget=256, limit=1024, num_spec_tokens=5)
    decode = _start(maker)
    seq = _add(maker, 1, 225, max_new_tokens=1)
    batch = maker._make_forward_inputs(False)
    assert (batch['inputs'] is not None) == expected
    assert batch['running'] == (decode + [seq] if expected else decode)
    assert seq.num_blocks == (4 if expected else 0)
    assert seq.status == (MessageStatus.READY if expected else MessageStatus.WAITING)


def test_v2_microbatch_dummy_draft_graph_width(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent.dp_utils import DPForwardMeta
    from lmdeploy.pytorch.engine.model_agent.inputs_maker import DPForwardInputsMaker
    from lmdeploy.pytorch.model_inputs import DPMeta
    from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
    maker, factory, _ = _maker(True, method='eagle3')
    agent = _worker(monkeypatch, factory, True, 1, ar_draft=True)
    agent.dist_config = agent.dist_ctx.dist_config = NS(dp=2, world_size=2, enable_microbatch=True)
    agent.dist_ctx.cpu_group = None
    agent.cache_config = maker.scheduler.cache_config
    agent.enable_microbatch = True
    agent.enable_microbatch_decode_batchsize_threshold = 2
    agent.state = NS(is_sleeping=False)
    agent._dp_schedule_round = 0
    agent.make_dummy_meta = None
    spec = agent.spec_agent
    spec.rank = 0
    spec.get_proposal_method = lambda: ProposalMethod.AUTOREGRESSIVE
    graph = NS(padding_batch_size=None)
    agent.patched_model = NS(update_inputs=lambda x: x, get_meta=lambda: NS(), get_model=lambda: NS())
    spec.proposer.model = NS(update_inputs=lambda x: x, get_meta=lambda: graph)
    dummy = object.__new__(DPForwardInputsMaker)
    dummy.dist_ctx, dummy.model_agent = agent.dist_ctx, agent
    dummy.model_config = NS(vocab_size=64)
    dummy.cache_config = agent.cache_config
    dummy.inputs_strategy = factory.build_model_inputs_strategy()
    dummy.device = 'cpu'
    inputs = dummy._make_dummy_forward_inputs()['inputs']
    assert inputs.is_dummy and inputs.input_ids.numel() == 8
    peer = DPForwardMeta(True, False, 4, False, 1, 64, draft_num_tokens=4, num_decode_seqs=1)

    class Gather:
        def __init__(self, values, *args, **kwargs):
            self.values = torch.tensor([values, peer.values(is_spec_enabled=True, is_microbatch_enabled=True,
                                                            is_mixed_enabled=True)])

        async def async_wait(self):
            return self.values

    monkeypatch.setattr(worker, 'DistGatherScalar', Gather)
    monkeypatch.setattr(DPMeta, 'build', staticmethod(lambda n, counts: DPMeta(dp_token_counts=tuple(counts))))
    inputs, _ = asyncio.run(agent._prepare_dp_v1(inputs))
    assert inputs.dp_meta.dp_batches == [2, 1] and inputs.global_is_decoding()
    extra = ARSpecExtraInputs(next_token_ids=torch.tensor([0, 0]), num_rejected_tokens=torch.zeros(2).long(),
                              last_token_indices=torch.tensor([3, 7]), output_token_ids=torch.zeros(2, 4).long(),
                              target_hidden_states=torch.zeros(1, 8, 3))
    draft, extra = spec._prepare_inputs_from_main(inputs, extra)
    calls = []

    def forward(x):
        calls.append((x.input_ids.numel(), graph.padding_batch_size, x.dp_meta.dp_batches, x.dp_meta.dp_token_counts))
        return {}

    spec._forward_impl = forward
    asyncio.run(spec._async_autoregressive_model_forward(draft, extra, None))
    print('draft passes', calls)
    assert calls == [(8, 2, [2, 1], (8, 4)), (1, 1, [1, 1], (1, 1)), (1, 1, [1, 1], (1, 1))]
    assert inputs.dp_meta.dp_batches == [2, 1]


@pytest.mark.parametrize('interval', [1, 16])
def test_v2_fair_zero_budget_under_continuous_exclusive_arrivals(interval):
    maker, compatible = _saturated_history()
    maker.config.prefill_interval = interval
    seen = []
    for step in range(1, 35):
        _add(maker, 100 + step, 4, max_new_tokens=0)
        batch = maker._make_forward_inputs(maker.do_prefill())
        _dispatch(maker, batch)
        if batch['inputs'] is None:
            continue
        seq = batch['running'][-1]
        seen.append((step, seq is compatible))
        seq.finish()
        if any(mixed for _, mixed in seen) and any(not mixed for _, mixed in seen):
            break
    print('admissions (step, compatible)', seen)
    assert sorted(mixed for _, mixed in seen) == [False, True]
    assert seen[-1][0] <= interval + 1


def test_v2_one_free_page_admits_smaller_waiter():
    maker, _, _ = _maker(blocks=2, budget=256, limit=1024)
    decode = _start(maker)
    assert maker.scheduler.block_manager.get_num_free_gpu_blocks() == 1
    large = _add(maker, 1, 129)
    small = _add(maker, 2, 16)
    batch = maker._make_forward_inputs(False)
    print('admission', [s.session_id for s in batch['running']])
    assert batch['running'] == decode + [small]
    assert large.status == MessageStatus.WAITING and not large.num_blocks
    assert small.num_blocks == 1


def test_v2_multi_prompt_protected_tails():
    maker, _, _ = _maker(budget=128, limit=1024, floor=128)
    _start(maker)
    prompts = [_add(maker, 1, 256), _add(maker, 2, 200)]
    sizes = [[], []]
    for _ in range(10):
        batch = maker._make_forward_inputs(False)
        inputs = batch['inputs']
        for row, size in zip(batch['running'][inputs.num_decode_seqs:], inputs.prefill_layout.lengths):
            sizes[prompts.index(row)].append(size)
        _dispatch(maker, batch)
        if not maker.mixed_chunks:
            break
    print('protected tail chains', sizes)
    assert sizes[1] == [64, 136] and sum(sizes[0]) == 256
    assert sizes[0][-1] >= 128 and not maker.mixed_chunks


def test_v2_soft_budget_documented():
    parser = argparse.ArgumentParser()
    ArgumentHelper.mixed_prefill_decode(parser)
    for text in (parser.format_help(), PytorchEngineConfig.__doc__):
        text = ' '.join(text.lower().split())
        assert 'soft' in text and '2 *' in text and 'max_prefill_token_num' in text


def test_v2_lone_prompt_detaches_canonical_ancestor_and_replays_once():
    # Inject a valid non-shifted, private overlap. Its child holds a trie
    # reference beneath a different canonical page until we release the owner.
    maker, _, _ = _maker(blocks=3, prefix=True, limit=128)
    sched = maker.scheduler
    cached = _add(maker, 1, 65)
    sched.block_manager.allocate(cached)
    sched.block_trie.allocate(cached)
    root_page = cached.prefix_cache.trie_cursor
    sched.end_session(cached.session_id)

    seq = _add(maker, 2, 160)
    seq.token_ids[:64] = 2
    seq.kv_token_limit = 128
    sched.block_manager.allocate(seq)
    sched.block_trie.allocate(seq, token_limit=128)
    assert root_page.children and seq.logical_blocks[0] != root_page.block_id
    seq.state.activate()
    _dispatch(maker, dict(running=[seq], inputs=maker.create_mixed_prefill_inputs([seq], 0)))
    assert maker._make_forward_inputs(True, enable_empty=True) is None
    assert seq.num_history_ids == 128 and root_page.children
    retry = maker._make_forward_inputs(True)
    assert retry['running'] == [seq] and not maker.mixed_chunks
    assert seq.num_history_ids == 0 and not root_page.children
    _dispatch(maker, retry)
    final = maker._make_forward_inputs(True)
    assert final['inputs'].is_last_chunk and final['inputs'].seq_length.tolist() == [32]
    assert seq.num_blocks == 3


def test_v2_impossible_lone_prompt_only_fails_its_own_request():
    from lmdeploy.messages import ResponseType
    from lmdeploy.pytorch.engine.engine_loop import build_runable_event

    maker, _, _ = _maker(blocks=1, limit=64)
    seq = _add(maker, 1, 90)
    seq.resp.type = ResponseType.SUCCESS
    assert maker.scheduler.schedule_mixed_prefill(64, 1) == [seq]
    _dispatch(maker, dict(running=[seq], inputs=maker.create_mixed_prefill_inputs([seq], 0)))
    assert maker._make_forward_inputs(True, enable_empty=True) is None
    assert seq.num_blocks == 1 and seq.status == MessageStatus.RUNNING
    loop = object.__new__(EngineLoop)
    loop.inputs_maker = maker
    loop.req_manager = Mock()
    loop.has_runable_event = build_runable_event(maker.scheduler, maker.has_pending_long_context_chunk)
    loop.has_runable_event.set()
    assert loop.has_runable_event.event.is_set()
    loop._sleep_requested = False
    assert asyncio.run(loop._main_loop_try_send_next_inputs()) == (None, None)
    loop.req_manager.response.assert_called_once_with(seq.resp)
    assert seq.resp.type == ResponseType.OUT_OF_MEMORY and loop.forward_started_at is None
    assert seq.status == MessageStatus.STOPPED and not seq.num_blocks
    assert not maker.has_pending_long_context_chunk()
    assert not loop.has_runable_event.has_unfinished()
    assert not loop.has_runable_event.event.is_set()
    other = _add(maker, 2, 16)
    loop.has_runable_event.set()
    assert loop.has_runable_event.event.is_set()
    assert maker._make_forward_inputs(True)['running'] == [other]


def test_v2_minimum_zero_for_scoring_and_wide_verifier_session_limit():
    from lmdeploy.pytorch.engine.engine import Engine

    maker, factory, _ = _maker(True, blocks=5, num_spec_tokens=32, limit=512)
    sched = maker.scheduler
    engine = NS(cache_config=sched.cache_config, scheduler_config=sched.scheduler_config,
                engine_strategy=maker.engine_strategy, specdecode_config=factory.specdecode_config)
    assert Engine._get_max_session_len(engine) == 320 - 66
    seq = _add(maker, 0, 320, max_new_tokens=0)
    assert maker._make_forward_inputs(True)['running'] == [seq]
    assert seq.num_blocks == 5


def test_v2_capacity_misses_bound_transactions(monkeypatch):
    from lmdeploy.pytorch.paging import prefill_scheduler as policy

    maker, _, _ = _maker(blocks=2, budget=1024, limit=4096)
    decode = _start(maker)
    attempts = []
    original = policy._PrefillAdmissionAttempt.run

    def run(attempt):
        attempts.append(attempt.seq)
        return original(attempt)

    monkeypatch.setattr(policy._PrefillAdmissionAttempt, 'run', run)
    waiting = [_add(maker, i, 129) for i in range(1, 20)]
    assert maker._make_forward_inputs(False)['running'] == decode
    assert attempts == waiting[:4]


def test_v2_decode_grows_after_minimum_prefill_reservation():
    maker, _, _ = _maker(True, blocks=5, limit=256, num_spec_tokens=5)
    seq = _add(maker, 0, 244)
    _dispatch(maker, maker._make_forward_inputs(True))
    assert seq.num_blocks == 4
    # The next physical verify window crosses the fourth page. Six pages
    # would be needed to cover the entire optimistic interval.
    seq.update_token_ids([3], draft_token_ids=[4] * 5, mode=UpdateTokenMode.PREFILL)
    batch = maker._make_forward_inputs(False)
    assert batch['running'] == [seq] and batch['inputs'] is None
    assert seq.num_blocks == 5 and seq.status == MessageStatus.RUNNING


def test_v2_failed_tail_reservation_does_not_lend_budget_to_other_rows():
    maker, _, _ = _maker(budget=128, limit=1024, floor=128)
    _start(maker)
    blocked = _add(maker, 1, 200)
    long = _add(maker, 2, 512)
    _dispatch(maker, maker._make_forward_inputs(False))
    assert blocked.num_token_ids == 136
    reserve = maker.scheduler.reserve_long_context_chunk
    maker.scheduler.reserve_long_context_chunk = lambda s, *args, **kw: s is not blocked and reserve(s, *args, **kw)
    batch = maker._make_forward_inputs(False)
    assert batch['running'][-1] is long and batch['inputs'].prefill_layout.lengths == (128,)
    assert blocked.num_token_ids == 136


def test_v3_disabled_mixed_keeps_baseline_spec_prealloc():
    maker, _, _ = _maker(True, blocks=5, limit=256, num_spec_tokens=5, method='eagle3')
    maker.config.enable_mixed_prefill_decode = False
    maker.scheduler.cache_config.enable_mixed_prefill_decode = False
    seq = _add(maker, 0, 256, max_new_tokens=0)
    # Without mixed mode, ordinary prefill omits prefill_layout so the worker
    # still runs AR draft past pos 256. Must not fall back to 0 prealloc.
    assert maker._make_forward_inputs(True) is None
    assert seq.status == MessageStatus.WAITING and seq.num_blocks == 0


@pytest.mark.parametrize('interval', [1, 2, 16])
def test_v3_fair_zero_budget_under_one_step_prefetch(interval):
    maker, compatible = _saturated_history()
    maker.config.prefill_interval = interval
    in_flight_exclusive = None
    seen = []
    for step in range(1, interval * 3 + 6):
        _add(maker, 200 + step, 4, max_new_tokens=0)
        # Prefetch next step BEFORE the previous in-flight exclusive completes.
        batch = maker._make_forward_inputs(maker.do_prefill())
        _dispatch(maker, batch)
        if in_flight_exclusive is not None:
            in_flight_exclusive.finish()
            in_flight_exclusive = None
        if batch['inputs'] is None:
            continue
        seq = batch['running'][-1]
        if batch['inputs'].is_mixed_batch:
            seen.append((step, True))
            assert seq is compatible
            seq.finish()
        else:
            seen.append((step, False))
            in_flight_exclusive = seq
        if any(mixed for _, mixed in seen) and any(not mixed for _, mixed in seen):
            break
    assert any(mixed for _, mixed in seen), f'Compatible waiter starved under 1-step prefetch: {seen}'
    assert any(not mixed for _, mixed in seen), f'Exclusive waiter starved under 1-step prefetch: {seen}'


@pytest.mark.parametrize('interval', [1, 2])
def test_v4_positive_budget_one_step_prefetch_fairness(interval):
    maker, _, _ = _maker(budget=0, max_batches=2, limit=256)
    maker.config.prefill_interval = interval
    _start(maker, 1)
    # Start an exclusive turn occupying the sole remaining batch slot.
    first_excl = _add(maker, 10, 4, max_new_tokens=0)
    maker._mixed_rounds = max(1, interval)
    excl_batch = maker._make_forward_inputs(True)
    assert excl_batch['running'] == [first_excl]
    _dispatch(maker, excl_batch)
    assert maker.scheduler.num_running() == 2

    # Compatible waiter and continuous exclusive arrivals show up while
    # first_excl is still in flight (1-step prefetch sees 0 free slots).
    compatible = _add(maker, 20, 4)
    in_flight = first_excl
    admitted = []
    for step in range(1, 8):
        _add(maker, 100 + step, 4, max_new_tokens=0)
        batch = maker._make_forward_inputs(maker.do_prefill())
        _dispatch(maker, batch)
        if in_flight is not None:
            in_flight.finish()
            in_flight = None
        if batch['inputs'] is None:
            continue
        seq = batch['running'][-1]
        if batch['inputs'].is_mixed_batch:
            admitted.append((step, True))
            assert seq is compatible
            seq.finish()
            break
        admitted.append((step, False))
        in_flight = seq
    assert any(is_compat for _, is_compat in admitted), f'Compatible waiter starved under positive budget: {admitted}'


def test_v4_zero_room_does_not_block_exclusive_waiter():
    # 32 active spec decodes * width 4 == 128 == max_prefill_token_num -> room == 0.
    maker, _, _ = _maker(True, budget=0, max_batches=64, limit=128)
    maker.config.prefill_interval = 2
    _start(maker, 32)
    compat = _add(maker, 100, 4)
    excl = _add(maker, 101, 4, max_new_tokens=0)
    maker._zero_budget_rounds = 10
    maker._mixed_rounds = 2
    batch = maker._make_forward_inputs(True)
    assert batch['running'] == [excl] and not batch['inputs'].is_mixed_batch
    assert compat.status == MessageStatus.WAITING


def test_v5_zero_room_drains_active_mixed_chunk_then_admits_exclusive():
    # Exact Gate-2 v5 counterexample: 31 spec decodes (width 4, limit 128 -> room 4)
    # admit len-2 (graduates -> decode #32, room 0) and len-4 (2 left in mixed_chunks).
    maker, _, _ = _maker(True, budget=0, max_batches=64, limit=128)
    maker.config.prefill_interval = 2
    _start(maker, 31)
    short = _add(maker, 100, 2)
    chunked = _add(maker, 101, 4)
    first = maker._make_forward_inputs(False)
    assert first['inputs'].is_mixed_batch and first['running'][31:] == [short, chunked]
    _dispatch(maker, first)
    assert len(maker.running_seqs) == 32 and list(maker.mixed_chunks.rows) == [chunked]

    excl = _add(maker, 102, 4, max_new_tokens=0)
    drained = False
    admitted_excl = False
    for _ in range(8):
        batch = maker._make_forward_inputs(maker.do_prefill())
        _dispatch(maker, batch)
        maker._last_forward_kind = maker._forward_kind(batch['inputs'], batch['delta'])
        if batch['inputs'] is not None and not batch['inputs'].is_mixed_batch:
            if batch['running'] == [chunked]:
                drained = True
            elif batch['running'] == [excl]:
                admitted_excl = True
                break
    assert drained and admitted_excl and not maker.mixed_chunks


def test_dp_prefill_period_aligns_mixed_admission_and_bounds_deferral():
    maker, _, _ = _maker(budget=16, max_batches=12, limit=256)
    maker.config.dp_prefill_period = 4
    _start(maker, 2)
    seq = _add(maker, 99, 32)
    maker.observe_dp_round(0)  # upcoming = 1

    # Rounds 1, 2, 3 stay in pure decode; round 4 admits chunk 1 (16 tokens);
    # rounds 5, 6, 7 stay in pure decode; round 8 finishes chunk 2 (16 tokens).
    kinds = []
    for _ in range(8):
        batch = maker._make_forward_inputs(False)
        inputs = batch['inputs']
        kind = maker._forward_kind(inputs, batch['delta'])
        kinds.append(kind)
        _dispatch(maker, batch)
        maker._last_forward_kind = kind
        maker._record_dp_mixed_dispatch(inputs)
    assert kinds == ['decode', 'decode', 'decode', 'mixed', 'decode', 'decode', 'decode', 'mixed']
    assert seq in maker.running_seqs and not maker.mixed_chunks

    # Anti-starvation bound: even if observed round never aligns to 0 mod period,
    # deferral caps at dp_prefill_period rounds.
    seq2 = _add(maker, 100, 16)
    maker._deferred_prefill_rounds = 0
    for step in range(5):
        maker.observe_dp_round(0)  # always keeps upcoming == 1 (off-phase)
        batch = maker._make_forward_inputs(False)
        inputs = batch['inputs']
        kind = maker._forward_kind(inputs, batch['delta'])
        _dispatch(maker, batch)
        maker._last_forward_kind = kind
        maker._record_dp_mixed_dispatch(inputs)
        if kind == 'mixed':
            assert step == 4 and seq2 in maker.running_seqs
            break
    else:
        pytest.fail('Mixed prefill starved beyond dp_prefill_period bound')


def test_overlay_decode_delta_scalars_and_generated_ids():
    from dataclasses import dataclass

    @dataclass
    class _ExtendedDelta(SamplingInputsDelta):
        generated_ids: torch.Tensor | None = None
        max_ignore_eos: int | None = None
        ngram_window: int | None = None

    policy = SamplingInputs(
        batch_size=3,
        all_ids=torch.tensor([[0], [0], [8]]),
        generated_ids=torch.tensor([[10, 11], [12, 13], [14, 15]]),
        random_offsets=torch.tensor([0, 0, 7]),
        num_ignore_eos=torch.tensor([0, 0, 3]),
    )
    policy.max_ignore_eos = 2
    policy.has_ignore_eos = True
    delta = _ExtendedDelta(
        num_ignore_eos=torch.tensor([3, 4]),
        random_offsets=torch.tensor([5, 6]),
        all_ids=torch.tensor([[1, 2, 3], [4, 5, 6]]),
        generated_ids=torch.tensor([[20, 21, 22, 23], [24, 25, 26, 27]]),
        max_ignore_eos=5,
        ngram_window=4,
    )
    policy.overlay_decode_delta(delta, 2)
    assert policy.max_ignore_eos == 5 and policy.has_ignore_eos is True
    assert policy.all_ids.tolist() == [[1, 2, 3], [4, 5, 6], [8, -1, -1]]
    assert policy.generated_ids.tolist() == [[20, 21, 22, 23], [24, 25, 26, 27], [14, 15, -1, -1]]
    assert policy.num_ignore_eos.tolist() == [3, 4, 3]
    assert policy.random_offsets.tolist() == [5, 6, 7]

    # Narrower delta generated_ids and zero max_ignore_eos update cleanly.
    policy_narrow = SamplingInputs(
        batch_size=3,
        generated_ids=torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
    )
    policy_narrow.max_ignore_eos = 0
    policy_narrow.has_ignore_eos = True
    policy_narrow.overlay_decode_delta(
        _ExtendedDelta(generated_ids=torch.tensor([[30], [31]]), max_ignore_eos=0, ngram_window=2),
        2,
    )
    assert policy_narrow.generated_ids.tolist() == [[30, -1, -1], [31, -1, -1], [7, 8, 9]]
    assert policy_narrow.max_ignore_eos == 0 and policy_narrow.has_ignore_eos is False

    # Missing fresh generated_ids fills prefill tail with -1 and preserves larger cur max_ignore_eos.
    policy_missing = SamplingInputs(batch_size=3)
    policy_missing.max_ignore_eos = 4
    policy_missing.has_ignore_eos = False
    policy_missing.overlay_decode_delta(
        _ExtendedDelta(generated_ids=torch.tensor([[40, 41], [42, 43]]), max_ignore_eos=1, ngram_window=8),
        2,
    )
    assert policy_missing.generated_ids.tolist() == [[40, 41], [42, 43], [-1, -1]]
    assert policy_missing.max_ignore_eos == 4 and policy_missing.has_ignore_eos is True


@pytest.mark.parametrize('use_do_prefill', [True, False])
def test_saturated_mixed_batch_releases_compatible_waiter(use_do_prefill):
    # 32 active spec decodes * width 4 == 128 == max_prefill_token_num -> room == 0,
    # empty mixed_chunks, compatible waiting seq must not starve across rounds.
    maker, _, _ = _maker(True, budget=0, max_batches=64, limit=128, num_spec_tokens=3)
    maker.config.prefill_interval = 2
    _start(maker, 32)
    assert len(maker.running_seqs) == 32 and not maker.mixed_chunks
    waiter = _add(maker, 100, 4)
    released_step = None
    for step in range(1, 21):
        prefill_flag = maker.do_prefill() if use_do_prefill else False
        batch = maker._make_forward_inputs(prefill_flag)
        inputs = batch['inputs']
        kind = maker._forward_kind(inputs, batch['delta'])
        _dispatch(maker, batch)
        maker._last_forward_kind = kind
        if inputs is not None and not inputs.is_mixed_batch and batch['running'] == [waiter]:
            released_step = step
            break
    assert released_step is not None, 'Compatible waiter starved on saturated mixed batch'
    assert released_step <= maker.config.prefill_interval + 1
    assert waiter in maker.running_seqs and maker._zero_budget_rounds == 0


def test_duck_typed_prefill_delayer_coordination():
    # 1. _dp_mixed_phase_deferred honors duck-typed _prefill_delayer_active / _delayer_should_hold.
    maker, _, _ = _maker(budget=16, max_batches=12, limit=256)
    _start(maker, 2)
    seq = _add(maker, 50, 16)
    state = dict(active=True, hold=True, release=False)
    maker._prefill_delayer_active = lambda: state['active']
    maker._delayer_should_hold = lambda: state['hold']
    maker._delayer_should_release = lambda: state['release']

    assert maker._dp_mixed_phase_deferred() is True
    held = maker._make_forward_inputs(False)
    assert held['inputs'] is None and seq.status == MessageStatus.WAITING

    state['hold'] = False
    assert maker._dp_mixed_phase_deferred() is False
    admitted = maker._make_forward_inputs(False)
    assert admitted['inputs'] is not None and admitted['inputs'].is_mixed_batch and admitted['running'][-1] is seq

    # Inactive delayer falls back to dp_prefill_period.
    state['active'] = False
    maker.config.dp_prefill_period = 4
    maker.observe_dp_round(0)
    assert maker._dp_mixed_phase_deferred() is True

    # 2. Saturated verifier: hold suppresses release even past prefill_interval,
    #    while _delayer_should_release releases immediately before prefill_interval.
    sat, _, _ = _maker(True, budget=0, max_batches=64, limit=128, num_spec_tokens=3)
    sat.config.prefill_interval = 16
    _start(sat, 32)
    waiter = _add(sat, 200, 4)
    sat_state = dict(active=True, hold=True, release=False)
    sat._prefill_delayer_active = lambda: sat_state['active']
    sat._delayer_should_hold = lambda: sat_state['hold']
    sat._delayer_should_release = lambda: sat_state['release']
    sat._zero_budget_rounds = 16
    sat._last_forward_kind = 'decode'
    assert sat._make_forward_inputs(True)['inputs'] is None and waiter.status == MessageStatus.WAITING

    sat._zero_budget_rounds = 0
    sat._last_forward_kind = 'prefill'
    sat_state['hold'] = False
    sat_state['release'] = True
    released = sat._make_forward_inputs(False)
    assert released['inputs'] is not None and not released['inputs'].is_mixed_batch
    assert released['running'] == [waiter]

    # 3. _mixed_budget zero-dynamic-budget path releases immediately when _delayer_should_release is True.
    zero_maker, zero_waiter = _saturated_history()
    zero_maker.config.prefill_interval = 16
    zero_maker._prefill_delayer_active = lambda: True
    zero_maker._delayer_should_hold = lambda: False
    zero_maker._delayer_should_release = lambda: True
    mixed_rel = zero_maker._make_forward_inputs(False)
    assert mixed_rel['inputs'] is not None and mixed_rel['inputs'].is_mixed_batch
    assert mixed_rel['running'][-1] is zero_waiter


def test_mixed_spec_stop_word_clamps_state_commit_and_steps_once(monkeypatch):
    from contextlib import contextmanager

    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs, ARSpecStoppingCriteria

    # Verify ARSpecExtraInputs.select_rows handles None draft/rejection fields and slices extra row tensors.
    pre_draft = ARSpecExtraInputs(
        next_token_ids=torch.tensor([10, 20, 30]),
        last_token_indices=torch.tensor([1, 5, 9]),
        output_draft_token_ids=None,
        num_rejected_tokens=None,
        output_token_ids=torch.tensor([[10, 11], [20, 21], [30, -1]]),
        context_lengths=torch.tensor([2, 3, 1]),
    )
    sliced = pre_draft.select_rows(slice(2))
    assert sliced.output_draft_token_ids is None and sliced.num_rejected_tokens is None
    assert sliced.next_token_ids.tolist() == [10, 20]
    assert sliced.last_token_indices.tolist() == [1, 5]
    assert sliced.context_lengths.tolist() == [2, 3]

    # Row 0 has stop_words=[3]; cold prefill emits 2 and drafts [3, 4, 5], so the mixed
    # verifier emits [3, 4, 5, -1] (3 tokens accepted, stop word hits at draft index 0).
    # Row 1 has no stop word and accepts all 3 tokens. Row 2 is a final prefill row.
    maker, factory, _ = _maker(True, num_spec_tokens=3)
    agent = _worker(monkeypatch, factory, True, accepted=3)
    _add(maker, 0, 3, max_new_tokens=10, stop_words=[3])
    _add(maker, 1, 3, max_new_tokens=10)
    cold = maker._make_forward_inputs(True)
    _dispatch(maker, cold)
    _execute(agent, cold)
    assert agent.step_inputs.stopping_criteria.num_appendable_ids.tolist() == [9, 9]

    agent.step_inputs.model_inputs.state_offsets = torch.tensor([17, 29])
    maker.config.is_ssm = maker.config.capabilities.supports_stateful_mixed_prefill_decode = True
    _add(maker, 2, 2, max_new_tokens=10)
    batch = maker._make_forward_inputs(False)

    events = []
    commit_calls = []

    def commit_spec_state(*args):
        events.append('commit')
        commit_calls.append(args)

    orig_draft_fwd = agent.spec_agent.async_model_forward

    async def tracked_draft_fwd(*args, **kwargs):
        events.append('draft_forward')
        return await orig_draft_fwd(*args, **kwargs)

    step_calls = []
    orig_step = ARSpecStoppingCriteria.step

    def tracked_step(self, *args, **kwargs):
        step_calls.append(self.num_appendable_ids.tolist())
        return orig_step(self, *args, **kwargs)

    agent.state_cache_engine = NS(named_state_caches={})
    agent.patched_model.get_model = lambda: NS(commit_spec_state=commit_spec_state)
    monkeypatch.setattr(agent.spec_agent, 'async_model_forward', tracked_draft_fwd)
    monkeypatch.setattr(ARSpecStoppingCriteria, 'step', tracked_step)

    reply = _execute(agent, batch)
    assert events == ['commit', 'draft_forward']
    assert len(commit_calls) == 1
    assert commit_calls[0][1].tolist() == [17, 29]
    assert commit_calls[0][-1].tolist() == [1, 3]
    assert reply.stopped.tolist() == [True, False, False]
    assert reply.stop_pos.tolist() == [0, -1, -1]
    # Stopping criteria must step exactly once per partition (no double decrement).
    assert step_calls == [[9, 9], [10]]
    assert agent.step_inputs.stopping_criteria.num_appendable_ids.tolist() == [0, 6, 9]

    # TP follower broadcasts authoritative stop_pos from rank 0, clamps commit_spec_state,
    # and steps local stopping criteria exactly once.
    maker2, factory2, _ = _maker(True, num_spec_tokens=3)
    follower = _worker(monkeypatch, factory2, True, accepted=3)
    _add(maker2, 0, 3, max_new_tokens=10)
    cold2 = maker2._make_forward_inputs(True)
    _dispatch(maker2, cold2)
    _execute(follower, cold2)
    follower.step_inputs.model_inputs.state_offsets = torch.tensor([55])
    maker2.config.is_ssm = maker2.config.capabilities.supports_stateful_mixed_prefill_decode = True
    _add(maker2, 1, 2, max_new_tokens=10)
    batch2 = maker2._make_forward_inputs(False)

    follower.need_output = False
    follower.dist_ctx.dist_config.attn_tp = 2
    sentinel_group = object()
    follower.dist_ctx.attn_tp_group = NS(gpu_group=sentinel_group)
    follower.state_cache_engine = NS(named_state_caches={})
    follower_commit = Mock()
    follower.patched_model.get_model = lambda: NS(commit_spec_state=follower_commit)
    follower.spec_agent.async_sampling_logits = Mock(side_effect=AssertionError('TP follower must not sample'))

    @contextmanager
    def fake_broadcast(anchors, extra, enable):
        assert enable and anchors.shape == (2,)
        anchors.copy_(torch.tensor([5, 3]))
        extra.num_rejected_tokens.copy_(torch.tensor([1, 0]))
        extra.last_token_indices.copy_(torch.tensor([2, 5]))
        extra.output_token_ids.copy_(torch.tensor([[3, 4, 5, -1], [3, -1, -1, -1]]))
        extra.stop_pos = torch.tensor([0, -1], dtype=torch.long)
        yield

    follower._broadcast_next_token = fake_broadcast
    follower.spec_agent.post_broadcast = lambda *args: nullcontext()
    step_calls.clear()

    _execute(follower, batch2)
    follower_commit.assert_called_once()
    assert follower_commit.call_args.args[1].tolist() == [55]
    assert follower_commit.call_args.args[-1].tolist() == [1]
    assert step_calls == [[9], [10]]
    assert follower.step_inputs.stopping_criteria.num_appendable_ids.tolist() == [6, 9]


def test_explicit_mixed_opt_in_fallback_warnings(caplog, monkeypatch):
    import logging

    from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder
    from lmdeploy.utils import get_logger

    lmdeploy_logger = get_logger('lmdeploy')
    monkeypatch.setattr(lmdeploy_logger, 'propagate', True)

    # 1. MixedPrefillConfig.resolve_mixed warns on explicit opt-in for unsupported model.
    cfg = ConfigBuilder.build_cache_config(PytorchEngineConfig(max_batch_size=8, enable_mixed_prefill_decode=True))
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        caplog.clear()
        cfg.resolve_mixed(ModelCapabilities(supports_mixed_prefill_decode=False), True)
    assert not cfg.enable_mixed_prefill_decode
    assert any('supports_mixed_prefill_decode' in rec.message for rec in caplog.records)

    # Omitted opt-in does not warn.
    cfg_default = ConfigBuilder.build_cache_config(PytorchEngineConfig(max_batch_size=8))
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        caplog.clear()
        cfg_default.resolve_mixed(ModelCapabilities(supports_mixed_prefill_decode=False), False)
    assert not cfg_default.enable_mixed_prefill_decode
    assert not caplog.records

    # 2. DeepSeek-V4.1 declares mixed P+D capability and enables cleanly without warning.
    v41_hf = NS(
        model_type='deepseek_v41',
        num_hidden_layers=40,
        hidden_size=5120,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=128,
        vocab_size=129280,
        sliding_window=128,
        compress_ratios=[0] + [2] * 19 + [1] * 20,
        kv_source_layer_ids=[1, 20],
        index_source_layer_ids=[1, 20, 21],
        candidate_source_layer_id=20,
        engram_layer_ids=[2],
        engram_max_ngram_size=4,
    )
    v41_model_cfg = DeepseekV41ModelConfigBuilder.build(v41_hf)
    assert v41_model_cfg.capabilities.supports_mixed_prefill_decode is True
    assert v41_model_cfg.capabilities.default_mixed_prefill_decode is False
    assert v41_model_cfg.capabilities.supports_stateful_mixed_prefill_decode is True
    assert v41_model_cfg.capabilities.mixed_prefill_min_final_chunk_tokens == 128
    assert v41_model_cfg.capabilities.mixed_prefill_chunk_alignment == 64
    assert v41_model_cfg.capabilities.mixed_prefill_reference_tokens == 3584
    assert v41_model_cfg.capabilities.mixed_prefill_sparse_kv_cap == 4096

    v41_cache = ConfigBuilder.build_cache_config(
        PytorchEngineConfig(max_batch_size=8, enable_mixed_prefill_decode=True, max_mixed_prefill_tokens=4096))
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        caplog.clear()
        v41_cache.resolve_mixed(v41_model_cfg.capabilities, v41_cache.mixed_explicit)
    assert v41_cache.enable_mixed_prefill_decode is True
    assert not caplog.records

    # 3. InputsMakerConfig.from_engine warns with exact reason for each disablement condition.
    def _make_engine(*, caps=None, states_shapes=(), device_type='cuda', dcp=1, memdecode=None, spec_cfg=None,
                     explicit=True):
        engine_cfg = PytorchEngineConfig(
            max_batch_size=8,
            **({'enable_mixed_prefill_decode': True} if explicit else {}),
        )
        cache_cfg = ConfigBuilder.build_cache_config(engine_cfg)
        cache_cfg.device_type = device_type
        cache_cfg.states_shapes = list(states_shapes)
        if caps is not None and caps.supports_mixed_prefill_decode:
            cache_cfg.resolve_mixed(caps, cache_cfg.mixed_explicit, warn=False)
        model_cfg = NS(
            capabilities=caps or ModelCapabilities(),
            model_paradigm='ar',
            use_mrope=False,
            enable_replayssm=False,
        )
        return NS(
            engine_config=engine_cfg,
            cache_config=cache_cfg,
            model_config=model_cfg,
            dist_config=NS(dp=1, dcp=dcp, enable_microbatch=False),
            misc_config=NS(memdecode_config=memdecode, enable_chunked_prefill=True),
            specdecode_config=spec_cfg,
        )

    supported = ModelCapabilities(supports_mixed_prefill_decode=True, supports_stateful_mixed_prefill_decode=False)
    cases = [
        ('unsupported', dict(caps=ModelCapabilities()), 'supports_mixed_prefill_decode'),
        ('stateful', dict(caps=supported, states_shapes=[((2,), torch.float32)]),
         'supports_stateful_mixed_prefill_decode'),
        ('device', dict(caps=supported, device_type='cpu'), 'not cuda'),
        ('dcp', dict(caps=supported, dcp=2), 'dcp=2'),
        ('memdecode', dict(caps=supported, memdecode=object()), 'memdecode'),
        ('dflash_av', dict(caps=supported, spec_cfg=NS(method='dflash', enable_adaptive_verification=True)),
         'DFlash2 adaptive verification'),
    ]
    for name, kwargs, expected_substr in cases:
        eng = _make_engine(**kwargs)
        with caplog.at_level(logging.WARNING, logger='lmdeploy'):
            caplog.clear()
            im_cfg = InputsMakerConfig.from_engine(eng)
        assert not im_cfg.enable_mixed_prefill_decode, name
        messages = [r.message for r in caplog.records]
        assert any(expected_substr in msg for msg in messages), (name, messages)

    # 4. V4.1 DSpark with adaptive verification stays enabled for mixed P+D without warning.
    v41_eng = _make_engine(
        caps=v41_model_cfg.capabilities,
        states_shapes=v41_model_cfg.states_shapes,
        spec_cfg=NS(method='dspark', enable_adaptive_verification=True),
    )
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        caplog.clear()
        v41_im_cfg = InputsMakerConfig.from_engine(v41_eng)
    assert v41_im_cfg.enable_mixed_prefill_decode is True
    assert not caplog.records


def test_mixed_step_with_packed_verification_updates_confidence(monkeypatch):
    from lmdeploy.pytorch.spec_decode.packed_verification import AcceptanceEstimator, PackedVerification
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    class _BlockWithFeatures(_Block):
        async def propose(self, inputs, extra, sampling, proposal_ctx=None):
            res = await super().propose(inputs, extra, sampling, proposal_ctx=proposal_ctx)
            batch = inputs.seq_length.numel()
            res.draft_features = torch.full((batch, 3), 0.75, dtype=torch.float32)
            return res

    maker, factory, _ = _maker(spec=True, num_spec_tokens=3)
    agent = _worker(monkeypatch, factory, spec=True, accepted=2)
    agent.spec_agent.proposer = _BlockWithFeatures()
    packed = PackedVerification(4)
    packed.estimator = AcceptanceEstimator(3, 'cpu')
    agent.spec_agent.packed_verification = packed
    agent.spec_agent.method = 'dflash'

    # Step 1: cold prefill publishes [1, 3] draft_confidence.
    _add(maker, 0, 3, max_new_tokens=20)
    cold = maker._make_forward_inputs(True)
    _dispatch(maker, cold)
    _execute(agent, cold)
    assert agent.step_inputs.extra_inputs.draft_features.shape == (1, 3)
    assert agent.step_inputs.extra_inputs.draft_confidence is not None
    assert agent.step_inputs.extra_inputs.draft_confidence.current.shape == (1, 3)

    # Step 2: mixed step with 1 decode row + 1 final prompt row -> [2, 3] features & confidence.
    _add(maker, 1, 2, max_new_tokens=20)
    mixed_final = maker._make_forward_inputs(False)
    assert mixed_final['inputs'].is_mixed_batch
    assert mixed_final['inputs'].prefill_layout.final_rows == (0,)
    _dispatch(maker, mixed_final)
    _execute(agent, mixed_final)
    assert agent.step_inputs.extra_inputs.draft_features.shape == (2, 3)
    assert agent.step_inputs.extra_inputs.draft_confidence is not None
    assert agent.step_inputs.extra_inputs.draft_confidence.current.shape == (2, 3)
    assert agent.step_inputs.stopping_criteria.num_appendable_ids.shape == (2,)
    step_after_final = packed.step

    # Step 3: mixed step with 2 decode rows + 1 non-final prompt chunk (is_chunk=True, is_last_chunk=False, f=0).
    _add(maker, 2, 12, max_new_tokens=20)
    mixed_nonfinal = maker._make_forward_inputs(False)
    assert mixed_nonfinal['inputs'].is_mixed_batch
    assert mixed_nonfinal['inputs'].prefill_layout.final_rows == ()
    assert mixed_nonfinal['stopping_criteria'] is None
    # Simulate non-final chunk flags on the mixed batch to verify PackedBatch.complete still predicts.
    mixed_nonfinal['inputs'].is_chunk = True
    mixed_nonfinal['inputs'].is_last_chunk = False
    _dispatch(maker, mixed_nonfinal)
    _execute(agent, mixed_nonfinal)
    assert packed.step == step_after_final + 1
    assert agent.step_inputs.extra_inputs.draft_features.shape == (2, 3)
    assert agent.step_inputs.extra_inputs.draft_confidence is not None
    assert agent.step_inputs.extra_inputs.draft_confidence.current.shape == (2, 3)
    assert agent.step_inputs.stopping_criteria.num_appendable_ids.shape == (2,)

    # Step 4: verify PackedBatch.complete directly on a mixed batch with is_chunk=True, is_last_chunk=False.
    packed_orig = agent.forwarded[-1]
    packed_orig.is_chunk = True
    packed_orig.is_last_chunk = False
    plan = packed.prepare(agent, packed_orig, ARSpecExtraInputs(), None)
    test_extra = agent.step_inputs.extra_inputs.clone(draft_confidence=None)
    plan.complete(test_extra, agent.replies[-1], agent.step_inputs.stopping_criteria)
    assert test_extra.draft_confidence is not None
    assert test_extra.draft_confidence.current.shape == (2, 3)
