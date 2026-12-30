# Copyright (c) OpenMMLab. All rights reserved.
"""CPU/Gloo TP fixtures: real head all-gather and production proposer
ownership.

Not a GPU/NCCL or full-model replacement; real TP8 is separately required.
"""
import asyncio
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F


def _worker(rank, world, rendezvous):
    from lmdeploy.pytorch.backends.communicator import DeviceCommunicator
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager
    from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector
    from lmdeploy.pytorch.nn.embedding import ParallelLMHead
    from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    group = DistGroup(rank=rank, cpu_group=dist.group.WORLD, gpu_group=dist.group.WORLD)
    context = DistContext(rank=rank, dist_config=DistConfig(tp=world), attn_tp_group=group, tp_group=group)
    try:
        with get_dist_manager().context(context), torch.inference_mode():
            torch.manual_seed(261)
            full_weight = torch.randn(12, 8)
            # Exercise actual ParallelLMHead gather/layout; only its GEMM
            # provider is CPU F.linear rather than the CUDA backend.
            head = ParallelLMHead.__new__(ParallelLMHead)
            nn.Module.__init__(head)
            head.enable_batch_invariant = False
            head.weight = nn.Parameter(full_weight.chunk(world, dim=0)[rank].clone(), requires_grad=False)
            head.bias = None
            head.impl = SimpleNamespace(forward=F.linear)
            head.tp, head.tp_group, head.all_reduce = world, dist.group.WORLD, world > 1
            head.vocab_size, head._logits_gather_workspace = 11, None
            head._communicator = DeviceCommunicator(dist.group.WORLD)
            cfg = SimpleNamespace(hidden_size=8, vocab_size=11,
                                  dflash_config={'selector_rank': 3, 'selector_top_k': 4})
            selector = CandidateSelector(cfg, dtype=torch.float32)
            for parameter in selector.parameters():
                parameter.normal_(std=.1)
            draft = nn.Module()

            def select(*args, **kwargs):
                assert rank == 0, 'non-owner rank entered candidate selection'
                return selector.select(*args, **kwargs)

            draft.select_proposal = select
            proposer = DFlash(SimpleNamespace(num_speculative_tokens=3, mask_token_id=10,
                                               enable_adaptive_verification=False,
                                               target_layer_ids=(0,), model_config=None), device='cpu')
            proposer.model = draft
            proposer.target_model = SimpleNamespace(get_logits=head)
            proposer._materialize_context = lambda *args: None
            for step, batch in enumerate((3, 1, 2)):
                torch.manual_seed(1000 + step)  # owner-only selection advances its CPU reference RNG
                hidden = torch.randn(1, batch * 4, 8)
                anchors = torch.arange(batch) + step
                positions = torch.full((batch,), 7 + step, dtype=torch.long)
                inputs = SimpleNamespace(is_dummy=False, is_chunk=False, seq_length=torch.full((batch,), 4))
                query = SimpleNamespace(seq_length=torch.full((batch,), 4), history_lengths=positions,
                                        dp_meta=None, ssm_state_meta=None)
                proposer._prepare_context_materialization = lambda *args: (None, None, None, None)
                proposer._build_query_inputs = lambda *args, **kwargs: query
                proposer._forward = lambda *args, **kwargs: {'hidden_states': hidden}
                extra = ARSpecExtraInputs(next_token_ids=anchors)
                sampling = SimpleNamespace(temperature=None, max_top_k=1, has_greedy=True,
                                           random_seeds=None, random_offsets=None, sequence_ids=torch.arange(batch))
                output = asyncio.run(proposer.propose_block(inputs, extra, object(), sampling_inputs=sampling))
                dist.broadcast(output, src=0)
                mask_hidden = hidden.reshape(batch, 4, 8)[:, 1:]
                expected_logits = F.linear(mask_hidden, full_weight[:11])
                expected, _, _ = selector.select(mask_hidden, expected_logits, anchors, torch.ones(batch),
                                                  torch.ones(batch, dtype=torch.bool))
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                if rank == 0:
                    assert extra.proposal is not None
                    extra.proposal.validate(output, anchors[:, None], positions, sampling.sequence_ids)
                    torch.testing.assert_close(extra.proposal.dense(11).sum(-1), torch.ones(batch, 3))
                else:
                    assert extra.proposal is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('world', [1, 2])
def test_dflash2_tp_head_collective_and_owner_q(tmp_path, world):
    rendezvous = (tmp_path / 'gloo-store').as_uri()
    mp.spawn(_worker, args=(world, rendezvous), nprocs=world, join=True)


def _dp_worker(rank, rendezvous, tp, width):
    """Production host gather/query/proposer/head, with a tiny CPU backbone."""
    from lmdeploy.pytorch.backends.communicator import DeviceCommunicator
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.model_inputs import ModelInputs
    from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector
    from lmdeploy.pytorch.nn.embedding import ParallelLMHead
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
    from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
    from lmdeploy.pytorch.spec_decode.proposers.base import ProposalContext
    from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    groups = [dist.new_group(list(range(start, start + tp))) for start in range(0, 4, tp)]
    dp_rank, local_rank = divmod(rank, tp)
    group = DistGroup(rank=local_rank, cpu_group=groups[dp_rank], gpu_group=groups[dp_rank])
    cfg = DistConfig(tp=tp, dp=4 // tp, ep=4)
    ctx = DistContext(rank=rank, dist_config=cfg, attn_tp_group=group, tp_group=group,
                      cpu_group=dist.group.WORLD)
    try:
        with get_dist_manager().context(ctx), torch.inference_mode():
            torch.manual_seed(261)
            weight = torch.randn(12, 8)
            head = ParallelLMHead.__new__(ParallelLMHead)
            nn.Module.__init__(head)
            head.enable_batch_invariant = False
            head.weight = nn.Parameter(weight.chunk(tp)[local_rank].clone(), requires_grad=False)
            head.bias = None
            head.impl = SimpleNamespace(forward=F.linear)
            head.tp, head.tp_group, head.all_reduce = tp, group.gpu_group, tp > 1
            head.vocab_size, head._logits_gather_workspace = 11, None
            head._communicator = DeviceCommunicator(group.gpu_group)
            selector = CandidateSelector(SimpleNamespace(hidden_size=8, vocab_size=11,
                dflash_config=dict(selector_rank=3, selector_top_k=3)), dtype=torch.float32, device='cpu')
            for param in selector.parameters():
                param.normal_(std=.1)
            draft = nn.Module()
            calls = []

            def select(*args, **kwargs):
                assert local_rank == 0
                calls.append('selector')
                return selector.select(*args, **kwargs)

            draft.select_proposal = select
            draft.backend_config = SimpleNamespace(eager_mode=False)
            draft.get_meta = lambda: SimpleNamespace(padding_batch_size=None)
            draft._get_capture_tokens = lambda n: 4
            draft.update_inputs = lambda inputs: inputs
            proposer = DFlash(SimpleNamespace(num_speculative_tokens=width - 1, mask_token_id=10,
                enable_adaptive_verification=False,
                                               target_layer_ids=(0,), model_config=None), device='cpu')
            proposer.model = draft
            proposer.guided_helper = GuidedSpecHelper()

            def shared_head(hidden):
                calls.append('head')
                return head(hidden)

            proposer.target_model = SimpleNamespace(get_logits=shared_head)
            def materialize(inputs, hidden, cache):
                from lmdeploy.pytorch.spec_decode.block_parallel import context_inputs
                assert context_inputs(inputs).dp_meta is None and inputs.state_offsets is None
                calls.append('context')
            proposer._materialize_context = materialize
            agent = BaseModelAgent.__new__(BaseModelAgent)
            agent.dist_config, agent.dist_ctx = cfg, ctx
            agent.rank = rank
            agent._dp_schedule_round = 0
            agent.enable_microbatch = False
            agent.state = SimpleNamespace(is_sleeping=False)
            agent.spec_agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
            agent.spec_agent.method, agent.spec_agent._enabled = 'dflash', True
            agent.spec_agent.get_padding_batch_size = lambda n: n
            agent.patched_model = draft
            cache = SimpleNamespace(cache_config=SimpleNamespace(block_size=64, kernel_block_size=64))
            # Mixed phase, all decode graph bucket, empty replica, all non-last
            # chunks, then refill: no stale q survives a no-query step.
            for step, kinds in enumerate((('decode', 'nonlast'), ('decode', 'decode'),
                                           ('last', 'dummy'), ('nonlast', 'nonlast'),
                                           ('scoring', 'decode'), ('decode', 'last'))):
                if tp == 1:
                    kinds = kinds + (('decode', 'decode') if kinds == ('decode', 'decode') else
                                     ('nonlast', 'nonlast') if kinds == ('nonlast', 'nonlast') else
                                     ('dummy', 'scoring'))
                kind = kinds[dp_rank]
                batch = 2 if dp_rank == 0 else 1
                inputs = ModelInputs(input_ids=torch.arange(batch * width)[None],
                    seq_length=torch.full((batch,), width), history_lengths=torch.full((batch,), 64),
                    block_offsets=torch.full((batch, 2), 30), num_ignored_history=torch.zeros(batch, dtype=torch.long),
                    is_decoding=kind == 'decode', is_dummy=kind == 'dummy',
                    is_chunk=kind in ('nonlast', 'last'), is_last_chunk=kind == 'last',
                    max_q_seqlen=width, max_kv_seqlen=64 + width, sum_kv_seqlen=(64 + width) * batch)
                if kind == 'scoring':
                    inputs.logits_indices = torch.tensor([0])
                    inputs.seq_logit_length = torch.ones(batch, dtype=torch.long)
                inputs, _ = asyncio.run(agent._prepare_dp_v1(inputs))
                original_meta = inputs.dp_meta
                assert original_meta.block_plan.global_is_decoding == all(k == 'decode' for k in kinds)
                assert inputs.is_decoding == (kind == 'decode')
                if kind == 'scoring':
                    inputs = inputs.clone(is_dummy=True)
                active = kind in ('decode', 'last')
                extra = ARSpecExtraInputs(next_token_ids=torch.zeros(batch, dtype=torch.long),
                                          target_hidden_states=torch.ones(1, batch * width, 8))
                sampling = SimpleNamespace(temperature=None, max_top_k=1, has_greedy=True,
                    random_seeds=None, random_offsets=None, sequence_ids=torch.arange(batch),
                    session_ctx=None, response_formats=None) if active and local_rank == 0 else None
                def forward(query, **kwargs):
                    calls.append('backbone')
                    assert query.dp_meta is not original_meta
                    assert query.is_decoding  # local FA3 block attention, not global target phase
                    real = batch if active else 0
                    assert not query.block_offsets[real:].count_nonzero()
                    return dict(hidden_states=torch.ones(1, query.input_ids.numel(), 8))
                proposer._forward = forward
                calls.clear()
                output = asyncio.run(proposer.propose(inputs, extra, sampling, ProposalContext(cache_engine=cache)))
                query_ready = any(k in ('decode', 'last') for k in kinds)
                assert calls.count('head') == int(query_ready)
                assert calls.count('backbone') == int(query_ready)
                assert calls.count('context') == 1
                assert calls.count('selector') == int(active and local_rank == 0)
                assert (output.proposal is not None) == (active and local_rank == 0)
                assert output.output_draft_token_ids.shape == (batch, width - 1)
                if output.proposal is not None:
                    assert output.proposal.valid.all()
                    assert output.proposal.sequence_ids.tolist() == list(range(batch))
                assert original_meta.dp_batches == [2] * tp + [1] * (4 - tp)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('tp', [1, 2])
@pytest.mark.parametrize('width', [3, 8])
def test_dflash2_dp_mixed_collectives_and_real_owner_q(tmp_path, tp, width):
    mp.spawn(_dp_worker, args=((tmp_path / 'dp-gloo-store').as_uri(), tp, width), nprocs=4, join=True)


def _standalone_av_dp_worker(rank, rendezvous, tp):
    """Run packed admission over four DP ranks, including an idle replica."""
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.spec_decode.packed_verification import (
        DecodeTiming,
        DraftConfidence,
        PackedVerification,
        capture_sizes,
    )
    from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod
    from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs

    torch.set_num_threads(1)
    world = 4 * tp
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=60))
    groups = [dist.new_group(list(range(i, i + tp))) for i in range(0, world, tp)]
    replica, local_rank = divmod(rank, tp)
    group = DistGroup(rank=local_rank, cpu_group=groups[replica], gpu_group=groups[replica])
    cfg = DistConfig(dp=4, ep=world, tp=tp, mlp_tp=tp)
    ctx = DistContext(rank=rank, dist_config=cfg, cpu_group=dist.group.WORLD, attn_tp_group=group, tp_group=group)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.dist_config, agent.dist_ctx = cfg, ctx
    agent.rank, agent.need_output = rank, local_rank == 0
    agent.enable_microbatch = False
    agent._dp_schedule_round = 0
    agent.state = SimpleNamespace(is_sleeping=False)
    agent.spec_agent = SimpleNamespace(is_enabled=lambda: True, get_proposal_method=lambda: ProposalMethod.DIFFUSION)
    runner = SimpleNamespace(padding_batch_size=None)
    agent.patched_model = SimpleNamespace(get_meta=lambda: runner, update_inputs=lambda inputs: inputs)
    policy = PackedVerification(8)
    policy.batches = (1, 2)
    policy.graphs = capture_sizes(policy.batches, policy.width)
    policy.all_fit_limit = 0
    policy.draft = torch.ones(3).numpy()
    policy.target = {(False, n): torch.ones(8 * n + 1).numpy() for n in policy.batches}
    policy.mixed_draft = torch.ones(5).numpy()
    policy.mixed_native = torch.ones(5).numpy()
    policy.mixed_target = {n: torch.ones(8 * n + 1).numpy() for n in range(1, 5)}

    try:
        with get_dist_manager().context(ctx), torch.inference_mode():
            batches = (2, 1, 1, 1)
            caps = (2, 1, 3, 2)
            for idle_rank in (3, 1):
                batch = batches[replica]
                inputs = make_dummy_inputs(batch, 8, True)
                inputs.is_dummy = replica == idle_rank
                available = torch.full((batch,), caps[replica])
                if replica == 0:
                    available = torch.tensor([1, 3])
                extra = SimpleNamespace(draft_confidence=None, draft_features=None)
                if not inputs.is_dummy and agent.need_output:
                    extra.draft_features = torch.ones(batch, 7)
                    extra.draft_confidence = DraftConfidence.publish(extra.draft_features, available + 1, policy.step)
                plan = policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=available + 1))
                prepared, _ = asyncio.run(agent._prepare_dp_v1(inputs, plan))
                expected = [1 if r == idle_rank else n * (cap + 1)
                            for r, (n, cap) in enumerate(zip(batches, caps)) for _ in range(tp)]
                assert prepared.dp_meta.dp_is_decoding and runner.padding_batch_size == 6
                assert not plan.full_block
                assert prepared.dp_meta.dp_batches == [n for n in batches for _ in range(tp)]
                ready = tuple(r != idle_rank for r in range(4) for _ in range(tp))
                assert prepared.dp_meta.block_plan.query_ready == ready
                assert prepared.dp_meta.dp_draft_num_tokens == [8 * n for n in batches for _ in range(tp)]
                assert prepared.input_ids.numel() == expected[rank]
                assert prepared.dp_meta.dp_token_counts == tuple(expected)
                assert plan.layout.verified.tolist() == ([0] if inputs.is_dummy else available.tolist())
                assert plan.restore(prepared).input_ids.shape == (1, 8 * batch)

            # No model call occurs while all replicas are idle. Resuming
            # the same graph must not treat the idle interval as decode.
            policy.timing = DecodeTiming() if agent.need_output else None
            if policy.timing is not None:
                policy.timing.update((False, 2), 1., 0.)
            idle = make_dummy_inputs(1, 8, True)
            idle.is_dummy = True
            plan = policy.prepare(agent, idle, None, None)
            result, _ = asyncio.run(agent._prepare_dp_v1(idle, plan))
            assert result is None
            if policy.timing is not None:
                assert policy.timing.previous is None
                policy.timing.update((False, 2), 1., 3600.)
                assert not policy.timing.samples

            # Real DP/TP peers must agree on a native replay even when
            # three requests leave a fourth captured row unused.
            policy.timing = None
            policy.batches = (1, 2, 4)
            policy.graphs = capture_sizes(policy.batches, policy.width)
            policy.draft = torch.ones(5).numpy()
            policy.target = {(False, n): torch.ones(8*n+1).numpy() for n in policy.batches}
            for faster, idle_peer in ((False, True), (True, True), (True, False)):
                policy.native = {(False, n): (.5 if faster else 2.) for n in policy.batches}
                batch = (3, 2, 1, 1)[replica]
                inputs = make_dummy_inputs(batch, 8, True)
                inputs.is_dummy = idle_peer and replica == 3
                available = torch.full((batch,), 7)
                extra = SimpleNamespace(draft_confidence=None, draft_features=None)
                if not inputs.is_dummy and agent.need_output:
                    extra.draft_features = torch.ones(batch, 7)
                    extra.draft_confidence = DraftConfidence.publish(
                        extra.draft_features, available + 1, policy.step)
                plan = policy.prepare(agent, inputs, extra, SimpleNamespace(num_appendable_ids=available + 1))
                prepared, _ = asyncio.run(agent._prepare_dp_v1(inputs, plan))
                assert plan.full_block == faster
                assert runner.padding_batch_size == (3 if faster else 24)
                expected = [n*8 if faster or not idle_peer or r != 3 else 1
                            for r, n in enumerate((3, 2, 1, 1)) for _ in range(tp)]
                assert prepared.dp_meta.dp_token_counts == tuple(expected)
                assert prepared.input_ids.numel() == expected[rank]
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('tp', [1, 2])
def test_dflash2_dp4_packed_av_with_idle_replica(tmp_path, tp):
    mp.spawn(_standalone_av_dp_worker, args=((tmp_path / 'packed-av-gloo-store').as_uri(), tp),
             nprocs=4 * tp, join=True)
