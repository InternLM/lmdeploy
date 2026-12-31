# Copyright (c) OpenMMLab. All rights reserved.
"""End-to-end checks for the bounded V4.1 mixed target and bundled block
draft."""
from types import SimpleNamespace as NS

import pytest
import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.consts import V41_COMPRESS_STATE_R2_CACHE_NAME as R2
from lmdeploy.pytorch.consts import V41_ENGRAM_HISTORY_CACHE_NAME as HISTORY
from lmdeploy.pytorch.consts import V41_WINDOW_KV_CACHE_NAME as WINDOW
from lmdeploy.pytorch.model_inputs import PrefillLayout
from lmdeploy.pytorch.utils import forbid_cuda_sync

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
HOT = 'hot_swa_plus_bounded_replay'
ALWAYS = 'always_bounded_replay'


@pytest.fixture
def target(tmp_path, monkeypatch):
    yield from _make_target(tmp_path, monkeypatch)


def _make_target(tmp_path, monkeypatch):
    from tests.pytorch.models.test_deepseek_v41_model import (
        TestDeepseekV41TinyForward,
        _close_model_engram_tables,
        _load_model_engram_tables,
        _make_engram_v41_config,
        _write_tiny_engram_ckpt,
    )

    monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'gpu')
    monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
    device = torch.device('cuda')
    cfg = _make_engram_v41_config()
    for c in (cfg, cfg.text_config):
        c.num_hidden_layers = 40
        c.compress_ratios = [0] + [2] * 19 + [1] * 20
        c.kv_source_layer_ids = [1, 20]
        c.index_source_layer_ids = [1, 20, 21]
        c.candidate_source_layer_id = 20
    ckpt = tmp_path / 'tiny'
    _write_tiny_engram_ckpt(ckpt, cfg)
    cfg._model_path = str(ckpt)
    helper = TestDeepseekV41TinyForward()
    model, manager = helper._init_deterministic_tiny_model(
        cfg, device, enable_return_routed_experts=False, weight_std=0.01, expert_scale_exp=118)
    model.target_aux_hidden_state_layers = (37, 38, 39)
    _load_model_engram_tables(model, ckpt, tmp_path / 'shm', device)
    try:
        state, pages = helper._allocate_caches(model, cfg, device, num_blocks=64, num_slots=10)
        state._data[WINDOW] = torch.zeros((40, 10, 144, 584), device=device, dtype=torch.float8_e4m3fn)
        yield model, manager, state, pages
    finally:
        _close_model_engram_tables(model)


def _step(target, slots, starts, sizes, *, k=0, layout=None, sync_guard=False, dp_meta=None, replica=None,
          policy=HOT, decoder_mode='compact', image_mask=None):
    from contextlib import nullcontext

    from tests.pytorch.models.test_deepseek_v41_model import _make_batch_step

    model, manager, state, pages = target
    if not hasattr(state, '_tensors'):
        # Compressor writes and speculative rollback must share storage for every R2 source.
        sources = model._r2_source_layer_ids()
        r2 = torch.stack([state._data[R2][lid] for lid in sources])
        state._data[R2] = dict(zip(sources, r2.unbind(0), strict=True))
        state._tensors = {WINDOW: state._data[WINDOW], R2: r2, HISTORY: state._data[HISTORY][0]}
    device = torch.device('cuda')
    ends = [s + q for s, q in zip(starts, sizes)]
    tokens = [(7 * i + b) % 251 for b, s, end in zip(slots, starts, ends) for i in range(s, end)]
    blocks = [list(range(b * 6, b * 6 + 6)) for b in slots]
    ctx, kw = _make_batch_step(tokens, sizes, ends, slots, blocks, state, pages, device, is_decoding=k == len(slots))
    ctx.cache_config.swa_recovery_policy = policy
    ctx.cache_config.swa_alignment = ctx.cache_config.swa_window_size = 128
    ctx.cache_config.encoder_swa_bounded_replay = 'compact'
    ctx.cache_config.decoder_swa_bounded_replay = decoder_mode
    if image_mask is not None:
        kw['image_mask'] = image_mask
    ctx.num_decode_seqs = k
    ctx.is_mixed_batch = 0 < k < len(slots)
    ctx.has_logits_indices = ctx.is_mixed_batch
    ctx.mixed_decode_max_q = max(sizes[:k], default=0)
    ctx.prefill_layout = layout
    ctx.dp_meta = dp_meta
    if layout:
        ctx.swa_start_pos = tuple(starts[k:])
        ctx.swa_q_lengths = layout.lengths
        ctx.is_chunk = not k and not layout.final_rows
        ctx.is_last_chunk = not ctx.is_chunk
        ctx.engram_prefix_ids = torch.tensor(
            [[(7 * i + b) % 251 for i in range(s - 3, s)] for b, s in zip(slots, starts)],
            dtype=torch.int32, device=device)
        ctx.engram_prefix_len = torch.tensor([min(3, s) for s in starts], dtype=torch.int32, device=device)
        if replica is not None:
            ctx.swa_attach_pos = torch.tensor([0] * k + [128] * len(layout.lengths), device=device)
            ctx.swa_replica_buf = replica
    with manager.context(ctx), (forbid_cuda_sync() if sync_guard else nullcontext()):
        return model(**kw)


@cuda
@pytest.mark.parametrize('widths', [(1, 1), (1, 2, 3, 4, 5, 6)])
@torch.inference_mode()
def test_mixed_target_parity(target, widths):
    from tests.pytorch.models.test_deepseek_v41_model import _clone_state_and_block_caches

    model, manager, state, pages = target
    k = len(widths)
    slots = list(range(k + 3))
    starts = [143 + i for i in range(k)] + [3, 0, 0]
    _step(target, slots[:k + 1], [0] * (k + 1), starts[:k + 1])
    layout = PrefillLayout((151, 64, 132), (0,), (0, 128, 32))
    prompt = list(layout.lengths)
    sizes = list(widths) + prompt
    # Deliberately destroy only the new prompt's history. Seeding a decode
    # slot here would hide a regression in the live verifier history path.
    pristine = _clone_state_and_block_caches(state, pages)
    reference = (model, manager, *pristine)
    dec = _step(reference, slots[:k], starts[:k], list(widths), k=k)
    accepted = torch.tensor([min(w, 2) for w in widths], device='cuda')
    if max(widths) > 1:
        model.commit_spec_state(reference[2], torch.arange(k, device='cuda'), torch.tensor(starts[:k], device='cuda'),
                                torch.tensor(widths, device='cuda'), accepted)
    pre = _step(reference, slots[k:], starts[k:], prompt, layout=layout)
    state._data[HISTORY][0][k].fill_(-1)
    replica = torch.zeros((10, 20, 128, 584), dtype=torch.float8_e4m3fn, device='cuda')
    out = _step(target, slots, starts, sizes, k=k, layout=layout, sync_guard=True, replica=replica)
    n = sum(widths)
    for name in ('hidden_states', 'aux_hidden_states'):
        expected = torch.cat((dec[name], pre[name]), dim=1)
        actual = out[name]
        assert actual.shape == (1, sum(sizes), 256 * (3 if name.startswith('aux') else 1))
        assert actual[:, n:n + 23].count_nonzero() == 0
        assert actual[:, n + 151:n + 215].count_nonzero() == 0
        assert actual[:, -128:].count_nonzero() > 0
        # Different GEMM row counts change BF16 rounding. Check each
        # nonzero vector independently so a bad short row cannot hide
        # behind a much larger prompt. Dropped rows must be exactly zero.
        live = expected.count_nonzero(dim=-1) > 0
        cosine = torch.nn.functional.cosine_similarity(actual.float(), expected.float(), dim=-1)
        assert cosine[live].min() > 0.999
        assert not actual[~live].count_nonzero()
        torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.01)
        print(name, 'min_cosine', cosine[live].min().item(), 'max_abs', (actual - expected).abs().max().item())
        if name == 'hidden_states':
            logits = [*range(n), n + 150]
            mixed_logits = model.get_logits(actual[:, logits]).float()
            ref_logits = model.get_logits(expected[:, logits]).float()
            torch.testing.assert_close(mixed_logits, ref_logits, atol=0.02, rtol=0.01)
            print('logits max_abs', (mixed_logits - ref_logits).abs().max().item())
    assert replica[k].view(torch.uint8).count_nonzero() > 0
    assert replica[:k].view(torch.uint8).count_nonzero() == 0
    if max(widths) > 1:
        assert model._pending_spec_tx.slot.numel() == k
        frozen = state._data[WINDOW][:, k:].view(torch.uint8).clone()
        with forbid_cuda_sync():
            model.commit_spec_state(state, torch.arange(k, device='cuda'),
                                    torch.arange(143, 143 + k, device='cuda'), accepted.new_ones(k).cumsum(0), accepted)
        assert torch.equal(frozen, state._data[WINDOW][:, k:].view(torch.uint8))
    assert torch.equal(state._tensors[HISTORY], reference[2]._tensors[HISTORY])
    torch.testing.assert_close(state._tensors[R2], reference[2]._tensors[R2], atol=0.003, rtol=0.03)


@pytest.mark.parametrize('policy', [HOT, ALWAYS, 'exact'])
@pytest.mark.parametrize('length', [127, 128, 200, 255, 256, 260, 384, 513])
def test_bundled_prefix_contract(policy, length):
    from lmdeploy.pytorch.config import DistConfig, StateCacheSpec
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase
    from lmdeploy.pytorch.models.deepseek_v41.dspark_config import V41_DSPARK_WINDOW_KV_CACHE_NAME
    from tests.pytorch.kernel.test_v41_swa_policy_and_hot_pool import _builder
    from tests.pytorch.kv_connector.test_v41_mooncake_4owner_replay import _cache, _paging, _seed

    cache = _cache(policy)
    model = _builder(cache)
    model.hf_config.model_type = 'deepseek_v41'
    draft_ring = StateCacheSpec(V41_DSPARK_WINDOW_KV_CACHE_NAME, (144, 584), torch.float8_e4m3fn, [0, 1, 2])
    hf = NS(model_type='deepseek_v41_dspark', architectures=['DeepseekV41DSparkModel'])
    draft = NS(state_cache_specs=[draft_ring], hf_config=hf,
               num_replicate_key_value_heads=model.num_replicate_key_value_heads)
    spec = NS(method='dspark', enable_adaptive_verification=False, dspark=NS(bundled_draft=True), model_config=draft,
              cache_config=_cache(policy))
    ExecutorBase('', model, cache, NS(), DistConfig(), NS(), specdecode_config=spec)
    exact = policy == 'exact'
    assert cache.swa_recovery_policy == policy
    assert cache.has_store_checkpoints == spec.cache_config.has_store_checkpoints == exact
    assert draft_ring.prefix_checkpoint == draft_ring.store_cacheable == exact
    assert all(s.prefix_checkpoint == s.store_cacheable == exact for s in model.state_cache_specs)
    cap = max(0, length - (1 if exact else 128)) // 128 * 128
    with _paging(cache) as (scheduler, store):
        if not exact:
            _seed(scheduler, n=640)
        seq = scheduler.add_session(1).add_sequence(range(length))
        assert seq.get_prefix_cache_max_match_step() == cap
        if not exact:
            assert store._lookup_range(seq, 0) == (cap, 0)
            assert cache.num_store_state_caches == spec.cache_config.num_store_state_caches == 0
            assert store._state_slots is None
            scheduler.block_trie.match(seq)
            assert seq.prefix_cache.swa_write_floor == cap
            assert seq.num_history_ids == max(0, cap - 128)


def _inputs(lengths, *, device='cpu', decode=False, layout=None, k=0, dummy=False):
    from lmdeploy.pytorch.model_inputs import ModelInputs

    batch = len(lengths)
    tokens = sum(lengths)
    return ModelInputs(input_ids=torch.arange(tokens, device=device)[None] % 251,
                       seq_length=torch.tensor(lengths, device=device),
                       history_lengths=torch.arange(batch, device=device) + 142,
                       num_ignored_history=torch.zeros(batch, device=device, dtype=torch.long),
                       block_offsets=torch.zeros((batch, 8), dtype=torch.int32, device=device),
                       is_decoding=decode, is_dummy=dummy, max_q_seqlen=max(lengths),
                       max_kv_seqlen=max(lengths) + 142 + batch, sum_kv_seqlen=tokens + batch * (142 + batch),
                       state_offsets=torch.arange(batch, device=device), num_decode_seqs=k,
                       is_mixed_batch=0 < k < batch, prefill_layout=layout)


@pytest.mark.parametrize('mixed', [False, True])
def test_replay_domains_and_flat_kv_capacity_cpu(mixed):
    from unittest.mock import patch

    from lmdeploy.pytorch.backends.attention import AttentionMetadata
    from lmdeploy.pytorch.backends.default.op_backend import DefaultOpsBackend
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM, V41SharedStepState

    # The first prompt is trimmed, the second is short and the third is deferred.
    layout = PrefillLayout((192, 32, 64), (0, 1), (0, 0, 128))
    widths = (1, 3) if mixed else ()
    sizes = widths + layout.lengths
    inputs = _inputs(sizes, k=len(widths), layout=layout)
    slots = inputs.state_offsets
    attn = AttentionMetadata(False, inputs.block_offsets, q_seqlens=inputs.seq_length,
                             kv_seqlens=inputs.history_lengths + inputs.seq_length)
    ctx = NS(cache_config=NS(block_size=64, num_gpu_blocks=64), max_q_seqlen=max(sizes),
             sum_kv_seqlen=inputs.sum_kv_seqlen, max_kv_seqlen=inputs.max_kv_seqlen,
             is_mixed_batch=mixed, num_decode_seqs=len(widths), prefill_layout=layout,
             swa_start_pos=tuple(inputs.history_lengths[len(widths):].tolist()))
    cls = DefaultOpsBackend.get_v41_attention_metadata_cls()
    meta = cls.from_step_context(attn, ctx, slot=slots, total_tokens=sum(sizes))
    if mixed:
        shared = V41SharedStepState()
        decode, prompt = shared.partitions(meta, slots)
        assert decode[1].is_decoding and decode[1].cu_q_seqlens.tolist() == [0, 1, 4]
        assert not prompt[1].is_decoding and prompt[1].cu_q_seqlens.tolist() == [0, 192, 224, 288]
        assert decode[3] is not prompt[3] and decode[1].prefill_index_k_cache is not prompt[1].prefill_index_k_cache
        assert prompt[1].max_kv_seqlen == max(attn.kv_seqlens[2:]).item()
        floor = torch.tensor([0, 0, 80, 90, 100])
        rebuilt = _replay_model()._with_prompt_floor(meta, slots, floor)
        assert rebuilt.decode_part is meta.decode_part and rebuilt.prefill_part.kv_floor.tolist() == [80, 90, 100]
    model = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    model.args = NS(window_size=128)
    model._attn_metadata_cls = cls
    with patch.object(cls, 'build_replay', wraps=cls.build_replay) as build:
        rows, replay, count = model._layout_replay(ctx, meta, slots, None)
    n = sum(widths)
    assert rows.tolist() == [*range(n), *range(n + 64, n + 224)]
    assert count == n + 160 and replay.decode_part is meta.decode_part
    assert replay.replay_slots.tolist() == slots[:-1].tolist()
    assert (replay.prefill_part or replay).q_seqlens.tolist() == [128, 32]
    assert build.call_args.kwargs['sum_uncompressed_kv'] == 160 + 128

    # Only a pure prefill rank needs the one-token EP placeholder.
    ctx.prefill_layout = PrefillLayout(layout.lengths, (), (128,) * 3)
    with patch.object(cls, 'build_replay', wraps=cls.build_replay) as build:
        _, replay, count = model._layout_replay(ctx, meta, slots, None)
    if mixed:
        assert count == n and replay.prefill_part is None and not replay.replay_placeholder
        build.assert_not_called()
    else:
        assert count == 1 and replay.replay_placeholder and replay.replay_slots.tolist() == [-1]
        assert build.call_args.kwargs['sum_uncompressed_kv'] == 1


@pytest.mark.parametrize('finals', [(), (0,)])
def test_mixed_proposal_probabilities_survive_standalone_prefill(finals):
    from lmdeploy.pytorch.models.deepseek_v41.dspark import run_dspark_propose_epilogue
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    scratch = torch.empty(8, 2, 4)

    def sample(hidden, ids, *, draft_probs_out, **kwargs):
        draft_probs_out.fill_(hidden[0, 0, 0])
        return torch.zeros(len(draft_probs_out), 2, dtype=torch.long), None, draft_probs_out

    model = NS(_draft_probs_scratch=scratch, dspark_draft_query_len=2, sample_proposal=sample)
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = 2
    agent.proposer = NS(skip_nonfinal_context=True, num_speculative_tokens=2, _draft_model=lambda: model)
    policy = NS(max_top_k=0, temperature=None, has_greedy=False)
    mixed = _inputs([3, 3, 128], k=2, layout=PrefillLayout((128,), finals, (0 if finals else 128,)))
    n = 2 + len(finals)
    extra = ARSpecExtraInputs(num_rejected_tokens=torch.zeros(n, dtype=torch.long))
    emit, features = agent._prepare_mixed_block_inputs(mixed, extra)
    assert not emit.is_decoding and emit.seq_length.numel() == n

    def propose(view, extra, value):
        query = _inputs([2] * view.seq_length.numel(), decode=True)
        outputs = dict(hidden_states=torch.full((1, query.input_ids.numel(), 4), value))
        run_dspark_propose_epilogue(agent.proposer, view, extra, query, outputs, policy)
        return extra.draft_probs

    live = propose(emit, features, .75)
    new = propose(_inputs([8]), ARSpecExtraInputs(), .25)
    assert live.data_ptr() == scratch.data_ptr() and live.shape[0] == n
    assert new.data_ptr() == scratch[-1:].data_ptr()
    assert live.eq(.75).all() and new.eq(.25).all()


def _replay_model():
    from lmdeploy.pytorch.backends.default.op_backend import DefaultOpsBackend
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM

    model = object.__new__(DeepseekV41ForCausalLM)
    torch.nn.Module.__init__(model)
    model.args = NS(window_size=128)
    model.enable_return_routed_experts = model.enable_deterministic = False
    model._decoder_replay_cut = 20
    model._cache_config = NS(bounded_swa=True, decoder_swa_bounded_replay='compact',
                             block_size=64, num_gpu_blocks=64)
    model._can_use_decoder_replay = lambda: True
    model._has_early_aux_hidden_states = lambda cut: False
    model._attn_metadata_cls = DefaultOpsBackend.get_v41_attention_metadata_cls()
    return model


def _replay_plan(model, inputs, counts):
    from lmdeploy.pytorch.backends.attention import AttentionMetadata
    from lmdeploy.pytorch.model_inputs import DPMeta

    ctx = NS(**vars(inputs))
    ctx.cache_config = model._cache_config
    ctx.dp_meta = DPMeta(dp_post_cut_num_tokens=counts)
    ctx.has_logits_indices = ctx.logits_indices is not None
    del ctx.logits_indices, ctx.seq_logit_length
    attn = AttentionMetadata(inputs.is_decoding, inputs.block_offsets, q_seqlens=inputs.seq_length,
                             kv_seqlens=inputs.history_lengths + inputs.seq_length)
    meta = model._attn_metadata_cls.from_step_context(attn, ctx, slot=inputs.state_offsets)
    return model._build_decoder_replay_plan(ctx, meta, inputs.state_offsets, 1)


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('synced, env, tail', [(False, '1', 128), (True, '0', 0), (None, '0', 128), (None, '1', 0)])
def test_layout_replay_placeholder_policy(monkeypatch, mixed, synced, env, tail):
    monkeypatch.setenv('LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER', env)
    model = _replay_model()
    model._synced_placeholder_enabled = synced
    inputs = _inputs([6, 512] if mixed else [512], k=int(mixed), layout=PrefillLayout((512,), (), (512,)))
    count = model.get_post_cut_num_tokens(inputs)
    plan = _replay_plan(model, inputs, (count,))
    assert count == plan.rows.numel() == (6 + tail if mixed else max(1, tail))
    assert plan.replay_meta.replay_placeholder == (not mixed and not tail)
    with pytest.raises(RuntimeError, match='DP replay mismatch'):
        _replay_plan(model, inputs, (count + 1,))


@pytest.mark.parametrize('gate', ['lora', 'tail_lora', 'microbatch', 'dcp', 'store', 'disabled', 'exact', 'save'])
def test_layout_replay_exclusions(monkeypatch, gate):
    from lmdeploy.pytorch.models.deepseek_v41 import model as mod

    model = _replay_model()
    cfg = model._cache_config
    cfg.swa_allow_approx_in_exact = True
    inputs = _inputs([512], layout=PrefillLayout((512,), (0,), (0,)))
    if gate == 'lora':
        inputs.local_adapter_ids = torch.tensor([0])
    elif gate == 'tail_lora':
        model._synced_tail_has_lora = True
    elif gate == 'microbatch':
        inputs.enable_microbatch = True
    elif gate == 'dcp':
        monkeypatch.setattr(mod, 'get_dcp_world_rank', lambda: (2, 0))
    elif gate == 'store':
        cfg.kv_transfer_config = NS(kv_connector='MooncakeStoreConnector')
        cfg.has_store_checkpoints = True
    elif gate == 'disabled':
        cfg.decoder_swa_bounded_replay = None
        model._synced_replay_enabled = False
    elif gate == 'exact':
        cfg.swa_recovery_policy = 'exact'
    else:
        inputs.state_save_dst_slots = torch.tensor([1])
    count = model.get_post_cut_num_tokens(inputs)
    assert count == 512
    plan = _replay_plan(model, inputs, (count,))
    assert plan is None or plan.rows is None


def _check_scoring_replay_group(rank, group):
    import torch.distributed as dist

    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager

    cfg = DistConfig(dp=2, dp_rank=rank, attn_tp=1, moe_tp=2)
    ctx = DistContext(rank=rank, dist_config=cfg, dcp_group=DistGroup(),
                      moe_tp_group=DistGroup(rank=rank, gpu_gather_group=group))
    model = _replay_model()
    with get_dist_manager().context(ctx):
        for override, force_exact in ((False, False), (True, False), (True, True)):
            model._cache_config.swa_allow_approx_in_exact = override
            if rank == 0:
                inputs = _inputs([512], layout=PrefillLayout((512,), (), (0,)))
                inputs.swa_force_exact = force_exact
                inputs.logits_indices = torch.arange(512)
                inputs.seq_logit_length = torch.tensor([512])
            else:
                inputs = _inputs([6], decode=True, k=1)
            counts = torch.empty(2, dtype=torch.long)
            dist.all_gather_into_tensor(counts, torch.tensor([model.get_post_cut_num_tokens(inputs)]), group=group)
            sizes = counts.tolist()
            plan = _replay_plan(model, inputs, tuple(sizes))
            rows = plan.rows.numel() if plan.rows is not None else inputs.input_ids.numel()
            expect_r0 = 128 if (override and not force_exact) else 512
            assert plan.dp_updates.moe_tp_sizes == sizes == [expect_r0, 6]
            # Exercise uneven splits with Gloo, which requires equal rows for all_gather.
            out = torch.empty(sum(sizes), dtype=torch.long)
            dist.all_to_all_single(out, torch.full((2 * rows,), rank), sizes, [rows, rows], group=group)
            assert out.tolist() == [0] * sizes[0] + [1] * sizes[1]


async def _dp_worker(rank, size, group):
    from lmdeploy.pytorch.engine.model_agent.dp_utils import DistGatherScalar, DPForwardMeta, GatheredDPForwardMeta

    _check_scoring_replay_group(rank, group)
    model = _replay_model()
    flags = dict(is_spec_enabled=True, is_block_spec_enabled=True, is_microbatch_enabled=True, is_mixed_enabled=True)
    for turn, expected in enumerate(((135, 6), (1, 2), (128, 40))):
        cases = (
            (_inputs([1, 6, 152, 96], layout=PrefillLayout((152, 96), (0,), (0, 128)), k=2),
             _inputs([6], decode=True, k=1)),
            (_inputs([64], layout=PrefillLayout((64,), (), (160,))), _inputs([2], dummy=True)),
            (_inputs([256], layout=PrefillLayout((256,), (0,), (0,))),
             _inputs([40], layout=PrefillLayout((40,), (), (32,)))))
        inputs = cases[turn][rank]
        active = inputs.draft_batch_size()
        meta = DPForwardMeta(inputs.is_decoding, inputs.is_dummy, inputs.input_ids.numel(), False,
                             inputs.seq_length.numel(), inputs.max_kv_seqlen, draft_num_tokens=max(1, active) * 5,
                             block_query_ready=bool(active), num_decode_seqs=inputs.num_decode_seqs,
                             num_final_prefill_seqs=active - inputs.num_decode_seqs,
                             is_mixed_batch=inputs.is_mixed_batch)
        meta.post_cut_num_tokens = model.get_post_cut_num_tokens(inputs)
        model.prepare_mixed_dp_meta(inputs, meta)
        fields = meta.values(**flags)
        width = len(DPForwardMeta.field_names(**flags))
        assert len(fields) == width and all(type(x) is int for x in fields)
        op = DistGatherScalar(fields, size, group=group)
        raw = await op.async_wait()
        assert raw.shape == (2, width) and raw.dtype == torch.int64
        gathered = GatheredDPForwardMeta.from_values(raw, **flags)
        assert tuple(gathered.all_post_cut_num_tokens) == expected
        if turn == 0:
            assert gathered.all_draft_num_tokens == [15, 5]
            assert gathered.any_mixed_batch and not gathered.global_is_decoding


def _run_dp_gloo_worker(rank, world, init_file):
    import asyncio
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=f'file://{init_file}', world_size=world, rank=rank,
                            timeout=timedelta(seconds=60))
    try:
        asyncio.run(_dp_worker(rank, world, dist.group.WORLD))
    finally:
        dist.destroy_process_group()


def test_two_rank_mixed_gloo(tmp_path):
    import torch.multiprocessing as mp

    init_file = str(tmp_path / 'gloo_init')
    mp.spawn(_run_dp_gloo_worker, args=(2, init_file), nprocs=2, join=True)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=cuda)])
def test_draft_valid_count_rebind(device, monkeypatch):
    from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import CUDASingleGraphRunner
    from lmdeploy.pytorch.model_inputs import DPMeta
    from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMeta
    from lmdeploy.pytorch.spec_decode.block_parallel import BlockDraftStepPlan, prepare_query

    monkeypatch.setattr(DPMeta, 'build', staticmethod(lambda n, counts: DPMeta([n], [n])))
    model = NS(backend_config=NS(eager_mode=True), get_meta=lambda: NS(), update_inputs=lambda x: x,
               fill_buffers_cudagraph=lambda m, **kw: kw, update_context_cudagraph=lambda m, ctx: None)
    proposer = NS(model=model, specdecode_config=NS(mask_token_id=254))
    cache = NS(cache_config=NS(kernel_block_size=64))
    meta = CudaGraphMeta(max_batchs=3, max_tokens=15, num_blocks=1, is_decoding=True, device=torch.device(device))
    runner = NS(meta=meta, model=model, _moe_valid_token_count=None, _use_graph=True, _graph=None)
    storage = None
    graph = None
    for real in (2, 0, 1, 3):
        inp = _inputs([5] * max(1, real), device=device, decode=True, dummy=not real)
        inp.target_position_ids = torch.arange(inp.input_ids.numel(), device=device)[None]
        inp.dp_meta = DPMeta([5], [5], dp_batches=[real, 3],
                             block_plan=BlockDraftStepPlan((real, 3), (bool(real), True), False))
        query = prepare_query(proposer, inp, cache)
        assert query.input_ids.numel() == 15
        assert query.state_offsets.tolist() == list(range(real)) + [-1] * (3 - real)
        assert query.moe_valid_token_count.dtype == torch.int32
        runner._ctx_mgr = NS(current_context=lambda: query)
        runner._graph = graph
        CUDASingleGraphRunner._bind_inputs(runner, input_ids=query.input_ids)
        assert query._cudagraph_is_replay is (graph is not None)
        assert (query._cudagraph_max_batches, query._cudagraph_max_tokens) == (3, 15)
        if storage is None:
            storage = query.moe_valid_token_count
        assert query.moe_valid_token_count is storage and storage.item() == real * 5
        if device == 'cuda':
            from lmdeploy.pytorch.kernels.cuda.moe.route_mask import mask_invalid_routes
            if graph is None:
                routes = torch.zeros((15, 2), dtype=torch.int32, device=device)
                mask_invalid_routes(routes, storage)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    routes.fill_(0)
                    mask_invalid_routes(routes, storage)
            graph.replay()
            assert (routes[:real * 5] == 0).all() and (routes[real * 5:] == -1).all()


@cuda
@torch.inference_mode()
def test_bundled_draft_parity_and_active_slots(monkeypatch):
    import asyncio

    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import DSparkAdaptiveVerification
    from lmdeploy.pytorch.models.deepseek_v41.dspark_config import V41_DSPARK_WINDOW_KV_CACHE_NAME
    from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
    from lmdeploy.pytorch.strategies.base.model_agent import effective_accepted_lengths
    from tests.pytorch.model.test_deepseek_v41_dspark import (
        _build_synthetic_dspark_model,
        _make_step_ctx,
        _split_window_regions,
    )

    model, manager, _ = _build_synthetic_dspark_model('cuda')
    cfg = NS(num_speculative_tokens=5, mask_token_id=254, dspark=NS(bundled_draft=True, draft_query_len=5))
    proposer = DSpark(cfg, device='cuda')
    proposer.model = model
    agent = object.__new__(SpecModelAgent)
    agent.proposer, agent.num_spec_tokens, agent.dist_ctx = proposer, 5, None
    agent.cache_config = NS(mixed_prefill_min_final_chunk_tokens=128)
    agent.adaptive_verification = av = DSparkAdaptiveVerification(
        num_spec_tokens=5, max_slots=16, device='cuda', confidence_threshold=0.2)
    dense = _inputs([6, 6, 6], decode=True, device='cuda')
    confidences = torch.tensor([[0.] * 5, [0.7] * 5, [1.] * 5], device='cuda')
    for _ in range(2):
        av.record_confidences(confidences, dense.state_offsets)
    monkeypatch.setattr(av, 'select_decode_budget', lambda *a, **kw: 7)
    extra = ARSpecExtraInputs(output_draft_token_ids=dense.input_ids.reshape(3, 6)[:, 1:])
    agent.prepare_mixed_verification(dense, extra, NS())
    with forbid_cuda_sync():
        packed, decision = agent.prepare_mixed_verification(dense, extra, NS())
    assert dense.input_ids.shape == (1, 18) and packed.input_ids.shape == (1, 10)
    assert packed.seq_length.tolist() == [1, 3, 6]
    assert decision.verification_layout is not None
    layout = PrefillLayout((164, 64, 156), (0,), (0, 128, 32))
    inputs = _inputs([1, 3, 6, *layout.lengths], layout=layout, k=3, device='cuda')
    aux = torch.randn((1, inputs.input_ids.numel(), 768), dtype=torch.bfloat16, device='cuda')
    raw = torch.tensor([1, 3, 5], device='cuda')
    stop = torch.tensor([-1, 1, 0], device='cuda')
    effective = effective_accepted_lengths(raw, stop)
    extra = ARSpecExtraInputs(target_hidden_states=aux, effective_accepted=effective,
                              num_rejected_tokens=torch.tensor([5, 3, 1, 0], device='cuda'),
                              next_token_ids=torch.tensor([4, 16, 22, 29], device='cuda'))
    ring = torch.zeros((3, 6, 144, 584), dtype=torch.float8_e4m3fn, device='cuda')
    reference = torch.zeros_like(ring)

    def engine(buf):
        state = NS(named_state_caches={V41_DSPARK_WINDOW_KV_CACHE_NAME: buf})
        return NS(state_cache_engine=state, block_caches={}, cache_config=agent.cache_config)

    agent.cache_engine = engine(ring)

    def query(ids, slots, history, buf):
        q = torch.full_like(slots, 5)
        positions = (history[:, None] + torch.arange(5, device='cuda')).reshape(1, -1)
        ctx = _make_step_ctx(manager, input_ids=ids, position_ids=positions, q_seqlens=q, kv_seqlens=history + q,
                             state_offsets=slots, window_state=buf, is_decoding=True)
        with manager.context(ctx):
            return model(ids, positions, attn_metadata=ctx.attn_metadata, state_ids=slots)

    calls = []

    def forward(view, cache_engine):
        calls.append(view)
        return query(view.input_ids, view.state_offsets, view.history_lengths, ring)

    proposer._forward = forward
    emit, features = agent._prepare_mixed_block_inputs(inputs, extra)
    assert emit.state_offsets.tolist() == [0, 1, 2, 3]
    assert features.context_lengths.tolist() == [1, 2, 1, 128]
    ids = asyncio.run(proposer.propose_block(emit, features, agent.cache_engine))
    assert len(calls) == 1 and calls[0].input_ids.numel() == 20
    assert calls[0].state_offsets.tolist() == [0, 1, 2, 3]
    assert features.draft_confidences.shape == (4, 5)
    # Independent one-request materialization uses only accepted rows
    # and absolute last-window spans from the original target layout.
    starts = [0, 1, 4, 10, 174, 238]
    for slot, length, trim in [(0, 1, 0), (1, 2, 0), (2, 1, 0), (3, 128, 36), (5, 128, 28)]:
        one = _inputs([length], device='cuda')
        one.state_offsets.fill_(slot)
        one.history_lengths.fill_(142 + slot + trim)
        start = starts[slot] + trim
        model.materialize_context_direct(one, aux[0, start:start + length], engine(reference), eager_mode=True)
    (values, scales), (ephemeral, _) = _split_window_regions(ring)
    (ref_values, ref_scales), _ = _split_window_regions(reference)
    assert torch.equal(values, ref_values) and torch.equal(scales, ref_scales)
    assert values[:, 4].count_nonzero() == 0 and values[:, 5].count_nonzero() > 0
    assert ephemeral[:, 4:].count_nonzero() == 0 and ephemeral[:, :, 8:].count_nonzero() == 0
    ref = query(calls[0].input_ids, calls[0].state_offsets, calls[0].history_lengths, reference)
    assert torch.equal(ids, ref['draft_token_ids'])
    torch.testing.assert_close(features.draft_confidences, ref['draft_confidences'])


@cuda
@torch.inference_mode()
def test_empty_tail_and_dp_phase_restore(target, monkeypatch):
    from lmdeploy.pytorch.model_inputs import DPMeta

    model, _, state, _ = target
    dp = DPMeta([64], [64], dp_token_counts=(64, 6), dp_post_cut_num_tokens=(1, 6))
    original = dict(vars(dp))
    seen = []
    monkeypatch.setattr(torch.distributed, 'all_gather_object', lambda *a, **kw: pytest.fail('object collective'))
    model.layers[21].register_forward_pre_hook(lambda *_: seen.append(dp.dp_token_counts))
    before = state._data[WINDOW][20:].view(torch.uint8).clone()
    result = _step(target, [1], [0], [64], layout=PrefillLayout((64,), (), (128,)), dp_meta=dp)
    assert seen == [(1, 6)] and vars(dp) == original
    assert not result['hidden_states'].count_nonzero() and not result['aux_hidden_states'].count_nonzero()
    assert torch.equal(before, state._data[WINDOW][20:].view(torch.uint8))


@pytest.mark.parametrize('hot_hit', [False, True])
def test_mixed_store_leases_only_prompt_rows(hot_hit):
    from lmdeploy.pytorch.config import ModelCapabilities
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
    from lmdeploy.pytorch.strategies.ar import ARStrategyFactory
    from lmdeploy.pytorch.strategies.ar.model_inputs import pack_mixed_model_inputs
    from tests.pytorch.engine.test_mixed_prefill_decode import _dispatch
    from tests.pytorch.kv_connector.test_v41_mooncake_4owner_replay import _cache, _paging, _seed

    cfg = _cache(HOT, role='kv_producer')
    cfg.enable_mixed_prefill_decode = True
    cfg.mixed_prefill_min_final_chunk_tokens = 128
    with _paging(cfg) as (scheduler, store):
        factory = ARStrategyFactory(NS(bos_token_id=0))
        maker = InputsMakerAsync(
            NS(device_type='cuda'), scheduler, scheduler.state_checkpoints, NS(num_adapters=lambda: 0),
            factory.build_engine_strategy(cfg, scheduler.scheduler_config), factory.build_sampling_strategy(),
            factory.build_model_agent_strategy(),
            InputsMakerConfig(2, 512, cfg.role, 64, 64, -1, True, 0, is_ssm=True, swa_alignment=128,
                              swa_window_size=128, bounded_swa=True, kv_only_store=True, hot_swa_enabled=True,
                              engram_prefix_lookback=3, mixed_prefill_min_final_chunk_tokens=128,
                              mixed_prefill_chunk_alignment=64, enable_mixed_prefill_decode=True,
                              capabilities=ModelCapabilities(True, supports_stateful_mixed_prefill_decode=True)))
        _seed(scheduler, 256, hot=hot_hit)
        decode = scheduler.add_session(2).add_sequence([1, 2, 3])
        _dispatch(maker, maker._make_forward_inputs(True))
        seq = scheduler.add_session(3).add_sequence(range(384))
        payload = maker._make_forward_inputs(False)
        assert payload['running'] == [decode, seq]
        prompt = payload['inputs']
        assert prompt.is_mixed_batch and prompt.num_decode_seqs == 1
        start = 256 if hot_hit else 128
        assert prompt.history_lengths.tolist() == [start]
        assert prompt.engram_prefix_ids.tolist() == [list(range(start - 3, start))]
        assert prompt.swa_write_floor.tolist() == [256]
        assert prompt.swa_kv_floor.tolist() == [0 if hot_hit else 128]
        dense = _inputs([1], decode=True)
        packed = pack_mixed_model_inputs(dense, prompt)
        assert packed.swa_write_floor.tolist() == [0, 256]
        assert packed.swa_hot_restore.tolist() == [False, hot_hit]
        assert packed.swa_save_offsets == (0, 0)
        assert packed.engram_prefix_len.tolist() == [0, 3]
        assert packed.logits_indices.tolist() == [0, 384 - start]
        assert packed.seq_logit_length is None
        plan = maker._plan_hot_swa(scheduler.hot_swa, [seq], prompt, payload['cache_inputs'])
        assert bool(plan.hot_swa_restore_plan) == hot_hit
        assert all(src == seq.logical_state for src, _ in plan.hot_swa_commit_plan)
        scheduler.hot_swa.dispatched(plan.hot_swa_commit_plan, plan.hot_swa_restore_plan)
        saves = payload['kv_connector_metadata'].save_requests
        assert len(saves) == 1 and saves[0].request_id == seq.seq_id
        assert saves[0].state is None
        assert store._state_slots is None
        maker.config.bounded_swa = False
        assert not maker.can_mix()


def test_stop_before_mixed_commit_and_proposal(monkeypatch):
    from tests.pytorch.engine.test_mixed_prefill_decode import _add, _dispatch, _execute, _maker, _worker

    maker, factory, _ = _maker(True, stateful=True, method='dspark', num_spec_tokens=5)
    agent = _worker(monkeypatch, factory, True, 5)

    async def draft_five(inputs, extra, cache):
        return extra.next_token_ids[:, None] + torch.arange(1, 6)

    agent.spec_agent.proposer.propose_block = draft_five
    _add(maker, 0, 3, max_new_tokens=3)
    first = maker._make_forward_inputs(True)
    _dispatch(maker, first)
    _execute(agent, first)
    agent.cache_config.swa_alignment = 128
    agent.dist_config = agent.dist_ctx.dist_config
    agent.stream = None
    events = []

    def commit(state, slots, history, physical, accepted):
        events.append(('commit', slots.tolist(), physical.tolist(), accepted.tolist()))
        return True

    def capture(window, slots, history, accepted, stream):
        events.append(('capture', slots.tolist(), accepted.tolist()))

    original = agent.spec_agent.async_model_forward

    async def propose(inputs, extra, sampling):
        events.append(('draft', extra.stop_pos.tolist(), extra.effective_accepted.tolist()))
        return await original(inputs, extra, sampling)

    agent.state_cache_engine = NS(named_state_caches={WINDOW: object()}, hot_swa=NS(capture_decode=capture))
    agent.patched_model.get_model = lambda: NS(commit_spec_state=commit)
    agent.spec_agent.async_model_forward = propose
    _add(maker, 1, 2)
    _add(maker, 2, 20)
    payload = maker._make_forward_inputs(False)
    payload['delta'].may_cross_swa_boundary = True
    slot = agent.step_inputs.model_inputs.state_offsets.tolist()
    result = _execute(agent, payload)
    assert events == [('commit', slot, [6], [2]), ('capture', slot, [2]), ('draft', [1, -1], [2, 1])]
    assert result.stop_pos.tolist() == [1, -1] and result.target_state_committed
    assert result.next_token_ids[0, 2:].tolist() == [-1] * 4
    assert agent.step_inputs.model_inputs.state_offsets[0] == -1
    assert agent.step_inputs.model_inputs.history_lengths.tolist() == [5, 2]


def _gpu_rank(rank, tmp_path):
    """Run the serving planner, two unequal rank-local targets and a shared
    draft bucket."""
    import asyncio
    import os
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.kernels.cuda.moe.route_mask import mask_invalid_routes
    from lmdeploy.pytorch.model_inputs import step_ctx_manager
    from lmdeploy.pytorch.spec_decode.block_parallel import prepare_query
    from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    os.environ['GLOO_SOCKET_IFNAME'] = 'lo'
    os.environ['LMDEPLOY_DP_SHM_GATHER'] = '1'
    envs.dp_shm_gather = True
    torch.cuda.set_device(rank)
    work = tmp_path / str(rank)
    work.mkdir()
    with pytest.MonkeyPatch.context() as mp, torch.inference_mode():
        fixture = _make_target(work, mp)
        local = next(fixture)
        model, manager, _, _ = local
        dist.init_process_group('gloo', rank=rank, world_size=2, init_method=(tmp_path / 'init').as_uri(),
                                timeout=timedelta(seconds=120))
        try:
            gpu = dist.new_group(backend='nccl')
            agent = object.__new__(BaseModelAgent)
            agent.rank, agent._dp_schedule_round = rank, 0
            agent.dist_config = DistConfig(dp=2, ep=2)
            agent.dist_ctx = NS(cpu_group=dist.group.WORLD, dist_config=agent.dist_config)
            agent.cache_config = NS(enable_mixed_prefill_decode=True)
            agent.state = NS(is_sleeping=False)
            agent.enable_microbatch = False
            agent.patched_model = NS(get_model=lambda: model, update_inputs=lambda view: view)
            spec = agent.spec_agent = object.__new__(SpecModelAgent)
            spec.dist_ctx = spec.draft_dist_ctx = agent.dist_ctx
            spec._enabled, spec.method, spec.num_spec_tokens = True, 'dspark', 5
            spec.specdecode_config = NS(num_speculative_tokens=5, mask_token_id=254,
                                        dspark=NS(bundled_draft=True, draft_query_len=5))
            spec.proposer = DSpark(spec.specdecode_config, device='cuda')
            spec.proposer.model = NS(backend_config=NS(eager_mode=True), get_meta=lambda: NS(),
                                     update_inputs=lambda view: view)
            spec._check_block_draft_topology()
            layout = PrefillLayout((140, 64), (0,), (0, 128)) if not rank else None
            lengths, k = ([1, 5, 140, 64], 2) if not rank else ([6], 1)
            inputs = _inputs(lengths, k=k, device='cuda', decode=bool(rank), layout=layout)
            with patch.object(dist, 'all_gather_object', side_effect=AssertionError):
                planned, _ = asyncio.run(agent._prepare_dp_v1(inputs))
                dp = planned.dp_meta
                assert dp.dp_token_counts == (210, 6) and dp.dp_post_cut_num_tokens == (134, 6)
                assert dp.dp_draft_num_tokens == [15, 5] and dp.block_plan.query_batches == (3, 1)
                assert not dp.dp_is_decoding and dp.dp_is_mixed_batch
                previous = dict(vars(dp))
                captured = []

                def observe(module, args):
                    ctx = manager.current_context()
                    captured.append((ctx.dp_meta.dp_token_counts, ctx.moe_valid_token_count.clone()))

                model.layers[21].ffn.register_forward_pre_hook(observe)
                with step_ctx_manager(manager):
                    _step(local, list(range(len(lengths))), [0] * len(lengths), lengths, k=k,
                          layout=layout, dp_meta=dp)
                counts, valid = captured[0]
                assert counts == (134, 6) and valid.item() == counts[rank]
                assert vars(dp) == previous
            active = dp.block_plan.query_batches[rank]
            draft = _inputs([5] * active, device='cuda', decode=True)
            draft.target_position_ids = torch.arange(active * 5, device='cuda')[None]
            draft.dp_meta = dp
            query = prepare_query(spec.proposer, draft, NS(cache_config=NS(kernel_block_size=64)))
            routes = torch.ones((15, 2), device='cuda', dtype=torch.int32)
            mask_invalid_routes(routes, query.moe_valid_token_count)
            assert (routes[:active * 5] == 1).all() and (routes[active * 5:] == -1).all()
            for _ in range(3):
                valid_rows = (routes[:, 0] >= 0).int().sum()
                dist.all_reduce(valid_rows, group=gpu)
                assert valid_rows.item() == 20
        finally:
            dist.destroy_process_group()
            fixture.close()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='Requires two CUDA GPUs')
def test_dp_rank_mixed_and_decode(tmp_path):
    torch.multiprocessing.spawn(_gpu_rank, args=(tmp_path,), nprocs=2)


def _mixed_sp_config(dim):
    from tests.pytorch.models.test_deepseek_v41_model import _make_engram_v41_config
    from tests.pytorch.models.test_deepseek_v41_vl import _make_tiny_vl_config

    if dim == 5120:
        cfg = _make_engram_v41_config(hidden_size=dim, hc_sinkhorn_iters=20, engram_layer_ids=[])
        # Suite 2 isolates dim=5120 mHC prefill fusion across full_cut without random top-k tie flips;
        # Suite 1 exercises real sparse top-16 + 2-level candidate indexing and prefill TP sharding.
        for c in (cfg, cfg.text_config):
            c.index_topk = 256
            c.candidate_topk_blocks = 64
    else:
        cfg = _make_tiny_vl_config(engram_layer_ids=[1, 14])
        for c in (cfg, cfg.text_config):
            c.num_hidden_layers = 40
            c.compress_ratios = [0, 0] + [2] * 18 + [1] * 20
            c.kv_source_layer_ids = [2, 8, 14, 20]
            c.index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]
            c.candidate_source_layer_id = 20
    for c in (cfg, cfg.text_config):
        c.moe_intermediate_size = 256
        c.index_n_heads = 32
        c.num_experts_per_tok = 1
    return cfg


def _check_mixed_sp_tensor(label, actual, expected, *, atol, rtol):
    """Check every live vector, including exact zeros for omitted queries and
    unused cache rows."""
    assert actual.shape == expected.shape, label
    actual, expected = actual.float(), expected.float()
    assert actual.isfinite().all() and expected.isfinite().all(), label
    live = expected.count_nonzero(dim=-1) > 0
    assert torch.equal(actual.count_nonzero(dim=-1) > 0, live), label
    cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
    minimum = cosine.masked_fill(~live, 1.).amin().item()
    maximum = (actual - expected).abs().amax().item()
    print(f'{label} max_abs={maximum} min_cosine={minimum}', flush=True)
    assert minimum > 0.999, label
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=lambda msg: f'{label} {msg}')


def _commit_mixed_verify(model, state, starts, widths):
    from lmdeploy.pytorch.kernels.cuda.v41_spec_rollback import snapshot_window_slots_fp8

    k = len(widths)
    tx = model._pending_spec_tx
    slots = torch.arange(k, device='cuda')
    assert tx is not None and torch.equal(tx.slot, slots)
    history = torch.tensor(starts[:k], device='cuda')
    lengths = torch.tensor(widths, device='cuda')
    accepted = lengths.clamp_max(2)
    window = state._tensors[WINDOW]
    prompt = window[:, k:].view(torch.uint8).clone()
    with forbid_cuda_sync():
        assert model.commit_spec_state(state, slots, history, lengths, accepted)
    assert model._pending_spec_tx is None
    assert torch.equal(prompt, window[:, k:].view(torch.uint8))
    # Verify the rejected suffix against the original snapshot, independently of SP parity.
    after = snapshot_window_slots_fp8(window, slots, history, max(widths))
    offsets = torch.arange(max(widths), device='cuda')
    rejected = (offsets >= accepted[:, None]) & (offsets < lengths[:, None])
    for current, before in zip(after, (tx.window_payload_snap, tx.window_scales_snap), strict=True):
        assert torch.equal(current[:, rejected], before[:, rejected])


def _mixed_sp_case(target, rank, widths, layout, mode, aux, *, masked=False):
    import os
    from contextlib import ExitStack
    from functools import partial
    from unittest.mock import patch

    from lmdeploy.pytorch.models.deepseek_v41.dspark import _unpack_window_tokens_fp8_ref
    from tests.pytorch.models.test_deepseek_v41_model import _clone_state_and_block_caches

    model, manager, initial, pages = target
    model.target_aux_hidden_state_layers = aux
    dim, cut = model.args.dim, model._decoder_replay_cut
    k, n = len(widths), sum(widths)
    sizes = [*widths, *layout.lengths]
    tokens = sum(sizes)
    slots = list(range(len(sizes)))
    starts = [143 + i for i in range(k)] + [0] * len(layout.lengths)
    mask = None
    if masked:
        mask = torch.zeros((1, tokens), dtype=torch.bool, device='cuda')
        mask[:, n + 31::37] = True
        mask[:, -1] = True

    # Seed real decode histories once. Both runs start with the same wrapped SWA rings.
    seed = (model, manager, *_clone_state_and_block_caches(initial, pages))
    model._reset_decoder_floors()
    os.environ['LMDEPLOY_V41_PREFILL_SP_MIN_TOKENS'] = '999999999'
    model._sync_distributed_capabilities()
    _step(seed, slots[:k], [0] * k, starts[:k], policy='exact', decoder_mode='off')
    compact = mode == 'compact'
    exact = mode == 'exact'
    keep = list(range(n))
    logits_rows = list(keep)
    offset = n
    for j, (length, left) in enumerate(zip(layout.lengths, layout.remaining, strict=True)):
        offset += length
        if j in layout.final_rows:
            logits_rows.append(offset - 1)
        if j in layout.final_rows or left < 128:
            keep.extend(range(offset - min(128, length), offset))
    if compact:
        logits_index = torch.tensor(logits_rows, dtype=torch.long, device='cuda')
        live = torch.zeros(tokens, dtype=torch.bool, device='cuda')
        live[keep] = True
    results = []
    for threshold in (999999999, 32):
        os.environ['LMDEPLOY_V41_PREFILL_SP_MIN_TOKENS'] = str(threshold)
        model._sync_distributed_capabilities()
        model._reset_decoder_floors()
        state, blocks = _clone_state_and_block_caches(*seed[2:])
        replica = torch.zeros((10, cut, 128, 584), device='cuda', dtype=torch.float8_e4m3fn)
        gate_rows, index_rows, tail, fused_rows = {}, [], [], []
        with ExitStack() as stack:
            def observe_gate(module, args, *, layer):
                gate_rows.setdefault(layer, []).append(args[0].size(0))

            def observe_tail(module, args):
                meta = args[1]
                tail.append((meta.decode_part.sum_q_seqlen, meta.prefill_part is None))

            def observe_index(module, args):
                index_rows.append(args[0].size(1))

            for lid in (0, cut, len(model.layers) - 1):
                hook = model.layers[lid].ffn.gate.register_forward_pre_hook(partial(observe_gate, layer=lid))
                stack.callback(hook.remove)
            stack.callback(model.layers[cut].attn.register_forward_pre_hook(observe_tail).remove)
            first_index = model.layers[model.args.index_source_layer_ids[0]].attn.indexer
            stack.callback(first_index.wq_b.register_forward_pre_hook(observe_index).remove)
            if dim == 5120:
                mhc = model._hc_impl
                original = mhc.hc_post_expand_rms_norm

                def observe_norm(x, *args, **kwargs):
                    if kwargs.get('return_inv_rms'):
                        fused_rows.append(x.size(1))
                    return original(x, *args, **kwargs)

                stack.enter_context(patch.object(mhc, 'hc_post_expand_rms_norm', observe_norm))
            output = _step((model, manager, state, blocks), slots, starts, sizes, k=k, layout=layout, sync_guard=True,
                           replica=replica, policy='exact' if exact else HOT, decoder_mode='off' if exact else mode,
                           image_mask=mask)
        local = (tokens + 1) // 2 if threshold == 32 else tokens
        tail_rows = local if exact else (len(keep) if compact else tokens)
        assert gate_rows == {0: [local], cut: [tail_rows], len(model.layers) - 1: [tail_rows]}
        assert tail == [(n, compact and len(keep) == n)]
        if sum(layout.lengths) == 347 and first_index.runner.supports_prefill_contig_mqa(model.device):
            assert index_rows == [n, len(range(rank, 347, 2))]
        if dim == 5120:
            # Two encoder FFNs, two attention boundaries up to the cut, then three decoder boundaries.
            assert fused_rows == ([local] * 4 if local > 48 else []) + [tokens] * 3
        if max(widths) > 1:
            _commit_mixed_verify(model, state, starts, widths)
        if masked:
            assert state._tensors[HISTORY][slots[-1], -1] == model.engram_hasher.DEAD
        assert not replica[:k].view(torch.uint8).count_nonzero()
        assert replica[k:].view(torch.uint8).count_nonzero()
        if not aux:
            assert isinstance(output, torch.Tensor)
            output = {'hidden_states': output}
        else:
            assert output['aux_hidden_states'].shape == (1, tokens, len(aux) * dim)
        assert output['hidden_states'].shape == (1, tokens, dim)
        if compact:
            for tensor in output.values():
                assert torch.equal(tensor[0].count_nonzero(dim=-1) > 0, live)
        with forbid_cuda_sync():
            hidden = output['hidden_states']
            logits = model.get_logits(hidden.index_select(1, logits_index) if compact else hidden)
        assert logits.shape == (1, len(logits_rows) if compact else tokens, model.args.vocab_size)
        results.append((output, logits, state._tensors, replica))

    (ref, ref_logits, ref_state, ref_replica), (got, logits, state, replica) = results
    label = f'rank={rank} D={dim} T={tokens} mode={mode} aux={aux}'
    for name in ref:
        _check_mixed_sp_tensor(f'{label} {name}', got[name].reshape(-1, dim), ref[name].reshape(-1, dim),
                               atol=.05, rtol=.01)
    _check_mixed_sp_tensor(f'{label} logits', logits, ref_logits, atol=.05 if dim == 5120 else .02, rtol=.01)
    assert torch.equal(state[HISTORY], ref_state[HISTORY]), label
    _check_mixed_sp_tensor(f'{label} R2', state[R2], ref_state[R2], atol=.003, rtol=.03)
    for name, actual, expected in (('WINDOW', state[WINDOW], ref_state[WINDOW]), ('replica', replica, ref_replica)):
        # Each entry mixes FP8, BF16 RoPE and scale bytes. Compare dequantized rows within one E4M3 step.
        _check_mixed_sp_tensor(f'{label} {name}', _unpack_window_tokens_fp8_ref(actual.flatten(0, 1)),
                               _unpack_window_tokens_fp8_ref(expected.flatten(0, 1)), atol=.03, rtol=.125)


def _exercise_mixed_sp(rank, tmp_path, dim):
    from tests.pytorch.models.test_deepseek_v41_model import (
        TestDeepseekV41TinyForward,
        _close_model_engram_tables,
        _load_model_engram_tables,
    )

    cfg = _mixed_sp_config(dim)
    device = torch.device('cuda', rank)
    helper = TestDeepseekV41TinyForward()
    model, manager = helper._init_deterministic_tiny_model(
        cfg, device, enable_return_routed_experts=False, weight_std=.01, expert_scale_exp=116)
    try:
        if dim == 256:
            _load_model_engram_tables(model, tmp_path, tmp_path / 'shm', device)
            assert all(model.layers[i].engram.placement == 'cpu' for i in (1, 14))
        for layer in model.layers:
            # Keep routing away from near-ties while making VL and text take distinct experts.
            layer.ffn.gate.bias[0] = 10.
            layer.ffn.gate.bias_vl[1] = 10.
        state, pages = helper._allocate_caches(model, cfg, device, num_blocks=64, num_slots=10)
        state._data[WINDOW] = torch.zeros((len(model.layers), 10, 144, 584), device=device, dtype=torch.float8_e4m3fn)
        target = model, manager, state, pages
        with torch.inference_mode():
            if dim == 5120:
                for length in (133, 63):
                    _mixed_sp_case(target, rank, (1, 1), PrefillLayout((length,), (0,), (0,)), 'mask', (3,))
                return
            aux = (37, 38, 39)
            layout = PrefillLayout((151, 64, 132), (0,), (0, 128, 32))
            for layers in ((), aux):
                _mixed_sp_case(target, rank, (1, 1), layout, 'compact', layers)
            _mixed_sp_case(target, rank, (1, 2, 3, 4, 5, 6), layout, 'compact', aux, masked=True)
            _mixed_sp_case(target, rank, (1, 3), PrefillLayout((161,), (), (256,)), 'compact', aux)
            for last in (64, 65):
                _mixed_sp_case(target, rank, (1, 2), PrefillLayout((151, last), (0, 1), (0, 0)), 'mask', aux,
                               masked=True)
            for last in (66, 67):
                _mixed_sp_case(target, rank, (1, 2), PrefillLayout((95, last), (0, 1), (0, 0)), 'exact', aux)
    finally:
        _close_model_engram_tables(model)


def _mixed_sp_tp2_worker(rank, tmp_path):
    import os
    from datetime import timedelta

    import torch.distributed as dist

    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager

    os.environ.update(GLOO_SOCKET_IFNAME='lo', LMDEPLOY_ENGRAM_PLACEMENT='cpu', LMDEPLOY_ENGRAM_CPU_UVA='1',
                      LMDEPLOY_V41_MOE_BACKEND='triton', LMDEPLOY_V41_INDEX_TP_SHARD='1',
                      LMDEPLOY_V41_INDEX_PREFILL_CONTIG='1')
    envs.v41_moe_backend = 'triton'
    envs.v41_decoder_replay_cudagraph = False
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=2, init_method=(tmp_path / 'tp-init').as_uri(),
                            timeout=timedelta(seconds=300))
    try:
        cpu = dist.new_group(backend='gloo')
        tp = DistGroup(rank=rank, gpu_group=dist.group.WORLD, cpu_group=cpu)
        ctx = DistContext(rank=rank, tp_group=tp, attn_tp_group=tp, moe_tp_group=tp, mlp_tp_group=tp,
                          dcp_group=DistGroup(), cpu_group=cpu, dist_config=DistConfig(tp=2))
        with get_dist_manager().context(ctx), torch.no_grad():
            for dim in (256, 5120):
                _exercise_mixed_sp(rank, tmp_path, dim)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available()
                    or not torch.distributed.is_gloo_available(), reason='Requires two CUDA GPUs, NCCL and Gloo')
def test_mixed_prefill_sp_tp2(tmp_path):
    from tests.pytorch.models.test_deepseek_v41_model import _write_tiny_engram_ckpt

    _write_tiny_engram_ckpt(tmp_path, _mixed_sp_config(256))
    torch.multiprocessing.spawn(_mixed_sp_tp2_worker, args=(tmp_path,), nprocs=2, join=True)


def test_exact_swa_resolve_mixed_keeps_prefill_scheduler_tail_floor_zero(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from lmdeploy.pytorch.config import CacheConfig, DistConfig, MiscConfig, ModelCapabilities, ModelConfig
    from lmdeploy.pytorch.engine.executor import build_executor
    from lmdeploy.pytorch.paging.prefill_scheduler import _PrefillScheduler

    caps = ModelCapabilities(supports_mixed_prefill_decode=True, mixed_prefill_min_final_chunk_tokens=128)
    fake_model_cfg = SimpleNamespace(
        capabilities=caps,
        hf_config=SimpleNamespace(),
        model_paradigm='ar',
        use_flash_mla=False,
        mla_index_topk=None,
        supports_mla_fp8_cache=False,
        state_cache_is_indexed=False,
        states_shapes=[],
        enable_replayssm=False,
    )
    sentinel = object()
    monkeypatch.setattr(ModelConfig, 'from_pretrained', Mock(return_value=fake_model_cfg))
    monkeypatch.setattr('lmdeploy.pytorch.engine.executor.uni_executor.UniExecutor', lambda **kwargs: sentinel)

    cache_cfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=0, num_gpu_blocks=32)
    cache_cfg.swa_alignment = 128
    cache_cfg.swa_recovery_policy = 'exact'
    assert not cache_cfg.bounded_swa
    spec_cache_cfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=0, num_gpu_blocks=32)
    spec_cfg = SimpleNamespace(cache_config=spec_cache_cfg, model_config=fake_model_cfg,
                               method='dspark', num_speculative_tokens=5)
    out = build_executor('model', cache_cfg, None, DistConfig(), MiscConfig(),
                         distributed_executor_backend='uni', specdecode_config=spec_cfg)
    assert out is sentinel
    assert cache_cfg.mixed_prefill_min_final_chunk_tokens == 0
    assert spec_cache_cfg.mixed_prefill_min_final_chunk_tokens == 0

    # Even if a caller passes an un-zeroed exact-SWA CacheConfig directly, _PrefillScheduler zeros tail_floor.
    cache_cfg.mixed_prefill_min_final_chunk_tokens = 128
    prefill_sched = _PrefillScheduler(
        SimpleNamespace(max_batches=4), cache_cfg, is_ssm=False,
        block_manager=None, block_trie=None, state_manager=None,
        eviction_helper=None, load_coordinator=None,
    )
    assert prefill_sched.tail_floor == 0


def test_dp_prepare_v1_respects_memdecode_and_require_all_logits(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from lmdeploy.pytorch.config import CacheConfig, DistConfig
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.engine.model_agent.dp_utils import DPForwardMeta
    from lmdeploy.pytorch.model_inputs import ModelInputs

    def _make_agent(model, *, memdecode_agent=None):
        ag = BaseModelAgent.__new__(BaseModelAgent)
        ag.rank = 0
        ag.dist_config = DistConfig(dp=2, ep=2)
        ag.dist_ctx = SimpleNamespace(cpu_group=None, dist_config=ag.dist_config)
        ag.state = SimpleNamespace(is_sleeping=False)
        ag.enable_microbatch = False
        ag._dp_schedule_round = 0
        ag.cache_config = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=0, num_gpu_blocks=32,
                                      enable_mixed_prefill_decode=True)
        ag.cache_config.swa_alignment = 128
        ag.cache_config.swa_recovery_policy = 'hot_swa_plus_bounded_replay'
        assert ag.cache_config.bounded_swa
        ag.spec_agent = SimpleNamespace(
            is_enabled=lambda: False,
            get_proposal_method=lambda: None,
            get_padding_batch_size=lambda n: n,
            shares_target_weights=False,
        )
        ag.memdecode_agent = memdecode_agent
        ag.patched_model = SimpleNamespace(
            get_model=lambda: model,
            get_meta=lambda: SimpleNamespace(),
            update_inputs=lambda x: x,
        )
        ag.kv_connector = None
        ag._av_decode_slots_cpu = None
        return ag

    captured_len = []

    class _FakeGather:
        def __init__(self, vals, world_size, device='cpu', group=None):
            captured_len.append(len(vals))
            self._vals = torch.tensor([vals, vals], dtype=torch.int64)

        async def async_wait(self):
            return self._vals

    monkeypatch.setattr(agent_module, 'DistGatherScalar', _FakeGather)

    # 1. V4.1 model honors require_all_logits=True on both get_post_cut_num_tokens and _can_use_layout_replay.
    v41_model = _replay_model()
    inputs = ModelInputs(
        input_ids=torch.zeros((1, 256), dtype=torch.long),
        seq_length=torch.tensor([256]),
        history_lengths=torch.tensor([0]),
        block_offsets=torch.zeros((1, 4), dtype=torch.int32),
        is_decoding=False,
        num_ignored_history=torch.tensor([0]),
        max_q_seqlen=256,
        max_kv_seqlen=256,
        sum_kv_seqlen=256,
        prefill_layout=PrefillLayout((256,), (0,), (0,)),
    )
    assert v41_model.get_post_cut_num_tokens(inputs) == 128
    assert v41_model.get_post_cut_num_tokens(inputs, require_all_logits=True) == 256
    assert not v41_model._can_use_layout_replay(inputs, require_all_logits=True)

    # 2. _prepare_dp_v1 with require_all_logits=True announces full 256 (matching _async_model_forward).
    ag = _make_agent(v41_model)
    out_inputs, _ = asyncio.run(ag._prepare_dp_v1(inputs.clone(), require_all_logits=True))
    assert out_inputs.dp_meta.dp_post_cut_num_tokens == (256, 256)

    # 3. _prepare_dp_v1 falls back to full num_tokens when model's get_post_cut_num_tokens takes only (inputs).
    ag_1arg = _make_agent(SimpleNamespace(get_post_cut_num_tokens=lambda inp: 128))
    out_1arg, _ = asyncio.run(ag_1arg._prepare_dp_v1(inputs.clone(), require_all_logits=True))
    assert out_1arg.dp_meta.dp_post_cut_num_tokens == (256, 256)

    # 4. _prepare_dp_v1 disables mixed_enabled schema when memdecode_agent is present.
    captured_len.clear()
    ag_mem = _make_agent(v41_model, memdecode_agent=object())
    out_mem, _ = asyncio.run(ag_mem._prepare_dp_v1(inputs.clone()))
    assert captured_len == [len(DPForwardMeta.BASE_FIELDS)]
    assert getattr(out_mem.dp_meta, 'dp_post_cut_num_tokens', None) is None

    # 5. _async_step forwards require_all_logits=True to _prepare_dp_v1 when return_logits=True without spec.
    ag_step = _make_agent(v41_model)
    ag_step._prepare_dp_v1 = AsyncMock(return_value=(None, False))
    monkeypatch.setattr(agent_module, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ag_step))
    dummy_in = SimpleNamespace(is_dummy=True, is_decoding=False, seq_length=torch.tensor([1]),
                               input_ids=torch.tensor([[1]]))
    asyncio.run(ag_step._async_step(inputs=dummy_in, return_logits=True))
    assert ag_step._prepare_dp_v1.await_args.kwargs == {'require_all_logits': True}
