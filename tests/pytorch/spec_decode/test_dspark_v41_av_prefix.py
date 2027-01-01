# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.messages import SpeculativeConfig
from lmdeploy.pytorch.backends.rejection_sampling import PLACEHOLDER_TOKEN_ID
from lmdeploy.pytorch.config import CacheConfig, DistConfig, DSparkConfig, ModelConfig, SpecDecodeConfig, StateCacheSpec
from lmdeploy.pytorch.consts import V4_PACKED_TOKEN_DIM
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta
from lmdeploy.pytorch.models.deepseek_v41.dspark import V41_DSPARK_WINDOW_KV_CACHE_NAME
from lmdeploy.pytorch.models.deepseek_v41.dspark_av import (
    DSparkAdaptiveVerification,
    assign_draft_token_budget,
    build_cost_tables_from_curves,
    expand_sampling_inputs_packed,
    fit_verify_cost_model,
    packed_graph_shape,
    packed_rejection_sample,
)
from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
from lmdeploy.pytorch.spec_decode.dspark_utils import validate_dspark_prefix_config
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

HAS_CUDA = torch.cuda.is_available()


class _RefRejectionImpl:
    """CPU reference implementation mirroring CudaRejectionSamplingImpl
    semantics."""

    def forward_greedy(self, target_token_ids: torch.LongTensor, draft_token_ids: torch.LongTensor):
        bsz, k = draft_token_ids.shape
        out = draft_token_ids.new_full((bsz, k + 1), PLACEHOLDER_TOKEN_ID)
        rej = draft_token_ids.new_zeros((bsz,))
        last = draft_token_ids.new_zeros((bsz,))
        for b in range(bsz):
            rejected = False
            acc = 0
            for pos in range(k):
                if not rejected:
                    t_tok = int(target_token_ids[b, pos].item())
                    out[b, pos] = t_tok
                    last[b] = t_tok
                    acc += 1
                    if int(draft_token_ids[b, pos].item()) != t_tok:
                        rejected = True
            if not rejected:
                b_tok = int(target_token_ids[b, k].item())
                out[b, k] = b_tok
                last[b] = b_tok
                acc += 1
            rej[b] = (k + 1) - acc
        return out, rej, last

    def forward(
        self,
        target_logits: torch.Tensor,
        draft_token_ids: torch.LongTensor,
        bonus_token_ids: torch.LongTensor,
        *,
        is_greedy: torch.Tensor | None,
        random_seeds: torch.Tensor,
        random_offsets: torch.Tensor,
        draft_probs: torch.Tensor | None = None,
    ):
        del random_seeds, random_offsets, draft_probs
        bsz, k, _ = target_logits.shape
        out = draft_token_ids.new_full((bsz, k + 1), PLACEHOLDER_TOKEN_ID)
        rej = draft_token_ids.new_zeros((bsz,))
        last = draft_token_ids.new_zeros((bsz,))
        probs = target_logits.softmax(dim=-1, dtype=torch.float32)
        argmax = target_logits.argmax(dim=-1)
        for b in range(bsz):
            greedy = bool(is_greedy[b].item()) if is_greedy is not None else False
            rejected = False
            acc = 0
            for pos in range(k):
                if not rejected:
                    d_tok = int(draft_token_ids[b, pos].item())
                    assert d_tok >= 0, 'random_rejection_sample requires in-bounds draft token IDs!'
                    if greedy:
                        t_tok = int(argmax[b, pos].item())
                        out[b, pos] = t_tok
                        last[b] = t_tok
                        acc += 1
                        if d_tok != t_tok:
                            rejected = True
                    else:
                        # Deterministic threshold check for unit test reproducibility.
                        if float(probs[b, pos, d_tok].item()) >= 0.5:
                            out[b, pos] = d_tok
                            last[b] = d_tok
                            acc += 1
                        else:
                            rec = int(probs[b, pos].argmax().item())
                            out[b, pos] = rec
                            last[b] = rec
                            acc += 1
                            rejected = True
            if not rejected:
                b_tok = int(bonus_token_ids[b].item())
                out[b, k] = b_tok
                last[b] = b_tok
                acc += 1
            rej[b] = (k + 1) - acc
        return out, rej, last


def _make_sampling_inputs(batch_size: int, *, top_k_vals: list[int], temp_vals: list[float], device: str = 'cpu'):
    top_k = torch.tensor(top_k_vals, dtype=torch.int32, device=device)
    temp = torch.tensor(temp_vals, dtype=torch.float32, device=device)
    has_greedy = any(k == 1 for k in top_k_vals)
    max_top_k = max(top_k_vals)
    return SamplingInputs(
        temperature=temp,
        min_p=torch.zeros(batch_size, dtype=torch.float32, device=device),
        top_p=torch.ones(batch_size, dtype=torch.float32, device=device),
        top_k=top_k,
        bad_words=None,
        bad_mask=None,
        stop_words=None,
        stop_mask=None,
        repetition_penalty=torch.ones(batch_size, dtype=torch.float32, device=device),
        random_seeds=torch.arange(batch_size, dtype=torch.int64, device=device) + 17,
        random_offsets=torch.arange(batch_size, dtype=torch.int64, device=device) * 10,
        num_ignore_eos=torch.full((batch_size,), 5, dtype=torch.int64, device=device),
        batch_size=batch_size,
        max_top_k=max_top_k,
        min_top_p=1.0,
        has_greedy=has_greedy,
    )


def test_survival_budget_allocation_prefix_and_tie_breaking():
    # Request 0: [0.9, 0.9, 0.5] -> surv [0.9, 0.81, 0.405]
    # Request 1: [0.9, 0.9, 0.1] -> surv [0.9, 0.81, 0.081]  (exact ties on first 2 slots!)
    # Request 2: [0.5, 0.5, 0.5] -> surv [0.5, 0.25, 0.125]
    conf = torch.tensor([[0.9, 0.9, 0.5], [0.9, 0.9, 0.1], [0.5, 0.5, 0.5]], dtype=torch.float32)
    idx = torch.tensor([0, 1, 2], dtype=torch.long)

    # Budget=1: tie at 0.9 between req 0 and req 1 -> req 0 wins deterministically!
    caps = torch.tensor([3, 3, 3], dtype=torch.int32)
    assign_draft_token_budget(conf, idx, caps, draft_budget=1)
    assert caps.tolist() == [1, 0, 0]

    # Budget=3: top 2 are both 0.9 (req 0, req 1), 3rd is tie at 0.81 -> req 0 wins!
    caps = torch.tensor([3, 3, 3], dtype=torch.int32)
    assign_draft_token_budget(conf, idx, caps, draft_budget=3)
    assert caps.tolist() == [2, 1, 0]

    # Budget=5: [0.9, 0.9, 0.81, 0.81, 0.5] -> [2, 2, 1]
    caps = torch.tensor([3, 3, 3], dtype=torch.int32)
    assign_draft_token_budget(conf, idx, caps, draft_budget=5)
    assert caps.tolist() == [2, 2, 1]

    # Budget=0 -> all zeros.
    caps = torch.tensor([3, 3, 3], dtype=torch.int32)
    assign_draft_token_budget(conf, idx, caps, draft_budget=0)
    assert caps.tolist() == [0, 0, 0]


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA GPU required.')
def test_survival_budget_triton_matches_cpu_bit_exact():
    torch.manual_seed(99)
    conf_cpu = torch.rand(12, 5, dtype=torch.float32)
    # Inject exact ties across requests.
    conf_cpu[1] = conf_cpu[0]
    conf_cpu[5, 0] = 0.75
    conf_cpu[7, 0] = 0.75
    idx_cpu = torch.arange(12, dtype=torch.long)
    for budget in (0, 1, 5, 13, 27, 45, 60):
        caps_cpu = torch.full((12,), 5, dtype=torch.int32)
        caps_gpu = caps_cpu.cuda()
        assign_draft_token_budget(conf_cpu, idx_cpu, caps_cpu, draft_budget=budget)
        assign_draft_token_budget(conf_cpu.cuda(), idx_cpu.cuda(), caps_gpu, draft_budget=budget)
        assert torch.equal(caps_gpu.cpu(), caps_cpu), f'Mismatch at budget={budget}'
        assert int(caps_gpu.sum().item()) == budget


def test_av_cost_tables_budget_selection_packing_and_graph_shape():
    dense_curve, kv_ms = fit_verify_cost_model([
        (4, 1000, 3.5),
        (4, 5000, 4.3),
        (16, 1000, 4.1),
        (16, 5000, 4.9),
    ])
    assert pytest.approx(kv_ms, rel=1e-4) == 0.0002
    assert len(dense_curve) == 2

    draft_tbl, verify_tbl = build_cost_tables_from_curves(
        [(1, 0.8), (4, 1.0)], [(4, 3.0), (16, 5.0), (20, 7.0), (28, 11.0)],
        max_num_reqs=8, max_batch_tokens=48, cudagraph_limit=16,
    )
    assert verify_tbl[4] == pytest.approx(3.0)
    assert verify_tbl[12] == pytest.approx(5.0)  # step-function pad bucket <= 16
    assert verify_tbl[24] == pytest.approx(9.0)  # linear interpolation between points > 16

    av = DSparkAdaptiveVerification(num_spec_tokens=5, max_slots=16, device='cpu', confidence_threshold=0.2)
    assert av.adaptive_verification_uses_draft_logits is False

    # Record low confidence for slot 0, high confidence for slot 1 (two steps to cycle ring depth=2).
    slots = torch.tensor([0, 1], dtype=torch.long)
    confs = torch.tensor([
        [0.05, 0.05, 0.05, 0.05, 0.05],
        [0.98, 0.95, 0.92, 0.90, 0.88],
    ], dtype=torch.float32)
    av.record_confidences(confs, slots)
    av.record_confidences(confs, slots)

    # Pack verify inputs: slot 0 should be pruned while slot 1 retains its high-confidence drafts!
    dense_ids = torch.arange(12, dtype=torch.long).unsqueeze(0)  # B=2, width=6
    mi = ModelInputs(
        input_ids=dense_ids,
        seq_length=torch.tensor([6, 6], dtype=torch.long),
        history_lengths=torch.tensor([100, 200], dtype=torch.long),
        block_offsets=torch.zeros((2, 4), dtype=torch.int32),
        is_decoding=True,
        num_ignored_history=torch.zeros(2, dtype=torch.long),
        max_q_seqlen=6,
        max_kv_seqlen=206,
        sum_kv_seqlen=312,
        state_offsets=slots,
    )
    extra = ARSpecExtraInputs(
        output_draft_token_ids=dense_ids.view(2, 6)[:, 1:].clone(),
        draft_confidences=confs,
    )
    packed_mi, packed_extra = av.pack_verify_inputs(mi, extra)
    layout = packed_extra.verification_layout
    assert layout is not None
    assert int(layout.verified[0].item()) == 0
    assert int(layout.verified[1].item()) >= 3
    assert packed_mi.input_ids.numel() == int(layout.q_seqlens.sum().item())

    # Verify packed_graph_shape bounds.
    b_cap, t_cap = packed_graph_shape((1, 2, 4, 8, 16), batch=5, tokens=19, max_width=6)
    assert b_cap == 6 and t_cap >= 19


def test_packed_rejection_sampling_greedy_and_mixed_probabilistic():
    impl = _RefRejectionImpl()
    av = DSparkAdaptiveVerification(num_spec_tokens=5, max_slots=8, device='cpu')
    slots = torch.tensor([0, 1, 2], dtype=torch.long)
    scheduled = torch.tensor([5, 5, 5], dtype=torch.int32)
    confs = torch.tensor([
        [0.10, 0.10, 0.10, 0.10, 0.10],  # gets 0 verified drafts (anchor-only)
        [0.95, 0.90, 0.10, 0.10, 0.10],  # gets 2 verified drafts
        [0.99, 0.98, 0.97, 0.96, 0.95],  # gets 5 verified drafts
    ], dtype=torch.float32)
    layout = av.build_layout(slots, scheduled, draft_budget=7, confidence_probs=confs, exact_total_tokens=10)
    assert layout.verified.tolist() == [0, 2, 5]
    assert layout.q_seqlens.tolist() == [1, 3, 6]
    assert layout.offsets.tolist() == [0, 1, 4, 10]

    vocab = 32
    draft_ids = torch.tensor([
        [3, 4, 5, 6, 7],
        [10, 11, 12, 13, 14],
        [20, 21, 22, 23, 24],
    ], dtype=torch.long)
    # Build packed logits [10, vocab]:
    # Req 0 (row 0): anchor predicts 8
    # Req 1 (rows 1,2,3): draft 0=10 matches, draft 1=11 matches, bonus row 3 predicts 19
    # Req 2 (rows 4..9): draft 0=20 matches, draft 1=21 REJECTED (target=29)
    logits = torch.full((10, vocab), -10.0, dtype=torch.float32)
    logits[0, 8] = 10.0
    logits[1, 10] = 10.0
    logits[2, 11] = 10.0
    logits[3, 19] = 10.0
    logits[4, 20] = 10.0
    logits[5, 29] = 10.0
    for r in range(6, 10):
        logits[r, 30] = 10.0

    # 1) Greedy packed rejection:
    s_greedy = _make_sampling_inputs(3, top_k_vals=[1, 1, 1], temp_vals=[0.0, 0.0, 0.0])
    exp_greedy = expand_sampling_inputs_packed(s_greedy, layout)
    assert exp_greedy.batch_size == 10
    # Verify random_offsets and num_ignore_eos adjusted by layout.columns!
    expected_offsets = s_greedy.random_offsets.index_select(0, layout.rows) + layout.columns
    expected_ignore = s_greedy.num_ignore_eos.index_select(0, layout.rows) - layout.columns
    assert torch.equal(exp_greedy.random_offsets, expected_offsets)
    assert torch.equal(exp_greedy.num_ignore_eos, expected_ignore)

    out_g, rej_g, next_g = packed_rejection_sample(impl, logits, draft_ids, exp_greedy, None, layout, s_greedy)
    # Req 0: v=0 -> [8, -1, -1, -1, -1, -1], rej=5, accepted=1
    assert out_g[0].tolist() == [8, -1, -1, -1, -1, -1]
    assert int(rej_g[0].item()) == 5 and int(next_g[0].item()) == 8
    # Req 1: v=2, both accepted + bonus=19 -> [10, 11, 19, -1, -1, -1], rej=3, accepted=3
    assert out_g[1].tolist() == [10, 11, 19, -1, -1, -1]
    assert int(rej_g[1].item()) == 3 and int(next_g[1].item()) == 19
    # Req 2: v=5, draft 0 accepted, draft 1 rejected -> [20, 29, -1, -1, -1, -1], rej=4, accepted=2
    assert out_g[2].tolist() == [20, 29, -1, -1, -1, -1]
    assert int(rej_g[2].item()) == 4 and int(next_g[2].item()) == 29

    # Verify exact last_token_indices formula under AV!
    accepted = 6 - rej_g
    last_idx = layout.offsets[:-1] + (accepted - 1)
    assert last_idx.tolist() == [0, 3, 5]  # exact packed target rows for [8, 19, 29]!

    # 2) Mixed greedy + probabilistic packed rejection (tests non-negative draft_ids & exact post-truncation):
    s_mixed = _make_sampling_inputs(3, top_k_vals=[1, 0, 0], temp_vals=[0.0, 1.0, 1.0])
    exp_mixed = expand_sampling_inputs_packed(s_mixed, layout)
    out_m, rej_m, next_m = packed_rejection_sample(impl, logits, draft_ids, exp_mixed, None, layout, s_mixed)
    assert out_m[0].tolist() == [8, -1, -1, -1, -1, -1] and int(rej_m[0].item()) == 5
    # Req 1 probabilistic: drafts 10, 11 have prob ~1.0 >= 0.5 -> both accepted + bonus=19, truncated at v=2!
    assert out_m[1].tolist() == [10, 11, 19, -1, -1, -1] and int(rej_m[1].item()) == 3
    assert int(next_m[1].item()) == 19
    # Req 2 probabilistic: draft 20 accepted, draft 21 has prob ~0 -> rejected with recovered=29!
    assert out_m[2].tolist() == [20, 29, -1, -1, -1, -1] and int(rej_m[2].item()) == 4

    # 3) Anchors-only layout (draft_budget=0):
    layout_a0 = av.build_layout(slots, scheduled, draft_budget=0, confidence_probs=confs)
    assert layout_a0.anchors_only is True
    out_a0, rej_a0, next_a0 = packed_rejection_sample(
        impl, logits[[0, 3, 5]], draft_ids, s_greedy, None, layout_a0, s_greedy
    )
    assert rej_a0.tolist() == [5, 5, 5]
    assert next_a0.tolist() == [8, 19, 29]


def test_prefix_cache_validation_coupled_state_and_weight_routing():
    target_hf = SimpleNamespace(model_type='deepseek_v41', architectures=['DeepseekV41ForCausalLM'])
    draft_hf = SimpleNamespace(model_type='deepseek_v41_dspark', architectures=['DeepseekV41DSparkModel'])
    target_mc = ModelConfig(
        hidden_size=5120, num_layers=40, num_attention_heads=64, num_key_value_heads=1, head_dim=512,
        bos_token_id=0, eos_token_id=1,
        vocab_size=129280, states_shapes=[((128, V4_PACKED_TOKEN_DIM), torch.float8_e4m3fn)], hf_config=target_hf,
    )
    draft_spec = StateCacheSpec(V41_DSPARK_WINDOW_KV_CACHE_NAME, (144, V4_PACKED_TOKEN_DIM), torch.float8_e4m3fn,
                                layer_ids=[0, 1, 2], prefix_checkpoint=True, store_cacheable=True)
    draft_mc = ModelConfig(
        hidden_size=5120, num_layers=3, num_attention_heads=64, num_key_value_heads=1, head_dim=512,
        bos_token_id=0, eos_token_id=1,
        vocab_size=129280, states_shapes=[((144, V4_PACKED_TOKEN_DIM), torch.float8_e4m3fn)],
        state_cache_specs=[draft_spec], hf_config=draft_hf,
    )
    dspark_cfg = DSparkConfig(
        target_layer_ids=(37, 38, 39), mask_token_id=128799, sample_from_anchor=True, draft_query_len=5,
        verify_block_len=6, checkpoint_block_capacity=5, draft_vocab_size=129280, markov_rank=256,
        markov_head_type='vanilla', enable_confidence_head=True, confidence_head_with_markov=True,
        bundled_draft=True, ring_storage_capacity=144,
    )
    spec_cfg = SpecDecodeConfig(
        model='dummy', method='dspark', num_speculative_tokens=5, model_config=draft_mc, dspark=dspark_cfg,
        enable_adaptive_verification=True,
    )
    dist_cfg = DistConfig()

    # Valid local prefix caching with prefix_cache_state_budget > 0 -> admitted!
    cache_ok = CacheConfig(max_batches=16, block_size=64, num_cpu_blocks=0, num_gpu_blocks=128,
                           enable_prefix_caching=True, prefix_cache_state_budget=8, role=EngineRole.Hybrid)
    validate_dspark_prefix_config(target_mc, cache_ok, spec_cfg, dist_cfg)

    # Zero state budget (cold draft ring!) -> MUST reject!
    cache_cold = CacheConfig(max_batches=16, block_size=64, num_cpu_blocks=0, num_gpu_blocks=128,
                             enable_prefix_caching=True, prefix_cache_state_budget=0, role=EngineRole.Hybrid)
    with pytest.raises(ValueError, match='prefix_cache_state_budget > 0'):
        validate_dspark_prefix_config(target_mc, cache_cold, spec_cfg, dist_cfg)

    # Deferred budget check succeeds before update_cache_config_func populates budget=1024.
    from lmdeploy.pytorch.models.deepseek_v41.dspark import validate_v41_dspark_prefix_config

    validate_v41_dspark_prefix_config(target_mc, cache_cold, spec_cfg, dist_cfg, check_state_budget=False)

    # CPU KV blocks enabled -> MUST reject!
    cache_cpu = CacheConfig(max_batches=16, block_size=64, num_cpu_blocks=16, num_gpu_blocks=128,
                            enable_prefix_caching=True, prefix_cache_state_budget=8, role=EngineRole.Hybrid)
    with pytest.raises(ValueError, match='Hybrid GPU caches'):
        validate_dspark_prefix_config(target_mc, cache_cpu, spec_cfg, dist_cfg)

    # Online RL weight split routes mtp.* to draft and target layers to main.
    agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent._enabled = True
    agent.method = 'dspark'
    agent.specdecode_config = spec_cfg
    w = [
        ('embed.weight', torch.zeros(1)),
        ('layers.37.attn.wq_a.weight', torch.zeros(1)),
        ('mtp.0.main_proj.weight', torch.zeros(1)),
        ('mtp.2.confidence_head.proj.weight', torch.zeros(1)),
    ]
    main_w, draft_w = agent.split_updated_weights(w)
    assert [k for k, _ in main_w] == ['embed.weight', 'layers.37.attn.wq_a.weight']
    assert [k for k, _ in draft_w] == ['mtp.0.main_proj.weight', 'mtp.2.confidence_head.proj.weight']

    # SpeculativeConfig validation checks.
    sc = SpeculativeConfig(method='dspark', num_speculative_tokens=5, enable_adaptive_verification=True,
                           draft_sample_method='probabilistic', confidence_threshold=0.35)
    assert sc.enable_adaptive_verification is True and sc.draft_sample_method == 'probabilistic'
    with pytest.raises(ValueError, match='draft_sample_method'):
        SpeculativeConfig(method='dspark', draft_sample_method='invalid')
    with pytest.raises(ValueError, match='confidence_threshold'):
        SpeculativeConfig(method='dspark', confidence_threshold=1.5)

    # CLI argument plumbing for DSpark AV / sampling flags.
    import argparse

    from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config

    parser = argparse.ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    parsed = parser.parse_args([
        '--speculative-algorithm', 'dspark',
        '--speculative-num-draft-tokens', '5',
        '--speculative-enable-adaptive-verification',
        '--speculative-draft-sample-method', 'probabilistic',
        '--speculative-confidence-threshold', '0.25',
    ])
    cli_sc = get_speculative_config(parsed)
    assert cli_sc is not None
    assert cli_sc.method == 'dspark' and cli_sc.num_speculative_tokens == 5
    assert cli_sc.enable_adaptive_verification is True
    assert cli_sc.draft_sample_method == 'probabilistic'
    assert cli_sc.confidence_threshold == pytest.approx(0.25)
    with pytest.raises(ValueError, match='DSpark adaptive verification'):
        get_speculative_config(parser.parse_args(['--speculative-enable-adaptive-verification']))

    # ARSpecExtraInputs merge/update preserves draft_confidences and drops transient verification_layout.
    e1 = ARSpecExtraInputs(output_draft_token_ids=torch.zeros(2, 5, dtype=torch.long),
                           num_rejected_tokens=torch.zeros(2, dtype=torch.long),
                           draft_confidences=torch.full((2, 5), 0.7), verification_layout='transient')
    e2 = ARSpecExtraInputs(output_draft_token_ids=torch.ones(1, 5, dtype=torch.long),
                           num_rejected_tokens=torch.ones(1, dtype=torch.long),
                           draft_confidences=torch.full((1, 5), 0.3), verification_layout='transient2')
    merged = e1.merge(e2)
    assert merged.draft_confidences is not None and merged.draft_confidences.shape == (3, 5)
    assert merged.verification_layout is None
    delta = ModelInputsDelta(indices=torch.tensor([0, 2]), block_offsets=torch.zeros(2, 1),
                             indice_cpu=np.array([0, 2]), max_q_seqlen=6, max_kv_seqlen=10, sum_kv_seqlen=20)
    updated = merged.update(delta)
    assert updated.draft_confidences is not None and updated.draft_confidences.shape == (2, 5)
    assert updated.verification_layout is None


@pytest.mark.skipif(
    not HAS_CUDA or torch.cuda.get_device_capability() < (8, 9),
    reason='SM89+ FP8 (fp8e4nv) CUDA GPU required.',
)
def test_cuda_state_cache_engine_prefix_restore_and_real_rejection_impl():
    from lmdeploy.pytorch.backends.cuda.rejection_sampling import CudaRejectionSamplingImpl
    from lmdeploy.pytorch.engine.cache_engine.state import StateCacheEngine
    from lmdeploy.pytorch.models.deepseek_v41.dspark import build_v41_dspark_model_config
    from tests.pytorch.model.test_deepseek_v41_dspark import _build_synthetic_dspark_model, _make_step_ctx

    device = 'cuda'
    # 1) Real StateCacheEngine prefix-cache checkpoint/restore on GPU for V4.1 DSpark two-region ring!
    model, ctx_mgr, draft_hf = _build_synthetic_dspark_model(device, num_heads=8)
    draft_mc = build_v41_dspark_model_config(draft_hf, num_spec_tokens=5)
    draft_cc = CacheConfig(
        max_batches=4,
        block_size=64,
        num_cpu_blocks=0,
        num_gpu_blocks=16,
        states_shapes=draft_mc.states_shapes,
        num_state_caches=8,
        enable_prefix_caching=True,
        prefix_cache_state_budget=4,
        role=EngineRole.Hybrid,
    )
    state_engine = StateCacheEngine(draft_cc, draft_mc)
    window_state = state_engine.named_state_caches[V41_DSPARK_WINDOW_KV_CACHE_NAME]
    assert tuple(window_state.shape) == (3, 8, 144, V4_PACKED_TOKEN_DIM)
    assert len(state_engine.connector_state_cache_pools) == 1

    torch.manual_seed(314)
    prefill_len = 150
    target_h = torch.randn(prefill_len, model.args.dim * 3, dtype=torch.bfloat16, device=device)
    pos = torch.arange(prefill_len, dtype=torch.long, device=device)
    c_pf = _make_step_ctx(
        ctx_mgr,
        input_ids=torch.zeros((1, prefill_len), dtype=torch.long, device=device),
        position_ids=pos.unsqueeze(0),
        q_seqlens=torch.tensor([prefill_len], device=device),
        kv_seqlens=torch.tensor([prefill_len], device=device),
        state_offsets=torch.tensor([1], device=device),
        window_state=window_state,
        is_decoding=False,
    )
    with ctx_mgr.context(c_pf):
        model.precompute_and_store_context_kv(target_h, pos, attn_metadata=c_pf.attn_metadata, max_q_seqlen=prefill_len)

    # Save checkpoint of slot 1 -> checkpoint slot 5 (prefix cache save), then run live draft on slot 1.
    state_engine.copy_slots([1], [5], checkpoint_only=True)
    q_ids = torch.tensor([[19, 254, 254, 254, 254]], dtype=torch.long, device=device)
    q_pos = torch.arange(prefill_len, prefill_len + 5, dtype=torch.long, device=device).unsqueeze(0)
    c_live = _make_step_ctx(
        ctx_mgr,
        input_ids=q_ids,
        position_ids=q_pos,
        q_seqlens=torch.tensor([5], device=device),
        kv_seqlens=torch.tensor([prefill_len + 5], device=device),
        state_offsets=torch.tensor([1], device=device),
        window_state=window_state,
        is_decoding=True,
    )
    with ctx_mgr.context(c_live):
        out_live = model(q_ids, q_pos, attn_metadata=c_live.attn_metadata, state_ids=torch.tensor([1], device=device))

    # Clobber slot 1, then restore checkpoint slot 5 -> fresh active slot 3 (prefix cache hit!).
    state_engine.zero_slots(torch.tensor([1], dtype=torch.long, device=device),
                            torch.tensor([True], dtype=torch.bool, device=device))
    state_engine.copy_slots([5], [3], checkpoint_only=True)
    c_hit = _make_step_ctx(
        ctx_mgr,
        input_ids=q_ids,
        position_ids=q_pos,
        q_seqlens=torch.tensor([5], device=device),
        kv_seqlens=torch.tensor([prefill_len + 5], device=device),
        state_offsets=torch.tensor([3], device=device),
        window_state=window_state,
        is_decoding=True,
    )
    with ctx_mgr.context(c_hit):
        out_hit = model(q_ids, q_pos, attn_metadata=c_hit.attn_metadata, state_ids=torch.tensor([3], device=device))
    torch.testing.assert_close(out_hit['draft_token_ids'], out_live['draft_token_ids'], atol=0, rtol=0)
    torch.testing.assert_close(out_hit['draft_confidences'], out_live['draft_confidences'], atol=0, rtol=0)

    # 2) Real CudaRejectionSamplingImpl under packed AV (greedy + mixed probabilistic, zero OOB)!
    cuda_impl = CudaRejectionSamplingImpl()
    av = DSparkAdaptiveVerification(num_spec_tokens=5, max_slots=8, device=device)
    slots = torch.tensor([0, 1, 2], dtype=torch.long, device=device)
    scheduled = torch.tensor([5, 5, 5], dtype=torch.int32, device=device)
    confs = torch.tensor([
        [0.10, 0.10, 0.10, 0.10, 0.10],
        [0.95, 0.90, 0.10, 0.10, 0.10],
        [0.99, 0.98, 0.97, 0.96, 0.95],
    ], dtype=torch.float32, device=device)
    layout = av.build_layout(slots, scheduled, draft_budget=7, confidence_probs=confs, exact_total_tokens=10)
    vocab = 32
    draft_ids = torch.tensor([
        [3, 4, 5, 6, 7],
        [10, 11, 12, 13, 14],
        [20, 21, 22, 23, 24],
    ], dtype=torch.long, device=device)
    logits = torch.full((10, vocab), -20.0, dtype=torch.float32, device=device)
    logits[0, 8] = 20.0
    logits[1, 10] = 20.0
    logits[2, 11] = 20.0
    logits[3, 19] = 20.0
    logits[4, 20] = 20.0
    logits[5, 29] = 20.0
    for r in range(6, 10):
        logits[r, 30] = 20.0

    s_mixed = _make_sampling_inputs(3, top_k_vals=[1, 0, 0], temp_vals=[0.0, 1.0, 1.0], device=device)
    exp_mixed = expand_sampling_inputs_packed(s_mixed, layout)
    out_m, rej_m, next_m = packed_rejection_sample(cuda_impl, logits, draft_ids, exp_mixed, None, layout, s_mixed)
    assert out_m[0].tolist() == [8, -1, -1, -1, -1, -1] and int(rej_m[0].item()) == 5
    assert out_m[1].tolist() == [10, 11, 19, -1, -1, -1] and int(rej_m[1].item()) == 3
    assert out_m[2].tolist() == [20, 29, -1, -1, -1, -1] and int(rej_m[2].item()) == 4
    assert next_m.tolist() == [8, 19, 29]


def test_av_batch_multiple_budget_cudagraph_step_decode_and_state_budget_sync():
    """Verify AV CUDA-graph batch-multiple packing, StepContext positions,
    step_decode, and 1024-budget sync."""
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase
    from lmdeploy.pytorch.model_inputs import StepContext
    from lmdeploy.pytorch.strategies.ar_spec.cudagraph import ARSpecCudagraphStrategy
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs

    # 1) sync_cache_config expands ring max_slots from 130 -> 1154 when prefix_cache_state_budget=1024 resolves.
    av = DSparkAdaptiveVerification(num_spec_tokens=5, max_slots=130, device='cpu', confidence_threshold=0.2)
    cc_big = CacheConfig(max_batches=128, block_size=64, num_cpu_blocks=0, num_gpu_blocks=512,
                         enable_prefix_caching=True, prefix_cache_state_budget=1024, num_state_caches=1154)
    av.sync_cache_config(cc_big)
    assert av.max_slots == 1154
    assert av._ring.live_gpu.shape == (1154, 5)
    high_slots = torch.tensor([1000, 1023, 1100], dtype=torch.long)
    high_confs = torch.tensor([
        [0.05, 0.05, 0.05, 0.05, 0.05],
        [0.98, 0.96, 0.94, 0.92, 0.90],
        [0.95, 0.90, 0.05, 0.05, 0.05],
    ], dtype=torch.float32)
    av.record_confidences(high_confs, high_slots)
    av.record_confidences(high_confs, high_slots)
    # Slot 1023 must retain its recorded confidences (never silently dropped!).
    stale = av._ring.read_stale_np(np.array([1000, 1023, 1100]))
    assert stale[0, 0] == pytest.approx(0.05, abs=1e-5)
    assert stale[1, 0] == pytest.approx(0.98, abs=1e-5)

    # 2) pack_verify_inputs enforces exact T_live % B == 0 with variable per-request widths!
    bsz = 3
    dense_ids = torch.arange(bsz * 6, dtype=torch.long).unsqueeze(0)
    mi = ModelInputs(
        input_ids=dense_ids,
        seq_length=torch.full((bsz,), 6, dtype=torch.long),
        history_lengths=torch.tensor([100, 200, 300], dtype=torch.long),
        block_offsets=torch.zeros((bsz, 8), dtype=torch.int32),
        is_decoding=True,
        num_ignored_history=torch.zeros(bsz, dtype=torch.long),
        max_q_seqlen=6,
        max_kv_seqlen=306,
        sum_kv_seqlen=618,
        state_offsets=high_slots,
    )
    extra = ARSpecExtraInputs(
        output_draft_token_ids=dense_ids.view(bsz, 6)[:, 1:].clone(),
        draft_confidences=high_confs,
    )
    packed_mi, packed_extra = av.pack_verify_inputs(mi, extra, slots_cpu=np.array([1000, 1023, 1100]))
    layout = packed_extra.verification_layout
    assert layout is not None
    t_live = int(packed_mi.input_ids.numel())
    assert t_live % bsz == 0, f'T_live={t_live} must be divisible by B={bsz} for CUDAGraphRunner!'
    assert packed_mi.target_position_ids is None
    assert packed_mi.max_q_seqlen == (1 if layout.anchors_only else 6)
    # Per-request widths remain variable (slot 1000 pruned to 0, slot 1023 high!).
    assert int(layout.verified[0].item()) == 0
    assert int(layout.verified[1].item()) >= 3
    # ARSpecCudagraphStrategy.get_max_tokens >= T_live for every capture bucket >= bsz!
    cg_strat = ARSpecCudagraphStrategy(num_spec_tokens=5, method='dspark')
    assert cg_strat.get_max_tokens(4, bsz, t_live) >= t_live
    # StepContext.get_mask_and_position_ids produces exact ragged positions!
    _, pos_ids = StepContext.get_mask_and_position_ids(packed_mi)
    expected_pos = (mi.history_lengths.index_select(0, layout.rows) + layout.columns).unsqueeze(0)
    assert torch.equal(pos_ids, expected_pos)

    # 3) step_decode on unpacked rectangular ModelInputs advances history_lengths by exact accepted counts!
    from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraOutputs, ARSpecStoppingCriteria

    step_inputs = ARSpecStepInputs(_pad_token_id=0, _num_spec_tokens=5)
    # Simulate rejection results: req 0 accepted 1 (rej=5), req 1 accepted 4 (rej=2), req 2 accepted 2 (rej=4).
    rej = torch.tensor([5, 2, 4], dtype=torch.long)
    post_extra = ARSpecExtraInputs(
        output_draft_token_ids=torch.zeros((bsz, 5), dtype=torch.long),
        num_rejected_tokens=rej,
        output_token_ids=torch.full((bsz, 6), PLACEHOLDER_TOKEN_ID, dtype=torch.long),
    )
    stopping = ARSpecStoppingCriteria(num_appendable_ids=torch.full((bsz,), 10, dtype=torch.long))
    s_delta = SamplingInputsDelta(
        num_ignore_eos=torch.zeros(bsz, dtype=torch.long),
        random_offsets=torch.zeros(bsz, dtype=torch.long),
        all_ids=None,
    )
    step_inputs.step_decode(
        mi,  # unpacked rectangular ModelInputs (seq_length=[6,6,6])
        post_extra,
        stopping,
        s_delta,
        torch.tensor([10, 20, 30], dtype=torch.long),
        None,
        ARSpecExtraOutputs(draft_token_ids=post_extra.output_draft_token_ids),
    )
    assert step_inputs.model_inputs.history_lengths.tolist() == [101, 204, 302]
    assert step_inputs.model_inputs.seq_length.tolist() == [6, 6, 6]
    assert step_inputs.model_inputs.max_q_seqlen == 6

    # 4) ExecutorBase._reserve_state_cache_mem syncs num_state_caches & prefix_cache_state_budget to spec_cache_config.
    exec_stub = ExecutorBase.__new__(ExecutorBase)
    exec_stub.cache_config = CacheConfig(
        max_batches=16, block_size=64, num_cpu_blocks=0, num_gpu_blocks=128,
        states_shapes=[((128, V4_PACKED_TOKEN_DIM), torch.float8_e4m3fn)],
        enable_prefix_caching=True, prefix_cache_state_budget=1024,
    )
    exec_stub.model_config = SimpleNamespace(num_layers=1, states_shapes=exec_stub.cache_config.states_shapes,
                                             state_cache_specs=None)
    exec_stub.misc_config = SimpleNamespace(memdecode_config=None)
    exec_stub.memory_model_config = None
    spec_cc = CacheConfig(
        max_batches=16, block_size=64, num_cpu_blocks=0, num_gpu_blocks=128,
        states_shapes=[((144, V4_PACKED_TOKEN_DIM), torch.float8_e4m3fn)],
        enable_prefix_caching=True, prefix_cache_state_budget=0,
    )
    spec_mc = SimpleNamespace(num_layers=3, states_shapes=spec_cc.states_shapes, state_cache_specs=None)
    exec_stub._reserve_state_cache_mem([64 << 30], spec_cache_config=spec_cc, spec_model_config=spec_mc)
    assert exec_stub.cache_config.num_state_caches == 16 + 2 + 1024
    assert spec_cc.num_state_caches == exec_stub.cache_config.num_state_caches
    assert spec_cc.prefix_cache_state_budget == 1024


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA GPU required.')
def test_cuda_av_zero_d2h_sync_pack_verify_inputs():
    """Prove pack_verify_inputs + build_layout execute with ZERO
    cudaStreamSynchronize on GPU."""
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import warmup_dspark_av_kernels

    dev = 'cuda'
    warmup_dspark_av_kernels(dev, num_spec_tokens=5)
    av = DSparkAdaptiveVerification(num_spec_tokens=5, max_slots=64, device=dev, confidence_threshold=0.2)

    bsz = 4
    slots_np = np.array([2, 5, 9, 12], dtype=np.int64)
    slots_t = torch.tensor(slots_np, dtype=torch.long, device=dev)
    confs = torch.tensor([
        [0.05, 0.05, 0.05, 0.05, 0.05],
        [0.98, 0.96, 0.94, 0.92, 0.90],
        [0.95, 0.90, 0.85, 0.05, 0.05],
        [0.10, 0.05, 0.05, 0.05, 0.05],
    ], dtype=torch.float32, device=dev)
    av.record_confidences(confs, slots_t)
    av.record_confidences(confs, slots_t)
    torch.cuda.synchronize()

    dense_ids = torch.arange(bsz * 6, dtype=torch.long, device=dev).unsqueeze(0)
    mi = ModelInputs(
        input_ids=dense_ids,
        seq_length=torch.full((bsz,), 6, dtype=torch.long, device=dev),
        history_lengths=torch.tensor([50, 100, 150, 200], dtype=torch.long, device=dev),
        block_offsets=torch.zeros((bsz, 4), dtype=torch.int32, device=dev),
        is_decoding=True,
        num_ignored_history=torch.zeros(bsz, dtype=torch.long, device=dev),
        max_q_seqlen=6,
        max_kv_seqlen=206,
        sum_kv_seqlen=524,
        state_offsets=slots_t,
    )
    extra = ARSpecExtraInputs(
        output_draft_token_ids=dense_ids.view(bsz, 6)[:, 1:].clone(),
        draft_confidences=confs,
    )
    # Run once to warm up scratch buffer allocation, then assert ZERO D2H syncs!
    av.pack_verify_inputs(mi, extra, slots_cpu=slots_np)
    torch.cuda.synchronize()

    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode('error')
        packed_mi, packed_extra = av.pack_verify_inputs(mi, extra, slots_cpu=slots_np)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    torch.cuda.synchronize()

    layout = packed_extra.verification_layout
    assert layout is not None
    assert int(packed_mi.input_ids.numel()) % bsz == 0
    # Verify Triton _pack_verified_rows_cols matches dense expand+mask reference bit-exact.
    steps = torch.arange(6, dtype=torch.long, device=dev)
    valid = steps.unsqueeze(0) < layout.q_seqlens.unsqueeze(1)
    ref_rows = torch.arange(bsz, dtype=torch.long, device=dev).unsqueeze(1).expand_as(valid)[valid]
    ref_cols = steps.unsqueeze(0).expand_as(valid)[valid]
    assert torch.equal(layout.rows, ref_rows)
    assert torch.equal(layout.columns, ref_cols)


def test_wave3_attn_tp_cost_tables_and_pure_greedy_fast_path(monkeypatch):
    """Verify Deliverable 4 (TP1 vs TP8 H200 cost curves) and Deliverable 3
    (pure-greedy fast path)."""
    import asyncio

    from lmdeploy.pytorch.config import CacheConfig, DistConfig, SpecDecodeConfig
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import maybe_build_dspark_av
    from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
    from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent, _expand_sampling_inputs

    # 1) Deliverable 4: attn_tp=1 (DP8+EP8) vs attn_tp=8 (TP8) H200 analytical cost tables.
    cc = CacheConfig(max_batches=32, block_size=64, num_cpu_blocks=0, num_gpu_blocks=64, num_state_caches=128)
    sc_tp1 = SimpleNamespace(
        enable_adaptive_verification=True,
        method='dspark',
        num_speculative_tokens=5,
        dspark=SimpleNamespace(confidence_threshold=None),
        dist_config=DistConfig(dp=8, tp=1, ep=8),
    )
    sc_tp8 = SimpleNamespace(
        enable_adaptive_verification=True,
        method='dspark',
        num_speculative_tokens=5,
        dspark=SimpleNamespace(confidence_threshold=None),
        dist_config=DistConfig(dp=1, tp=8, ep=1),
    )
    av_tp1 = maybe_build_dspark_av(sc_tp1, cc, device='cpu')
    av_tp8 = maybe_build_dspark_av(sc_tp8, cc, device='cpu')
    assert av_tp1 is not None and av_tp1.attn_tp == 1
    assert av_tp8 is not None and av_tp8.attn_tp == 8
    d1, v1 = av_tp1.cost_tables
    d8, v8 = av_tp8.cost_tables
    assert v1[1] == pytest.approx(14.4) and v1[6] == pytest.approx(16.0) and v1[64] == pytest.approx(52.0)
    assert v8[1] == pytest.approx(5.20) and v8[6] == pytest.approx(5.75) and v8[384] == pytest.approx(25.80)
    assert d1[1] == pytest.approx(1.05) and d8[1] == pytest.approx(0.75)
    # Survives sync_cache_config expansion!
    cc_big = CacheConfig(max_batches=64, block_size=64, num_cpu_blocks=0, num_gpu_blocks=64, num_state_caches=512)
    av_tp1.sync_cache_config(cc_big)
    assert av_tp1.cost_tables[1][1] == pytest.approx(14.4) and av_tp1.cost_tables[1][64] == pytest.approx(52.0)

    # 2) Deliverable 3: Pure-greedy fast path in _rejection_sampling (rectangular + packed AV + stop_words).
    dev = 'cuda' if HAS_CUDA else 'cpu'
    bsz, num_spec, vocab = 3, 5, 32
    width = num_spec + 1
    torch.manual_seed(777)
    raw_logits = torch.randn(bsz * width, vocab, dtype=torch.float32, device=dev)
    draft_ids = torch.randint(0, vocab, (bsz, num_spec), dtype=torch.long, device=dev)
    # Force EOS token 7 to be highest at row 0 pos 1 so num_ignore_eos > 0 masks it!
    raw_logits.view(bsz, width, vocab)[0, 1, 7] = 50.0
    draft_ids[0, 0] = raw_logits.view(bsz, width, vocab)[0, 0].argmax()
    draft_ids[0, 1] = 7

    si = SamplingInputs(
        max_top_k=1,
        has_greedy=True,
        batch_size=bsz,
        max_num_logprobs=-1,
        logits_processors=[None] * bsz,
        stop_words=torch.tensor([[7, -1], [8, 9], [10, -1]], dtype=torch.long, device=dev),
        stop_mask=torch.tensor([[True, False], [True, True], [True, False]], dtype=torch.bool, device=dev),
        num_ignore_eos=torch.tensor([2, 0, 1], dtype=torch.long, device=dev),
    )

    # Reference slow path via FusedLogitsProcessor + _expand_sampling_inputs.
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor

    exp_si = _expand_sampling_inputs(si, width)
    ref_scores, _ = asyncio.run(FusedLogitsProcessor(exp_si)(raw_logits.clone()))
    if HAS_CUDA:
        sampler = RejectionSampler('cuda')
    else:
        sampler = RejectionSampler.__new__(RejectionSampler)
        torch.nn.Module.__init__(sampler)
        sampler._impl = _RefRejectionImpl()
    ref_out, ref_rej, ref_next = sampler(ref_scores.view(bsz, width, vocab), draft_ids, exp_si)

    # Fast path must NOT call _expand_sampling_inputs or FusedLogitsProcessor!
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = num_spec
    agent.specdecode_config = SpecDecodeConfig(model='', method='dspark', num_speculative_tokens=num_spec)
    agent.misc_config = SimpleNamespace(logprobs_mode=None)
    agent.guided_helper = GuidedSpecHelper(None)
    agent.rejection_sampler = sampler

    mi = ModelInputs(
        input_ids=torch.zeros((1, bsz * width), dtype=torch.long, device=dev),
        seq_length=torch.full((bsz,), width, dtype=torch.long, device=dev),
        history_lengths=torch.full((bsz,), 16, dtype=torch.long, device=dev),
        block_offsets=torch.zeros((bsz, 2), dtype=torch.int32, device=dev),
        is_decoding=True,
        num_ignored_history=torch.zeros(bsz, dtype=torch.long, device=dev),
        max_q_seqlen=width,
        max_kv_seqlen=22,
        sum_kv_seqlen=66,
    )

    def _forbid(*_a, **_kw):
        raise AssertionError('Pure-greedy fast path must bypass SamplingInputs expansion & FusedLogitsProcessor!')

    monkeypatch.setattr('lmdeploy.pytorch.spec_decode.spec_agent._expand_sampling_inputs', _forbid)
    monkeypatch.setattr('lmdeploy.pytorch.spec_decode.spec_agent.FusedLogitsProcessor', _forbid)

    fast_res = asyncio.run(
        agent._rejection_sampling(
            mi,
            ARSpecExtraInputs(target_logits=raw_logits.clone(), output_draft_token_ids=draft_ids),
            si,
        )
    )
    assert torch.equal(fast_res.output_token_ids, ref_out)
    assert torch.equal(fast_res.num_rejected_tokens, ref_rej)
    assert torch.equal(fast_res.next_token_ids, ref_next)
    # Row 0 pos 1 had stop_word=7 with num_ignore_eos=2 (2 - 1 = 1 > 0), so token 7 MUST be suppressed!
    assert int(fast_res.output_token_ids[0, 1].item()) != 7

    # Also test packed AV layout (both variable width and anchors_only=True) on pure-greedy fast path!
    av = DSparkAdaptiveVerification(num_spec_tokens=num_spec, max_slots=16, device=dev)
    for budget in (0, 6):
        confs = torch.tensor(
            [[0.99, 0.98, 0.97, 0.96, 0.95], [0.90, 0.80, 0.10, 0.05, 0.02], [0.20, 0.10, 0.05, 0.02, 0.01]],
            dtype=torch.float32,
            device=dev,
        )
        layout = av.build_layout(
            torch.arange(bsz, dtype=torch.long, device=dev),
            torch.full((bsz,), num_spec, dtype=torch.int32, device=dev),
            draft_budget=budget,
            confidence_probs=confs,
            exact_total_tokens=bsz + budget,
        )
        packed_logits = raw_logits.view(bsz, width, vocab)[layout.rows, layout.columns].contiguous()
        packed_mi = mi.clone(
            input_ids=torch.zeros((1, int(layout.rows.numel())), dtype=torch.long, device=dev),
            seq_length=layout.q_seqlens,
        )
        fast_packed = asyncio.run(
            agent._rejection_sampling(
                packed_mi,
                ARSpecExtraInputs(
                    target_logits=packed_logits.clone(),
                    output_draft_token_ids=draft_ids,
                    verification_layout=layout,
                ),
                si,
            )
        )
        exp_p = expand_sampling_inputs_packed(si, layout)
        ref_p_scores, _ = asyncio.run(FusedLogitsProcessor(exp_p)(packed_logits.clone()))
        ref_p_out, ref_p_rej, ref_p_next = packed_rejection_sample(
            sampler._impl, ref_p_scores, draft_ids, exp_p, None, layout, si
        )
        assert torch.equal(fast_packed.output_token_ids, ref_p_out)
        assert torch.equal(fast_packed.num_rejected_tokens, ref_p_rej)
        assert torch.equal(fast_packed.next_token_ids, ref_p_next)


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA backend required for probabilistic rejection sampling kernel.')
def test_wave3_probabilistic_acceptance_uplift_and_scratch_continuous_batching():
    """Prove true probabilistic p(x)/q(x) drafting with preallocated
    _draft_probs_scratch lifts non-greedy acceptance to ~100% when
    target==draft (including temperature=None -> T=1.0 and merge/update)."""
    import asyncio

    from lmdeploy.pytorch.config import SpecDecodeConfig
    from lmdeploy.pytorch.models.deepseek_v41.dspark import sample_dspark_from_inputs
    from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
    from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
    from tests.pytorch.model.test_deepseek_v41_dspark import _build_synthetic_dspark_model

    dev = 'cuda'
    model, _, _ = _build_synthetic_dspark_model(dev, num_heads=8, sample_method='probabilistic')
    vocab = model.args.vocab_size
    num_spec = model.dspark_num_speculative_tokens
    max_batches = 12
    scratch = torch.zeros((max_batches, num_spec, vocab), dtype=torch.float32, device=dev)
    object.__setattr__(model, '_draft_probs_scratch', scratch)

    # 1) Continuous batching scratch lifecycle: decode (B=3) -> update(keep [0, 2]) -> prefill (B=2) -> merge (B=4).
    torch.manual_seed(4242)
    h_dec = torch.randn(1, 3 * num_spec, model.args.dim, dtype=torch.bfloat16, device=dev)
    ids_dec = torch.zeros((1, 3 * num_spec), dtype=torch.long, device=dev)
    ids_dec.view(3, num_spec)[:, 0] = torch.tensor([3, 7, 11], device=dev)
    si_dec = SamplingInputs(
        temperature=None,  # OpenAI default T=1.0 when non-greedy!
        max_top_k=0,
        has_greedy=False,
        batch_size=3,
        random_seeds=torch.tensor([11, 22, 33], dtype=torch.long, device=dev),
        random_offsets=torch.tensor([0, 0, 0], dtype=torch.long, device=dev),
    )
    d_ids, d_conf, d_probs = sample_dspark_from_inputs(
        model, {'hidden_states': h_dec}, SimpleNamespace(input_ids=ids_dec), si_dec, 3, is_decoding_step=True
    )
    assert d_probs is not None and d_probs.data_ptr() == scratch.data_ptr()
    saved_row0 = d_probs[0].clone()
    saved_row2 = d_probs[2].clone()

    extra_dec = ARSpecExtraInputs(
        output_draft_token_ids=d_ids,
        num_rejected_tokens=torch.zeros(3, dtype=torch.long, device=dev),
        draft_confidences=d_conf,
        draft_probs=d_probs,
        _draft_probs_base=scratch,
    )
    delta = ModelInputsDelta(
        indices=torch.tensor([0, 2], dtype=torch.long, device=dev),
        block_offsets=torch.zeros((2, 1), dtype=torch.int32, device=dev),
        indice_cpu=np.array([0, 2]),
        max_q_seqlen=6,
        max_kv_seqlen=20,
        sum_kv_seqlen=40,
    )
    extra_kept = extra_dec.update(delta)
    assert extra_kept.draft_probs is not None and extra_kept.draft_probs.shape == (2, num_spec, vocab)

    # Concurrent prefill (B=2, is_decoding_step=False) writes to tail of scratch without clobbering [:2]!
    h_pre = torch.randn(1, 2 * num_spec, model.args.dim, dtype=torch.bfloat16, device=dev)
    ids_pre = torch.zeros((1, 2 * num_spec), dtype=torch.long, device=dev)
    ids_pre.view(2, num_spec)[:, 0] = torch.tensor([15, 19], device=dev)
    si_pre = SamplingInputs(
        temperature=torch.tensor([0.8, 0.8], device=dev),
        max_top_k=0,
        has_greedy=False,
        batch_size=2,
        random_seeds=torch.tensor([44, 55], dtype=torch.long, device=dev),
        random_offsets=torch.tensor([0, 0], dtype=torch.long, device=dev),
    )
    p_ids, p_conf, p_probs = sample_dspark_from_inputs(
        model, {'hidden_states': h_pre}, SimpleNamespace(input_ids=ids_pre), si_pre, 2, is_decoding_step=False
    )
    assert p_probs is not None and p_probs.data_ptr() != scratch.data_ptr()
    saved_pre = p_probs.clone()

    extra_pre = ARSpecExtraInputs(
        output_draft_token_ids=p_ids,
        num_rejected_tokens=torch.zeros(2, dtype=torch.long, device=dev),
        draft_confidences=p_conf,
        draft_probs=p_probs,
        _draft_probs_base=scratch,
    )
    merged = extra_kept.merge(extra_pre)
    assert merged.draft_probs is not None and merged.draft_probs.is_contiguous()
    assert merged.draft_probs.data_ptr() == scratch.data_ptr()
    assert merged.draft_probs.shape == (4, num_spec, vocab)
    assert torch.equal(merged.draft_probs[0], saved_row0)
    assert torch.equal(merged.draft_probs[1], saved_row2)
    assert torch.equal(merged.draft_probs[2:], saved_pre)

    # Greedy request on probabilistic model STILL takes zero-overhead sharded greedy path (draft_probs is None)!
    si_greedy = SamplingInputs(max_top_k=1, has_greedy=True, batch_size=3)
    _, _, g_probs = sample_dspark_from_inputs(
        model, {'hidden_states': h_dec}, SimpleNamespace(input_ids=ids_dec), si_greedy, 3, is_decoding_step=True
    )
    assert g_probs is None

    # 2) Acceptance-length uplift when target distribution matches draft Markov distribution (p == q at T=1.0):
    bsz = 8
    trials = 16
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = num_spec
    agent.specdecode_config = SpecDecodeConfig(model='', method='dspark', num_speculative_tokens=num_spec)
    agent.misc_config = SimpleNamespace(logprobs_mode=None)
    agent.guided_helper = GuidedSpecHelper(None)
    agent.rejection_sampler = RejectionSampler('cuda')

    prob_accepted_total = 0.0
    greedy_accepted_total = 0.0
    for t in range(trials):
        torch.manual_seed(9000 + t)
        # Scale hidden states so top-1 prob is ~0.35 (realistic non-greedy entropy where greedy one-hot rejects often).
        h_step = torch.randn(1, bsz * num_spec, model.args.dim, dtype=torch.bfloat16, device=dev) * 3.0
        q_ids = torch.zeros((1, bsz * num_spec), dtype=torch.long, device=dev)
        q_ids.view(bsz, num_spec)[:, 0] = torch.arange(bsz, device=dev) + 2
        si_step = SamplingInputs(
            temperature=None,  # T=1.0
            max_top_k=0,
            has_greedy=False,
            batch_size=bsz,
            max_num_logprobs=-1,
            logits_processors=[None] * bsz,
            random_seeds=torch.arange(bsz, dtype=torch.long, device=dev) + 100 * t + 7,
            random_offsets=torch.full((bsz,), 10 * t, dtype=torch.long, device=dev),
        )
        prop_ids, prop_conf, prop_q = sample_dspark_from_inputs(
            model, {'hidden_states': h_step}, SimpleNamespace(input_ids=q_ids), si_step, bsz, is_decoding_step=True
        )
        # Build exact matching target logits [B, K+1, V] from draft model's own base + Markov logits!
        with torch.no_grad():
            base_l = model.compute_base_logits(h_step.view(bsz, num_spec, model.args.dim)).float()
            prev_prob = q_ids.view(bsz, num_spec)[:, 0]
            tgt_prob_cols = []
            for k in range(num_spec):
                bias_k = model.markov_head.markov_w2(model.markov_head.markov_w1(prev_prob)).float()
                tgt_prob_cols.append(base_l[:, k] + bias_k)
                prev_prob = prop_ids[:, k]
            tgt_prob_cols.append(torch.zeros((bsz, vocab), dtype=torch.float32, device=dev))
            target_for_prob = torch.stack(tgt_prob_cols, dim=1).reshape(bsz * (num_spec + 1), vocab)

            g_ids, _, _ = model.sample_proposal(h_step, q_ids)
            prev_g = q_ids.view(bsz, num_spec)[:, 0]
            tgt_g_cols = []
            for k in range(num_spec):
                bias_k = model.markov_head.markov_w2(model.markov_head.markov_w1(prev_g)).float()
                tgt_g_cols.append(base_l[:, k] + bias_k)
                prev_g = g_ids[:, k]
            tgt_g_cols.append(torch.zeros((bsz, vocab), dtype=torch.float32, device=dev))
            target_for_greedy = torch.stack(tgt_g_cols, dim=1).reshape(bsz * (num_spec + 1), vocab)

        mi_step = ModelInputs(
            input_ids=torch.zeros((1, bsz * (num_spec + 1)), dtype=torch.long, device=dev),
            seq_length=torch.full((bsz,), num_spec + 1, dtype=torch.long, device=dev),
            history_lengths=torch.full((bsz,), 32, dtype=torch.long, device=dev),
            block_offsets=torch.zeros((bsz, 2), dtype=torch.int32, device=dev),
            is_decoding=True,
            num_ignored_history=torch.zeros(bsz, dtype=torch.long, device=dev),
            max_q_seqlen=num_spec + 1,
            max_kv_seqlen=38,
            sum_kv_seqlen=38 * bsz,
        )
        res_prob = asyncio.run(
            agent._rejection_sampling(
                mi_step,
                ARSpecExtraInputs(
                    target_logits=target_for_prob,
                    output_draft_token_ids=prop_ids,
                    draft_probs=prop_q,
                ),
                si_step,
            )
        )
        res_greedy = asyncio.run(
            agent._rejection_sampling(
                mi_step,
                ARSpecExtraInputs(
                    target_logits=target_for_greedy,
                    output_draft_token_ids=g_ids,
                    draft_probs=None,
                ),
                si_step,
            )
        )
        prob_accepted_total += float(((num_spec + 1) - res_prob.num_rejected_tokens).float().mean().item())
        greedy_accepted_total += float(((num_spec + 1) - res_greedy.num_rejected_tokens).float().mean().item())

    mean_prob_accept = prob_accepted_total / trials
    mean_greedy_accept = greedy_accepted_total / trials
    # When p == q, min(1, p(x)/q(x)) == 1 (modulo BF16->FP32 rounding), so mean_prob_accept ~ 6.0!
    assert mean_prob_accept >= 5.85, f'Expected ~6.0 accepted tokens for p==q, got {mean_prob_accept:.3f}'
    assert mean_prob_accept > mean_greedy_accept + 1.5, (
        f'Expected large uplift over greedy one-hot ({mean_greedy_accept:.3f}), got {mean_prob_accept:.3f}'
    )


def _tp2_wave3_worker(rank: int, rendezvous: str):
    """Spawned TP2 CUDA worker verifying zero-sync AV, single-broadcast token
    sync, and TP2 probabilistic consensus."""
    import torch.distributed as dist

    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, get_dist_manager
    from lmdeploy.pytorch.models.deepseek_v41.dspark import sample_dspark_from_inputs
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import warmup_dspark_av_kernels
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecModelAgentStrategy
    from tests.pytorch.model.test_deepseek_v41_dspark import _build_synthetic_dspark_model

    torch.cuda.set_device(rank)
    dev = torch.device(f'cuda:{rank}')
    dist.init_process_group(backend='nccl', init_method=rendezvous, rank=rank, world_size=2, device_id=dev)
    dist_ctx = None
    try:
        dist_ctx = DistContext.build(rank, DistConfig(tp=2), ccl_backend='nccl')
        with get_dist_manager().context(dist_ctx):
            # ---- A) Deliverable 1: TP2 pack_verify_inputs executes with ZERO cudaStreamSynchronize! ----
            warmup_dspark_av_kernels(dev, num_spec_tokens=5)
            av = DSparkAdaptiveVerification(
                num_spec_tokens=5, max_slots=32, device=dev, confidence_threshold=0.2, attn_tp=8
            )
            bsz = 4
            slots_np = np.array([1, 4, 7, 11], dtype=np.int64)
            slots_t = torch.tensor(slots_np, dtype=torch.long, device=dev)
            # Rank 0 has mixed confidences (partial budget); Rank 1 intentionally has all-0.99 confidences
            # to prove Gloo cpu_group consensus + NCCL gpu_group capacity broadcast enforce Rank 0's layout!
            if rank == 0:
                confs = torch.tensor(
                    [
                        [0.05, 0.05, 0.05, 0.05, 0.05],
                        [0.98, 0.96, 0.94, 0.92, 0.90],
                        [0.95, 0.90, 0.85, 0.05, 0.05],
                        [0.10, 0.05, 0.05, 0.05, 0.05],
                    ],
                    dtype=torch.float32,
                    device=dev,
                )
            else:
                confs = torch.full((bsz, 5), 0.99, dtype=torch.float32, device=dev)
            av.record_confidences(confs, slots_t)
            av.record_confidences(confs, slots_t)
            torch.cuda.synchronize(dev)

            dense_ids = torch.arange(bsz * 6, dtype=torch.long, device=dev).unsqueeze(0)
            mi = ModelInputs(
                input_ids=dense_ids,
                seq_length=torch.full((bsz,), 6, dtype=torch.long, device=dev),
                history_lengths=torch.tensor([50, 100, 150, 200], dtype=torch.long, device=dev),
                block_offsets=torch.zeros((bsz, 4), dtype=torch.int32, device=dev),
                is_decoding=True,
                num_ignored_history=torch.zeros(bsz, dtype=torch.long, device=dev),
                max_q_seqlen=6,
                max_kv_seqlen=206,
                sum_kv_seqlen=524,
                state_offsets=slots_t,
            )
            extra = ARSpecExtraInputs(
                output_draft_token_ids=dense_ids.view(bsz, 6)[:, 1:].clone(),
                draft_confidences=confs,
            )
            # Warmup once, barrier, then run under strict sync_debug_mode('error')!
            av.pack_verify_inputs(mi, extra, dist_ctx=dist_ctx, slots_cpu=slots_np)
            torch.cuda.synchronize(dev)
            dist.barrier(group=dist_ctx.attn_tp_group.cpu_group)

            prev_sync = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode('error')
                packed_mi, packed_extra = av.pack_verify_inputs(mi, extra, dist_ctx=dist_ctx, slots_cpu=slots_np)
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync)
            torch.cuda.synchronize(dev)

            layout = packed_extra.verification_layout
            assert layout is not None
            assert layout.draft_budget < bsz * 5  # Rank 1 obeyed Rank 0's pruned budget!
            gathered_verified = [torch.empty_like(layout.verified) for _ in range(2)]
            dist.all_gather(gathered_verified, layout.verified, group=dist_ctx.attn_tp_group.gpu_group)
            assert torch.equal(gathered_verified[0], gathered_verified[1])

            # ---- B) Deliverable 3: Single flat int64 NCCL broadcast in ARSpecModelAgentStrategy ----
            strat = ARSpecModelAgentStrategy(num_spec_tokens=5)
            if rank == 0:
                next_tok = torch.tensor([101, 202, 303], dtype=torch.long, device=dev)
                b_extra = ARSpecExtraInputs(
                    next_token_ids=next_tok.clone(),
                    last_token_indices=torch.tensor([3, 9, 17], dtype=torch.long, device=dev),
                    output_token_ids=torch.arange(18, dtype=torch.long, device=dev).view(3, 6) + 10,
                    num_rejected_tokens=torch.tensor([2, 0, 4], dtype=torch.long, device=dev),
                )
            else:
                next_tok = torch.zeros(3, dtype=torch.long, device=dev)
                b_extra = ARSpecExtraInputs(
                    next_token_ids=next_tok,
                    last_token_indices=torch.zeros(3, dtype=torch.long, device=dev),
                    output_token_ids=torch.zeros((3, 6), dtype=torch.long, device=dev),
                    num_rejected_tokens=torch.zeros(3, dtype=torch.long, device=dev),
                )

            orig_bcast = dist.broadcast
            bcast_calls = 0

            def _counting_bcast(*a, **kw):
                nonlocal bcast_calls
                bcast_calls += 1
                return orig_bcast(*a, **kw)

            dist.broadcast = _counting_bcast
            torch.cuda.synchronize(dev)
            prev_sync = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode('error')
                with strat.broadcast_next_token(next_tok, b_extra, dist_ctx):
                    pass
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync)
                dist.broadcast = orig_bcast
            torch.cuda.synchronize(dev)

            assert bcast_calls == 1, f'Expected 1 packed NCCL broadcast, got {bcast_calls}'
            assert next_tok.tolist() == [101, 202, 303]
            assert b_extra.next_token_ids.tolist() == [101, 202, 303]
            assert b_extra.last_token_indices.tolist() == [3, 9, 17]
            assert torch.equal(b_extra.output_token_ids, torch.arange(18, dtype=torch.long, device=dev).view(3, 6) + 10)
            assert b_extra.num_rejected_tokens.tolist() == [2, 0, 4]

            # ---- C) Deliverable 2: TP2 probabilistic sample_dspark_from_inputs consensus & in-place scratch ----
            model, _, _ = _build_synthetic_dspark_model(dev, num_heads=16, sample_method='probabilistic')
            # Synchronize shared head + markov_w1 + confidence_head weights identically across TP ranks,
            # and shard markov_w2 properly across TP2!
            for p in model.parameters():
                if (
                    p.dtype in (torch.float32, torch.bfloat16, torch.float16)
                    and p.shape != model.markov_head.markov_w2.weight.shape
                ):
                    dist.broadcast(p.data, src=0, group=dist_ctx.attn_tp_group.gpu_group)
            dist.broadcast(model.get_output_head().weight.data, src=0, group=dist_ctx.attn_tp_group.gpu_group)

            vocab = model.args.vocab_size
            scratch = (
                torch.zeros((8, 5, vocab), dtype=torch.float32, device=dev) if rank == 0 else None
            )
            object.__setattr__(model, '_draft_probs_scratch', scratch)

            torch.manual_seed(5150)
            h_in = torch.randn(1, 2 * 5, model.args.dim, dtype=torch.bfloat16, device=dev)
            dist.broadcast(h_in, src=0, group=dist_ctx.attn_tp_group.gpu_group)
            q_ids = torch.zeros((1, 2 * 5), dtype=torch.long, device=dev)
            q_ids.view(2, 5)[:, 0] = torch.tensor([6, 12], device=dev)

            for temp_t in (None, torch.tensor([0.7, 1.1], device=dev)):
                si_prob = SamplingInputs(temperature=temp_t, max_top_k=50, has_greedy=False, batch_size=2)
                p_ids, p_conf, p_probs = sample_dspark_from_inputs(
                    model, {'hidden_states': h_in}, SimpleNamespace(input_ids=q_ids), si_prob, 2, is_decoding_step=True
                )
                gathered_ids = [torch.empty_like(p_ids) for _ in range(2)]
                gathered_conf = [torch.empty_like(p_conf) for _ in range(2)]
                dist.all_gather(gathered_ids, p_ids, group=dist_ctx.attn_tp_group.gpu_group)
                dist.all_gather(gathered_conf, p_conf, group=dist_ctx.attn_tp_group.gpu_group)
                assert torch.equal(gathered_ids[0], gathered_ids[1])
                torch.testing.assert_close(gathered_conf[0], gathered_conf[1], atol=1e-6, rtol=1e-6)
                if rank == 0:
                    assert p_probs is not None and p_probs.data_ptr() == scratch.data_ptr()
                    torch.testing.assert_close(
                        p_probs.sum(dim=-1), torch.ones((2, 5), device=dev), atol=1e-4, rtol=1e-4
                    )
                else:
                    assert p_probs is None
    finally:
        if dist_ctx is not None:
            dist_ctx.close()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(not HAS_CUDA or torch.cuda.device_count() < 2, reason='Requires >= 2 CUDA GPUs for TP2 NCCL/Gloo.')
def test_tp2_av_zero_sync_packed_broadcast_and_probabilistic_consensus(tmp_path):
    """Run multi-GPU TP2 verification of Deliverables 1, 2, and 3 on real NCCL
    + Gloo process groups."""
    import torch.multiprocessing as mp

    rendezvous = (tmp_path / 'tp2_wave3_store').as_uri()
    mp.spawn(_tp2_wave3_worker, args=(rendezvous,), nprocs=2, join=True)


def test_phase5_stack2_p0_1_b01_consecutive_prefill_scratch_and_merge_fixes(monkeypatch):
    """P0-1/B01 + Opus P2-5 + Neon P3-4 + Neon P1-1: consecutive prefills,
    overlap clone, conf pad, single wait."""
    import torch.distributed as dist

    from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecModelAgentStrategy
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs

    vocab, k_dim = 16, 3
    scratch = torch.zeros((4, k_dim, vocab), dtype=torch.float32)

    # Simulate Prefill 1 (B=2) writing to tail scratch[2:4], then merge_prefill into empty StepInputs.
    p1_vals = torch.arange(2 * k_dim * vocab, dtype=torch.float32).view(2, k_dim, vocab) + 1.0
    scratch[2:4].copy_(p1_vals)
    extra1 = ARSpecExtraInputs(
        output_draft_token_ids=torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long),
        num_rejected_tokens=torch.tensor([0, 0], dtype=torch.long),
        draft_confidences=torch.full((2, k_dim), 0.8),
        draft_probs=scratch[2:4],
        _draft_probs_base=scratch,
    )
    mi1 = ModelInputs(
        input_ids=torch.tensor([[10, 11, 12, 13]], dtype=torch.long),
        seq_length=torch.tensor([2, 2], dtype=torch.long),
        history_lengths=torch.tensor([0, 0], dtype=torch.long),
        block_offsets=torch.zeros((2, 2), dtype=torch.int32),
        is_decoding=False,
        num_ignored_history=torch.zeros(2, dtype=torch.long),
        max_q_seqlen=2,
        max_kv_seqlen=2,
        sum_kv_seqlen=4,
    )
    si = ARSpecStepInputs(_num_spec_tokens=k_dim)
    stop_stub = SimpleNamespace(
        clone=lambda: SimpleNamespace(merge=lambda _o: SimpleNamespace()),
        merge=lambda _o: SimpleNamespace(),
    )
    sdelta = SamplingInputsDelta(
        num_ignore_eos=torch.zeros(2, dtype=torch.long),
        random_offsets=torch.zeros(2, dtype=torch.long),
    )
    ex_out1 = SimpleNamespace(draft_token_ids=extra1.output_draft_token_ids)
    si.merge_prefill(mi1, extra1, stop_stub, sdelta, torch.tensor([7, 8], dtype=torch.long), [None, None], ex_out1)
    # P0-1/B01: Prefill 1 must have been relocated to scratch[0:2] so tail scratch[2:4] is safe!
    assert si.extra_inputs.draft_probs.data_ptr() == scratch.data_ptr()
    assert torch.equal(si.extra_inputs.draft_probs, p1_vals)

    # Now Prefill 2 (B=2) overwrites tail scratch[2:4] BEFORE any decode step.
    p2_vals = torch.arange(2 * k_dim * vocab, dtype=torch.float32).view(2, k_dim, vocab) + 100.0
    scratch[2:4].copy_(p2_vals)
    extra2 = ARSpecExtraInputs(
        output_draft_token_ids=torch.tensor([[9, 10, 11], [12, 13, 14]], dtype=torch.long),
        num_rejected_tokens=torch.tensor([0, 0], dtype=torch.long),
        draft_confidences=None,  # Opus P2-5: missing confidences on one side must pad with 1.0!
        draft_probs=scratch[2:4],
        _draft_probs_base=scratch,
    )
    orig_self_draft = si.extra_inputs.output_draft_token_ids
    orig_self_rej = si.extra_inputs.num_rejected_tokens
    ex_out2 = SimpleNamespace(draft_token_ids=extra2.output_draft_token_ids)
    si.merge_prefill(mi1, extra2, stop_stub, sdelta, torch.tensor([9, 10], dtype=torch.long), [None, None], ex_out2)
    assert torch.equal(si.extra_inputs.draft_probs[:2], p1_vals)
    assert torch.equal(si.extra_inputs.draft_probs[2:4], p2_vals)
    assert si.extra_inputs.draft_confidences is not None
    assert torch.allclose(si.extra_inputs.draft_confidences[:2], torch.full((2, k_dim), 0.8))
    assert torch.allclose(si.extra_inputs.draft_confidences[2:4], torch.ones((2, k_dim)))
    # Neon P3-4: original tensors must NOT have been mutated in place by merge().
    assert orig_self_draft.shape == (2, k_dim)
    assert orig_self_rej.shape == (2,)

    # Direct overlapping ARSpecExtraInputs.merge when self.draft_probs starts mid-buffer (scratch[1:3]).
    scratch2 = torch.zeros((4, k_dim, vocab), dtype=torch.float32)
    a_vals = torch.full((2, k_dim, vocab), 3.0)
    b_vals = torch.full((2, k_dim, vocab), 7.0)
    scratch2[1:3].copy_(a_vals)
    ea = ARSpecExtraInputs(
        output_draft_token_ids=torch.zeros((2, k_dim), dtype=torch.long),
        num_rejected_tokens=torch.zeros(2, dtype=torch.long),
        draft_confidences=None,
        draft_probs=scratch2[1:3],
        _draft_probs_base=scratch2,
    )
    eb = ARSpecExtraInputs(
        output_draft_token_ids=torch.ones((2, k_dim), dtype=torch.long),
        num_rejected_tokens=torch.zeros(2, dtype=torch.long),
        draft_confidences=torch.full((2, k_dim), 0.5),
        draft_probs=b_vals,
        _draft_probs_base=scratch2,
    )
    merged_ab = ea.merge(eb)
    assert torch.equal(merged_ab.draft_probs[:2], a_vals)
    assert torch.equal(merged_ab.draft_probs[2:4], b_vals)
    assert torch.allclose(merged_ab.draft_confidences[:2], torch.ones((2, k_dim)))
    assert torch.allclose(merged_ab.draft_confidences[2:4], torch.full((2, k_dim), 0.5))

    # Neon P1-1: broadcast_next_token calls handle.wait() exactly ONCE.
    wait_calls = {'count': 0}

    class _FakeHandle:
        def wait(self):
            wait_calls['count'] += 1

    monkeypatch.setattr(dist, 'get_global_rank', lambda g, r: 0)
    monkeypatch.setattr(dist, 'get_rank', lambda g: 0)
    monkeypatch.setattr(dist, 'broadcast', lambda t, src=0, group=None, async_op=False: _FakeHandle())
    strat = ARSpecModelAgentStrategy(num_spec_tokens=k_dim)
    nt = torch.tensor([1, 2], dtype=torch.long)
    b_ex = ARSpecExtraInputs(
        last_token_indices=torch.tensor([2, 5], dtype=torch.long),
        output_token_ids=torch.zeros((2, k_dim + 1), dtype=torch.long),
        num_rejected_tokens=torch.zeros(2, dtype=torch.long),
    )
    dctx = SimpleNamespace(attn_tp_group=SimpleNamespace(gpu_group=object()))
    with strat.broadcast_next_token(nt, b_ex, dctx):
        pass
    assert wait_calls['count'] == 1


def test_phase5_stack2_p0_2_b03_av_logprobs_and_r3_routed_experts_remap():
    """P0-2/B03a + B03b: packed AV remaps raw_logprobs and all_routed_experts
    via layout.restore."""
    import asyncio

    from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
    from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    bsz, num_spec, vocab = 2, 3, 12
    av = DSparkAdaptiveVerification(num_spec_tokens=num_spec, max_slots=8, device='cpu')
    confs = torch.tensor([[0.95, 0.90, 0.10], [0.10, 0.10, 0.10]], dtype=torch.float32)
    layout = av.build_layout(
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([num_spec, num_spec], dtype=torch.int32),
        draft_budget=2,
        confidence_probs=confs,
        exact_total_tokens=4,
    )
    assert layout.verified.tolist() == [2, 0]
    assert layout.rows.numel() == 4

    sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler._impl = _RefRejectionImpl()
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = num_spec
    agent.specdecode_config = SpecDecodeConfig(model='', method='dspark', num_speculative_tokens=num_spec)
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logprobs')
    agent.guided_helper = GuidedSpecHelper(None)
    agent.rejection_sampler = sampler

    packed_logits = torch.randn((4, vocab), dtype=torch.float32)
    draft_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
    mi = ModelInputs(
        input_ids=torch.zeros((1, 4), dtype=torch.long),
        seq_length=layout.q_seqlens,
        history_lengths=torch.tensor([10, 10], dtype=torch.long),
        block_offsets=torch.zeros((2, 2), dtype=torch.int32),
        is_decoding=True,
        num_ignored_history=torch.zeros(2, dtype=torch.long),
        max_q_seqlen=num_spec + 1,
        max_kv_seqlen=14,
        sum_kv_seqlen=24,
    )
    si = SamplingInputs(
        max_top_k=1,
        has_greedy=True,
        batch_size=bsz,
        max_num_logprobs=2,
        logits_processors=[None] * bsz,
        random_offsets=torch.zeros(bsz, dtype=torch.long),
    )
    res = asyncio.run(
        agent._rejection_sampling(
            mi,
            ARSpecExtraInputs(
                target_logits=packed_logits.clone(),
                output_draft_token_ids=draft_ids,
                verification_layout=layout,
            ),
            si,
        )
    )
    # P0-2/B03a: logprobs must match rectangular [B*(K+1), 1+max_num_logprobs] = [8, 3].
    assert res.logprobs is not None
    assert res.logprobs.vals.shape == (bsz * (num_spec + 1), 3)
    assert res.logprobs.indices.shape == (bsz * (num_spec + 1), 3)

    # B03b: remapping packed all_routed_experts [4, 2, 2] -> [8, 2, 2] matches rectangular .split([4, 4]).
    packed_r3 = torch.arange(4 * 2 * 2, dtype=torch.int32).to(torch.uint16).view(4, 2, 2)
    remapped = packed_r3.index_select(0, layout.restore.flatten())
    assert remapped.shape == (bsz * (num_spec + 1), 2, 2)
    parts = remapped.split([num_spec + 1, num_spec + 1], dim=0)
    assert torch.equal(parts[0][:3], packed_r3[:3])
    assert torch.equal(parts[1][0], packed_r3[3])


def test_phase5_stack2_p0_3_b02_non_zero_global_rank_and_dp_q_avg_alignment(monkeypatch):
    """P0-3/B02: subgroup global src rank in set_cost_curves/select_budget & DP
    AV global_q_avg alignment."""
    import asyncio

    import torch.distributed as dist

    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod

    # 1. Non-zero global rank for cpu_tp_group local rank 0 (e.g. DP rank 1 owning global ranks 4..7).
    seen_srcs: list[int] = []
    fake_cpu_pg = object()
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda group=None: 4)
    monkeypatch.setattr(dist, 'get_global_rank', lambda group, r: 4 + r)

    def _fake_bcast_obj(payload, src=0, group=None):
        seen_srcs.append(src)

    monkeypatch.setattr(dist, 'broadcast_object_list', _fake_bcast_obj)
    monkeypatch.setattr(dist, 'get_rank', lambda group=None: 0)
    monkeypatch.setattr(dist, 'broadcast', _fake_bcast_obj)
    av = DSparkAdaptiveVerification(num_spec_tokens=5, max_slots=16, device='cpu')
    av.set_cost_curves([(1, 1.0)], [(1, 5.0), (16, 15.0)], tp_group=fake_cpu_pg)
    av.select_budget(np.array([5, 5], dtype=np.int32), np.array([0, 1], dtype=np.int64), tp_group=fake_cpu_pg)
    assert seen_srcs == [4, 4]

    # 2. _prepare_dp_v1 with AV: active DP0 wants q_avg=3, dummy DP1 has raw 1*6 -> global_q_avg=3,
    #    padding_batch_size=max(all_batch_sizes)=2 (not 6//6=1!), and dummy DP1 trimmed to 1*3!
    class _FakeGather:
        def __init__(self, vals, ws, device='cpu', group=None):
            self._vals = vals

        async def async_wait(self):
            # Row 0: active decode B=2, planned_num_tokens=6 (q_avg=3), draft_num_tokens=12
            # Row 1: dummy decode B=1, raw_num_tokens=6, draft_num_tokens=6
            return torch.tensor(
                [
                    [1, 0, 6, 0, 2, 100, 12, 1],
                    [1, 1, 6, 0, 1, 100, 6, 0],
                ],
                dtype=torch.int64,
            )

    monkeypatch.setattr(agent_mod, 'DistGatherScalar', _FakeGather)
    monkeypatch.setattr(dist, 'is_initialized', lambda: False)

    fake_meta = SimpleNamespace(padding_batch_size=0)
    ma = BaseModelAgent.__new__(BaseModelAgent)
    ma.rank = 0
    ma.dist_config = SimpleNamespace(world_size=2, dp=2)
    ma.dist_ctx = SimpleNamespace(cpu_group=None, attn_tp_group=None)
    ma.enable_microbatch = False
    ma.state = SimpleNamespace(is_sleeping=False)
    ma.spec_agent = SimpleNamespace(
        is_enabled=lambda: True,
        num_spec_tokens=5,
        get_proposal_method=lambda: ProposalMethod.DIFFUSION,
        get_padding_batch_size=lambda n: n,
    )
    ma.patched_model = SimpleNamespace(get_meta=lambda: fake_meta, update_inputs=lambda x: x)

    # Test active rank (DP0, B=2, raw 12 -> packed 6).
    mi_active = ModelInputs(
        input_ids=torch.arange(12, dtype=torch.long).unsqueeze(0),
        seq_length=torch.tensor([6, 6], dtype=torch.long),
        history_lengths=torch.tensor([32, 32], dtype=torch.long),
        block_offsets=torch.zeros((2, 2), dtype=torch.int32),
        is_decoding=True,
        is_dummy=False,
        num_ignored_history=torch.zeros(2, dtype=torch.long),
        max_q_seqlen=6,
        max_kv_seqlen=38,
        sum_kv_seqlen=76,
        state_offsets=torch.tensor([0, 1], dtype=torch.long),
    )
    extra_box = [
        ARSpecExtraInputs(
            output_draft_token_ids=torch.zeros((2, 5), dtype=torch.long),
            draft_confidences=torch.tensor([[0.9, 0.9, 0.9, 0.1, 0.1], [0.9, 0.1, 0.1, 0.1, 0.1]]),
        )
    ]
    out_active, _ = asyncio.run(
        ma._prepare_dp_v1(
            mi_active,
            planned_num_tokens=6,
            av=av,
            extra_inputs_box=extra_box,
            slots_cpu=np.array([0, 1], dtype=np.int64),
        )
    )
    assert fake_meta.padding_batch_size == 2
    assert out_active.input_ids.numel() == 6
    assert out_active.dp_meta.dp_batches == [2, 1]
    assert out_active.dp_meta.dp_draft_num_tokens == [12, 6]
    assert extra_box[0].verification_layout is not None
    assert extra_box[0].verification_layout.rows.numel() == 6

    # Test dummy rank (DP1, B=1, raw 6 -> trimmed to 3).
    mi_dummy = ModelInputs(
        input_ids=torch.arange(6, dtype=torch.long).unsqueeze(0),
        seq_length=torch.tensor([6], dtype=torch.long),
        history_lengths=torch.tensor([0], dtype=torch.long),
        block_offsets=torch.zeros((1, 2), dtype=torch.int32),
        is_decoding=True,
        is_dummy=True,
        num_ignored_history=torch.zeros(1, dtype=torch.long),
        max_q_seqlen=6,
        max_kv_seqlen=6,
        sum_kv_seqlen=6,
    )
    out_dummy, _ = asyncio.run(ma._prepare_dp_v1(mi_dummy, av=av))
    assert out_dummy.input_ids.numel() == 3
    assert out_dummy.seq_length.tolist() == [3]
    assert out_dummy.max_q_seqlen == 6


def test_phase5_stack2_b04_noncompact_stateful_stop_truncation_resume():
    """B04: non-compact stateful V4.1/DSpark mid-verify stop truncation sets _recompute_compact_on_resume."""
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, BatchedOutputs
    from lmdeploy.pytorch.messages import MessageStatus
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    # 1. _commit_model_spec_state reports True when target commits non-compact spec state.
    committed_calls: list[tuple] = []
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.spec_agent = SimpleNamespace(num_spec_tokens=3)
    agent.state_cache_engine = SimpleNamespace(named_state_caches={'v41_window_kv_fp8': []})
    raw_model = SimpleNamespace(commit_spec_state=lambda *args: committed_calls.append(args))
    agent.patched_model = SimpleNamespace(get_model=lambda: raw_model)
    mi_commit = SimpleNamespace(
        is_decoding=True,
        is_dummy=False,
        state_offsets=torch.tensor([5], dtype=torch.long),
        history_lengths=torch.tensor([16], dtype=torch.long),
        seq_length=torch.tensor([4], dtype=torch.long),
    )
    ex_commit = SimpleNamespace(num_rejected_tokens=torch.tensor([1], dtype=torch.long))
    assert agent._commit_model_spec_state(mi_commit, ex_commit) is True
    assert len(committed_calls) == 1

    # 2. ARSpecSequenceStrategy sets _recompute_compact_on_resume for spec_state_committed + logical_state >= 0,
    #    while preserving legacy compact=False behavior when spec_state_committed is False.
    strat = ARSpecSequenceStrategy()

    def _mk_msg(logical_state: int):
        calls: list[dict] = []
        msg = SimpleNamespace(
            status=MessageStatus.RUNNING,
            logical_state=logical_state,
            _recompute_compact_on_resume=False,
            finished=False,
            update_token_ids=lambda *a, **kw: calls.append(kw),
        )
        msg.finish = lambda: setattr(msg, 'finished', True)
        return msg

    msg_stateful = _mk_msg(logical_state=5)
    msg_stateless = _mk_msg(logical_state=-1)
    batched = BatchedOutputs(
        next_token_ids=torch.tensor([[10, 11, 12, -1], [20, 21, 22, -1]], dtype=torch.long),
        stopped=torch.tensor([True, True]),
        stop_pos=torch.tensor([1, 1], dtype=torch.long),  # truncated at idx 1 < 3 - 1 = 2
        model_metas=[None, None],
        all_routed_experts=None,
        extra_outputs=None,
        ssm_state_access_id=None,  # non-compact!
        spec_state_committed=True,
    )
    mi_stub = SimpleNamespace(is_decoding=True, seq_length=torch.tensor([4, 4], dtype=torch.long))
    strat.update_running([msg_stateful, msg_stateless], batched, mi_stub, None)
    assert msg_stateful._recompute_compact_on_resume is True
    assert msg_stateless._recompute_compact_on_resume is False

    msg_legacy = _mk_msg(logical_state=5)
    batched_legacy = BatchedOutputs(
        next_token_ids=torch.tensor([[10, 11, 12, -1]], dtype=torch.long),
        stopped=torch.tensor([True]),
        stop_pos=torch.tensor([1], dtype=torch.long),
        model_metas=[None],
        all_routed_experts=None,
        extra_outputs=None,
        ssm_state_access_id=None,
        spec_state_committed=False,
    )
    mi_legacy = SimpleNamespace(is_decoding=True, seq_length=torch.tensor([4]))
    strat.update_running([msg_legacy], batched_legacy, mi_legacy, None)
    assert msg_legacy._recompute_compact_on_resume is False


def test_phase5_stack2_b05_repetition_penalty_draft_prefix_expansion():
    """B05: packed, rectangular, and bonus SamplingInputs append preceding draft prefixes to generated_ids/all_ids."""
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import expand_sampling_inputs_with_draft_prefix
    from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs

    # Zero-overhead no-op when generated_ids and all_ids are both None.
    si_plain = SamplingInputs(max_top_k=5, batch_size=2, random_offsets=torch.zeros(2, dtype=torch.long))
    exp_plain = _expand_sampling_inputs(si_plain, 3)
    assert expand_sampling_inputs_with_draft_prefix(exp_plain, si_plain, torch.tensor([[1, 2], [3, 4]])) is exp_plain

    # Rectangular expansion with generated_ids and all_ids.
    drafts = torch.tensor([[30, 40], [50, 60]], dtype=torch.long)
    si = SamplingInputs(
        max_top_k=5,
        batch_size=2,
        random_offsets=torch.zeros(2, dtype=torch.long),
        repetition_penalty=torch.tensor([1.5, 1.5]),
        generated_ids=torch.tensor([[10, 20], [11, 21]], dtype=torch.long),
        all_ids=torch.tensor([[-1, 10, 20], [5, 11, 21]], dtype=torch.long),
    )
    exp_rect = expand_sampling_inputs_with_draft_prefix(_expand_sampling_inputs(si, 3), si, drafts)
    assert exp_rect.generated_ids.tolist() == [
        [-1, -1, 10, 20],
        [-1, 10, 20, 30],
        [10, 20, 30, 40],
        [-1, -1, 11, 21],
        [-1, 11, 21, 50],
        [11, 21, 50, 60],
    ]
    assert exp_rect.all_ids.tolist() == [
        [-1, -1, -1, 10, 20],
        [-1, -1, 10, 20, 30],
        [-1, 10, 20, 30, 40],
        [-1, -1, 5, 11, 21],
        [-1, 5, 11, 21, 50],
        [5, 11, 21, 50, 60],
    ]

    # Packed expansion matches exact (row, col) prefixes.
    av = DSparkAdaptiveVerification(num_spec_tokens=2, max_slots=4, device='cpu')
    layout = av.build_layout(
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([2, 2], dtype=torch.int32),
        draft_budget=2,
        confidence_probs=torch.tensor([[0.99, 0.98], [0.10, 0.10]]),
        exact_total_tokens=4,
    )
    exp_pack = expand_sampling_inputs_packed(si, layout, draft_token_ids=drafts)
    assert exp_pack.generated_ids.tolist() == [
        [-1, -1, 10, 20],
        [-1, 10, 20, 30],
        [10, 20, 30, 40],
        [-1, -1, 11, 21],
    ]
    assert exp_pack.all_ids.tolist() == [
        [-1, -1, -1, 10, 20],
        [-1, -1, 10, 20, 30],
        [-1, 10, 20, 30, 40],
        [-1, -1, 5, 11, 21],
    ]


def test_phase5_stack2_b06_a10_a15_opus_p2_9_draft_lifecycle():
    """B06 + A10 + A15 + Opus P2-9: empty post-sleep(2) check, E5M2 wo_a,
    MegaMoE workspaces, scratch sleep/wakeup."""
    from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config
    from lmdeploy.pytorch.model_inputs import SpecModelBuildContext, StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41.dspark import (
        DeepseekV41DSparkModel,
        alloc_dspark_draft_probs_scratch,
        prepare_v41_dspark_hf_config,
    )
    from lmdeploy.pytorch.models.patch import BuildModelContext, build_model_context

    raw_cfg = DeepseekV41Config(
        architectures=['DeepseekV41ForCausalLM'],
        dtype='bfloat16',
        quantization_config=None,
        text_config={
            'vocab_size': 64,
            'hidden_size': 256,
            'moe_intermediate_size': 128,
            'num_hidden_layers': 6,
            'num_attention_heads': 8,
            'num_key_value_heads': 1,
            'head_dim': 512,
            'qk_rope_head_dim': 64,
            'q_lora_rank': 64,
            'o_lora_rank': 64,
            'o_groups': 4,
            'rms_norm_eps': 1e-20,
            'n_routed_experts': 8,
            'n_shared_experts': 1,
            'num_experts_per_tok': 2,
            'dspark_n_routed_experts': 4,
            'dspark_num_experts_per_tok': 2,
            'dspark_block_size': 3,
            'num_nextn_predict_layers': 2,
            'dspark_target_layer_ids': [4, 5],
            'dspark_noise_token_id': 2,
            'dspark_markov_rank': 32,
            'hc_mult': 4,
            'hc_sinkhorn_iters': 5,
            'hc_eps': 1e-6,
            'sliding_window': 128,
        },
    )
    draft_hf = prepare_v41_dspark_hf_config(raw_cfg)
    bm_ctx = BuildModelContext(
        enable_deterministic=True,
        quant_config=None,
        spec_model_ctx=SpecModelBuildContext(target_aux_hidden_state_layers=(4, 5), speculative_mask_token_id=2),
    )
    with build_model_context(bm_ctx):
        draft = DeepseekV41DSparkModel(draft_hf, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')

    # B06: fresh empty_init/post-sleep(2) draft must reject process_weights_after_loading() when 0 mtp keys loaded!
    assert draft._weights_materialized is False
    assert draft.support_cuda_graph() is False
    draft.begin_weight_update()
    with pytest.raises(RuntimeError, match='Missing .* DeepSeek-V4.1 DSpark weights'):
        draft.process_weights_after_loading()
    assert draft._weights_materialized is False
    assert draft.confidence_head is not None  # must NOT silently disable confidence_head on empty load!

    # A10: E5M2 wo_a clears canonical FP8 instead of retaining E4M3-only CuTe GEMV state.
    draft.quantization_config = {
        'quant_method': 'fp8',
        'activation_scheme': 'dynamic',
        'weight_block_size': [32, 32],
        'scale_fmt': 'ue8m0',
        'expert_dtype': 'fp4',
    }
    wo_out = draft.args.o_groups * draft.args.o_lora_rank
    wo_in = draft.args.n_heads * draft.args.head_dim // draft.args.o_groups
    params = dict(draft.named_parameters())
    scale_u8 = torch.full((wo_out // 32, wo_in // 32), 127, dtype=torch.uint8)
    w_e4m3 = torch.ones((wo_out, wo_in), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    draft._load_wo_a('layers.0.attn.wo_a.weight', w_e4m3, params)
    draft._load_wo_a('layers.0.attn.wo_a.scale', scale_u8, params)
    assert draft.layers[0].attn.wo_a.has_canonical_fp8 is True
    w_e5m2 = torch.ones((wo_out, wo_in), dtype=torch.bfloat16).to(torch.float8_e5m2)
    draft._load_wo_a('layers.0.attn.wo_a.weight', w_e5m2, params)
    draft._load_wo_a('layers.0.attn.wo_a.scale', scale_u8, params)
    assert draft.layers[0].attn.wo_a.has_canonical_fp8 is False

    # A15 + Opus P2-9: MegaMoE workspace deduplicated release/restore & _draft_probs_scratch sleep/wakeup!
    fake_runner = SimpleNamespace(rel=0, res=0)
    fake_runner.release_workspaces = lambda: setattr(fake_runner, 'rel', fake_runner.rel + 1)
    fake_runner.restore_workspaces = lambda: setattr(fake_runner, 'res', fake_runner.res + 1)
    for layer in draft.layers:
        layer.ffn.experts.impl = SimpleNamespace(
            runner=fake_runner,
            update_weights=lambda w1, s1, w2, s2, **kw: (w1, s1, w2, s2),
        )
    fake_agent = SimpleNamespace(
        specdecode_config=SimpleNamespace(dspark=SimpleNamespace(draft_sample_method='probabilistic')),
        proposer=SimpleNamespace(_draft_model=lambda: draft),
        cache_config=SimpleNamespace(max_batches=4),
        num_spec_tokens=3,
        model_config=SimpleNamespace(vocab_size=64),
        device='cpu',
        _draft_probs_scratch=None,
    )
    alloc_dspark_draft_probs_scratch(fake_agent)
    assert fake_agent._draft_probs_scratch is not None
    assert draft._draft_probs_scratch is fake_agent._draft_probs_scratch
    draft.on_sleep(level=1)
    assert draft._draft_probs_scratch is None
    assert fake_runner.rel == 1
    draft.on_wakeup()
    assert fake_runner.res == 1
    fake_agent._draft_probs_scratch = None
    alloc_dspark_draft_probs_scratch(fake_agent)
    assert draft._draft_probs_scratch is fake_agent._draft_probs_scratch
    draft.on_release()
    assert draft._draft_probs_scratch is None and fake_runner.rel == 2


def test_phase5_stack2_opus_p1_1_p1_2_neon_p1_2_guided_bonus_nie_and_stop_words_zero():
    """Opus P1-1 (guided bypass + guard), Opus P1-2 (bonus num_ignore_eos),
    Neon P1-2 (stop_words=[0, -1])."""
    import asyncio

    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import try_pure_greedy_rejection_sample
    from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
    from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    # 1. Opus P1-1: guided_active=True bypasses AV packing cleanly.
    av = DSparkAdaptiveVerification(num_spec_tokens=3, max_slots=8, device='cpu', confidence_threshold=0.9)
    mi = ModelInputs(
        input_ids=torch.arange(8, dtype=torch.long).unsqueeze(0),
        seq_length=torch.tensor([4, 4], dtype=torch.long),
        history_lengths=torch.tensor([16, 16], dtype=torch.long),
        block_offsets=torch.zeros((2, 2), dtype=torch.int32),
        is_decoding=True,
        num_ignored_history=torch.zeros(2, dtype=torch.long),
        max_q_seqlen=4,
        max_kv_seqlen=20,
        sum_kv_seqlen=40,
        state_offsets=torch.tensor([0, 1], dtype=torch.long),
    )
    extra = ARSpecExtraInputs(
        output_draft_token_ids=torch.zeros((2, 3), dtype=torch.long),
        draft_confidences=torch.full((2, 3), 0.1),
    )
    out_mi, out_ex = av.pack_verify_inputs(mi, extra, guided_active=True)
    assert out_mi is mi and out_ex is extra and out_ex.verification_layout is None

    # Defense-in-depth guard in spec_agent._rejection_sampling raises NotImplementedError if packed + guided.
    sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler._impl = _RefRejectionImpl()
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = 3
    agent.specdecode_config = SpecDecodeConfig(model='', method='dspark', num_speculative_tokens=3)
    agent.misc_config = SimpleNamespace(logprobs_mode=None)
    agent.guided_helper = SimpleNamespace(
        cleanup_sessions=lambda _s: None,
        get_processors=lambda _ctx, _rf: {0: object()},
    )
    agent.rejection_sampler = sampler
    layout = av.build_layout(
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([3, 3], dtype=torch.int32),
        draft_budget=2,
        confidence_probs=torch.tensor([[0.95, 0.90, 0.1], [0.1, 0.1, 0.1]]),
        exact_total_tokens=4,
    )
    with pytest.raises(NotImplementedError, match='packed guided decoding'):
        asyncio.run(
            agent._rejection_sampling(
                mi.clone(input_ids=torch.zeros((1, 4), dtype=torch.long), seq_length=layout.q_seqlens),
                ARSpecExtraInputs(
                    target_logits=torch.zeros((4, 16)),
                    output_draft_token_ids=torch.zeros((2, 3), dtype=torch.long),
                    verification_layout=layout,
                ),
                SamplingInputs(max_top_k=5, batch_size=2, max_num_logprobs=-1, logits_processors=[None, None]),
            )
        )

    # 2. Opus P1-2: bonus_inputs subtracts layout.verified from num_ignore_eos.
    #    Make bonus logits put max weight on stop_word=5; with request num_ignore_eos=2 and verified=2,
    #    bonus num_ignore_eos = 2 - 2 = 0 (EOS token 5 ALLOWED!), whereas if unadjusted (2 > 0) it would be masked!
    #    Wait: FusedLogitsProcessor.sampling doesn't apply stop_words — check that bonus_inputs.num_ignore_eos is
    #    actually passed decremented by layout.verified by inspecting FusedLogitsProcessor init!
    seen_bonus_nie: list[list[int]] = []
    from lmdeploy.pytorch.models.deepseek_v41 import dspark_av as av_mod

    orig_flp = av_mod.FusedLogitsProcessor

    class _SpyFLP(orig_flp):
        def sampling(self, logits):
            if self.sampling_inputs.num_ignore_eos is not None:
                seen_bonus_nie.append(self.sampling_inputs.num_ignore_eos.tolist())
            return logits.argmax(dim=-1)

    av_mod.FusedLogitsProcessor = _SpyFLP
    try:
        req_si = SamplingInputs(
            max_top_k=4,
            top_k=torch.tensor([1, 1], dtype=torch.long),
            has_greedy=True,
            batch_size=2,
            random_seeds=torch.zeros(2, dtype=torch.long),
            random_offsets=torch.zeros(2, dtype=torch.long),
            num_ignore_eos=torch.tensor([5, 3], dtype=torch.long),
            logits_processors=[None, None],
        )
        exp_si = expand_sampling_inputs_packed(req_si, layout)
        packed_rejection_sample(
            _RefRejectionImpl(),
            torch.randn((4, 16)),
            torch.zeros((2, 3), dtype=torch.long),
            exp_si,
            None,
            layout,
            req_si,
        )
    finally:
        av_mod.FusedLogitsProcessor = orig_flp
    assert seen_bonus_nie == [[3, 3]]  # [5 - 2, 3 - 0] == [3, 3]!

    # 3. Neon P1-2: stop_words=[[0, -1]] with stop_mask=[[True, False]] & num_ignore_eos > 0 must deterministically
    #    suppress token 0 in BOTH rectangular (layout is None) and packed (layout is not None) greedy fast paths!
    agent.guided_helper = GuidedSpecHelper(None)
    si_sw0 = SamplingInputs(
        max_top_k=1,
        has_greedy=True,
        batch_size=2,
        max_num_logprobs=-1,
        logits_processors=[None, None],
        stop_words=torch.tensor([[0, -1], [0, -1]], dtype=torch.long),
        stop_mask=torch.tensor([[True, False], [True, False]], dtype=torch.bool),
        num_ignore_eos=torch.tensor([4, 4], dtype=torch.long),
    )
    rect_logits = torch.zeros((8, 8), dtype=torch.float32)
    rect_logits[:, 0] = 100.0
    rect_logits[:, 3] = 1.0
    res_rect = try_pure_greedy_rejection_sample(
        agent,
        mi,
        ARSpecExtraInputs(target_logits=rect_logits.clone(), output_draft_token_ids=torch.full((2, 3), 3)),
        si_sw0,
        None,
        {},
    )
    assert res_rect is not None
    assert (res_rect.output_token_ids == 3).all()

    pack_logits = torch.zeros((4, 8), dtype=torch.float32)
    pack_logits[:, 0] = 100.0
    pack_logits[:, 3] = 1.0
    res_pack = try_pure_greedy_rejection_sample(
        agent,
        mi.clone(input_ids=torch.zeros((1, 4), dtype=torch.long), seq_length=layout.q_seqlens),
        ARSpecExtraInputs(
            target_logits=pack_logits.clone(),
            output_draft_token_ids=torch.full((2, 3), 3),
            verification_layout=layout,
        ),
        si_sw0,
        layout,
        {},
    )
    assert res_pack is not None
    assert res_pack.output_token_ids[0, :3].tolist() == [3, 3, 3]
    assert res_pack.output_token_ids[1, 0].item() == 3


def test_phase5_stack2_neon_p1_3_p3_1_no_tilelang_no_triton_and_spec_config_validation():
    """Neon P1-3 (zero-CUDA/TileLang/Triton config import) + Neon P3-1
    (SpeculativeConfig method != 'dspark')."""
    import os
    import subprocess
    import sys

    # Neon P3-1: unsupported methods reject method-specific SpeculativeConfig options.
    with pytest.raises(ValueError, match='enable_adaptive_verification'):
        SpeculativeConfig(method='eagle3', enable_adaptive_verification=True)
    with pytest.raises(ValueError, match='draft_sample_method'):
        SpeculativeConfig(method='eagle3', draft_sample_method='probabilistic')
    with pytest.raises(ValueError, match='confidence_threshold'):
        SpeculativeConfig(method='eagle3', confidence_threshold=0.5)
    dflash_cfg = SpeculativeConfig(method='dflash', draft_sample_method='probabilistic')
    assert dflash_cfg.draft_sample_method == 'probabilistic'
    ok_cfg = SpeculativeConfig(
        method='dspark',
        enable_adaptive_verification=True,
        draft_sample_method='probabilistic',
        confidence_threshold=0.2,
    )
    assert ok_cfg.enable_adaptive_verification is True

    # Neon P1-3: subprocess with CUDA_VISIBLE_DEVICES="" and tilelang=None, triton=None imports config stack cleanly!
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[3])
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = ''
    env['PYTHONPATH'] = repo_root
    code = (
        "import sys; sys.modules['tilelang'] = None; sys.modules['triton'] = None; "
        'from lmdeploy.messages import SpeculativeConfig; '
        'import lmdeploy.pytorch.config as pc; '
        'import lmdeploy.pytorch.spec_decode.dspark_utils as du; '
        'import lmdeploy.pytorch.models.deepseek_v41.dspark_config as dc; '
        'assert dc.compute_v41_dspark_ring_capacity(128, 5) == 144; '
        'assert callable(du.parse_dspark_config); '
        "assert 'lmdeploy.pytorch.models.deepseek_v41.dspark' not in sys.modules; "
        "print('NO_TILELANG_NO_TRITON_CONFIG_OK')"
    )
    proc = subprocess.run([sys.executable, '-c', code], cwd=repo_root, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f'stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}'
    assert 'NO_TILELANG_NO_TRITON_CONFIG_OK' in proc.stdout


def test_phase5_stack2_b10_lazy_host_rows_nonblocking_ring_and_attn_tp_fallback(monkeypatch):
    """B10 (lazy host_rows + non-blocking event.query ring) + Neon P3-3 / Opus
    P2-7 (attn_tp fallback)."""
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import _StaleConfidenceRing, maybe_build_dspark_av

    # 1. expand_sampling_inputs_packed must NOT call layout.rows.tolist() when host fields are trivial/empty.
    av = DSparkAdaptiveVerification(num_spec_tokens=3, max_slots=8, device='cpu')
    layout = av.build_layout(
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([3, 3], dtype=torch.int32),
        draft_budget=2,
        confidence_probs=torch.tensor([[0.95, 0.90, 0.1], [0.1, 0.1, 0.1]]),
        exact_total_tokens=4,
    )

    class _NoToListTensor(torch.Tensor):
        def tolist(self):
            raise AssertionError('B10 violation: layout.rows.tolist() must not be called on hot path!')

    guarded_layout = SimpleNamespace(
        **{f: getattr(layout, f) for f in layout.__dataclass_fields__},
    )
    guarded_layout.rows = layout.rows.as_subclass(_NoToListTensor)
    si_hot = SamplingInputs(
        max_top_k=4,
        batch_size=2,
        random_offsets=torch.zeros(2, dtype=torch.long),
        num_ignore_eos=torch.tensor([2, 2], dtype=torch.long),
        response_formats=(None, None),
        logits_processors=[None, None],
        session_ctx=[{'session_id': 1}, {'session_id': 2}],
    )
    exp_hot = expand_sampling_inputs_packed(si_hot, guarded_layout)
    assert exp_hot.batch_size == 4
    assert exp_hot.response_formats == (None, None, None, None)
    assert exp_hot.logits_processors == [None, None, None, None]

    # 2. _StaleConfidenceRing.record() uses event.query() and NEVER calls blocking event.synchronize().
    ring = _StaleConfidenceRing(max_slots=4, num_steps=3, device=torch.device('cpu'), ring_depth=2)
    sync_called = {'count': 0}

    class _FakeEvent:
        def __init__(self, ready: bool):
            self.ready = ready

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            sync_called['count'] += 1

        def record(self, _stream=None) -> None:
            pass

    ring._events = [_FakeEvent(False), _FakeEvent(False)]
    ring.record(torch.full((1, 3), 0.25), torch.tensor([0], dtype=torch.long))
    assert sync_called['count'] == 0
    # Live GPU tensor updated immediately while stale CPU snapshot stays at previous ready value (1.0).
    assert torch.allclose(ring.live_gpu[0], torch.full((3,), 0.25))
    assert np.allclose(ring.read_stale_np(np.array([0])), np.ones((1, 3)))

    ring._events = [_FakeEvent(True), _FakeEvent(True)]
    ring.record(torch.full((1, 3), 0.4), torch.tensor([0], dtype=torch.long))
    assert sync_called['count'] == 0
    assert torch.allclose(ring.live_gpu[0], torch.full((3,), 0.4))

    # 3. Neon P3-3 / Opus P2-7: maybe_build_dspark_av does NOT hardcode attn_tp=8 when dist_config is absent.
    cc = CacheConfig(max_batches=16, block_size=64, num_cpu_blocks=0, num_gpu_blocks=16, num_state_caches=32)
    sc = SimpleNamespace(
        enable_adaptive_verification=True,
        method='dspark',
        num_speculative_tokens=5,
        dspark=SimpleNamespace(confidence_threshold=None),
        dist_config=None,
    )
    monkeypatch.setattr('lmdeploy.pytorch.distributed.get_tp_world_rank', lambda *a, **kw: (2, 0))
    built = maybe_build_dspark_av(sc, cc, device='cpu', dist_ctx=None)
    assert built is not None and built.attn_tp == 2


@pytest.mark.parametrize('batch,confidence,short_q,long_q', [
    (1, .55, 6, 6), (8, .55, 4, 5), (32, .60, 3, 5), (64, .60, 3, 4),
])
def test_tp8_calibrated_budget(batch, confidence, short_q, long_q):
    av = DSparkAdaptiveVerification(5, max_slots=batch, device='cpu', attn_tp=8)
    slots = torch.arange(batch)
    for _ in range(2):
        av.record_confidences(torch.full((batch, 5), confidence), slots)
    scheduled = np.full(batch, 5)
    for context, width in ((8192, short_q), (91211, long_q)):
        budget, _ = av.select_budget(scheduled, np.arange(batch), total_kv_tokens=batch * context, budget_step=batch)
        assert budget == (width - 1) * batch
        assert av.select_budget(scheduled, np.arange(batch), np.full(batch, context), budget_step=batch)[0] == budget
    if batch >= 8:
        av.kv_cost_ms_per_token = 0.
        assert av.select_budget(scheduled, np.arange(batch), total_kv_tokens=91211 * batch,
                                budget_step=batch)[0] == (short_q - 1) * batch


@pytest.mark.parametrize('tp', [1, 4, 8])
def test_cost_overrides_and_capture_buckets_survive_resize(tp):
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import maybe_build_dspark_av

    sc = SimpleNamespace(enable_adaptive_verification=True, method='dspark', num_speculative_tokens=5,
                         dspark=None, dist_config=SimpleNamespace(attn_tp=tp))
    cache = SimpleNamespace(max_batches=16, cudagraph_capture_batch_sizes=[8, 4, 4, 32])
    av = maybe_build_dspark_av(sc, cache, device='cpu')
    assert av.batch_buckets == (4, 8, 16)
    assert av.build_layout(torch.arange(5), None, 0).batch_capacity == 8
    cache.num_state_caches = 256
    av.sync_cache_config(cache)
    assert av.kv_cost_ms_per_token == (4.5e-6 if tp >= 4 else 0.)
    draft, verify = av.cost_tables
    assert (draft[32], verify[128]) == ((1.05, 13.10) if tp >= 4 else (2.10, 96.0))
    av.set_cost_curves([(1, .25), (8, .5)], [(1, 4.), (16, 5.)], kv_cost_ms_per_token=2.e-5)
    cache.num_state_caches = 512
    av.sync_cache_config(cache)
    assert av.kv_cost_ms_per_token == 2.e-5 and av.cost_tables[0][8] == .5
    av.set_cost_curves([(1, .25)], [(1, 4.)])
    assert av.kv_cost_ms_per_token == 0.
    cache.cudagraph_capture_batch_sizes = []
    assert maybe_build_dspark_av(sc, cache, device='cpu').batch_buckets[0] == 1


@pytest.mark.parametrize('batch,context,confidence,q_avg', [
    (32, 91211, .60, 5), (64, 32768, .60, 3), (64, 50000, .55, 3),
])
def test_tp8_long_context_budget(batch, context, confidence, q_avg):
    av = DSparkAdaptiveVerification(5, max_slots=batch, device='cpu', attn_tp=8)
    for _ in range(2):
        av.record_confidences(torch.full((batch, 5), confidence), torch.arange(batch))
    budget, _ = av.select_budget(np.full(batch, 5), np.arange(batch),
                                 total_kv_tokens=batch * context, budget_step=batch)
    assert budget == batch * (q_avg - 1)
