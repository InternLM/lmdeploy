# Copyright (c) OpenMMLab. All rights reserved.
"""CPU checks for the target and draft sharing the same vocabulary
partition."""
import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from lmdeploy.pytorch.backends.default.norm import DefaultRMSNormImpl
from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
from lmdeploy.pytorch.model_inputs import StepContextManager
from lmdeploy.pytorch.models.deepseek_v41.dspark import DeepseekV41DSparkModel
from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM, _plain_head_dtype
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.nn.embedding import ParallelLMHead
from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
from lmdeploy.pytorch.utils import forbid_cuda_sync
from tests.pytorch.models.test_deepseek_v41_model import _build_ctx_for_config, _make_tiny_v41_config


def _context(rank=0, world=8, group=None, communicator=None):
    tp = DistGroup(rank=rank, cpu_group=group, gpu_group=group, communicator=communicator)
    ctx = DistContext(rank=rank, tp_group=tp, attn_tp_group=tp, mlp_tp_group=tp, moe_tp_group=tp,
                      cpu_group=group, dcp_group=DistGroup(), dist_config=DistConfig(tp=world))
    return get_dist_manager().context(ctx)


def _model(vocab=249, *, device='cpu', fp32=False, tied=False, adapters=False, routes=False):
    # The real checkpoint uses block FP8 on the backbone and a dense BF16 head.
    cfg = _make_tiny_v41_config(num_layers=0, quantized=True)
    cfg.text_config.vocab_size = vocab
    cfg.tie_word_embeddings = tied
    build = _build_ctx_for_config(cfg, enable_return_routed_experts=routes)
    build.fp32_lm_head, build.has_adapters = fp32, adapters
    with build_model_context(build):
        model = DeepseekV41ForCausalLM(cfg, StepContextManager(build), dtype=torch.bfloat16, device=device)
    model.norm.impl = DefaultRMSNormImpl(model.args.dim, model.args.norm_eps)
    return model


def _load(model, weight):
    model.load_weights([('head.weight', weight), ('norm.weight', torch.ones(weight.size(1))),
                        ('embed.weight', torch.zeros_like(weight))])
    model.update_weights()
    model.process_weights_after_loading()
    assert not model.get_missing_checkpoint_weights()


def _check_agent(model, hidden, full):
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.patched_model = model
    agent.need_output = model.enable_return_routed_experts
    spec = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    spec._enabled = True
    spec.specdecode_config = SimpleNamespace(target_layer_ids=())
    agent.spec_agent = spec
    agent._postprocess_forward_output = lambda out, inputs: out

    async def forward(inputs, **kwargs):
        return {'hidden_states': hidden}

    agent.async_forward = forward
    for dummy, is_decoding, return_logits in ((False, True, False), (False, False, True), (True, True, True)):
        inputs = SimpleNamespace(is_dummy=dummy, is_decoding=is_decoding,
                                 seq_length=torch.tensor([2, 2, 3]),
                                 logits_indices=None, seq_logit_length=None)
        result = asyncio.run(agent._async_model_forward(inputs, return_logits))
        expected = full if is_decoding else full[:, torch.tensor([1, 3, 6])]
        torch.testing.assert_close(result['logits'], expected, rtol=0, atol=0)
    indices = torch.tensor([1, 3, 6], dtype=torch.long)
    mixed = SimpleNamespace(is_dummy=False, is_decoding=False, is_mixed_batch=True, logits_indices=indices)
    result = asyncio.run(agent._async_model_forward(mixed, True))
    torch.testing.assert_close(result['logits'], full[:, indices], rtol=0, atol=0)
    indices = torch.tensor([1, 4], dtype=torch.long)
    inputs = SimpleNamespace(is_dummy=False, is_decoding=False,
                             seq_length=torch.tensor([2, 2, 3]),
                             logits_indices=indices, seq_logit_length=torch.tensor([2], dtype=torch.long))
    result = asyncio.run(agent._async_model_forward(inputs, False))
    torch.testing.assert_close(result['logits'], full[0, indices], rtol=0, atol=0)


def _worker(rank, world, uri):
    dist.init_process_group('gloo', init_method=uri, world_size=world, rank=rank, timeout=timedelta(seconds=90))
    try:
        with _context(rank, world, dist.group.WORLD), torch.no_grad():
            for fp32 in (False, True):
                model = _model(fp32=fp32, routes=rank == 0)
                head = model.head
                assert isinstance(head, ParallelLMHead)
                assert head.tp_group is dist.group.WORLD and head.vocab_size_padded == 32
                assert _plain_head_dtype(head) == (torch.float32 if fp32 else torch.bfloat16)
                weight = (torch.arange(249 * 256).view(249, 256) % 13 - 6).bfloat16()
                _load(model, weight)
                hidden = torch.ones(1, 10, 256, dtype=torch.bfloat16)
                hidden[:, 1::2, ::2] = -1.
                draft = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
                torch.nn.Module.__init__(draft)
                draft.norm = model.norm
                w2 = ParallelLMHead(249, 8, device='cpu', dtype=torch.bfloat16)
                draft.markov_head = SimpleNamespace(head_type='vanilla', markov_w2=w2)
                draft.sync_shared_target_weights(model)
                assert draft.get_output_head() is head and draft.get_input_embeddings() is model.embed
                addr = head.weight.data_ptr()
                for name in (None, 'lm_head.weight', 'head.weight'):
                    if name:
                        weight = weight + 1
                        model.begin_weight_update()
                        model.load_weights([(name, weight)])
                        with pytest.raises(RuntimeError, match='in progress'):
                            model.get_logits(hidden)
                        model.update_weights()
                        model.process_weights_after_loading()
                        model.commit_weight_update()
                    assert head.weight.data_ptr() == addr
                    actual = weight[rank * 32:(rank + 1) * 32].to(head.weight.dtype)
                    torch.testing.assert_close(head.weight, F.pad(actual, (0, 0, 0, 32 - len(actual))))
                    full = F.linear(model.norm(hidden).to(head.weight.dtype), weight.to(head.weight.dtype))
                    with forbid_cuda_sync():
                        torch.testing.assert_close(model.get_logits(hidden), full, rtol=0, atol=0)
                        torch.testing.assert_close(draft.compute_base_logits(hidden), full, rtol=0, atol=0)
                    with patch.object(head, 'all_gather_logits', side_effect=AssertionError):
                        local, start, valid, group, reduce = draft._compute_sharded_local_base_logits(
                            hidden.view(2, 5, -1))
                    assert (start, valid, group, reduce) == (32 * rank, len(actual), dist.group.WORLD, True)
                    torch.testing.assert_close(local, full.view(2, 5, -1)[..., start:start + valid], rtol=0, atol=0)
                _check_agent(model, hidden, full)
                model.on_sleep(1)
                model.on_wakeup()
                torch.testing.assert_close(model.get_logits(hidden), full, rtol=0, atol=0)
                model.on_release()
            tied = _model(tied=True, fp32=True)
            _load(tied, weight)
            assert tied.embed.weight is tied.head.weight
            tied.begin_weight_update()
            tied.load_weights([('embed.weight', weight)])
            tied.update_weights()
            tied.process_weights_after_loading()
            tied.commit_weight_update()
            torch.testing.assert_close(tied.get_logits(hidden), F.linear(tied.norm(hidden).float(), weight.float()))
    finally:
        dist.destroy_process_group()


def test_tp8_head_gloo_load_update_and_shared_logits(tmp_path, monkeypatch):
    monkeypatch.setenv('GLOO_SOCKET_IFNAME', 'lo')
    mp.start_processes(_worker, args=(8, (tmp_path / 'store').as_uri()), nprocs=8, start_method='forkserver')


@pytest.mark.parametrize('vocab', [129280, 249, 193])
def test_meta_to_empty_restores_full_weight_loader_and_workspace(vocab):
    comm = Mock()
    with _context(rank=7, communicator=comm):
        model = _model(vocab, device='meta', fp32=True)
        head = model.head
        assert isinstance(head, ParallelLMHead) and head.weight.is_meta and head.weight.dtype == torch.float32
        assert head.weight.size(0) == ((vocab + 63) // 64) * 8
        workspace = comm.create_all_gather_workspace.return_value
        model.to_empty(device='cpu')
        workspace.reset.assert_called_once_with(torch.device('cpu'), torch.float32)
        weight = torch.ones(1, 256, dtype=torch.bfloat16).expand(vocab, -1)
        with pytest.raises(ValueError, match='Shape mismatch'):
            model.load_weights([('head.weight', weight[:-1])])
        model.load_weights([('lm_head.weight', weight)])
        assert 'head.weight' in model._loaded_checkpoint_keys
        rows = max(0, vocab - head.start_index)
        assert torch.all(head.weight[:rows] == 1) and torch.all(head.weight[rows:] == 0)
        model.begin_weight_update()
        with pytest.raises(ValueError, match='Shape mismatch'):
            model.load_weights([('lm_head.weight', weight[:head.weight.size(0)])])
        assert not model._in_online_weight_update and not model._online_update_aborted
        model.on_sleep(1)
        workspace.close.assert_called_once()
        model.on_wakeup()
        workspace.prepare.assert_called_once()
        model.to('meta')
        model.on_sleep(2)
        assert head.weight.is_meta and not model._weights_materialized
        model.on_release()
        assert workspace.close.call_count == 3


@pytest.mark.parametrize('world,tied,adapters', [
    (1, False, False), (1, True, False), (8, True, True), (8, False, True),
])
def test_dense_head_fallback(world, tied, adapters):
    with _context(world=world):
        model = _model(tied=tied, adapters=adapters, fp32=True)
        assert not isinstance(model.head, ParallelLMHead)
        _load(model, torch.ones(249, 256))
        if tied:
            assert model.head.weight is model.embed.weight
        assert model.head.weight.shape == (249, 256)
        hidden = torch.ones(1, 2, 256, dtype=torch.bfloat16)
        torch.testing.assert_close(model.get_logits(hidden), F.linear(model.norm(hidden).float(), model.head.weight))


@pytest.mark.parametrize('max_positions,cap,largest', [
    (16384, 16384, 8192), (8192, 8192, 8192), (8191, 8192, 1536), (8192, 4096, 1536), (8192, 512, 512),
])
def test_extra_prefill_warmup_caps(max_positions, cap, largest):
    model = SimpleNamespace(args=SimpleNamespace(max_position_embeddings=max_positions))
    shapes = DeepseekV41ForCausalLM.get_extra_prefill_warmup_shapes(model, SimpleNamespace(max_prefill_token_num=cap))
    expected = [largest] + ([1536] if largest == 8192 else []) + [32, 24, 16, 8, 4]
    assert shapes == tuple((1, n) for n in expected)


def test_8k_dummy_preserves_short_replay_warmup():
    from tests.pytorch.models.test_deepseek_v41_model import _gate2_cpu_model, _gate2_replay_meta

    model = _gate2_cpu_model()
    model._prepare_replay_graphs = True
    ctx = SimpleNamespace(is_dummy=True, cache_config=SimpleNamespace(decoder_swa_bounded_replay='compact'))
    slot = torch.tensor([-1])
    long = model._build_local_decoder_replay(ctx, _gate2_replay_meta([8192], [0]), slot, 1)
    assert long[2] == 128
    assert model._warmup_replay_tail(v41_meta=long[1]) is None
    assert model._prepare_replay_graphs
    short = model._build_local_decoder_replay(ctx, _gate2_replay_meta([1536], [0]), slot, 1)
    assert short[2] == 128


def test_tp8_real_meta_markov_partition():
    from lmdeploy.hf_configs import config_from_pretrained
    from lmdeploy.pytorch.model_inputs import SpecModelBuildContext
    from lmdeploy.pytorch.models.deepseek_v41.dspark import prepare_v41_dspark_hf_config
    from tests.pytorch.model.test_deepseek_v41_dspark import META_CONFIG

    if not META_CONFIG.is_file():
        pytest.skip('requires V4.1 checkpoint metadata')
    cfg = config_from_pretrained(str(META_CONFIG))
    build = _build_ctx_for_config(cfg, language_model_only=True)
    build.spec_model_ctx = SpecModelBuildContext(target_aux_hidden_state_layers=(37, 38, 39),
                                                 speculative_mask_token_id=128799)
    with _context(rank=7), build_model_context(build):
        target = DeepseekV41ForCausalLM(cfg, StepContextManager(build), dtype=torch.bfloat16, device='meta')
        draft_cfg = prepare_v41_dspark_hf_config(cfg)
        draft_cfg.markov_rank = 256
        draft_cfg.markov_head_type = 'vanilla'
        draft_cfg.draft_vocab_size = target.args.vocab_size
        draft_cfg.dspark_sample_from_anchor = True
        draft_cfg.dspark_draft_query_len = draft_cfg.dspark_num_speculative_tokens = 5
        draft = DeepseekV41DSparkModel(draft_cfg, StepContextManager(build), dtype=torch.bfloat16, device='meta')
        draft.sync_shared_target_weights(target)
        assert draft.get_output_head() is target.head
        for head, dim in ((target.head, 5120), (draft.markov_head.markov_w2, 256)):
            assert isinstance(head, ParallelLMHead)
            assert head.weight.shape == (16160, dim)
            assert (head.start_index, head.end_index, head.vocab_size) == (113120, 129280, 129280)
