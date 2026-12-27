# Copyright (c) 2026, DeepLink. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.ascend import graph_runner as ascend_cudagraph


def _graph_meta(max_batches=4, query_len=1, sparse=True):
    return SimpleNamespace(
        max_batchs=max_batches,
        max_tokens=max_batches * query_len,
        num_blocks=3,
        device=torch.device('cpu'),
        is_ssm=False,
        use_mrope=False,
        vocab_size=128,
        mla_index_topk=2048 if sparse else None,
        input_buffers={},
    )


def _model(model_type='glm_moe_dsa'):
    return SimpleNamespace(config=SimpleNamespace(model_type=model_type))


@pytest.mark.parametrize('query_len', [1, 3])
def test_graph_buffers_use_canonical_sequence_metadata(query_len):
    graph_meta = _graph_meta(query_len=query_len)
    buffers = ascend_cudagraph.make_buffers_cudagraph(_model(), graph_meta)

    assert buffers['q_seqlens'].tolist() == [query_len] * 4
    assert buffers['cu_seqlens_q'].tolist() == [step * query_len for step in range(5)]
    assert buffers['kv_seqlens'].tolist() == [1, 1, 1, 1]
    assert 'cu_seqlens_q_cpu' not in buffers
    assert 'kv_seqlens_cpu' not in buffers
    assert 'attention_mask' not in buffers


def test_non_dsa_graph_uses_same_metadata_contract():
    buffers = ascend_cudagraph.make_buffers_cudagraph(_model('deepseek_v2'), _graph_meta(sparse=False))

    assert not any(name.startswith('nsa_') for name in buffers)
    assert (
        set(
            (
                'q_seqlens',
                'cu_seqlens_q',
                'cu_seqlens_q_cpu',
                'kv_seqlens',
                'kv_seqlens_cpu',
            )
        )
        <= buffers.keys()
    )
    assert 'attention_mask' in buffers


def test_fill_glm_dsa_graph_buffers_pads_and_rebinds_metadata(monkeypatch):
    graph_meta = _graph_meta()
    graph_meta.input_buffers = ascend_cudagraph.make_buffers_cudagraph(_model(), graph_meta)
    moe_metadata = SimpleNamespace(x_active_mask=None)
    context = SimpleNamespace(moe_metadata=moe_metadata)
    manager = SimpleNamespace(current_context=lambda: context)
    monkeypatch.setattr(ascend_cudagraph, 'get_step_ctx_manager', lambda: manager)

    metadata = SimpleNamespace(
        block_offsets=torch.tensor([[7, 8], [9, 10]], dtype=torch.int32),
        kv_seqlens=torch.tensor([5, 7], dtype=torch.int32),
        kv_seqlens_cpu=None,
        kv_start_indices=torch.tensor([4, 6], dtype=torch.int32),
        q_start_loc=None,
        cache_seqlens=None,
        is_multi_token_decoding=False,
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        cu_seqlens_q_cpu=None,
    )
    inputs = ascend_cudagraph.fill_buffers_cudagraph(
        _model(),
        graph_meta,
        input_ids=torch.tensor([[11, 12]], dtype=torch.int32),
        position_ids=torch.tensor([[4, 6]], dtype=torch.int32),
        past_key_values=[],
        attn_metadata=metadata,
        inputs_embeds=None,
    )

    assert metadata.q_seqlens is graph_meta.input_buffers['q_seqlens']
    assert metadata.cu_seqlens_q is graph_meta.input_buffers['cu_seqlens_q']
    assert metadata.cu_seqlens_q_cpu is None
    assert metadata.kv_seqlens is graph_meta.input_buffers['kv_seqlens']
    assert metadata.kv_seqlens_cpu is None
    assert metadata.q_seqlens.tolist() == [1, 1, 1, 1]
    assert metadata.cu_seqlens_q.tolist() == [0, 1, 2, 3, 4]
    assert metadata.kv_seqlens.tolist() == [5, 7, 0, 0]
    assert inputs['attn_metadata'] is metadata


def test_single_token_graph_refreshes_ring_and_draft_mask(monkeypatch):
    meta = _graph_meta(sparse=False)
    meta.uses_device_sparse_mla = True
    meta.is_ssm = True
    meta.input_buffers = ascend_cudagraph.make_buffers_cudagraph(_model(), meta)
    assert 'kv_seqlens_cpu' not in meta.input_buffers
    context = SimpleNamespace(moe_metadata=SimpleNamespace(x_active_mask=None))
    manager = SimpleNamespace(current_context=lambda: context)
    monkeypatch.setattr(ascend_cudagraph, 'get_step_ctx_manager', lambda: manager)
    for history, live in [(2, False), (15, True)]:
        attn = SimpleNamespace(block_offsets=torch.tensor([[7]]), kv_seqlens=torch.tensor([history + 1]),
                               kv_start_indices=torch.tensor([history]), cache_seqlens=torch.tensor([history]),
                               cache_write_mask=torch.tensor([live]), is_multi_token_decoding=False)
        ascend_cudagraph.fill_buffers_cudagraph(_model(), meta, torch.tensor([[10]]), torch.tensor([[history]]),
                                               [], attn, None, state_ids=torch.tensor([1]))
        assert attn.cache_seqlens is meta.input_buffers['cache_seqlens']
        assert attn.cache_seqlens.tolist() == [history, 0, 0, 0]
        assert attn.cache_write_mask is meta.input_buffers['cache_write_mask']
        assert attn.cache_write_mask.tolist() == [live, False, False, False]


def test_sparse_graph_replay_skips_cpu_metadata_update():
    class _Graph:
        replayed = False

        def replay(self):
            self.replayed = True

        def update(self, **kwargs):
            pytest.fail('sparse graph must not update CPU attention metadata')

    output = object()
    graph = _Graph()
    runner = object.__new__(ascend_cudagraph.AscendSingleGraphRunner)
    runner._graph = graph
    runner.meta = SimpleNamespace(
        mla_index_topk=2048,
        input_buffers={},
        output_buffers=output,
    )
    runner.model = SimpleNamespace(
        fill_buffers_cudagraph=lambda *args, **kwargs: None,
        update_context_cudagraph=lambda *args, **kwargs: None,
        get_outputs_cudagraph=lambda buffers, **kwargs: buffers,
    )
    runner.ctx_mgr = SimpleNamespace(current_context=lambda: object())
    runner.is_mla = True

    actual = runner.forward()

    assert graph.replayed
    assert actual is output


def test_alltoall_decode_uses_eager_path(monkeypatch):
    from lmdeploy.pytorch.kernels.ascend.types import MoECommType, MoeMetadata

    moe = MoeMetadata(ep_size=8, moe_comm_type=MoECommType.ALLTOALL)
    ctx = SimpleNamespace(global_is_decoding=lambda: True, moe_metadata=moe)
    monkeypatch.setattr(ascend_cudagraph, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    runner = ascend_cudagraph.AscendGraphRunner.__new__(ascend_cudagraph.AscendGraphRunner)
    runner.model = torch.nn.Identity()
    runner.model.make_output_buffers = lambda x: x
    runner.enable_graph = lambda **kwargs: True
    tokens = torch.zeros(1, 4 * 129)
    assert runner(input=tokens) is tokens


@pytest.mark.parametrize('a2, tokens, ranks, expected', [
    (False, 512, 8, 'MC2'), (False, 516, 8, 'ALLTOALL'),
    (True, 128, 8, 'ALLTOALL'), (True, 128, 16, 'MC2'), (True, 516, 16, 'ALLTOALL'),
])
def test_ep_dispatch_requires_global_expert_mapping(monkeypatch, a2, tokens, ranks, expected):
    from lmdeploy.pytorch.backends.ascend.op_backend import SocVersion, _select_ep_dispatch

    monkeypatch.setattr(SocVersion, 'is_A2', lambda: a2)
    monkeypatch.setattr(SocVersion, 'is_A3', lambda: not a2)
    assert _select_ep_dispatch(tokens, 512, ranks, True).name == expected
