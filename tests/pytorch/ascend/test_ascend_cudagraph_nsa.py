# Copyright (c) 2026, DeepLink. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.ascend import graph_runner as ascend_cudagraph
from lmdeploy.pytorch.backends.ascend import op_backend
from lmdeploy.pytorch.backends.ascend.attention import AscendAttentionImpl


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


@pytest.fixture
def paged_context(monkeypatch):
    backend = op_backend.AscendOpsBackend
    monkeypatch.setattr(backend, 'dist_meta', op_backend.DistMeta(1, 1, 1, 0, 0, None, None))
    monkeypatch.setattr(backend, 'total_slots', None)
    monkeypatch.setattr(backend, 'fia_causal_masks', {})
    monkeypatch.setattr(backend, 'enable_graph', True)
    monkeypatch.setattr(op_backend._envs, 'ascend_defer_cpu_seqlens', True)
    ctx = SimpleNamespace(
        kv_caches=[[torch.empty(8, 4)]],
        model_config=SimpleNamespace(is_gated_delta=False),
        is_decoding=True,
        block_offsets=torch.tensor([[3, 1], [5, 7]]),
        kv_seqlens=torch.tensor([5, 7]),
        sum_kv_seqlen=12,
        max_kv_seqlen=7,
        kv_quant_policy=0,
    )
    manager = SimpleNamespace(current_context=lambda: ctx, build_ctx=SimpleNamespace(num_spec_tokens=3))
    monkeypatch.setattr(op_backend, 'get_step_ctx_manager', lambda: manager)
    monkeypatch.setattr(ascend_cudagraph, 'get_step_ctx_manager', lambda: manager)

    def build(width, global_decode=True, model_type=None, decoding=True):
        ctx.model_config.hf_config = SimpleNamespace(model_type=model_type)
        ctx.is_decoding = decoding
        ctx.global_is_decoding = lambda: global_decode
        ctx.max_q_seqlen = width
        ctx.q_seqlens = torch.full((2,), width, dtype=torch.int32)
        ctx.input_ids = torch.arange(2 * width).view(1, -1)
        return backend.update_step_context(ctx)

    return build


@pytest.mark.parametrize('width,slots', [(1, [4, 30]), (4, [13, 14, 15, 4, 23, 28, 29, 30])])
def test_paged_decode_graph_defers_host_lengths(monkeypatch, paged_context, width, slots):
    def unexpected_copy(*args):
        pytest.fail('graph decode copied sequence lengths while building the step')

    monkeypatch.setattr(op_backend, '_get_cpu_attention_metadata', unexpected_copy)
    ctx = paged_context(width)
    meta = ctx.attn_metadata
    assert meta.cu_seqlens_q_cpu is None and meta.kv_seqlens_cpu is None
    assert meta.kv_start_indices.tolist() == slots
    assert bool(meta.attention_mask) == (width > 1)

    graph = _graph_meta(query_len=width, sparse=False)
    assert meta.requires_cpu_seqlens
    graph.input_buffers = ascend_cudagraph.make_buffers_cudagraph(None, graph, attn_metadata=meta)
    host = graph.input_buffers['kv_seqlens_cpu']
    host.fill_(99)
    ascend_cudagraph.fill_buffers_cudagraph(None, graph, ctx.input_ids, ctx.input_ids, [], meta, None)
    assert meta.kv_seqlens_cpu is host
    assert host.tolist() == meta.kv_seqlens.tolist() == [5, 7, 0, 0]
    assert meta.cu_seqlens_q_cpu.tolist() == [width * i for i in range(5)]


@pytest.mark.parametrize('width,slots', [(1, [4, 30]), (4, [13, 14, 15, 4, 23, 28, 29, 30])])
@pytest.mark.parametrize('mode', ['graph', 'eager', 'mixed_dp'])
def test_glm_kpool_decode_keeps_lengths_on_device(monkeypatch, paged_context, width, slots, mode):
    def unexpected_copy(*args):
        pytest.fail('GLM decode copied sequence lengths to the host')

    monkeypatch.setattr(op_backend, '_get_cpu_attention_metadata', unexpected_copy)
    monkeypatch.setattr(ascend_cudagraph, '_fill_kv_seqlens_cpu', unexpected_copy)
    monkeypatch.setattr(op_backend.AscendOpsBackend, 'enable_graph', mode != 'eager')
    ctx = paged_context(width, global_decode=mode != 'mixed_dp', model_type='glm5_next')
    meta = ctx.attn_metadata
    assert not meta.requires_cpu_seqlens
    assert meta.cu_seqlens_q_cpu is None and meta.kv_seqlens_cpu is None
    assert meta.kv_start_indices.tolist() == slots
    assert not meta.attention_mask
    if mode != 'graph':
        return

    graph = _graph_meta(query_len=width, sparse=False)
    buffers = graph.input_buffers = ascend_cudagraph.make_buffers_cudagraph(
        None, graph, ctx.input_ids, ctx.input_ids, [], meta)
    assert 'kv_seqlens_cpu' not in buffers and 'cu_seqlens_q_cpu' not in buffers
    assert 'attention_mask' not in buffers
    for lengths in ([5, 7], [6, 8]):
        ctx.kv_seqlens = torch.tensor(lengths, dtype=torch.int32)
        ctx.sum_kv_seqlen, ctx.max_kv_seqlen = sum(lengths), max(lengths)
        meta = paged_context(width, model_type='glm5_next').attn_metadata
        expected_slots = meta.kv_start_indices.tolist()
        ascend_cudagraph.fill_buffers_cudagraph(None, graph, ctx.input_ids, ctx.input_ids, [], meta, None)
        assert meta.kv_seqlens is buffers['kv_seqlens']
        assert meta.kv_seqlens.tolist() == [*lengths, 0, 0]
        assert meta.cu_seqlens_q_cpu is None and meta.kv_seqlens_cpu is None
        assert meta.kv_start_indices.tolist() == expected_slots + [-1] * (2 * width)


@pytest.mark.parametrize('decoding', [True, False])
def test_glm_prefill_and_opt_out_keep_host_lengths(monkeypatch, paged_context, decoding):
    monkeypatch.setattr(op_backend._envs, 'ascend_defer_cpu_seqlens', not decoding)
    ctx = paged_context(4, model_type='glm5_next', decoding=decoding)
    meta = ctx.attn_metadata
    assert meta.requires_cpu_seqlens
    assert meta.kv_seqlens_cpu.tolist() == [5, 7]
    assert meta.cu_seqlens_q_cpu.tolist() == [0, 4, 8]
    assert meta.attention_mask


def test_paged_verification_ragged_slots():
    slots = op_backend._get_device_kv_start_indices(
        torch.tensor([1, 4]), torch.tensor([5, 7]), torch.tensor([0, 1, 5]),
        torch.tensor([[3, 1], [5, 7]]), block_size=4, num_tokens=5, max_q_seqlen=4)
    assert slots.tolist() == [4, 23, 28, 29, 30]


@pytest.mark.parametrize('mode', ['eager', 'mixed_dp', 'disabled'])
def test_paged_verification_preserves_host_path(monkeypatch, paged_context, mode):
    monkeypatch.setattr(op_backend.AscendOpsBackend, 'enable_graph', mode != 'eager')
    monkeypatch.setattr(op_backend._envs, 'ascend_defer_cpu_seqlens', mode != 'disabled')
    ctx = paged_context(4, global_decode=mode != 'mixed_dp')
    meta = ctx.attn_metadata
    assert meta.cu_seqlens_q_cpu.tolist() == [0, 4, 8]
    assert meta.kv_seqlens_cpu.tolist() == [5, 7]
    assert meta.kv_start_indices.tolist() == [13, 14, 15, 4, 23, 28, 29, 30]


def test_paged_attention_materializes_lengths_when_graph_is_declined(paged_context):
    meta = paged_context(4).attn_metadata
    impl = SimpleNamespace(v_head_size=1, num_heads=1, num_kv_heads=1, scale=1.0,
                           fill_kv_cache=lambda *args, **kwargs: (None, None),
                           paged_attention_fwd=lambda *args, **kwargs: kwargs)
    result = AscendAttentionImpl.forward(impl, torch.empty(8, 1, 1), None, None, None, None, meta)
    assert result['cu_seqlens_q_cpu'].tolist() == [0, 4, 8]
    assert result['kv_seqlens_cpu'].tolist() == [5, 7]
    assert result['kv_seqlens_cpu'] is meta.kv_seqlens_cpu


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


@pytest.mark.parametrize('topk', [2048, None], ids=['nsa', 'glm_kpool'])
def test_sparse_graph_replay_skips_cpu_metadata_update(topk):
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
        mla_index_topk=topk,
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
