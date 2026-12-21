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
def step_context(monkeypatch):
    backend = op_backend.AscendOpsBackend
    monkeypatch.setattr(backend, 'dist_meta', op_backend.DistMeta(1, 1, 1, 0, 0, None, None))
    monkeypatch.setattr(backend, 'total_slots', None)
    monkeypatch.setattr(backend, 'fia_causal_masks', {})
    monkeypatch.setattr(backend, 'enable_graph', True)
    # The four-token windows straddle 64-token page boundaries in both rows.
    ctx = SimpleNamespace(
        kv_caches=[[torch.empty(8, 64)]],
        is_dummy=False,
        is_decoding=True,
        kv_quant_policy=0,
    )
    manager = SimpleNamespace(current_context=lambda: ctx, build_ctx=SimpleNamespace(num_spec_tokens=3))
    monkeypatch.setattr(op_backend, 'get_step_ctx_manager', lambda: manager)
    monkeypatch.setattr(ascend_cudagraph, 'get_step_ctx_manager', lambda: manager)

    def build(width, global_decode=True, model_config=None, decoding=True, batch_size=2):
        lengths = [65, 67][:batch_size]
        ctx.block_offsets = torch.tensor([[3, 1], [5, 7]][:batch_size])
        ctx.kv_seqlens = torch.tensor(lengths)
        ctx.sum_kv_seqlen, ctx.max_kv_seqlen = sum(lengths), max(lengths)
        ctx.model_config = model_config or SimpleNamespace(is_gated_delta=False)
        ctx.is_decoding = decoding
        ctx.global_is_decoding = lambda: global_decode
        ctx.max_q_seqlen = width
        ctx.q_seqlens = torch.full((batch_size,), width, dtype=torch.int32)
        ctx.input_ids = torch.arange(batch_size * width).view(1, -1)
        return backend.update_step_context(ctx)

    return build


@pytest.mark.parametrize('width,slots', [(1, [64, 450]), (4, [253, 254, 255, 64, 383, 448, 449, 450])])
def test_paged_decode_graph_defers_host_lengths(monkeypatch, step_context, width, slots):
    def unexpected_copy(*args):
        pytest.fail('graph decode copied sequence lengths while building the step')

    monkeypatch.setattr(op_backend, '_get_cpu_attention_metadata', unexpected_copy)
    ctx = step_context(width)
    meta = ctx.attn_metadata
    assert meta.cu_seqlens_q_cpu is None and meta.kv_seqlens_cpu is None
    assert meta.kv_start_indices.tolist() == slots
    assert bool(meta.attention_mask) == (width > 1)

    graph = _graph_meta(query_len=width, sparse=False)
    graph.input_buffers = ascend_cudagraph.make_buffers_cudagraph(None, graph, attn_metadata=meta)
    host = graph.input_buffers['kv_seqlens_cpu']
    host.fill_(99)
    ascend_cudagraph.fill_buffers_cudagraph(None, graph, ctx.input_ids, ctx.input_ids, [], meta, None)
    assert meta.kv_seqlens_cpu is host
    assert host.tolist() == meta.kv_seqlens.tolist() == [65, 67, 0, 0]
    assert meta.cu_seqlens_q_cpu.tolist() == [width * i for i in range(5)]


@pytest.fixture
def glm_config():
    from lmdeploy.hf_configs.configuration_glm5_next import Glm5NextConfig
    from lmdeploy.pytorch.configurations.glm5_next import Glm5NextModelConfigBuilder

    return Glm5NextModelConfigBuilder.build(Glm5NextConfig(), device_type='ascend', num_spec_tokens=3)


@pytest.mark.parametrize('width,slots', [(1, [64, 450]), (4, [253, 254, 255, 64, 383, 448, 449, 450])])
@pytest.mark.parametrize('mode', ['graph', 'eager', 'mixed_dp'])
def test_glm_kpool_decode_keeps_lengths_on_device(monkeypatch, step_context, glm_config, width, slots, mode):
    def unexpected_copy(*args):
        pytest.fail('GLM decode copied sequence lengths to the host')

    def unexpected_repeat(*args, **kwargs):
        pytest.fail('Uniform decode should gather slots without expanding request IDs')

    monkeypatch.setattr(op_backend, '_get_cpu_attention_metadata', unexpected_copy)
    monkeypatch.setattr(ascend_cudagraph, '_fill_kv_seqlens_cpu', unexpected_copy)
    monkeypatch.setattr(torch, 'repeat_interleave', unexpected_repeat)
    monkeypatch.setattr(op_backend.AscendOpsBackend, 'enable_graph', mode != 'eager')
    ctx = step_context(width, global_decode=mode != 'mixed_dp', model_config=glm_config)
    meta = ctx.attn_metadata
    assert meta.cu_seqlens_q_cpu is None and meta.kv_seqlens_cpu is None
    assert meta.kv_start_indices.tolist() == slots
    assert not meta.attention_mask
    if mode != 'graph':
        return

    runner = ascend_cudagraph.AscendSingleGraphRunner(
        SimpleNamespace(ctx_mgr=None), max_batches=4, max_tokens=4 * width, num_blocks=2, is_decoding=True,
        pool=None, model_config=glm_config, device=torch.device('cpu'), is_mla=True)
    graph = runner.meta
    buffers = graph.input_buffers = ascend_cudagraph.make_buffers_cudagraph(None, graph)
    assert 'kv_seqlens_cpu' not in buffers and 'cu_seqlens_q_cpu' not in buffers
    assert 'attention_mask' not in buffers
    ascend_cudagraph.fill_buffers_cudagraph(
        None, graph, ctx.input_ids, ctx.input_ids, [], meta, None, state_ids=torch.arange(2))
    assert meta.kv_seqlens is buffers['kv_seqlens']
    assert meta.kv_seqlens.tolist() == [65, 67, 0, 0]
    assert meta.cu_seqlens_q_cpu is None and meta.kv_seqlens_cpu is None
    assert meta.kv_start_indices.tolist() == slots + [-1] * (2 * width)
    assert meta.cache_write_mask.tolist() == [True, True, False, False]


def test_glm_prefill_keeps_device_lengths(step_context, glm_config):
    ctx = step_context(4, global_decode=False, model_config=glm_config, decoding=False)
    meta = ctx.attn_metadata
    assert meta.cu_seqlens_q_cpu is None and meta.kv_seqlens_cpu is None
    assert not meta.attention_mask
    assert meta.kv_start_indices.tolist() == [253, 254, 255, 64, 383, 448, 449, 450]


def test_single_request_verification_uses_host_lengths_only_for_paged_attention(step_context, glm_config):
    paged = step_context(4, batch_size=1).attn_metadata
    glm = step_context(4, batch_size=1, model_config=glm_config).attn_metadata
    assert paged.kv_start_indices.tolist() == glm.kv_start_indices.tolist() == [253, 254, 255, 64]
    assert paged.kv_seqlens_cpu.tolist() == [65]
    assert paged.cu_seqlens_q_cpu.tolist() == [0, 4]
    assert glm.kv_seqlens_cpu is None and glm.cu_seqlens_q_cpu is None


def test_paged_verification_ragged_slots():
    slots = op_backend._get_device_kv_start_indices(
        torch.tensor([1, 4]), torch.tensor([5, 7]), torch.tensor([0, 1, 5]),
        torch.tensor([[3, 1], [5, 7]]), block_size=4, num_tokens=5, max_q_seqlen=4)
    assert slots.tolist() == [4, 23, 28, 29, 30]


@pytest.mark.parametrize('mode', ['eager', 'mixed_dp'])
def test_paged_verification_preserves_host_path(monkeypatch, step_context, mode):
    monkeypatch.setattr(op_backend.AscendOpsBackend, 'enable_graph', mode != 'eager')
    ctx = step_context(4, global_decode=mode != 'mixed_dp')
    meta = ctx.attn_metadata
    assert meta.cu_seqlens_q_cpu.tolist() == [0, 4, 8]
    assert meta.kv_seqlens_cpu.tolist() == [65, 67]
    assert meta.kv_start_indices.tolist() == [253, 254, 255, 64, 383, 448, 449, 450]


def test_paged_attention_materializes_lengths_when_graph_is_declined(step_context):
    meta = step_context(4).attn_metadata
    impl = SimpleNamespace(v_head_size=1, num_heads=1, num_kv_heads=1, scale=1.0,
                           fill_kv_cache=lambda *args, **kwargs: (None, None),
                           paged_attention_fwd=lambda *args, **kwargs: kwargs)
    result = AscendAttentionImpl.forward(impl, torch.empty(8, 1, 1), None, None, None, None, meta)
    assert result['cu_seqlens_q_cpu'].tolist() == [0, 4, 8]
    assert result['kv_seqlens_cpu'].tolist() == [65, 67]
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
        uses_device_sparse_mla=topk is None,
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
