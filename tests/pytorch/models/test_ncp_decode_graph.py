# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.model_inputs import SequenceInfo
from lmdeploy.pytorch.models.ncp.decode_graph import (
    NCPDecodeGraphInputs,
    covering_page_graph,
    decode_key,
    prepare_decode,
    text_capture_sizes,
    warmup_decode_samples,
)
from lmdeploy.pytorch.models.ncp.metadata import NCPMetadata


def test_covering_graph_preserves_execution_layout_and_both_page_widths():
    key = (32, True, False, 1, 8, 128, 64)
    prefix = key[:-2]
    wrong_layouts = [(24, True, False, 1, 8), (32, True, False, 1, 16),
                     (32, True, True, 1, 8), (32, True, False, 2, 8)]
    misses = [layout + (256, 256) for layout in wrong_layouts]
    misses.extend((prefix + (64, 64), prefix + (256, 32)))
    assert covering_page_graph(key, misses) is None
    smaller = prefix + (128, 128)
    assert covering_page_graph(key, [*misses, prefix + (256, 64), smaller]) == smaller


def test_whole_decode_binds_real_slots_and_separate_page_widths():
    info = SequenceInfo((2112, 7, 10), (1, 1, 1), (2100, 7, 10), (3, 2, 1))
    metadata = NCPMetadata.build(info)
    table = torch.zeros(3, 64, dtype=torch.int32)

    def prepare_metadata(stage, pages, page_size, rotary, *, decode_padding):
        return pages.size(1), decode_padding

    attention = SimpleNamespace(prepare_metadata=prepare_metadata)
    stack = SimpleNamespace(layers=[SimpleNamespace(attention=attention)] * 4, mla_attention=attention)
    model = SimpleNamespace(model=SimpleNamespace(encoder=stack, predictor=stack), rotary=None)
    inputs = dict(ncp_metadata=metadata, block_offsets=table, kernel_block_size=64)
    _, _, _, reserved = prepare_decode(model, inputs, 4, reserved_pages=80)
    assert reserved == ((128, 1), (128, 0), (128, 1))
    assert decode_key(metadata, 64) == (1, 64, 32)
    layouts, routing, gdn, mla = prepare_decode(model, inputs, 4)
    assert [layout.num_rows for layout in layouts] == [4, 1, 4]
    assert mla == ((64, 1), (32, 0), (64, 1))
    assert gdn[0].slots.tolist() == [3, 2, 1, 0]
    assert routing.carry_slots.tolist() == [3, 2, 1, 0]
    assert gdn[0] is gdn[2] and mla[0] is mla[2]
    layouts, _, _, _ = prepare_decode(model, inputs)
    assert [layout.num_rows for layout in layouts] == [3, 1, 3]


@pytest.mark.parametrize(('histories', 'widths'), [
    ((2044, 2045, 2046, 2047), (64, 64)),
    ((2048, 2045, 2046, 2047), (64, 64)),
    ((4096, 7, 10, 8), (128, 64)),
    ((4096, 8, 10, 8), (128, 0)),
])
def test_decode_page_reservation_covers_growth_and_skew(histories, widths):
    metadata = NCPMetadata.build(SequenceInfo(histories, (1,) * 4, histories, (1, 2, 3, 4)))
    assert decode_key(metadata, 64, reserved_pages=40)[1:] == widths


def test_dynamic_window_decode_key_is_stable_across_context_lengths():
    # With reserved page capacity covering the full session, the graph key no
    # longer changes when a decode request's history crosses 2048/4096 tokens.
    keys = []
    for history in (1024, 2048, 4096):
        histories = (history, history, history, history)
        metadata = NCPMetadata.build(SequenceInfo(histories, (1,) * 4, histories, (1, 2, 3, 4)))
        keys.append(decode_key(metadata, 64, reserved_pages=4096))
    assert keys[0] == keys[1] == keys[2]


def test_decode_warmup_covers_both_clocks_and_respects_capacity():
    sizes = text_capture_sizes(23)
    assert sizes == [1, 2, 4, 8, 16, 23]
    assert text_capture_sizes(64)[-3:] == [48, 56, 64]
    samples = list(warmup_decode_samples([23]))
    assert [sum(h % 4 == 3 for h in hist) for hist, _, _ in samples] == [0, 1, 2, 4, 8, 16, 23]
    for hist, lengths, decoding in samples:
        assert len(hist) == 23 and lengths == (1,) * 23 and decoding
    assert len(list(warmup_decode_samples(text_capture_sizes(1024)))) == 66


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA paged attention and graph buffer binding')
@pytest.mark.parametrize('compact', [True, False])
@pytest.mark.parametrize('active_concepts', [0, 3])
@pytest.mark.parametrize('reserved_pages', [0, 140])
def test_decode_refills_captured_rows_and_pages(compact, active_concepts, reserved_pages, monkeypatch):
    from functools import partial

    from lmdeploy.pytorch.models.ncp.layers import NCPMLAttention
    from lmdeploy.pytorch.nn.attention import Attention

    attention = Attention(24, 256, paged_prefill=True, num_splits=1, device='cuda')
    layer = SimpleNamespace(attention=attention, compact_cache=compact, _get_attention=lambda device: attention)
    layer.prepare_metadata = partial(NCPMLAttention.prepare_metadata, layer)
    layer._compact_attention_metadata = partial(NCPMLAttention._compact_attention_metadata, layer)
    stack = SimpleNamespace(layers=[SimpleNamespace(attention=layer)] * 4, mla_attention=layer)
    rotary = SimpleNamespace(inv_freq=torch.ones(32, dtype=torch.float32, device='cuda'), mscale=1.0)
    model = SimpleNamespace(model=SimpleNamespace(encoder=stack, decoder=stack, predictor=stack), rotary=rotary)
    table = torch.arange(8 * 80, device='cuda', dtype=torch.int32).reshape(8, 80)
    if active_concepts and compact:
        # Wider than a kernel tile on both clocks, with partially used final tiles in the source.
        table = torch.arange(8 * 640, device='cuda', dtype=torch.int32).reshape(8, 640)
    bindings = None
    if not compact:
        # Give every scheduler byte a deterministic value so stale output is observable even
        # when FA3 would leave some of its real scheduling workspace uninitialized.
        def schedule(meta):
            return meta.kv_seqlens + 17

        monkeypatch.setattr(attention.impl, 'build_paged_scheduler', schedule)
    # A noncontiguous page view can alias live engine storage on the first step. Then change
    # physical page IDs, crossing requests, row order, slots, and the number of padded rows.
    for turn, (histories, slots) in enumerate([
            ((63, 130, 123, 59, 258, 261, 260, 511), (1, 2, 3, 4, 8, 6, 7, 9)),
            ((64, 131, 124, 63, 259, 262, 0, 0), (9, 6, 1, 4, 3, 8, 0, 0)),
            ((0, 63, 0, 127, 62, 0, 67, 0), (0, 3, 0, 8, 1, 0, 4, 0))]):
        if active_concepts and compact:
            histories = list(histories)
            histories[0 if turn == 0 else 1] += 140 * 64
            histories = tuple(histories)
        if not active_concepts:
            histories = tuple(h - 1 if h % 4 == 3 else h for h in histories)
        lengths = tuple(int(bool(slot)) for slot in slots)
        metadata = NCPMetadata.build(SequenceInfo(histories, lengths, histories, slots))
        pages = (table + 1000 * turn)[:, ::2 if turn != 1 else 3]
        inputs = dict(ncp_metadata=metadata, block_offsets=pages, kernel_block_size=64)
        if bindings is None:
            bindings = NCPDecodeGraphInputs.allocate(model, inputs, 8, reserved_pages)
            capture_address = bindings.step[3][0].attention.block_offsets.data_ptr()
            assert capture_address != pages.data_ptr()
        bindings.fill(inputs)
        _, actual, gdn, mla = bindings.step
        _, expected, ref_gdn, ref_mla = prepare_decode(model, inputs, 8, reserved_pages)
        assert mla[0] is mla[2] and gdn[0] is gdn[2]
        assert mla[0].attention.block_offsets.data_ptr() == capture_address
        for field in fields(expected):
            reference = getattr(expected, field.name)
            tensor = getattr(actual, field.name)
            if reference is None:
                assert tensor is None, field.name
            else:
                assert torch.equal(tensor, reference), field.name
        for layer_id in (0, 1):
            clock, reference = mla[layer_id], ref_mla[layer_id]
            if reference is None:
                assert clock is None
                continue
            assert torch.equal(gdn[layer_id].slots, ref_gdn[layer_id].slots)
            assert torch.equal(clock.positions, reference.positions)
            for name in ('block_offsets', 'kv_seqlens', 'q_seqlens', 'cu_seqlens_q'):
                assert torch.equal(getattr(clock.attention, name), getattr(reference.attention, name)), name
            if compact:
                assert clock.attention.scheduler_metadata is None
            else:
                assert torch.equal(clock.attention.scheduler_metadata, reference.attention.scheduler_metadata)


def test_support_cuda_graph_allows_cuda_and_ascend_backends(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.ncp import decode_graph

    mixin = decode_graph.NCPGraphMixin()
    meta = SimpleNamespace(
        text=SimpleNamespace(query_lengths=(1,), history_lengths=(4,)),
        concept=SimpleNamespace(history_lengths=(1,)),
    )
    kwargs = dict(input_ids=torch.tensor([[1]]), ncp_metadata=meta, is_dummy=False, inputs_embeds=None)
    monkeypatch.setattr(decode_graph, 'get_backend', lambda: SimpleNamespace(get_name=lambda: 'ascend'))
    assert mixin.support_cuda_graph(**kwargs) is True
    monkeypatch.setattr(decode_graph, 'get_backend', lambda: SimpleNamespace(get_name=lambda: 'cuda'))
    assert mixin.support_cuda_graph(**kwargs) is True
    monkeypatch.setattr(decode_graph, 'get_backend', lambda: SimpleNamespace(get_name=lambda: 'other'))
    assert mixin.support_cuda_graph(**kwargs) is False


@pytest.mark.parametrize('backend_name', ['cuda', 'ascend'])
def test_support_cuda_graph_history_window_is_ascend_only(monkeypatch, backend_name):
    """The static graph-read-window session gate applies to Ascend only.

    CUDA's compact MLA guards history per call, so long requests must keep using the CUDA decode graph instead of
    silently falling back to eager.
    """
    from lmdeploy.pytorch import envs as _envs
    from lmdeploy.pytorch.models.ncp import decode_graph as _dg

    def build_meta(history):
        return SimpleNamespace(
            text=SimpleNamespace(query_lengths=(1,), history_lengths=(history,)),
            concept=SimpleNamespace(history_lengths=(min(history, 4),)),
        )

    def support(history, window, *, dynamic=False):
        monkeypatch.setattr(_envs, 'ncp_graph_window', window, raising=False)
        meta = build_meta(history)
        kw = dict(input_ids=torch.tensor([[1]]), ncp_metadata=meta, is_dummy=False, inputs_embeds=None)
        monkeypatch.setattr(_dg, 'get_backend',
                            lambda: SimpleNamespace(get_name=lambda: backend_name))
        mixin = _dg.NCPGraphMixin()
        if dynamic:
            mixin.config = SimpleNamespace(kv_lora_rank=512, qk_pos_emb_head_dim=64)
        return mixin.support_cuda_graph(**kw)

    assert support(100, 2048) is True
    assert support(2047, 2048) is True
    # Dynamic-window eligibility also requires compatible MLA geometry.
    monkeypatch.setattr(_envs, 'ncp_mla_dyn_window', True, raising=False)
    mixin_small = _dg.NCPGraphMixin()
    mixin_small.config = SimpleNamespace(kv_lora_rank=8, qk_pos_emb_head_dim=64)
    assert mixin_small._dynamic_window_eligible() is False
    mixin_ok = _dg.NCPGraphMixin()
    mixin_ok.config = SimpleNamespace(kv_lora_rank=512, qk_pos_emb_head_dim=64)
    assert mixin_ok._dynamic_window_eligible() is True
    monkeypatch.setattr(_envs, 'ncp_mla_dyn_window', False, raising=False)
    assert mixin_ok._dynamic_window_eligible() is False
    monkeypatch.setattr(_envs, 'ncp_mla_dyn_window', True, raising=False)
    if backend_name == 'cuda':
        # No session-length gate on CUDA.
        assert support(2048, 2048) is True
        assert support(4096, 2048) is True
    else:
        monkeypatch.setattr(_envs, 'ncp_mla_dyn_window', False, raising=False)
        # The static read window keeps longer requests on the eager path.
        assert support(2048, 2048) is False
        assert support(4096, 2048) is False
        # Dynamic-window compact MLA graph has no sequence-length gate.
        monkeypatch.setattr(_envs, 'ncp_mla_dyn_window', True, raising=False)
        assert support(2048, 2048, dynamic=True) is True
        assert support(4096, 2048, dynamic=True) is True
        assert support(16384, 2048, dynamic=True) is True


def test_dynamic_window_eligibility_matches_kernel_dispatch(monkeypatch):
    """Graph gate and MLA dispatch must agree on the dynamic kernel path.

    With NCP_MLA_TRITON=0 (or a missing dynamic kernel) the MLA forward
    dispatches the static read-window path; the graph gate must then reject
    long contexts instead of capturing a graph that silently truncates KV.
    """
    from types import SimpleNamespace

    from lmdeploy.pytorch import envs as _envs
    from lmdeploy.pytorch.backends.default import mla_projection as _mp
    from lmdeploy.pytorch.models.ncp import decode_graph as _dg

    monkeypatch.setattr(_envs, 'ncp_mla_dyn_window', True, raising=False)
    monkeypatch.setattr(_envs, 'ncp_mla_triton', True, raising=False)
    monkeypatch.setattr(_envs, 'ncp_graph_window', 2048, raising=False)
    monkeypatch.setattr(_mp, '_HAS_DYN_MLA', True)
    monkeypatch.setattr(_dg, 'get_backend', lambda: SimpleNamespace(get_name=lambda: 'ascend'))

    mixin = _dg.NCPGraphMixin()
    mixin.config = SimpleNamespace(kv_lora_rank=512, qk_pos_emb_head_dim=64)
    assert mixin._dynamic_window_eligible() is True
    assert _mp.dynamic_window_decode_available(512, 64) is True

    # Triton kill switch: dispatch uses the static path, so eligibility is off.
    monkeypatch.setattr(_envs, 'ncp_mla_triton', False, raising=False)
    assert _mp.dynamic_window_decode_available(512, 64) is False
    assert mixin._dynamic_window_eligible() is False
    meta = SimpleNamespace(
        text=SimpleNamespace(query_lengths=(1,), history_lengths=(4096,)),
        concept=SimpleNamespace(history_lengths=(4,)),
    )
    kw = dict(input_ids=torch.tensor([[1]]), ncp_metadata=meta, is_dummy=False, inputs_embeds=None)
    assert mixin.support_cuda_graph(**kw) is False

    # Missing dynamic kernel has the same effect even with Triton enabled.
    monkeypatch.setattr(_envs, 'ncp_mla_triton', True, raising=False)
    monkeypatch.setattr(_mp, '_HAS_DYN_MLA', False)
    monkeypatch.setattr(_mp, '_dynamic_decode_fn', None)
    assert mixin._dynamic_window_eligible() is False
    assert mixin.support_cuda_graph(**kw) is False
