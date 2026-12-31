# Copyright (c) OpenMMLab. All rights reserved.
"""Contract tests for the DeepSeek-V4 DSpark adapter."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from lmdeploy.pytorch.backends.cuda.attention.v4 import (
    CudaV4AttentionMetadata,
    TritonV4AttentionImpl,
    _V4DecodeExecutor,
)
from lmdeploy.pytorch.engine.cache_engine import StateCacheEngine
from lmdeploy.pytorch.kernels.cuda.v4_sparse_indices import build_prefill_sparse_indices
from lmdeploy.pytorch.model_inputs import ModelInputs
from lmdeploy.pytorch.models.deepseek_v4 import DeepseekV4ForCausalLM
from lmdeploy.pytorch.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
from lmdeploy.pytorch.models.qwen3_dspark import Qwen3DSparkModel
from lmdeploy.pytorch.spec_decode.dspark_utils import (
    parse_dspark_config,
    prepare_dspark_hf_config,
    validate_dspark_target_config,
)
from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark


def _bundled_config(**kwargs):
    values = dict(
        architectures=['DeepseekV4ForCausalLM'],
        model_type='deepseek_v4',
        vocab_size=129280,
        dspark_block_size=5,
        dspark_noise_token_id=128799,
        dspark_target_layer_ids=[40, 41, 42],
        dspark_markov_rank=256,
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_parse_bundled_deepseek_v4_dspark_uses_gamma_capacity():
    cfg = _bundled_config()
    prepare_dspark_hf_config(cfg)
    resolved = parse_dspark_config(cfg, 5, target_num_layers=43)

    assert cfg.architectures == ['DeepseekV4ForCausalLMDSpark']
    assert resolved.bundled_draft is True
    assert resolved.sample_from_anchor is True
    assert resolved.draft_query_len == 5
    assert resolved.verify_block_len == 6
    assert resolved.checkpoint_block_capacity == 5
    assert resolved.mask_token_id == 128799
    assert resolved.markov_head_type == 'vanilla'


@pytest.mark.parametrize('cache_kind', [
    'pageable', 'v4', 'small_ring', 'small_window', 'compressed',
    'extra_state', 'unknown', 'missing_ring', 'mismatched_ring',
])
def test_dspark_context_materialization_layout(cache_kind):
    proposer = DSpark(SimpleNamespace(
        mask_token_id=99,
        target_layer_ids=(1, 5),
        num_speculative_tokens=5,
        enable_adaptive_verification=False,
        dspark=SimpleNamespace(draft_query_len=5, sample_from_anchor=True, bundled_draft=cache_kind != 'pageable'),
        model_config=None,
        dist_config=SimpleNamespace(dp=1, ep=1),
    ), device='cpu')
    inputs = ModelInputs(
        input_ids=torch.arange(18).reshape(1, 18),
        seq_length=torch.tensor([6, 6, 6]),
        history_lengths=torch.tensor([10, 20, 30]),
        block_offsets=torch.zeros((3, 2), dtype=torch.int32),
        is_decoding=True,
        num_ignored_history=torch.zeros(3, dtype=torch.long),
        max_q_seqlen=6,
        max_kv_seqlen=36,
        sum_kv_seqlen=78,
    )
    target_hidden = torch.arange(36, dtype=torch.float32).reshape(1, 18, 2)
    inputs.state_offsets = torch.tensor([2, 5, 3])
    inputs.target_hidden_states = target_hidden
    named_caches = {}
    if cache_kind == 'pageable':
        model = Qwen3DSparkModel.__new__(Qwen3DSparkModel)
        torch.nn.Module.__init__(model)
    elif cache_kind == 'unknown':
        model = SimpleNamespace()
    else:
        model = DeepseekV4ForCausalLMDSpark.__new__(DeepseekV4ForCausalLMDSpark)
        torch.nn.Module.__init__(model)
        model.dspark_num_speculative_tokens = 5
        model.args = SimpleNamespace(
            window_size=4 if cache_kind == 'small_window' else 128,
            ring_storage_capacity=128 if cache_kind == 'small_ring' else 134,
            compress_ratios=(4,) if cache_kind == 'compressed' else (0,),
        )
        capacity = model.args.ring_storage_capacity
        if cache_kind == 'mismatched_ring':
            capacity -= 2
        if cache_kind != 'missing_ring':
            named_caches['v4_window_kv_fp8'] = torch.empty(1, 3, capacity, 1)
        if cache_kind == 'extra_state':
            named_caches['unvalidated_state'] = torch.empty(1)
    proposer.model = model
    cache = SimpleNamespace(
        state_cache_engine=SimpleNamespace(named_state_caches=named_caches),
        cache_config=SimpleNamespace(block_size=64),
    )
    proposer._materialize_context = lambda *args: None
    if cache_kind in ('small_ring', 'small_window', 'compressed', 'unknown'):
        with pytest.raises(ValueError, match='validated full-context'):
            proposer._validate_context_materialization()
        return
    proposer._validate_context_materialization()
    proposer.model = SimpleNamespace(get_model=lambda: model)
    if cache_kind in ('missing_ring', 'extra_state', 'mismatched_ring'):
        error = RuntimeError if cache_kind == 'mismatched_ring' else ValueError
        with pytest.raises(error, match='ring capacity|window-only'):
            proposer.prepare_warmup_forward(inputs, cache)
        return
    proposer.prepare_warmup_forward(inputs, cache)
    extra = SimpleNamespace(
        target_hidden_states=target_hidden,
        num_rejected_tokens=torch.tensor([5, 3, 0]),
    )

    class NoNonzero(TorchDispatchMode):

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten.nonzero.default
            return func(*args, **(kwargs or {}))

    with NoNonzero():
        context, hidden, lengths, starts = (
            proposer._prepare_context_materialization(inputs, extra))

    if cache_kind == 'v4':
        assert context.state_offsets is inputs.state_offsets
    else:
        assert context.state_offsets is None
    assert lengths.tolist() == [1, 3, 6]
    assert starts.tolist() == [11, 23, 36]
    assert context.is_decoding is False
    assert context.seq_length.tolist() == [6, 6, 6]
    assert context.input_ids.data_ptr() == inputs.input_ids.data_ptr()
    assert hidden.data_ptr() == target_hidden.data_ptr()
    assert hidden.shape == (18, 2)
    query = proposer._build_query_inputs(
        inputs, lengths, torch.tensor([7, 8, 9]), query_start_positions=starts)
    assert query.history_lengths.tolist() == [11, 23, 36]
    assert query.target_position_ids.reshape(3, 5)[:, 0].tolist() == [11, 23, 36]


@pytest.mark.parametrize('query_len', [5, 6])
def test_dspark_query_does_not_commit_v4_window_rows(query_len):
    """Full/compact context have identical visible state across repeated
    wraps."""
    proposer = DSpark(SimpleNamespace(
        mask_token_id=99,
        target_layer_ids=(1, 5),
        num_speculative_tokens=5,
        dspark=SimpleNamespace(draft_query_len=query_len, sample_from_anchor=query_len == 5),
        model_config=None,
    ), device='cpu')
    window, capacity, width = 128, 134, 6
    slots = torch.tensor([2, 0, 3])
    history = torch.tensor([126, 132, 400])

    def payload(state):
        raw = state.named_state_caches['v4_window_kv_fp8'].view(torch.uint8).view(1, 4, -1)
        return raw[..., :capacity * 576].view(1, 4, capacity, 576).view(torch.float32)

    engines = []
    for _ in range(2):
        state = object.__new__(StateCacheEngine)
        state._named_state_caches = {
            'v4_window_kv_fp8': torch.zeros(1, 4, capacity, 584, dtype=torch.uint8).view(torch.float8_e4m3fn),
        }
        for slot, start in zip(slots.tolist(), history.tolist(), strict=True):
            positions = torch.arange(max(0, start - window), start)
            payload(state)[0, slot, positions % capacity, 0] = (
                positions.float() + slot * 10000)
        engines.append(SimpleNamespace(state_cache_engine=state))

    def visible(cache, starts):
        tensor = payload(cache.state_cache_engine)
        return [tensor[0, slot, torch.arange(max(0, start - window), start) % capacity].clone()
                for slot, start in zip(slots.tolist(), starts.tolist(), strict=True)]

    def fake_forward(inputs, cache_engine):
        # Observe exactly the historical range used by the raw-KV flatten path,
        # then simulate query KV writes that must be rolled back.
        result = visible(cache_engine, inputs.history_lengths)
        tensor = payload(cache_engine.state_cache_engine)
        rows = (inputs.history_lengths[:, None] + torch.arange(query_len)[None]) % capacity
        tensor[:, slots[:, None], rows] = -1
        return result

    proposer._forward = fake_forward
    for step in range(96):
        lengths = torch.tensor([1, 3, 6]).roll(step % 3)
        for full, cache in enumerate(engines):
            tensor = payload(cache.state_cache_engine)
            for slot, start, length in zip(slots.tolist(), history.tolist(), lengths.tolist(), strict=True):
                positions = torch.arange(start, start + (width if full else length))
                tensor[0, slot, positions % capacity, 0] = positions.float() + slot * 10000
        starts = history + lengths
        query = ModelInputs(
            input_ids=torch.zeros((1, 3 * query_len), dtype=torch.long),
            seq_length=torch.full((3,), query_len),
            history_lengths=starts,
            block_offsets=torch.zeros((3, 2), dtype=torch.int32),
            is_decoding=True,
            num_ignored_history=torch.zeros(3, dtype=torch.long),
            max_q_seqlen=query_len,
            max_kv_seqlen=int(starts.max()) + query_len,
            sum_kv_seqlen=int(starts.sum()) + 3 * query_len,
            state_offsets=slots,
        )
        expected = visible(engines[0], starts)
        for cache in engines:
            before = cache.state_cache_engine.named_state_caches['v4_window_kv_fp8'].clone()
            actual = proposer._forward_query(query, cache)
            for lhs, rhs in zip(actual, expected, strict=True):
                torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
            torch.testing.assert_close(
                cache.state_cache_engine.named_state_caches['v4_window_kv_fp8'].view(torch.uint8),
                before.view(torch.uint8), rtol=0, atol=0)
        history = starts


def test_deepseek_v4_cudagraph_preserves_aux_hidden_states():
    output_buffers = {
        'hidden_states': torch.arange(48).view(1, 3, 2, 8),
        'aux_hidden_states': torch.arange(60).view(1, 3, 20),
    }
    model = object.__new__(DeepseekV4ForCausalLM)
    outputs = model.get_outputs_cudagraph(output_buffers,
                                           torch.zeros((1, 2), dtype=torch.long))
    assert outputs['hidden_states'].shape == (1, 2, 2, 8)
    assert outputs['aux_hidden_states'].shape == (1, 2, 20)


def test_deepseek_v4_dspark_cudagraph_discards_padded_proposals():
    output_buffers = {
        'hidden_states': torch.arange(80).view(1, 20, 4),
        'draft_token_ids': torch.arange(20).view(4, 5),
    }
    model = object.__new__(DeepseekV4ForCausalLMDSpark)
    model.dspark_draft_query_len = 5
    outputs = model.get_outputs_cudagraph(
        output_buffers, torch.zeros((1, 15), dtype=torch.long))

    assert outputs['hidden_states'].shape == (1, 15, 4)
    assert outputs['draft_token_ids'].shape == (3, 5)
    assert outputs['draft_token_ids'].tolist() == [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
        [10, 11, 12, 13, 14],
    ]


def test_v4_rectangular_spec_block_is_marked_for_packed_decode():
    attn = SimpleNamespace(
        is_decoding=True,
        block_offsets=torch.zeros((2, 4), dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 5, 10], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 15, 35], dtype=torch.int32),
        kv_seqlens=torch.tensor([15, 20], dtype=torch.int32),
        q_seqlens=torch.tensor([5, 5], dtype=torch.int32),
    )
    step = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64, num_gpu_blocks=4),
        max_q_seqlen=5,
        max_kv_seqlen=20,
        sum_kv_seqlen=35,
    )
    meta = CudaV4AttentionMetadata.from_step_context(attn, step)

    assert meta.is_decoding is False
    assert meta.is_rectangular_decode is True
    assert meta.max_kv_seqlen == 4 * 64  # Fixed table capacity when session bound is absent.
    assert meta.causal is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_v4_rectangular_cudagraph_builds_packed_decode_metadata(monkeypatch):
    device = torch.device('cuda')
    attn = SimpleNamespace(
        is_decoding=True,
        # CUDA graphs pad this table to the global pool. Keep it deliberately
        # wider than the logical per-request session bound below.
        block_offsets=torch.zeros((4, 64), dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor([0, 5, 10, 15, 20], dtype=torch.int32,
                                 device=device),
        cu_seqlens_k=torch.tensor([0, 5, 10, 15, 20], dtype=torch.int32,
                                 device=device),
        kv_seqlens=torch.full((4, ), 5, dtype=torch.int32, device=device),
        q_seqlens=torch.full((4, ), 5, dtype=torch.int32, device=device),
    )
    step = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64, num_gpu_blocks=8,
                                     max_session_len=512),
        max_q_seqlen=5,
        max_kv_seqlen=5,
        sum_kv_seqlen=20,
    )
    from lmdeploy.pytorch.backends.cuda.attention import v4

    calls = []
    build = v4.build_rectangular_decode_prefix_compressed_sparse_indices

    def record(*args, **kwargs):
        calls.append((args[3], kwargs['max_topk']))
        return build(*args, **kwargs)

    monkeypatch.setattr(v4, 'build_rectangular_decode_prefix_compressed_sparse_indices', record)
    monkeypatch.setattr(CudaV4AttentionMetadata, '_build_index_score_meta',
                        staticmethod(lambda meta, ratio, lengths, pages: (ratio, lengths, pages)))
    slot = torch.tensor([0, 1, 2, -1], dtype=torch.long, device=device)
    meta = CudaV4AttentionMetadata.from_step_context(
        attn, step, window_size=128, ring_storage_capacity=132, slot=slot)

    assert meta.is_decoding is False
    assert meta.is_rectangular_decode is True
    assert meta.max_kv_seqlen == 512
    assert meta.sum_kv_seqlen == 20
    # Every token belonging to the padded graph row retains the negative
    # sentinel, so the FP8 pack kernel suppresses its persistent-state writes.
    assert meta.rectangular_decode.write_slot.tolist() == [
        0, 0, 0, 0, 0,
        1, 1, 1, 1, 1,
        2, 2, 2, 2, 2,
        -1, -1, -1, -1, -1,
    ]
    assert meta.rectangular_decode.write_pos[:5].tolist() == [0, 1, 2, 3, 4]
    # Causal target rows expose only their position-specific candidate prefix.
    assert meta.rectangular_decode.topk_length[:5].tolist() == [1, 2, 3, 4, 5]
    assert meta.rectangular_decode.topk_length[-5:].tolist() == [1] * 5
    assert calls == [(128, 512 // 128)]
    r4 = meta.get_ratio_meta(4)
    assert r4.decode.indices is None
    ratio, lengths, pages = r4.index_score_meta
    assert ratio == 4
    assert lengths.tolist() == [0, 0, 0, 1, 1] * 3 + [1] * 5
    torch.testing.assert_close(pages, attn.block_offsets[:, :8].repeat_interleave(5, dim=0))
    assert meta.get_ratio_meta(128).decode.indices.shape == (20, 1, 128)


def test_dspark_lookahead_matches_scheduler_for_target_and_draft():
    from lmdeploy.pytorch.engine.engine import _set_decode_lookahead

    cache, draft = SimpleNamespace(), SimpleNamespace()
    spec = SimpleNamespace(method='dspark', num_speculative_tokens=3, cache_config=draft)
    _set_decode_lookahead(cache, SimpleNamespace(prefill_interval=1), spec)
    assert cache.decode_lookahead == draft.decode_lookahead == 8
    assert (16510 + cache.decode_lookahead) // 128 >= 129


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_rectangular_lookahead_crosses_r128_boundary(monkeypatch):
    def tensor(values):
        return torch.tensor(values, dtype=torch.int32, device='cuda')

    pages = torch.arange(73108, dtype=torch.int32, device='cuda')[None]
    attn = SimpleNamespace(is_decoding=True, block_offsets=pages, cu_seqlens_q=tensor([0, 4]),
                           cu_seqlens_k=tensor([0, 16513]), kv_seqlens=tensor([16513]), q_seqlens=tensor([4]))
    step = SimpleNamespace(cache_config=SimpleNamespace(block_size=256, num_gpu_blocks=73108,
                                                 max_session_len=16511, decode_lookahead=8),
                           max_q_seqlen=4, max_kv_seqlen=16513, sum_kv_seqlen=16513)
    monkeypatch.setattr(CudaV4AttentionMetadata, '_build_index_score_meta',
                        staticmethod(lambda meta, ratio, lengths, pages: pages))
    meta = CudaV4AttentionMetadata.from_step_context(attn, step, window_size=128, ring_storage_capacity=131,
                                                      slot=tensor([0]).long())
    r128 = meta.get_ratio_meta(128).decode
    assert r128.topk_length.max().item() == 129
    assert r128.indices.size(-1) == 256
    torch.testing.assert_close(meta.get_ratio_meta(4).index_score_meta, pages[:, :65].expand(4, -1))


def test_v4_rectangular_workspace_caps_global_graph_pool():
    # Regression for TP8/B128 graph buffers with a ~73k-block global pool.
    # A meta tensor keeps this CPU test allocation-free while preserving the
    # real page-table shape used by the bound calculation.
    meta = SimpleNamespace(
        is_decoding=False,
        max_kv_seqlen=1_048_576,
        block_offsets=torch.empty((128, 73_108), device='meta'),
        block_size=256,
    )
    assert CudaV4AttentionMetadata._get_index_score_max_len(meta, 4) == 262_144
    assert CudaV4AttentionMetadata._get_index_score_max_len(meta, 128) == 8192

    # The physical page table remains the fallback and upper bound when it is
    # smaller than the logical session capacity.
    meta.block_offsets = torch.empty((128, 128), device='meta')
    assert CudaV4AttentionMetadata._get_index_score_max_len(meta, 4) == 8192


def test_v4_decode_window_write_preserves_padded_slot_sentinel():
    seen = {}

    class FakeImpl:

        @staticmethod
        def _pack_window_fp8(kv, cache, slot, position):
            seen['slot'] = slot.clone()

    executor = _V4DecodeExecutor(FakeImpl())
    kv = torch.zeros(2, 1, 4)
    cache = torch.zeros(2, 8, 4)
    slot = torch.tensor([0, -1])
    meta = SimpleNamespace(
        decode_window=SimpleNamespace(window_pos=torch.tensor([3, 3])))

    selected = executor._write_window(
        kv, cache, slot, meta)

    assert seen['slot'].tolist() == [0, -1]
    assert selected.shape == (2, 8, 4)


@pytest.mark.parametrize(('causal', 'expected'), [
    (True, 'rectangular'),
    (False, 'prefill'),
])
def test_v4_rectangular_dispatch_preserves_causal_mode(causal, expected):
    """Draft blocks cannot enter the causal target-only executor."""

    class FakeExecutor:

        def __init__(self, name):
            self.name = name

        def forward(self, *args, **kwargs):
            return self.name

    impl = object.__new__(TritonV4AttentionImpl)
    impl._decode_executor = FakeExecutor('decode')
    impl._rectangular_decode_executor = FakeExecutor('rectangular')
    impl._prefill_executor = FakeExecutor('prefill')
    # Supply rectangular metadata in both cases so the dispatch itself, not
    # merely metadata construction, enforces the causal-only contract.
    meta = SimpleNamespace(
        is_decoding=False,
        is_rectangular_decode=True,
        causal=causal,
        rectangular_decode=object(),
    )

    actual = impl.forward(None, None, None, meta, None, None, None)

    assert actual == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('history', [127, 128, 135])
@pytest.mark.parametrize('width, causal', [(1, True), (1, False), (3, False)])
def test_v4_dspark_draft_metadata_builds_block_noncausal_indices(monkeypatch, history, width, causal):
    """Exercise the metadata/index path used by the bundled draft."""
    device = torch.device('cuda')
    attn = SimpleNamespace(
        is_decoding=True,
        block_offsets=torch.zeros((1, 1), dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor([0, width], dtype=torch.int32, device=device),
        cu_seqlens_k=torch.tensor([0, history + width], dtype=torch.int32, device=device),
        kv_seqlens=torch.tensor([history + width], dtype=torch.int32, device=device),
        q_seqlens=torch.tensor([width], dtype=torch.int32, device=device),
    )
    step = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=256, num_gpu_blocks=1,
                                     max_session_len=256),
        max_q_seqlen=width,
        max_kv_seqlen=history + width,
        sum_kv_seqlen=history + width,
    )
    monkeypatch.setattr(
        CudaV4AttentionMetadata,
        '_build_prefill_index_score_meta',
        staticmethod(lambda *args, **kwargs: None),
    )
    monkeypatch.setattr(CudaV4AttentionMetadata, '_build_decode_index_score_meta',
                        staticmethod(lambda *args, **kwargs: None))
    meta = CudaV4AttentionMetadata.from_step_context(
        attn,
        step,
        window_size=128,
        ring_storage_capacity=132,
        slot=torch.tensor([0], dtype=torch.long, device=device),
        causal=causal,
    )
    assert attn.is_decoding is True
    if causal:
        assert meta.is_decoding and not meta.is_rectangular_decode
        assert meta.decode_window.topk_length.item() == 128
        return
    assert not meta.is_decoding

    # Rectangular describes the scheduler shape, but the draft deliberately
    # receives sparse-prefill metadata rather than causal target metadata.
    assert meta.is_rectangular_decode is True
    assert meta.causal is False
    assert meta.rectangular_decode is None
    assert meta.prefill_shared is not None
    prefill = meta.get_ratio_meta(0).prefill
    topk, topk_len = build_prefill_sparse_indices(
        start_pos=meta.start_pos,
        total_lens=meta.kv_seqlens,
        token_seq=meta.prefill_shared.token_seq,
        token_pos=meta.prefill_shared.token_pos,
        cu_seqlens_k=prefill.cu_seqlens_k,
        uncompressed_kv_lens=meta.prefill_shared.uncompressed_kv_lens,
        window_size=128,
        causal=False,
        max_q_seqlen=width,
    )

    count = min(history, 128) + width
    expected = torch.arange(count, dtype=torch.int32, device=device)
    torch.testing.assert_close(topk[:, 0, :count], expected.expand(width, -1))
    torch.testing.assert_close(topk_len, torch.full((width,), count, dtype=torch.int32, device=device))


@pytest.mark.parametrize('device_name', ['cpu', 'cuda'])
def test_v4_kv_only_metadata_matches_window_writes_without_scalar_read(device_name):
    """The KV-only path preserves cutoff, wrap, empty requests and padded
    slots."""
    if device_name == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    device = torch.device(device_name)
    impl = TritonV4AttentionImpl.__new__(TritonV4AttentionImpl)
    impl.compress_ratio = 0
    impl.window_size = 128
    impl.ring_storage_capacity = 134
    lengths = [2, 0, 137, 1]
    starts = [133, 0, 30, 260]
    slots = [2, -1, 0, -1]
    q = torch.tensor(lengths, dtype=torch.int32, device=device)
    cu = torch.tensor([0, 2, 2, 139, 140], dtype=torch.int32, device=device)
    kv = torch.tensor([s + n for s, n in zip(starts, lengths)], dtype=torch.int32, device=device)
    positions = torch.tensor([s + i for s, n in zip(starts, lengths) for i in range(n)], device=device)
    state_ids = torch.tensor(slots, device=device)
    attn = SimpleNamespace(is_decoding=False, q_seqlens=q, cu_seqlens_q=cu, kv_seqlens=kv)

    class NoScalarRead(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten._local_scalar_dense.default
            return func(*args, **(kwargs or {}))

    def build():
        return impl.build_cache_write_metadata(attn, positions, state_ids, positions.numel())

    with NoScalarRead():
        meta = build()
    expected_slots = torch.tensor([slot for slot, n in zip(slots, lengths) for _ in range(n)], device=device)
    expected_pos = torch.tensor([
        (s + i) % 134 if s + i >= max(0, s + n - 128) else -1
        for s, n in zip(starts, lengths) for i in range(n)
    ], device=device)
    torch.testing.assert_close(meta.slot, expected_slots)
    torch.testing.assert_close(meta.ring_pos, expected_pos)
    if device_name == 'cuda':
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = build()
        for shift in (1, 134, 129):
            positions.add_(shift)
            kv.add_(shift)
            graph.replay()
            reference = build()
            torch.testing.assert_close(replayed.slot, reference.slot)
            torch.testing.assert_close(replayed.ring_pos, reference.ring_pos)
    impl.compress_ratio = 4
    assert build() is None
    impl.compress_ratio = 0
    attn.is_decoding = True
    assert build() is None


@pytest.mark.parametrize('dp,tp,ep', [(1, 2, 2), (2, 1, 2), (2, 4, 4)])
def test_v4_query_projection_matches_attention_head_sharding(monkeypatch, dp, tp, ep):
    from torch import nn

    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.models import deepseek_v4 as model
    from lmdeploy.pytorch.nn import linear

    cfg = DistConfig(dp=dp, tp=tp, ep=ep)
    monkeypatch.setattr(model, 'get_tp_world_rank', lambda *_: (cfg.attn_tp, 0))
    monkeypatch.setattr(linear, 'get_dist_manager', lambda: SimpleNamespace(current_config=lambda: cfg))

    def build_linear(in_features, out_features, is_tp, **kwargs):
        # Exercise the real columnwise builder's distributed policy, replacing
        # only the device-specific implementation underneath it.
        local_out = out_features // cfg.attn_tp if is_tp else out_features
        return nn.Linear(in_features, local_out, bias=False)

    monkeypatch.setattr(linear, 'build_linear', build_linear)
    for name in ('RMSNorm', 'DeepseekV4BMM', 'build_o_proj', 'NativeV4Attention', 'ApplyRotaryEmb'):
        monkeypatch.setattr(model, name, lambda *args, **kwargs: nn.Identity())
    args = SimpleNamespace(n_heads=8, head_dim=4, rope_head_dim=2, o_groups=4, n_groups=4,
                           window_size=128, ring_storage_capacity=132, compress_ratios=[0],
                           norm_eps=1e-6, o_lora_rank=4, dim=16, q_lora_rank=8)
    attn = model.Attention(SimpleNamespace(attention_bias=False), 0, args, torch.float32, 'cpu')
    projected = attn.wq_b(torch.zeros(1, 3, args.q_lora_rank))
    assert projected.shape[-1] == attn.n_local_heads * args.head_dim
    assert projected.unflatten(-1, (attn.n_local_heads, args.head_dim)).shape == (
        1, 3, args.n_heads // cfg.attn_tp, args.head_dim)


@pytest.mark.parametrize('bundled', [False, True])
def test_v4_dspark_rejects_cross_family_pairing(bundled):
    target = SimpleNamespace(model_type='qwen3_5' if bundled else 'deepseek_v4')
    with pytest.raises(ValueError, match='requires its bundled DeepSeek-V4 draft and target'):
        validate_dspark_target_config(None, target, SimpleNamespace(bundled_draft=bundled))
