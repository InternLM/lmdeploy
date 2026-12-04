# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
from test_ncp_cache import make_inputs

from lmdeploy.pytorch.backends.concept_state import ConceptState
from lmdeploy.pytorch.models.ncp.metadata import NCPMetadata, build_concept_metadata, iter_ncp_phases
from lmdeploy.pytorch.nn.concept_state import ConceptStateOperator


def reference_pool(hidden, bank, state, metadata):
    outputs, banks = {}, {}
    for i, (h, q, slot) in enumerate(zip(metadata.text.history_lengths, metadata.text.query_lengths,
                                        metadata.text.state_ids)):
        start, end = metadata.text.query_offsets[i:i + 2]
        carry = h % 4
        rows = torch.cat((state['encoder_pool'][slot, :carry], hidden[start:end]))
        source = torch.cat((state['encoder_bank_pool'][slot, :carry], bank[start:end]))
        complete = len(rows) // 4
        if complete:
            outputs[metadata.text.request_indices[i]] = rows[:4 * complete].reshape(
                complete, 4, hidden.shape[-1]).mean(1)
            banks[metadata.text.request_indices[i]] = source[:4 * complete].reshape(
                complete, 4, bank.shape[1], hidden.shape[-1]).mean(1)
        state['encoder_pool'][slot].zero_()
        state['encoder_bank_pool'][slot].zero_()
        state['encoder_pool'][slot, :len(rows) % 4].copy_(rows[4 * complete:])
        state['encoder_bank_pool'][slot, :len(rows) % 4].copy_(source[4 * complete:])
    return ((torch.cat([outputs[i] for i in metadata.concept.request_indices]),
             torch.cat([banks[i] for i in metadata.concept.request_indices])) if outputs else (hidden[:0], bank[:0]))


def reference_align(concepts, bank, state, metadata):
    outputs, banks = [], []
    offsets = dict(zip(metadata.concept.request_indices, metadata.concept.query_offsets))
    for request, h, q, slot in zip(metadata.text.request_indices, metadata.text.history_lengths,
                                   metadata.text.query_lengths, metadata.text.state_ids):
        offset = offsets.get(request, 0)
        n = (h + q) // 4 - h // 4
        choices = torch.cat((state['latest_concept'][slot:slot + 1], concepts[offset:offset + n]))
        sources = torch.cat((state['latest_predictor_bank'][slot:slot + 1], bank[offset:offset + n]))
        indices = (torch.arange(q, device=concepts.device) + h % 4 + 1) // 4
        outputs.append(choices[indices])
        banks.append(sources[indices])
        if n:
            state['latest_concept'][slot].copy_(concepts[offset + n - 1])
            state['latest_predictor_bank'][slot].copy_(bank[offset + n - 1])
    return torch.cat(outputs), torch.cat(banks)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA concept state')
@pytest.mark.parametrize('indexed', [False, True])
@pytest.mark.parametrize('width', [16, 4096])
@pytest.mark.parametrize('schedule', [
    [([0], [n], [1]) for n in range(1, 6)],
    [([0, 0], [8, 4], [3, 1]), ([8, 4], [3, 8], [3, 1]), ([11, 12], [1, 12], [3, 1])],
    [([0], [4098], [1]), ([4098], [1], [1]), ([4099], [1], [1])],
    [([0, 0, 0], [63, 64, 65], [1, 2, 3]), ([65, 63, 64], [1, 1, 1], [3, 1, 2]),
     ([64, 66], [9, 3], [1, 3]), ([0, 73], [3, 1], [2, 1])],
])
@torch.inference_mode()
def test_pool_alignment_and_all_state_bytes(width, schedule, indexed):
    generator = torch.Generator().manual_seed(745)
    shapes = dict(encoder_pool=(5, 3, width), encoder_bank_pool=(5, 3, 3, width),
                  latest_concept=(5, width), latest_predictor_bank=(5, 5, width))
    actual = {name: torch.zeros(shape, device='cuda', dtype=torch.bfloat16) for name, shape in shapes.items()}
    expected = {name: value.clone() for name, value in actual.items()}
    for histories, counts, slots in schedule:
        # Framework resets request-owned state when a slot starts/recomputes.
        for h, slot in zip(histories, slots):
            if h == 0:
                for state in (actual, expected):
                    for tensor in state.values():
                        tensor[slot].zero_()
        meta = NCPMetadata.build(make_inputs(histories, counts, slots).sequence_info)
        plan = build_concept_metadata(meta, 'cuda', indexed=indexed)
        def values(rows, sources=1):
            return torch.randn(rows, sources, width, generator=generator).to('cuda', torch.bfloat16)
        hidden, bank = values(sum(counts))[:, 0].contiguous(), values(sum(counts), 3)
        out, sources = ConceptStateOperator().pool(
            hidden, tuple(bank[:, i].contiguous() for i in range(3)), ConceptState(**actual), plan)
        ref, ref_bank = reference_pool(hidden, bank, expected, meta)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        torch.testing.assert_close(torch.stack(sources, 1), ref_bank, rtol=0, atol=0)
        concepts, predictor = values(len(out))[:, 0].contiguous(), values(len(out), 5)
        aligned, sources = ConceptStateOperator().align(
            concepts, tuple(predictor[:, i].contiguous() for i in range(5)), ConceptState(**actual), plan)
        ref, ref_bank = reference_align(concepts, predictor, expected, meta)
        if indexed:
            # Exactly one physical row per distinct signed (new row / incoming slot) choice.
            dense = build_concept_metadata(meta, 'cuda').aligned_rows
            assert len(aligned) == len(torch.unique(dense))
            assert torch.equal(plan.aligned_rows.index_select(0, plan.text_to_concept), dense)
            streams = (hidden, bank[:, 0], bank[:, 1], bank[:, 2])
            additions = ConceptStateOperator().add_rows(streams, aligned, plan.text_to_concept)
            for result, stream in zip(additions, streams):
                assert torch.equal(result, stream + ref)
            aligned = aligned.index_select(0, plan.text_to_concept)
            sources = tuple(x.index_select(0, plan.text_to_concept) for x in sources)
        torch.testing.assert_close(aligned, ref, rtol=0, atol=0)
        torch.testing.assert_close(torch.stack(sources, 1), ref_bank, rtol=0, atol=0)
        for name in actual:
            assert torch.equal(actual[name], expected[name]), name
        assert all(not tensor[0].any() for tensor in actual.values())


def test_phase_packing_has_no_missing_or_duplicate_positions():
    info = make_inputs([0, 255, 4097], [4098, 5, 3], [3, 1, 2], [4098, 256, 4098]).sequence_info
    phases = list(iter_ncp_phases(info, 4096))
    flattened = [row for phase in phases for row in phase.input_indices]
    assert sorted(flattened) == list(range(4106)) and len(set(flattened)) == 4106
    for phase in phases:
        assert phase.metadata.text.num_tokens <= 4096
        for h, q, cutoff in zip(phase.metadata.text.history_lengths, phase.metadata.text.query_lengths,
                                phase.metadata.phase_cutoffs):
            assert (h < cutoff and h + q <= cutoff) or (h >= cutoff and q == 1)
    # Reordered phases map cache pages through the original request indices.
    assert phases[1].request_indices[0] in (0, 1, 2)
    with pytest.raises(ValueError, match='budget'):
        list(iter_ncp_phases(info, 0))


@torch.inference_mode()
def test_raw_logits_codebook_and_weight_reload():
    from test_ncp import checkpoint_weights, make_model

    from lmdeploy.pytorch.models.ncp.concept import predict_concept
    model = make_model()
    weights = checkpoint_weights(model)
    for index in range(2):
        weights[f'model.prediction_heads.{index}.weight'].zero_()
        weights[f'model.prediction_heads.{index}.bias'] = torch.tensor([1, -2, 3], dtype=torch.bfloat16)
        weights[f'model.codebooks.{index}'] = torch.arange(24).reshape(3, 8).to(torch.bfloat16)
    model.load_weights(weights.items())
    model.update_weights()
    hidden = torch.zeros(3, 16, dtype=torch.bfloat16)
    def check():
        output = predict_concept(hidden, model.model.prediction_heads, model.model.codebooks,
                                 model.model.concept_state.project_heads)
        expected = torch.cat([weights[f'model.prediction_heads.{i}.bias'] @ weights[f'model.codebooks.{i}']
                              for i in range(2)]).expand_as(hidden)
        assert torch.equal(output, expected)
        return output
    before = check()
    pointers = model.model.prediction_heads.weight.data_ptr(), model.model.codebooks.data_ptr()
    weights['model.prediction_heads.0.bias'] *= 2
    weights['model.codebooks.1'] *= 2
    model.load_weights(weights.items())
    model.update_weights()
    after = check()
    assert not torch.equal(before, after)
    assert pointers == (model.model.prediction_heads.weight.data_ptr(), model.model.codebooks.data_ptr())


def test_prepare_inputs_preserves_graph_runner_contract():
    from types import SimpleNamespace

    from test_ncp import make_model

    from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner
    model = make_model(device='meta')
    inputs = make_inputs([0], [1], [1])
    attention = SimpleNamespace(block_offsets=inputs.block_offsets)
    context = SimpleNamespace(sequence_info=inputs.sequence_info, is_dummy=False, global_is_decoding=lambda: False,
                              input_ids=inputs.input_ids,
                              position_ids=torch.zeros(1, 1, dtype=torch.long), block_offsets=inputs.block_offsets,
                              block_caches=None, named_state_caches=None,
                              cache_config=SimpleNamespace(kernel_block_size=64),
                              attn_metadata=attention)
    caches = []
    prepared = model.prepare_inputs_for_generation(caches, context=context)
    assert prepared['past_key_values'] is caches and prepared['attn_metadata'] is attention
    prepared = CUDAGraphRunner._prepare_inputs(None, **prepared)
    assert prepared['attn_metadata'].block_offsets.dtype == torch.int32



def test_concept_order_and_phase_input_remapping():
    metadata = NCPMetadata.build(make_inputs([0, 0], [8, 4], [3, 1]).sequence_info)
    assert metadata.concept.request_indices == (1, 0)
    assert metadata.concept.state_ids == (1, 3)
    plan = build_concept_metadata(metadata, 'cpu')
    assert plan.pool_rows.tolist() == [[8, 9, 10, 11], [0, 1, 2, 3], [4, 5, 6, 7]]
    assert plan.aligned_rows.tolist() == [-4, -4, -4, 1, 1, 1, 1, 2, -2, -2, -2, 0]
    info = make_inputs([0, 256], [8, 1], [1, 2], [256, 256]).sequence_info
    phases = list(iter_ncp_phases(info, 4096))
    assert len(phases) == 1
    assert phases[0].request_indices == (1, 0)
    assert phases[0].input_indices == (8, 0, 1, 2, 3, 4, 5, 6, 7)


@torch.inference_mode()
def test_graph_runner_eager_output_contract():
    from types import SimpleNamespace

    from test_ncp import checkpoint_weights, make_model

    from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner
    model = make_model()
    model.load_weights(checkpoint_weights(model).items())
    model.update_weights()
    inputs = make_inputs([0, 0], [1, 1], [1, 2])
    metadata = NCPMetadata.build(inputs.sequence_info, is_dummy=True)
    runner = SimpleNamespace(model=model)
    output = CUDAGraphRunner._forward_eager(
        runner, input_ids=inputs.input_ids, ncp_metadata=metadata,
        sequence_info=inputs.sequence_info, is_dummy=True)
    assert set(output) == {'hidden_states'}
    assert output['hidden_states'].shape == (1, 2, 16)
    assert not output['hidden_states'].any()
    assert not model.support_cuda_graph(input_ids=inputs.input_ids)

def test_full_phase_requires_complete_input_in_original_order():
    from lmdeploy.pytorch.model_inputs import SequenceInfo

    def phases(counts, budget):
        return list(iter_ncp_phases(SequenceInfo((0,) * len(counts), counts, counts,
                                                tuple(range(1, len(counts) + 1))), budget))

    assert phases((0, 4, 4), 8)[0].covers_input(8)
    assert not phases((4, 1), 8)[0].covers_input(5)
    split = phases((32768,), 4096)
    assert len(split) == 8
    assert all(not phase.covers_input(32768) for phase in split)


@pytest.mark.parametrize('prompt_length', [600, 256], ids=['original', 'rebuilt'])
@pytest.mark.parametrize('counts,expected_pages', [
    ((0, 0, 4), [[77], [77]]),
    ((8, 0, 4), [[11, 77], [77, 11]]),
])
def test_forward_maps_inactive_requests_on_both_clocks(monkeypatch, prompt_length, counts, expected_pages):
    from types import SimpleNamespace

    from test_ncp import checkpoint_weights, make_model

    from lmdeploy.pytorch.model_inputs import SequenceInfo

    info = SequenceInfo((512, 0, 512), counts, (prompt_length,) * 3, (3, 0, 7))
    pages = torch.tensor([[11], [33], [77]])
    model = make_model()
    model.load_weights(checkpoint_weights(model).items())
    model.update_weights()
    observed = []

    def record_pages(history, query, blocks, page_size, **kwargs):
        observed.append(blocks[:, 0].tolist())

    for stack in (model.model.encoder, model.model.predictor):
        monkeypatch.setattr(stack.layers[3].attention, 'attention', SimpleNamespace(build_paged_metadata=record_pages))
    monkeypatch.setattr(model.model, 'forward', lambda hidden, *args: hidden)
    hidden = torch.zeros(1, sum(counts), model.config.hidden_size)
    result = model(inputs_embeds=hidden, ncp_metadata=NCPMetadata.build(info), sequence_info=info,
                   state_caches={}, block_caches={}, block_offsets=pages, kernel_block_size=64)
    assert observed == expected_pages
    assert result.data_ptr() == hidden.data_ptr()


def test_full_phase_reuses_metadata_without_packed_indices():
    info = make_inputs([0, 12, 1], [0, 1, 4], [1, 2, 3]).sequence_info
    meta = NCPMetadata.build(info)
    phase, = iter_ncp_phases(info, 5, meta)
    assert phase.metadata is meta and phase.covers_input(5)
    assert phase.input_ranges is None and phase.input_indices == tuple(range(5))
    assert meta.text.request_indices == (1, 2)


@pytest.mark.parametrize('wanted', [
    (range(7, 8), range(8, 9), range(19, 20)),
    (range(2, 7), range(8, 8), range(10, 19)),
    (range(0), range(0), range(0)),
])
def test_copy_selected_hidden_across_reordered_split_phases(wanted):
    from itertools import accumulate
    info = make_inputs([0, 256, 252], [8, 1, 11], [3, 1, 2], [256, 256, 256]).sequence_info
    hidden = torch.arange(40).reshape(20, 2)
    offsets = tuple(accumulate(map(len, wanted), initial=0))
    result = hidden.new_full((offsets[-1], 2), -1)
    for phase in iter_ncp_phases(info, 8, NCPMetadata.build(info)):
        assert not phase.covers_input(len(hidden))
        phase.copy_output_rows(hidden[list(phase.input_indices)], result, wanted, offsets)
    assert torch.equal(result, torch.cat([hidden[r.start:r.stop] for r in wanted]))


@pytest.mark.parametrize('history, advance', [(2, 1), (3, 3), (4, 4), (5, 6)])
def test_checkpoint_concept_state_matches_truncated_prefix(history, advance):
    """Check both inherited and newly produced pooling rows at an interior
    checkpoint."""
    slot, dest, width = 1, 2, 16
    info = make_inputs([0, history], [5, 8], [3, slot], [512, 512]).sequence_info
    phase, = iter_ncp_phases(info, 128)
    mark, = phase.concept_checkpoints({slot: (advance, dest)})
    rng = torch.Generator().manual_seed(602)
    shapes = dict(encoder_pool=(3, 3, width), encoder_bank_pool=(3, 3, 3, width),
                  latest_concept=(3, width), latest_predictor_bank=(3, 5, width))
    actual = {key: torch.randn(shape, generator=rng) for key, shape in shapes.items()}
    ref = {key: value.clone() for key, value in actual.items()}
    encoded = torch.randn(13, width, generator=rng)
    bank = torch.randn(13, 3, width, generator=rng)
    concepts = torch.randn(phase.metadata.concept.num_tokens, width, generator=rng)
    sources = torch.randn(len(concepts), 5, width, generator=rng)
    state = ConceptState(**actual)
    mark.save_pool(state, encoded, bank.unbind(1))
    mark.save_latest(state, concepts, sources.unbind(1))
    subset = NCPMetadata.build(make_inputs([history], [advance], [slot], [512]).sequence_info)
    reference_pool(encoded[5:5 + advance], bank[5:5 + advance], ref, subset)
    n = subset.concept.num_tokens
    reference_align(concepts[1:1 + n], sources[1:1 + n], ref, subset)
    for name, value in actual.items():
        assert torch.equal(value[dest], ref[name][slot]), name


def test_prompt_tail_merge_accounts_for_graph_padding_and_replay():
    from types import SimpleNamespace

    from lmdeploy.pytorch.model_inputs import SequenceInfo

    # A missing graph executes the actual rows; a much wider captured graph
    # can instead make keeping one separate tail step cheaper.
    exact = SimpleNamespace(execution_rows=lambda rows, resumed: rows)
    wide = SimpleNamespace(execution_rows=lambda rows, resumed: 2048 if rows > 640 else 640)
    info = SequenceInfo((0,), (641,), (641,), (1,))
    meta = NCPMetadata.build(info)
    assert meta.with_prompt_tail(info, 1024, (wide, None, wide)) is meta
    assert meta.with_prompt_tail(info, 1024, (exact, None, exact)).fits_single_phase(1024)
    assert meta.with_prompt_tail(info, 640, ()) is meta
    generated = SequenceInfo((640,), (5,), (641,), (1,))
    original = NCPMetadata.build(generated)
    assert original.with_prompt_tail(generated, 1024, ()) is original


def test_prompt_tail_merge_keeps_mixed_request_order_and_concept_clock():
    from lmdeploy.pytorch.model_inputs import SequenceInfo

    info = SequenceInfo((508, 0, 640), (3, 511, 1), (511, 511, 640), (3, 1, 2))
    meta = NCPMetadata.build(info).with_prompt_tail(info, 1024, ())
    phase, = iter_ncp_phases(info, 1024, meta)
    assert phase.request_indices == (2, 0, 1)
    assert phase.metadata.text.query_lengths == (1, 3, 511)
    assert phase.metadata.concept.query_lengths == (127,)
    assert phase.metadata.next_carry_lengths == (1, 3, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('num_streams', [1, 4])
@pytest.mark.parametrize('prepared_scale', [False, True])
def test_inject_concept_add_matches_separate_addition(num_streams, prepared_scale):
    from lmdeploy.pytorch.kernels.cuda.concept_injection import inject_concept, inject_concept_add

    gen = torch.Generator(device='cuda').manual_seed(313 + num_streams)
    weight = torch.randn(4096, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.1
    scale = weight + 1.0 if prepared_scale else weight
    diag = torch.randn(4096, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.2
    for rows in (0, 1, 7, 32, 64):
        hidden = torch.randn(rows, 4096, device='cuda', dtype=torch.bfloat16, generator=gen)
        # Include strided (non-contiguous row stride) streams.
        backing = torch.randn(rows, num_streams, 4128, device='cuda', dtype=torch.bfloat16, generator=gen)
        streams = tuple(backing[:, i, :4096] for i in range(num_streams))
        fused = inject_concept_add(streams, hidden, scale, diag, prepared_scale=prepared_scale)
        delta = inject_concept(hidden, scale, diag, prepared_scale=prepared_scale) if rows else hidden
        expected = tuple(stream + delta for stream in streams)
        assert len(fused) == num_streams
        for got, want in zip(fused, expected):
            assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('num_streams', [1, 4])
@pytest.mark.parametrize('prepared_scale', [False, True])
def test_inject_concept_handles_strided_weights(num_streams, prepared_scale):
    from lmdeploy.pytorch.kernels.cuda.concept_injection import inject_concept, inject_concept_add

    device = 'cuda'
    buf = torch.full((8192,), 7.0, device=device, dtype=torch.bfloat16)
    buf[::2] = 1.0 if prepared_scale else 0.0
    strided_scale = buf[::2]
    diag_buf = torch.full((8192,), 7.0, device=device, dtype=torch.bfloat16)
    diag_buf[::2] = 1.0
    strided_diag = diag_buf[::2]
    contig_scale = strided_scale.contiguous()
    contig_diag = strided_diag.contiguous()

    hidden = torch.ones(3, 4096, device=device, dtype=torch.bfloat16)
    streams = tuple(torch.zeros(3, 4096, device=device, dtype=torch.bfloat16) for _ in range(num_streams))
    ref_delta = inject_concept(hidden, contig_scale, contig_diag, prepared_scale=prepared_scale)
    expected = tuple(stream + ref_delta for stream in streams)

    for w_in, d_in in ((strided_scale, contig_diag), (contig_scale, strided_diag), (strided_scale, strided_diag)):
        assert torch.equal(inject_concept(hidden, w_in, d_in, prepared_scale=prepared_scale), ref_delta)
        fused = inject_concept_add(streams, hidden, w_in, d_in, prepared_scale=prepared_scale)
        for got, want in zip(fused, expected):
            assert torch.equal(got, want)


def test_iter_ncp_phases_merges_preemption_recompute_past_prompt():
    from lmdeploy.pytorch.model_inputs import SequenceInfo
    from lmdeploy.pytorch.models.ncp.metadata import NCPRowLayout

    # prompt=256 + 1024 generated tokens should execute as 2 bounded phases (256 + 1024), not 1025.
    info = SequenceInfo((0,), (1280,), (256,), (1,))
    phases = list(iter_ncp_phases(info, 4096))
    assert [(p.metadata.text.history_lengths, p.metadata.text.query_lengths) for p in phases] == [
        ((0,), (256,)),
        ((256,), (1024,)),
    ]
    for p in phases:
        for stage in ('encoder', 'predictor', 'decoder'):
            NCPRowLayout.build(p.metadata, stage)

    # Unaligned prompt=513 + 1024 generated tokens merges tail + generated suffix into one phase.
    unaligned = SequenceInfo((0,), (1537,), (513,), (1,))
    uphases = list(iter_ncp_phases(unaligned, 4096))
    assert [(p.metadata.text.history_lengths, p.metadata.text.query_lengths) for p in uphases] == [
        ((0,), (512,)),
        ((512,), (1025,)),
    ]

    # Very long recompute stays strictly within max_rows workspace bound.
    long_info = SequenceInfo((0,), (10000,), (256,), (1,))
    lphases = list(iter_ncp_phases(long_info, 4096))
    assert [p.metadata.text.query_lengths for p in lphases] == [(256,), (4096,), (4096,), (1552,)]

    # Ordinary prompt tail (h + q == prompt) keeps existing 1-token tail split when with_prompt_tail isn't applied.
    prompt_only = SequenceInfo((0,), (258,), (258,), (1,))
    pphases = list(iter_ncp_phases(prompt_only, 4096))
    assert [p.metadata.text.query_lengths for p in pphases] == [(256,), (1,), (1,)]
